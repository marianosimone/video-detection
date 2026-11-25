import argparse
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import av
import cv2
from speciesnet import SpeciesNet

# --- CONFIGURATION ---
COUNTRY_CODE = "USA"
STATE_CODE = "CO"

DET_CONFIDENCE = 0.25
CLS_CONFIDENCE = 0.35
MIN_DETECTION_FRAMES = 2
SAMPLE_EVERY_N_FRAMES = 10
MAX_FRAMES_TO_SCAN = 30
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

HUMAN_LABELS = {"human", "person", "homo_sapiens"}
NON_ANIMAL_LABELS = {"blank", "empty", "unknown", "vehicle", "no_cv_result"} | HUMAN_LABELS
# ---------------------


@dataclass
class PreparedVideo:
    video_path: Path
    dt_str: str
    tmp_dir: tempfile.TemporaryDirectory[str]
    instances: list[dict[str, str]]
    decode_time: float
    meta_time: float
    frames_read: int
    frames_sampled: int
    open_failed: bool = False


def clean_label(raw_class_str: str) -> str:
    parts = [p.strip() for p in raw_class_str.split(";") if p.strip()]
    name = parts[-1].lower() if parts else "unknown"
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return name or "unknown"


def get_video_datetime_str(video_path: Path) -> str:
    try:
        with av.open(str(video_path)) as container:
            for raw in (
                container.metadata.get("creation_time"),
                container.metadata.get("date"),
            ):
                if isinstance(raw, str) and raw.strip():
                    cleaned = raw.strip()
                    if len(cleaned) >= 19 and cleaned[4] == ":" and cleaned[7] == ":":
                        cleaned = f"{cleaned[:4]}-{cleaned[5:7]}-{cleaned[8:10]}{cleaned[10:]}"
                    try:
                        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
                        if dt.tzinfo is not None:
                            dt = dt.astimezone()
                        return dt.strftime("%Y-%m-%d_%H-%M-%S")
                    except ValueError:
                        pass
    except Exception:
        pass

    mtime = video_path.stat().st_mtime
    return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d_%H-%M-%S")

def get_unique_filepath(dest_dir: Path, stem: str, suffix: str) -> Path:
    candidate = dest_dir / f"{stem}{suffix}"
    counter = 1
    while candidate.exists():
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def prepare_video(video_path: Path) -> PreparedVideo:
    t_meta = time.perf_counter()
    dt_str = get_video_datetime_str(video_path)
    meta_time = time.perf_counter() - t_meta

    t0 = time.perf_counter()
    tmp_dir = tempfile.TemporaryDirectory()
    tmp_path = Path(tmp_dir.name)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return PreparedVideo(
            video_path=video_path,
            dt_str=dt_str,
            tmp_dir=tmp_dir,
            instances=[],
            decode_time=time.perf_counter() - t0,
            meta_time=meta_time,
            frames_read=0,
            frames_sampled=0,
            open_failed=True,
        )

    instances: list[dict[str, str]] = []
    frame_idx = 0
    sampled_count = 0

    while sampled_count < MAX_FRAMES_TO_SCAN:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if (frame_idx - 1) % SAMPLE_EVERY_N_FRAMES == 0:
            img_file = tmp_path / f"frame_{sampled_count:03d}.jpg"
            cv2.imwrite(str(img_file), frame)
            instances.append(
                {
                    "filepath": str(img_file),
                    "country": COUNTRY_CODE,
                    "admin1_region": STATE_CODE,
                }
            )
            sampled_count += 1

    cap.release()
    decode_time = time.perf_counter() - t0

    return PreparedVideo(
        video_path=video_path,
        dt_str=dt_str,
        tmp_dir=tmp_dir,
        instances=instances,
        decode_time=decode_time,
        meta_time=meta_time,
        frames_read=frame_idx,
        frames_sampled=sampled_count,
    )


def evaluate_predictions(predictions: list[dict[str, Any]]) -> str | None:
    species_votes: Counter[str] = Counter()
    animal_frames = 0
    human_frames = 0

    for pred in predictions:
        frame_has_animal = False
        frame_has_human = False

        top_proc: dict[str, Any] | None = pred.get("processed_classification")
        if top_proc and float(top_proc.get("score", 0.0)) >= CLS_CONFIDENCE:
            sp = clean_label(str(top_proc.get("class", "")))
            if sp in HUMAN_LABELS:
                frame_has_human = True
            elif sp not in NON_ANIMAL_LABELS:
                frame_has_animal = True
                if sp != "animal":
                    species_votes[sp] += int(float(top_proc["score"])*100)

        for det in pred.get("detections", []):
            det_label = str(det.get("label", "")).lower()
            det_conf = float(det.get("conf", 0.0))

            if det_label in HUMAN_LABELS and det_conf >= DET_CONFIDENCE:
                frame_has_human = True
                continue

            if det_label == "animal" and det_conf >= DET_CONFIDENCE:
                frame_has_animal = True

            det_proc: dict[str, Any] | None = det.get("processed_classification")
            if det_proc and float(det_proc.get("score", 0.0)) >= CLS_CONFIDENCE:
                sp = clean_label(str(det_proc.get("class", "")))
                if sp in HUMAN_LABELS:
                    frame_has_human = True
                elif sp not in NON_ANIMAL_LABELS:
                    frame_has_animal = True
                    if sp != "animal":
                        species_votes[sp] += int(float(det_proc["score"])*100)
            elif det.get("raw_classifications"):
                raw_classes: list[str] = det["raw_classifications"].get("classes", [])
                raw_scores: list[float] = det["raw_classifications"].get("scores", [])
                if raw_classes and raw_scores and float(raw_scores[0]) >= CLS_CONFIDENCE:
                    sp = clean_label(str(raw_classes[0]))
                    if sp not in NON_ANIMAL_LABELS and sp != "animal":
                        species_votes[sp] += int(float(raw_scores[0]) * 0.5 * 100)

        if frame_has_animal:
            animal_frames += 1
        if frame_has_human:
            human_frames += 1

    if animal_frames >= MIN_DETECTION_FRAMES:
        return species_votes.most_common(1)[0][0] if species_votes else "animal"

    if human_frames >= MIN_DETECTION_FRAMES:
        return "human"

    return None


def iter_videos(input_dir: Path, excluded_dirs: set[Path]) -> list[Path]:
    videos: list[Path] = []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if any(p == ex or ex in p.parents for ex in excluded_dirs):
            continue
        videos.append(p)
    return videos


def get_torch_device_info() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda ({torch.cuda.get_device_name(0)})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps (Apple Silicon GPU)"
        return f"cpu (threads={torch.get_num_threads()})"
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sort and rename trailcam videos using SpeciesNet."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default="./samples",
        help="Directory containing videos (default: ./samples)",
    )
    parser.add_argument(
        "--keep-originals",
        action="store_true",
        help="Copy interesting/non-interesting videos instead of moving them.",
    )
    parser.add_argument(
        "--delete-uninteresting",
        action="store_true",
        help="Permanently delete non-interesting videos instead of saving them to not_interesting.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        print(f"Error: Directory '{input_dir}' does not exist.")
        sys.exit(1)

    is_samples = input_dir.name == "samples"
    base_out = input_dir.parent if is_samples else input_dir
    interesting_dir = (base_out / "interesting").resolve()
    empty_dir = (base_out / "not_interesting").resolve()

    excluded_dirs = {interesting_dir, empty_dir}
    videos = iter_videos(input_dir, excluded_dirs)

    print("Loading Google SpeciesNet (Colorado geofencing enabled)...")
    model = SpeciesNet("kaggle:google/speciesnet/pyTorch/v4.0.3a/1")
    print(f"\nFound {len(videos)} videos in {input_dir}.\n")


    with ThreadPoolExecutor(max_workers=1) as executor:
        next_future: Future[PreparedVideo] | None = (
            executor.submit(prepare_video, videos[0]) if videos else None
        )

        for idx, video_path in enumerate(videos, 1):
            rel_path = video_path.relative_to(input_dir)
            print(f"[{idx}/{len(videos)}] Scanning {rel_path}...")

            assert next_future is not None
            item = next_future.result()
            next_future = (
                executor.submit(prepare_video, videos[idx]) if idx < len(videos) else None
            )

            try:
                if item.open_failed:
                    print(f"  Warning: Could not open {item.video_path.name}")

                if item.instances:
                    results: dict[str, Any] = (
                        model.predict(instances_dict={"instances": item.instances}) or {}
                    )
                    predictions: list[dict[str, Any]] = results.get("predictions", [])
                else:
                    predictions = []

                label = evaluate_predictions(predictions) if predictions else None

                if label:
                    dest_dir = interesting_dir / rel_path.parent
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    new_stem = f"{item.dt_str}-potential-{label}"
                    print(f"  👀 might have found `{label}`")
                    dest_path = get_unique_filepath(
                        dest_dir, new_stem, item.video_path.suffix.lower()
                    )
                    print(f"  -> {dest_path.relative_to(base_out)}")
                    if args.keep_originals:
                        shutil.copy2(str(item.video_path), str(dest_path))
                    else:
                        shutil.move(str(item.video_path), str(dest_path))
                elif args.delete_uninteresting:
                    print("  🗑️  nothing interesting (deleting)")
                    item.video_path.unlink()
                else:
                    dest_dir = empty_dir / rel_path.parent
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    new_stem = f"{item.dt_str}-empty"
                    dest_path = get_unique_filepath(
                        dest_dir, new_stem, item.video_path.suffix.lower()
                    )
                    print("  😵 nothing interesting")
                    if args.keep_originals:
                        shutil.copy2(str(item.video_path), str(dest_path))
                    else:
                        shutil.move(str(item.video_path), str(dest_path))
            finally:
                item.tmp_dir.cleanup()

    if args.delete_uninteresting:
        if args.keep_originals:
            print("\nDone! Interesting videos were copied; non-interesting videos were deleted.")
        else:
            print("\nDone! Interesting videos were moved; non-interesting videos were deleted.")
    elif args.keep_originals:
        print("\nDone! Original files were left untouched.")
    else:
        print("\nDone! Original files were moved.")


if __name__ == "__main__":
    main()
