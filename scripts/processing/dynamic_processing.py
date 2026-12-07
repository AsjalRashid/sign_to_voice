"""Process dynamic ASL videos into per-video landmark sequences.

Expected input:
    data/raw/dynamic/asl/<split>/<sign>/<person>/<video>.mp4

Output:
    data/processed/dynamic/asl/<split>/<sign>/<person>/<video>.npy

Each output is a float32 array of shape (T, 147), one row per video frame:
    left hand (63) | right hand (63) | pose (21)

Pipeline per video:
    1. Decode every frame sequentially (no real-time pacing, no threading).
    2. Optionally mirror the frame so it matches the live-capture pipeline.
    3. Run the hand + pose landmarkers with deterministic timestamps derived
       from the frame index and the video's FPS.
    4. Stack the raw 147-D vectors into a (T, 147) sequence.
    5. Normalise with the body reference (shoulder-midpoint origin,
       shoulder-width scale) and the video's aspect ratio.
    6. Validate and save atomically.

The MediaPipe models are loaded ONCE and reused for every video.

Frames where a hand/pose is not detected keep zeros for that block, which is
the same missing-landmark convention used by normalise.py.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from signvoice.vision.landmark import FEATURE_DIM, LandmarkExtractor
from signvoice.vision.normalise import body_reference, normalise


VIDEO_EXTENSIONS = {".mp4"}
SPLITS = ("train", "valid", "test")
FALLBACK_FPS = 30.0
TIMESTAMP_GAP_MS = 1000  # gap inserted between videos on the shared extractor


@dataclass
class VideoStats:
    """Per-video diagnostics written to the processing log."""

    frames: int
    fps: float
    left_frames: int
    right_frames: int
    pose_frames: int
    mean_inference_ms: float


def parse_args() -> argparse.Namespace:
    """Parse dataset processing options."""

    parser = argparse.ArgumentParser(
        description="Extract 147-D landmark sequences from dynamic ASL videos."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data\raw\dynamic\asl"),
        help="Root directory containing split/sign/person/video.mp4.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data\processed\dynamic\asl"),
        help="Output root; mirrors the input hierarchy with .npy files.",
    )
    parser.add_argument(
        "--model-dir",
        default="weights\mediapipe",
        help="Directory containing MediaPipe model files.",
    )
    parser.add_argument(
        "--pose-model",
        default="pose_landmarker_lite.task",
        choices=("pose_landmarker_lite.task", "pose_landmarker_full.task"),
        help="Pose model to use (default: lite).",
    )
    parser.add_argument(
        "--pose-interval",
        type=int,
        default=1,
        help="Run pose detection every N frames and reuse it in between "
             "(default: 1 = every frame; higher is faster but staler).",
    )
    parser.add_argument(
        "--mode",
        choices=("video", "image"),
        default="video",
        help="MediaPipe running mode. 'video' tracks across frames (smoother, "
             "slight bleed-over at clip boundaries); 'image' detects every "
             "frame independently (no state shared between videos, slower).",
    )
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mirror frames before extraction (default: true, matches live capture).",
    )
    parser.add_argument(
        "--normalise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply body-reference normalisation (default: true). "
             "Use --no-normalise to save raw MediaPipe coordinates.",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=5,
        help="Fail videos that yield fewer frames than this (default: 5).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npy files.",
    )

    args = parser.parse_args()

    if args.pose_interval < 1:
        parser.error("--pose-interval must be >= 1.")
    if args.min_frames < 1:
        parser.error("--min-frames must be >= 1.")

    return args


def discover_videos(split_dir: Path) -> list[Path]:
    """Find supported videos recursively inside a dataset split."""

    return sorted(
        path
        for path in split_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def reset_extractor_state(extractor: LandmarkExtractor) -> None:
    """Clear per-video state so a loaded extractor can be reused safely.

    Resets the pose-gating counter and cached pose so the first frame of a new
    video always runs pose detection instead of reusing the previous video's
    last pose.
    """

    extractor._processed_frames = 0
    extractor._last_pose_xyz = None


def extract_video(
    video_path: Path,
    extractor: LandmarkExtractor,
    args: argparse.Namespace,
) -> tuple[np.ndarray, VideoStats]:
    """Extract and (optionally) normalise one video into a (T, 147) sequence.

    The extractor is created once by the caller and reused for every video,
    so the models are only loaded a single time. In VIDEO mode MediaPipe needs
    strictly increasing timestamps over the extractor's lifetime, so each
    video's timestamps start TIMESTAMP_GAP_MS after the previous video's last
    one, and the pose-gating state is reset between videos.

    Args:
        video_path (Path): Path to the .mp4 file.
        extractor (LandmarkExtractor): Already-initialised extractor to reuse.
        args (argparse.Namespace): Parsed processing options.

    Returns:
        tuple[np.ndarray, VideoStats]: Float32 sequence with shape (T, 147)
            and per-video diagnostics.

    Raises:
        ValueError: If the video cannot be decoded, is too short, contains
            no detected hands, or (when normalising) no pose.
    """

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video.")

    rows: list[np.ndarray] = []
    left_frames = right_frames = pose_frames = 0
    inference_total = 0.0
    width = height = 0

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 1e-3:
            fps = FALLBACK_FPS
        frame_ms = 1000.0 / fps

        base_ts = extractor.last_ts_ms + TIMESTAMP_GAP_MS
        reset_extractor_state(extractor)

        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            if index == 0:
                height, width = frame.shape[:2]

            result = extractor.process(
                frame,
                ts_ms=base_ts + int(round(index * frame_ms)),
            )

            rows.append(result.features)
            left_frames += int(result.left_found)
            right_frames += int(result.right_found)
            pose_frames += int(result.pose_found)
            inference_total += result.inference_ms
            index += 1
    finally:
        cap.release()

    n_frames = len(rows)

    if n_frames == 0:
        raise ValueError("Video contains no decodable frames.")
    if n_frames < args.min_frames:
        raise ValueError(
            f"Only {n_frames} frames (minimum is {args.min_frames})."
        )
    if left_frames == 0 and right_frames == 0:
        raise ValueError("No hands detected in any frame.")

    sequence = np.stack(rows).astype(np.float32, copy=False)

    if args.normalise:
        if pose_frames == 0:
            raise ValueError(
                "No pose detected in any frame; body reference unavailable."
            )
        aspect = width / height if height > 0 else 1.0
        sequence = normalise(sequence, reference=body_reference, aspect=aspect)

    if sequence.shape != (n_frames, FEATURE_DIM):
        raise ValueError(f"Unexpected sequence shape: {sequence.shape}")
    if not np.isfinite(sequence).all():
        raise ValueError("Sequence contains NaN or infinity.")

    stats = VideoStats(
        frames=n_frames,
        fps=round(fps, 3),
        left_frames=left_frames,
        right_frames=right_frames,
        pose_frames=pose_frames,
        mean_inference_ms=round(inference_total / n_frames, 2),
    )
    return sequence, stats


def save_sequence(sequence: np.ndarray, output_path: Path) -> None:
    """Save one sequence atomically as a NumPy .npy file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".npy.tmp")

    with temporary_path.open("wb") as file:
        np.save(file, sequence)

    temporary_path.replace(output_path)


def check_person_overlap(
    videos_by_split: dict[str, list[Path]],
    input_root: Path,
) -> None:
    """Warn if the same person folder appears in more than one split.

    Expected layout is split/sign/person/video, so the person is the third
    path component relative to the input root.
    """

    persons: dict[str, set[str]] = defaultdict(set)
    for split, videos in videos_by_split.items():
        for video in videos:
            parts = video.relative_to(input_root).parts
            if len(parts) >= 4:
                persons[split].add(parts[2])

    splits = list(persons)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            shared = persons[a] & persons[b]
            if shared:
                print(
                    f"WARNING: person folders shared between '{a}' and '{b}': "
                    f"{', '.join(sorted(shared))} (possible data leakage)"
                )


def run_videos(
    videos_by_split: dict[str, list[Path]],
    extractor: LandmarkExtractor,
    args: argparse.Namespace,
) -> tuple[int, int, int, list[dict], list[dict]]:
    """Process all discovered videos with one shared extractor.

    Returns:
        (processed, skipped, failed, failure_records, log_records)
    """

    processed = skipped = failed = 0
    failure_records: list[dict] = []
    log_records: list[dict] = []

    for split, videos in videos_by_split.items():
        print(f"\n[{split}] Found {len(videos)} videos.")

        for number, video_path in enumerate(videos, start=1):
            relative_path = video_path.relative_to(args.input)
            output_path = (args.out / relative_path).with_suffix(".npy")

            if output_path.exists() and not args.overwrite:
                skipped += 1
                continue

            try:
                sequence, stats = extract_video(video_path, extractor, args)
                save_sequence(sequence, output_path)
                processed += 1

                log_records.append({
                    "video": str(relative_path),
                    **stats.__dict__,
                })
                print(
                    f"  ({number}/{len(videos)}) {relative_path} -> "
                    f"{sequence.shape} | hands L/R "
                    f"{stats.left_frames}/{stats.right_frames} | "
                    f"pose {stats.pose_frames}"
                )

            except Exception as exc:
                failed += 1
                failure_records.append({
                    "video": str(video_path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                print(f"  FAILED: {relative_path}")
                print(f"          {type(exc).__name__}: {exc}")

    return processed, skipped, failed, failure_records, log_records


def process_dataset(args: argparse.Namespace) -> None:
    """Process every video in split/sign/person/ and mirror the hierarchy."""

    input_root = args.input
    output_root = args.out

    if not input_root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {input_root}"
        )

    videos_by_split: dict[str, list[Path]] = {}
    for split in SPLITS:
        split_dir = input_root / split
        if not split_dir.is_dir():
            print(f"Missing split: {split_dir}")
            continue
        videos_by_split[split] = discover_videos(split_dir)

    print(f"Input:         {input_root}")
    print(f"Output:        {output_root}")
    print(f"Feature dim:   {FEATURE_DIM}")
    print(f"Mirror:        {args.mirror}")
    print(f"Normalise:     {'body reference' if args.normalise else 'off (raw)'}")
    print(f"Mode:          {args.mode}")
    print(f"Pose model:    {args.pose_model} (every {args.pose_interval} frame(s))")
    print("Layout:        split / sign / person / video")

    check_person_overlap(videos_by_split, input_root)

    # Models are loaded once here and reused for every video.
    print("\nLoading MediaPipe models (once)...")
    with LandmarkExtractor(
        model_dir=args.model_dir,
        pose_model=args.pose_model,
        swap_handedness=False,
        mode=args.mode,
        frame_interval=args.pose_interval,
    ) as extractor:
        processed, skipped, failed, failure_records, log_records = run_videos(
            videos_by_split, extractor, args
        )

    output_root.mkdir(parents=True, exist_ok=True)

    failure_log = output_root / "failures.csv"
    with failure_log.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["video", "error_type", "error"]
        )
        writer.writeheader()
        writer.writerows(failure_records)

    stats_log = output_root / "processing_log.csv"
    with stats_log.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video", "frames", "fps", "left_frames",
                "right_frames", "pose_frames", "mean_inference_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(log_records)

    print("\n========== DATASET PROCESSING SUMMARY ==========")
    print(f"Processed:         {processed}")
    print(f"Skipped (exists):  {skipped}")
    print(f"Failed:            {failed}")
    print(f"Feature dimension: {FEATURE_DIM}")
    print(f"Failure log:       {failure_log}")
    print(f"Processing log:    {stats_log}")

    if failure_records:
        error_counts = Counter(r["error"] for r in failure_records)
        print("\nFailure breakdown:")
        for error, count in error_counts.most_common():
            print(f"  {count:>5}  {error}")

    print("================================================")


def main() -> None:
    """Run the dynamic dataset preprocessing pipeline."""

    args = parse_args()
    process_dataset(args)


if __name__ == "__main__":
    main()