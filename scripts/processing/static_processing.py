
"""Convert static ASL images into normalized 63-dimensional hand landmarks.

Input directory structure:
    data/raw/static/asl/<split>/<letter>/<image>

Output directory structure:
    data/processed/static/asl_63/<split>/<letter>/<image>.npy

Each vector represents 21 hand landmarks with three coordinates (x, y, z)
per landmark. The pipeline attempts detection on the original image first,
then optionally retries with padding. It extracts the single detected hand
regardless of MediaPipe's handedness slot, applies aspect-ratio correction,
wrist-centering, and palm-length scaling, validates the result, and saves it.

The script processes the train, test, and valid splits and reports processed,
skipped, failed, and padding-recovered image counts. Failed images are logged
in ``failures.csv`` under the output directory.
"""

from __future__ import annotations

import argparse
import csv
import string
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from signvoice.vision.landmark import (
    HAND_DIM,
    LEFT_HAND,
    RIGHT_HAND,
    LandmarkExtractor,
    ONE_HAND_PTS,
)


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}

SPLITS = ("train", "test", "valid")

WRIST_IDX = 0
MIDDLE_MCP_IDX = 9
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    """Parse command-line options for static landmark preprocessing.

    Returns:
        argparse.Namespace: Parsed paths, model directory, mirroring option,
            padding configuration, and overwrite flag.

    Raises:
        SystemExit: If arguments are invalid, including negative padding.
    """

    parser = argparse.ArgumentParser(
        description="Extract and normalize 63-D hand landmarks from static ASL images."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/static/asl"),
        help="Root directory containing split and letter folders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/static/asl_63"),
        help="Output directory for 63-dimensional landmark arrays.",
    )
    parser.add_argument(
        "--model-dir",
        default="models/mediapipe",
        help="Directory containing MediaPipe model files.",
    )
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mirror images before extraction (default: true).",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=45,
        help="Fallback padding in pixels on each side (default: 45). Use 0 to disable.",
    )
    parser.add_argument(
        "--padding-mode",
        choices=("replicate", "constant"),
        default="replicate",
        help="Padding method: replicate edge pixels or add a constant border.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npy files.",
    )

    args = parser.parse_args()

    if args.padding < 0:
        parser.error("--padding cannot be negative.")

    return args


def discover_images(split_dir: Path) -> list[Path]:
    """Discover supported image files recursively within a dataset split.

    Args:
        split_dir (Path): Directory containing images or nested folders.

    Returns:
        list[Path]: Sorted paths to files with supported image extensions.
    """

    return sorted(
        path
        for path in split_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def add_padding(
    image: np.ndarray,
    pixels: int,
    mode: str = "replicate",
) -> np.ndarray:
    """Add a border around an image for a fallback detection attempt.

    The input image is not modified. Replicate mode extends edge pixels;
    constant mode adds a constant border.

    Args:
        image (np.ndarray): Source image.
        pixels (int): Border width in pixels on each side. Non-positive values
            return the original image.
        mode (str): Padding mode, either ``"replicate"`` or ``"constant"``.

    Returns:
        np.ndarray: Padded image, or the original image when padding is disabled.
    """

    if pixels <= 0:
        return image

    border_type = (
        cv2.BORDER_REPLICATE
        if mode == "replicate"
        else cv2.BORDER_CONSTANT
    )

    return cv2.copyMakeBorder(
        image,
        pixels,
        pixels,
        pixels,
        pixels,
        border_type,
        value=(0, 0, 0),
    )


def extract_static_hand(
    features: np.ndarray,
    left_found: bool,
    right_found: bool,
) -> np.ndarray:
    """Extract the one detected hand from the full landmark feature vector.

    The selected hand is returned in a consistent 63-value representation,
    regardless of whether MediaPipe assigned it to the left or right slot.

    Args:
        features (np.ndarray): Full feature vector with shape ``(147,)``.
        left_found (bool): Whether the left-hand slot contains a detected hand.
        right_found (bool): Whether the right-hand slot contains a detected hand.

    Returns:
        np.ndarray: Float32 hand landmarks with shape ``(63,)``.

    Raises:
        ValueError: If no hand or multiple hands are detected, the feature shape
            is incorrect, or the selected hand contains non-finite values.
    """

    if not left_found and not right_found:
        raise ValueError("No hand detected.")

    if left_found and right_found:
        raise ValueError(
            "Multiple hands detected in a single-hand static dataset."
        )

    features = np.asarray(features, dtype=np.float32)

    if features.shape != (147,):
        raise ValueError(
            f"Expected raw feature shape (147,), got {features.shape}."
        )

    if left_found:
        hand = features[LEFT_HAND]
    else:
        hand = features[RIGHT_HAND]

    hand = hand.reshape(ONE_HAND_PTS, 3).copy()

    if not np.isfinite(hand).all():
        raise ValueError("Hand landmarks contain NaN or infinity.")

    return hand.reshape(HAND_DIM)


def normalize_static_hand(
    hand: np.ndarray,
    aspect: float = 1.0,
) -> np.ndarray:
    """Normalize one hand using aspect correction and a palm reference.

    Horizontal coordinates are corrected using the image aspect ratio. Detected
    landmarks are centered at the wrist and scaled by the wrist-to-middle-MCP
    distance. Missing landmarks remain zero.

    Args:
        hand (np.ndarray): Hand feature vector with shape ``(63,)``.
        aspect (float): Source image width-to-height ratio.

    Returns:
        np.ndarray: Normalized float32 hand vector with shape ``(63,)``.

    Raises:
        ValueError: If the input shape, values, aspect ratio, required landmarks,
            or calculated palm length are invalid.
    """

    hand = np.asarray(hand, dtype=np.float32)

    if hand.shape != (HAND_DIM,):
        raise ValueError(
            f"Expected hand shape ({HAND_DIM},), got {hand.shape}."
        )

    if not np.isfinite(hand).all():
        raise ValueError("Hand contains NaN or infinity.")

    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError(f"Invalid image aspect ratio: {aspect}")

    points = hand.reshape(ONE_HAND_PTS, 3).copy()

    # Correct horizontal coordinates for the image aspect ratio.
    points[:, 0] *= aspect

    # Identify detected landmarks.
    detected = np.any(points != 0, axis=-1)

    wrist = points[WRIST_IDX]
    middle_mcp = points[MIDDLE_MCP_IDX]

    wrist_found = detected[WRIST_IDX]
    middle_mcp_found = detected[MIDDLE_MCP_IDX]

    if not wrist_found:
        raise ValueError("Hand wrist landmark is missing.")

    if not middle_mcp_found:
        raise ValueError("Middle MCP landmark is missing.")

    # Calculate palm length using the wrist and middle MCP.
    palm_length = np.linalg.norm(middle_mcp - wrist)

    if palm_length <= EPS:
        raise ValueError(
            f"Invalid palm length: {palm_length}"
        )

    # Center all detected landmarks around the wrist.
    centered = np.where(
        detected[:, None],
        points - wrist,
        0.0,
    )

    # Scale using palm length.
    normalized = centered / palm_length

    vector = normalized.reshape(HAND_DIM).astype(np.float32)

    if not np.isfinite(vector).all():
        raise ValueError("Normalized hand contains NaN or infinity.")

    return vector


def process_image(
    image: np.ndarray,
    extractor: LandmarkExtractor,
    padding: int = 45,
    padding_mode: str = "replicate",
) -> tuple[np.ndarray, bool]:
    """Detect, extract, and normalize the hand in one image.

    Detection is first attempted on the supplied image. If no hand is found and
    padding is enabled, the image is padded and detection is retried. The hand
    is normalized using the dimensions of the image that produced the detection.

    Args:
        image (np.ndarray): Input image, already mirrored if requested.
        extractor (LandmarkExtractor): Initialized MediaPipe extractor.
        padding (int): Fallback padding width in pixels on each side.
        padding_mode (str): Padding method passed to :func:`add_padding`.

    Returns:
        tuple[np.ndarray, bool]: Normalized 63-dimensional float32 vector and a
            flag indicating whether padded fallback was used.

    Raises:
        ValueError: If detection, extraction, or normalization fails.
    """

    detection_image = image
    result = extractor.process(detection_image)

    used_padding = False


    if not result.hands_found and padding > 0:
        detection_image = add_padding(
            image,
            pixels=padding,
            mode=padding_mode,
        )

        result = extractor.process(detection_image)
        used_padding = True

    if not result.hands_found:
        raise ValueError(
            f"No hand detected in original or {padding}px padded image."
        )

    # Extract the detected hand into a canonical 63-D representation.
    raw_hand = extract_static_hand(
        features=result.features,
        left_found=result.left_found,
        right_found=result.right_found,
    )

    # Normalize using the dimensions of the image used for detection.
    height, width = detection_image.shape[:2]

    aspect = width / height if height > 0 else 1.0

    normalized = normalize_static_hand(
        raw_hand,
        aspect=aspect,
    )

    if normalized.shape != (HAND_DIM,):
        raise ValueError(
            f"Unexpected normalized shape: {normalized.shape}"
        )

    return normalized, used_padding


def save_vector(vector: np.ndarray, output_path: Path) -> None:
    """Save a landmark vector to a NumPy file using atomic replacement.

    The destination directory is created when necessary. The array is first
    written to a temporary file and then moved to the requested location.

    Args:
        vector (np.ndarray): Landmark vector to save.
        output_path (Path): Destination path for the ``.npy`` file.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(".npy.tmp")

    with temporary_path.open("wb") as file:
        np.save(file, vector)

    temporary_path.replace(output_path)


def process_dataset(args: argparse.Namespace) -> None:
    """Process all available static ASL dataset splits.

    The function traverses the input directory by split and uppercase letter,
    preserves relative paths in the output, skips existing vectors unless
    overwrite is enabled, and records per-image failures. A summary and CSV
    failure report are written after processing.

    Args:
        args (argparse.Namespace): Preprocessing options, including input/output
            paths, model directory, mirroring, padding, and overwrite settings.

    Raises:
        FileNotFoundError: If the input dataset root does not exist.
    """

    input_root = args.input
    output_root = args.out

    if not input_root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {input_root}"
        )

    processed = 0
    skipped = 0
    failed = 0
    fallback_recovered = 0

    failure_records = []

    print(f"Input:         {input_root}")
    print(f"Output:        {output_root}")
    print(f"Feature dim:   {HAND_DIM}")
    print(f"Mirror:        {args.mirror}")
    print(f"Fallback:      {args.padding}px")
    print(f"Padding mode:  {args.padding_mode}")
    print("Pose model:    Disabled")

    # Pose is disabled because static classification only needs one hand.
    with LandmarkExtractor(
        model_dir=args.model_dir,
        pose_model=None,
        swap_handedness=False,
        mode="image",
    ) as extractor:

        for split in SPLITS:
            split_dir = input_root / split

            if not split_dir.is_dir():
                print(f"\nMissing split: {split_dir}")
                continue

            for letter in string.ascii_uppercase:
                letter_dir = split_dir / letter

                if not letter_dir.is_dir():
                    continue

                images = discover_images(letter_dir)

                print(
                    f"\n[{split}/{letter}] "
                    f"Found {len(images)} images."
                )

                for image_path in images:

                    # Preserve the original directory structure.
                    relative_path = image_path.relative_to(input_root)

                    output_path = (
                        output_root / relative_path
                    ).with_suffix(".npy")

                    if output_path.exists() and not args.overwrite:
                        skipped += 1
                        continue

                    try:
                        image = cv2.imread(
                            str(image_path),
                            cv2.IMREAD_COLOR,
                        )

                        if image is None:
                            raise ValueError("Could not decode image.")

                        # Mirror before detection so both attempts use
                        # exactly the same image orientation.
                        if args.mirror:
                            image = cv2.flip(image, 1)

                        vector, used_padding = process_image(
                            image=image,
                            extractor=extractor,
                            padding=args.padding,
                            padding_mode=args.padding_mode,
                        )

                        save_vector(vector, output_path)

                        processed += 1

                        if used_padding:
                            fallback_recovered += 1

                    except Exception as exc:
                        failed += 1

                        failure_records.append({
                            "image": str(image_path),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        })

                        print(f"FAILED: {image_path}")
                        print(f"        {type(exc).__name__}: {exc}")

    # Write a fresh failure report.
    failure_log = output_root / "failures.csv"
    failure_log.parent.mkdir(parents=True, exist_ok=True)

    with failure_log.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "error_type", "error"],
        )
        writer.writeheader()
        writer.writerows(failure_records)

    print("\n========== DATASET PROCESSING SUMMARY ==========")
    print(f"Processed:          {processed}")
    print(f"Skipped:            {skipped}")
    print(f"Failed:             {failed}")
    print(f"Fallback recovered: {fallback_recovered}")
    print(f"Feature dimension:  {HAND_DIM}")
    print(f"Failure log:        {failure_log}")

    if failure_records:
        error_counts = Counter(
            record["error_type"] for record in failure_records
        )

        print("\nFailure breakdown:")

        for error_type, count in error_counts.most_common():
            print(f"{error_type}: {count}")

    print("================================================")


def main() -> None:
    """Run the static ASL landmark preprocessing command-line program.

    Parses command-line options and passes them to :func:`process_dataset`.
    """

    args = parse_args()
    process_dataset(args)


if __name__ == "__main__":
    main()