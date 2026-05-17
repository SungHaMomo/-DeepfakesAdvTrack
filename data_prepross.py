import argparse
import shutil
from pathlib import Path


REAL_DIRS = ("Celeb-real", "YouTube-real")
FAKE_DIRS = ("Celeb-synthesis",)
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")
REAL_LABEL = 0
FAKE_LABEL = 1
DEFAULT_FRAMES_BY_LABEL = {
    REAL_LABEL: 10,
    FAKE_LABEL: 5,
}
DEFAULT_FACE_SCALE = 2.2
DEFAULT_MIN_FACE_SIZE = 40
DEFAULT_CANDIDATE_FRAME_MULTIPLIER = 3


def get_args():
    parser = argparse.ArgumentParser(
        description="Preprocess Celeb-DF-v2 videos into uniformly sampled images."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset" / "Celeb-DF-v2",
        help="Path to the Celeb-DF-v2 directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset" / "Celeb",
        help="Directory for sampled images and train/val txt files.",
    )
    parser.add_argument(
        "--test-list",
        type=Path,
        default=None,
        help="Validation video list. Defaults to SOURCE_ROOT/List_of_testing_videos.txt.",
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=None,
        help=(
            "Legacy option. If set, overrides both --real-frames-per-video "
            "and --fake-frames-per-video."
        ),
    )
    parser.add_argument(
        "--real-frames-per-video",
        type=int,
        default=DEFAULT_FRAMES_BY_LABEL[REAL_LABEL],
        help="Number of uniformly sampled frames saved from each real video.",
    )
    parser.add_argument(
        "--fake-frames-per-video",
        type=int,
        default=DEFAULT_FRAMES_BY_LABEL[FAKE_LABEL],
        help="Number of uniformly sampled frames saved from each fake video.",
    )
    parser.add_argument(
        "--image-ext",
        type=str,
        default=".jpg",
        choices=(".jpg", ".png"),
        help="Output image format. Use .jpg to match the prepared UCAS validation set.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality used when --image-ext .jpg.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing train/val image folders and txt files before processing.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip writing an image if the target file already exists.",
    )
    parser.add_argument(
        "--crop-face",
        "--crop-subject",
        dest="crop_face",
        action="store_true",
        help=(
            "Detect and crop the main face before saving each sampled frame. "
            "Frames without a detected face are skipped."
        ),
    )
    parser.add_argument(
        "--face-scale",
        type=float,
        default=DEFAULT_FACE_SCALE,
        help=(
            "Scale factor used to enlarge the detected face box before cropping. "
            "The default matches the UCAS validation face crop rule."
        ),
    )
    parser.add_argument(
        "--face-cascade",
        type=Path,
        default=None,
        help=(
            "Optional OpenCV Haar cascade xml path. Defaults to "
            "haarcascade_frontalface_default.xml bundled with OpenCV."
        ),
    )
    parser.add_argument(
        "--min-face-size",
        type=int,
        default=DEFAULT_MIN_FACE_SIZE,
        help="Minimum face size in pixels for OpenCV cascade detection.",
    )
    parser.add_argument(
        "--candidate-frame-multiplier",
        type=int,
        default=DEFAULT_CANDIDATE_FRAME_MULTIPLIER,
        help=(
            "When subject cropping is enabled, first try the normal uniform "
            "sample, then try an expanded uniform candidate set of "
            "frames-per-video multiplied by this value."
        ),
    )
    return parser.parse_args()


def build_sample_config(args):
    if args.frames_per_video is not None:
        frames_by_label = {
            REAL_LABEL: args.frames_per_video,
            FAKE_LABEL: args.frames_per_video,
        }
    else:
        frames_by_label = {
            REAL_LABEL: args.real_frames_per_video,
            FAKE_LABEL: args.fake_frames_per_video,
        }

    for label, frames_per_video in frames_by_label.items():
        if frames_per_video <= 0:
            label_name = "real" if label == REAL_LABEL else "fake"
            raise ValueError(f"{label_name} frames per video must be greater than 0")
    return frames_by_label


def validate_crop_config(args):
    if args.candidate_frame_multiplier <= 0:
        raise ValueError("candidate-frame-multiplier must be greater than 0")
    if args.face_scale <= 0:
        raise ValueError("face-scale must be greater than 0")
    if args.min_face_size <= 0:
        raise ValueError("min-face-size must be greater than 0")


def normalize_rel_path(path_text):
    return Path(path_text.strip().replace("\\", "/")).as_posix()


def load_validation_videos(list_path):
    validation_videos = set()
    if not list_path.exists():
        raise FileNotFoundError(f"Validation list not found: {list_path}")

    with list_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            video_rel = parts[-1]
            validation_videos.add(normalize_rel_path(video_rel))
    return validation_videos


def iter_videos(source_root):
    class_dirs = [(name, REAL_LABEL) for name in REAL_DIRS]
    class_dirs += [(name, FAKE_LABEL) for name in FAKE_DIRS]
    for class_name, label in class_dirs:
        class_root = source_root / class_name
        if not class_root.exists():
            raise FileNotFoundError(f"Expected directory not found: {class_root}")

        for video_path in sorted(class_root.rglob("*")):
            if video_path.is_file() and video_path.suffix.lower() in VIDEO_SUFFIXES:
                rel_path = video_path.relative_to(source_root).as_posix()
                yield video_path, rel_path, label


def uniform_frame_indices(frame_count, frames_per_video):
    if frames_per_video <= 0:
        raise ValueError("frames_per_video must be greater than 0")
    if frame_count <= 0:
        return []

    sample_count = min(frame_count, frames_per_video)
    if sample_count == 1:
        return [frame_count // 2]

    return sorted(
        {
            round(i * (frame_count - 1) / (sample_count - 1))
            for i in range(sample_count)
        }
    )


def candidate_frame_indices(frame_count, frames_per_video, crop_face, multiplier):
    primary_indices = uniform_frame_indices(frame_count, frames_per_video)
    if not crop_face:
        return primary_indices

    expanded_indices = uniform_frame_indices(
        frame_count,
        frames_per_video * multiplier,
    )
    tried_indices = set(primary_indices)
    extra_indices = [
        frame_idx for frame_idx in expanded_indices if frame_idx not in tried_indices
    ]
    return primary_indices + extra_indices


def image_name(split, rel_video_path, frame_idx, image_ext):
    video_rel = Path(rel_video_path)
    video_stem = video_rel.with_suffix("").as_posix().replace("/", "_")
    return f"{split}_{video_stem}_f{frame_idx:06d}{image_ext}"


def load_face_cascade(cv2, cascade_path=None):
    if cascade_path is None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise FileNotFoundError(f"Failed to load face cascade: {cascade_path}")
    return cascade


def load_optional_cascade(cv2, cascade_name):
    cascade_path = Path(cv2.data.haarcascades) / cascade_name
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        return None
    return cascade


def load_subject_detectors(cv2, face_cascade_path=None):
    frontal_face = load_face_cascade(cv2, face_cascade_path)
    profile_face = load_optional_cascade(cv2, "haarcascade_profileface.xml")
    return {
        "frontal_face": frontal_face,
        "profile_face": profile_face,
    }


def enlarge_square_box(box, width, height, scale):
    x, y, w, h = box
    center_x = x + w / 2
    center_y = y + h / 2
    size = int(max(w, h) * scale)

    x1 = max(int(center_x - size / 2), 0)
    y1 = max(int(center_y - size / 2), 0)
    size = min(size, width - x1, height - y1)
    if size <= 0:
        return None
    return x1, y1, size, size


def score_box(box, width, height):
    x, y, w, h = box
    area = w * h
    center_x = x + w / 2
    center_y = y + h / 2
    norm_x = abs(center_x - width / 2) / max(width / 2, 1)
    norm_y = abs(center_y - height / 2) / max(height / 2, 1)
    centrality = 1 - min((norm_x + norm_y) / 2, 1)
    return area * (1 + 0.25 * centrality)


def best_box(boxes, width, height):
    if not boxes:
        return None
    return max(boxes, key=lambda item: score_box(item, width, height))


def detect_faces(frame, cv2, detectors, min_face_size):
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = []

    frontal_faces = detectors["frontal_face"].detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face_size, min_face_size),
    )
    faces.extend(tuple(face) for face in frontal_faces)

    profile_cascade = detectors.get("profile_face")
    if profile_cascade is not None:
        profile_faces = profile_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_face_size, min_face_size),
        )
        faces.extend(tuple(face) for face in profile_faces)

        flipped_gray = cv2.flip(gray, 1)
        flipped_faces = profile_cascade.detectMultiScale(
            flipped_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_face_size, min_face_size),
        )
        for x, y, w, h in flipped_faces:
            faces.append((width - x - w, y, w, h))

    return best_box(faces, width, height)


def crop_main_subject(
    frame,
    cv2,
    detectors,
    face_scale,
    min_face_size,
):
    height, width = frame.shape[:2]
    face = detect_faces(frame, cv2, detectors, min_face_size)
    if face is not None:
        box = enlarge_square_box(face, width, height, face_scale)
        if box is not None:
            x1, y1, crop_w, crop_h = box
            return frame[y1 : y1 + crop_h, x1 : x1 + crop_w]

    return None


def save_uniform_frames(
    video_path,
    rel_video_path,
    output_dir,
    split,
    label,
    frames_per_video,
    image_ext,
    jpeg_quality,
    skip_existing,
    crop_face,
    detectors,
    face_scale,
    min_face_size,
    candidate_frame_multiplier,
):
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for video preprocessing. "
            "Install detection/requirements.txt or run: pip install opencv-python"
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], f"Failed to open video: {video_path}"

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = candidate_frame_indices(
        frame_count,
        frames_per_video,
        crop_face,
        candidate_frame_multiplier,
    )
    if not indices:
        cap.release()
        return [], f"Invalid frame count ({frame_count}) for video: {video_path}"

    records = []
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    for frame_idx in indices:
        if len(records) >= frames_per_video:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        img_name = image_name(split, rel_video_path, frame_idx, image_ext)
        rel_img_path = Path(split) / img_name
        out_path = output_dir / rel_img_path

        if not (skip_existing and out_path.exists()):
            if crop_face:
                frame = crop_main_subject(
                    frame=frame,
                    cv2=cv2,
                    detectors=detectors,
                    face_scale=face_scale,
                    min_face_size=min_face_size,
                )
                if frame is None:
                    continue

            if image_ext == ".jpg":
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            else:
                cv2.imwrite(str(out_path), frame)

        records.append(f"{rel_img_path.as_posix()} {label}")

    cap.release()
    if not records:
        if crop_face:
            return [], f"No frames with detected face saved from video: {video_path}"
        return [], f"No frames saved from video: {video_path}"
    if len(records) < frames_per_video:
        return records, (
            f"Saved {len(records)}/{frames_per_video} frames from video "
            f"after checking {len(indices)} candidates: {video_path}"
        )
    return records, None


def prepare_output(output_root, overwrite):
    output_root.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        return

    for split in ("train", "val"):
        split_dir = output_root / split
        if split_dir.exists():
            shutil.rmtree(split_dir)

    for txt_name in ("train.txt", "val.txt"):
        txt_path = output_root / txt_name
        if txt_path.exists():
            txt_path.unlink()


def write_records(output_root, split, records):
    txt_path = output_root / f"{split}.txt"
    with txt_path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(record + "\n")


def main():
    args = get_args()
    validate_crop_config(args)
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    test_list = args.test_list or (source_root / "List_of_testing_videos.txt")
    frames_by_label = build_sample_config(args)
    detectors = None
    if args.crop_face:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "OpenCV is required for face cropping. "
                "Install detection/requirements.txt or run: pip install opencv-python"
            ) from exc
        detectors = load_subject_detectors(cv2, args.face_cascade)

    validation_videos = load_validation_videos(test_list)
    prepare_output(output_root, args.overwrite)

    all_records = {"train": [], "val": []}
    video_counts = {"train": 0, "val": 0}
    image_counts = {"train": 0, "val": 0}
    image_counts_by_label = {
        "train": {REAL_LABEL: 0, FAKE_LABEL: 0},
        "val": {REAL_LABEL: 0, FAKE_LABEL: 0},
    }
    warnings = []
    seen_videos = set()

    for video_path, rel_video_path, label in iter_videos(source_root):
        split = "val" if rel_video_path in validation_videos else "train"
        seen_videos.add(rel_video_path)
        video_counts[split] += 1

        records, warning = save_uniform_frames(
            video_path=video_path,
            rel_video_path=rel_video_path,
            output_dir=output_root,
            split=split,
            label=label,
            frames_per_video=frames_by_label[label],
            image_ext=args.image_ext,
            jpeg_quality=args.jpeg_quality,
            skip_existing=args.skip_existing,
            crop_face=args.crop_face,
            detectors=detectors,
            face_scale=args.face_scale,
            min_face_size=args.min_face_size,
            candidate_frame_multiplier=args.candidate_frame_multiplier,
        )
        if warning:
            warnings.append(warning)

        all_records[split].extend(records)
        image_counts[split] += len(records)
        image_counts_by_label[split][label] += len(records)

    for split in ("train", "val"):
        write_records(output_root, split, all_records[split])

    missing_validation = sorted(validation_videos - seen_videos)
    print(f"Output root: {output_root}")
    print(
        "Frames per video: "
        f"real={frames_by_label[REAL_LABEL]}, fake={frames_by_label[FAKE_LABEL]}"
    )
    if args.crop_face:
        print(
            "Face crop: enabled "
            f"(face_scale={args.face_scale}, "
            f"candidate_multiplier={args.candidate_frame_multiplier})"
        )
    print(f"Train videos: {video_counts['train']}, images: {image_counts['train']}")
    print(
        "  Train images by label: "
        f"real={image_counts_by_label['train'][REAL_LABEL]}, "
        f"fake={image_counts_by_label['train'][FAKE_LABEL]}"
    )
    print(f"Val videos: {video_counts['val']}, images: {image_counts['val']}")
    print(
        "  Val images by label: "
        f"real={image_counts_by_label['val'][REAL_LABEL]}, "
        f"fake={image_counts_by_label['val'][FAKE_LABEL]}"
    )
    print(f"Train txt: {output_root / 'train.txt'}")
    print(f"Val txt: {output_root / 'val.txt'}")

    if missing_validation:
        print(f"Warning: {len(missing_validation)} validation videos were not found.")
        for rel_path in missing_validation[:20]:
            print(f"  missing: {rel_path}")
        if len(missing_validation) > 20:
            print("  ...")

    if warnings:
        print(f"Warning: {len(warnings)} videos had read/save issues.")
        for warning in warnings[:20]:
            print(f"  {warning}")
        if len(warnings) > 20:
            print("  ...")


if __name__ == "__main__":
    main()
