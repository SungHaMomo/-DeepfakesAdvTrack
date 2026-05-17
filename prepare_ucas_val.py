import argparse
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image


DEFAULT_FACE_SCALE = 1.3


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Crop UCAS validation faces with the same rule as inference.py, "
            "save RGB images, and write a validation txt list."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=script_dir / "dataset" / "UCAS_AIAS-val",
        help="UCAS validation folder containing imgs/, img_list.txt, face_info.txt, and labels.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Label file. Defaults to <source-root>/val_gts.xlsx.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=script_dir / "dataset" / "ucas_val",
        help="Folder where converted RGB face images and val.txt are written.",
    )
    parser.add_argument(
        "--output-list",
        type=Path,
        default=None,
        help="Output txt path. Defaults to <output-root>/val.txt.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_FACE_SCALE,
        help="Face bbox enlargement scale, matching FolderDataset default.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality used when the output file extension is .jpg or .jpeg.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing converted images.",
    )
    return parser.parse_args()


def read_lines(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_labels(label_path):
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    if label_path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(label_path)
        required_columns = {"img_names", "labels"}
        missing = required_columns - set(frame.columns)
        if missing:
            raise ValueError(
                f"Missing columns in {label_path}: {sorted(missing)}. "
                "Expected columns: img_names, labels."
            )
        rows = zip(frame["img_names"].astype(str), frame["labels"].astype(int))
    else:
        rows = []
        with label_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 2:
                    raise ValueError(
                        f"Bad label format at {label_path}:{line_no}. "
                        "Expected: image_name label"
                    )
                rows.append((parts[0], normalize_label(parts[1], label_path, line_no)))

    labels_by_stem = {}
    output_names_by_stem = {}
    for img_name, label in rows:
        label = normalize_label(label, label_path)
        stem = Path(img_name).stem
        if stem in labels_by_stem:
            raise ValueError(f"Duplicate label for image stem '{stem}' in {label_path}")
        labels_by_stem[stem] = label
        output_names_by_stem[stem] = Path(img_name).name
    return labels_by_stem, output_names_by_stem


def normalize_label(value, label_path, line_no=None):
    if isinstance(value, str):
        raw_value = value.strip().lower()
        if raw_value in {"0", "real", "true"}:
            return 0
        if raw_value in {"1", "fake"}:
            return 1
    else:
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = None
        if value in (0, 1):
            return value

    location = f"{label_path}:{line_no}" if line_no is not None else str(label_path)
    raise ValueError(f"Bad label value at {location}: {value!r}. Expected 0 or 1.")


def parse_face_box(line, path, line_no):
    parts = line.split()
    if len(parts) != 4:
        raise ValueError(
            f"Bad face box format at {path}:{line_no}. Expected: x1 y1 x2 y2"
        )
    return [float(part) for part in parts]


def crop_face(image, box, scale):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

    size_bb = int(max(x2 - x1, y2 - y1) * scale)
    x1 = max(int(center_x - size_bb // 2), 0)
    y1 = max(int(center_y - size_bb // 2), 0)
    size_bb = min(width - x1, size_bb)
    size_bb = min(height - y1, size_bb)

    if size_bb <= 0:
        raise ValueError(f"Invalid crop size from box {box}")
    return image[y1 : y1 + size_bb, x1 : x1 + size_bb]


def save_rgb_image(cropped_bgr, output_path, jpeg_quality):
    rgb_image = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_kwargs = {}
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        save_kwargs["quality"] = jpeg_quality
    pil_image.save(output_path, **save_kwargs)


def main():
    args = parse_args()
    source_root = args.source_root
    label_path = args.labels or (source_root / "val_gts.xlsx")
    output_list = args.output_list or (args.output_root / "val.txt")

    img_names = read_lines(source_root / "img_list.txt")
    face_infos = read_lines(source_root / "face_info.txt")
    if len(img_names) != len(face_infos):
        raise ValueError(
            f"img_list.txt has {len(img_names)} lines, but face_info.txt has "
            f"{len(face_infos)} lines."
        )

    labels_by_stem, output_names_by_stem = read_labels(label_path)
    records = []
    converted = 0
    skipped_existing = 0

    for index, (src_name, face_info) in enumerate(zip(img_names, face_infos), start=1):
        stem = Path(src_name).stem
        if stem not in labels_by_stem:
            raise ValueError(f"No label found for source image: {src_name}")

        output_name = output_names_by_stem.get(stem, Path(src_name).name)
        output_path = args.output_root / output_name
        records.append(f"{output_name} {labels_by_stem[stem]}")

        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        image_path = source_root / "imgs" / src_name
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        box = parse_face_box(face_info, source_root / "face_info.txt", index)
        cropped_face = crop_face(image, box, args.scale)
        save_rgb_image(cropped_face, output_path, args.jpeg_quality)
        converted += 1

    output_list.parent.mkdir(parents=True, exist_ok=True)
    with output_list.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(record + "\n")

    print(f"Source images: {len(img_names)}")
    print(f"Converted images: {converted}")
    print(f"Skipped existing images: {skipped_existing}")
    print(f"Output image folder: {args.output_root}")
    print(f"Output list: {output_list}")


if __name__ == "__main__":
    main()
