import argparse
import csv
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPVisionModel


REAL_TOKENS = ("Celeb-real", "YouTube-real")
FAKE_TOKENS = ("Celeb-synthesis",)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_BACKBONE_NAME = "openai/clip-vit-large-patch14"
DEFAULT_BACKBONE_DIR_NAME = "clip-vit-large-patch14"
CLIP_IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Train a frozen CLIP vision backbone with a binary fully connected head "
            "for real/fake image classification."
        )
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        default=script_dir / "dataset" / "Celeb",
        help="Training dataset root. Uses train.txt if present, otherwise scans train/.",
    )
    parser.add_argument(
        "--val-root",
        type=Path,
        default=script_dir / "dataset" / "ucas_val",
        help="Validation dataset root containing val.txt.",
    )
    parser.add_argument(
        "--backbone-name",
        type=str,
        default=DEFAULT_BACKBONE_NAME,
        help="Hugging Face model id used when the local backbone is missing.",
    )
    parser.add_argument(
        "--backbone-root",
        type=Path,
        default=script_dir / "model" / "backbone",
        help="Directory where the CLIP vision backbone is stored.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "model",
        help="Directory for trained classifier checkpoints.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=script_dir / "results",
        help="Directory for metric logs and training visualizations.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable train-time RandomResizedCrop and JPEG compression simulation.",
    )
    parser.add_argument(
        "--rrc-scale",
        type=float,
        nargs=2,
        default=(0.85, 1.0),
        metavar=("MIN", "MAX"),
        help="RandomResizedCrop area range used when --augment is enabled.",
    )
    parser.add_argument(
        "--rrc-ratio",
        type=float,
        nargs=2,
        default=(0.9, 1.1),
        metavar=("MIN", "MAX"),
        help="RandomResizedCrop aspect-ratio range used when --augment is enabled.",
    )
    parser.add_argument(
        "--jpeg-prob",
        type=float,
        default=0.5,
        help="Probability of applying JPEG compression simulation when --augment is enabled.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        nargs=2,
        default=(50, 95),
        metavar=("MIN", "MAX"),
        help="Inclusive JPEG quality range used when --augment is enabled.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Only load the backbone from local files; do not try to download it.",
    )
    parser.add_argument(
        "--no-pos-weight",
        action="store_true",
        help="Disable BCE positive-class reweighting for imbalanced training data.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint to resume from. Training continues from checkpoint epoch + 1 "
            "until --epochs."
        ),
    )
    return parser.parse_args()


def validate_args(args):
    if args.image_size <= 0:
        raise ValueError("image-size must be greater than 0")
    if not 0 <= args.jpeg_prob <= 1:
        raise ValueError("jpeg-prob must be in [0, 1]")
    if len(args.rrc_scale) != 2 or not 0 < args.rrc_scale[0] <= args.rrc_scale[1] <= 1:
        raise ValueError("rrc-scale must satisfy 0 < MIN <= MAX <= 1")
    if len(args.rrc_ratio) != 2 or not 0 < args.rrc_ratio[0] <= args.rrc_ratio[1]:
        raise ValueError("rrc-ratio must satisfy 0 < MIN <= MAX")
    if (
        len(args.jpeg_quality) != 2
        or not 1 <= args.jpeg_quality[0] <= args.jpeg_quality[1] <= 100
    ):
        raise ValueError("jpeg-quality must satisfy 1 <= MIN <= MAX <= 100")
    if args.resume_checkpoint is not None and not args.resume_checkpoint.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_checkpoint}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def infer_label_from_path(path):
    text = path.as_posix()
    if any(token in text for token in FAKE_TOKENS):
        return 1
    if any(token in text for token in REAL_TOKENS):
        return 0
    raise ValueError(
        f"Could not infer label from image path: {path}. "
        "Expected one of Celeb-real, YouTube-real, or Celeb-synthesis in the name."
    )


def resolve_image_path(root, rel_path, split_hint=None):
    rel_path = Path(rel_path)
    candidates = [root / rel_path]

    if split_hint is not None:
        candidates.append(root / split_hint / rel_path.name)
    candidates.extend(
        [
            root / "train" / rel_path.name,
            root / "val" / rel_path.name,
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def read_labeled_list(root, list_path, split_hint=None):
    samples = []
    with list_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Bad list format at {list_path}:{line_no}. Expected: image label"
                )
            rel_path, label = parts
            image_path = resolve_image_path(root, rel_path, split_hint)
            samples.append((image_path, int(label)))
    return samples


def build_train_samples(train_root):
    list_path = train_root / "train.txt"
    if list_path.exists():
        return filter_existing_samples(
            read_labeled_list(train_root, list_path, split_hint="train"),
            list_path,
        )

    train_dir = train_root / "train"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training list not found: {list_path}, and image folder not found: {train_dir}"
        )

    samples = []
    for image_path in sorted(train_dir.rglob("*")):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
            samples.append((image_path, infer_label_from_path(image_path)))
    return samples


def build_val_samples(val_root):
    list_path = val_root / "val.txt"
    if not list_path.exists():
        raise FileNotFoundError(f"Validation list not found: {list_path}")
    return filter_existing_samples(
        read_labeled_list(val_root, list_path, split_hint="val"),
        list_path,
    )


def filter_existing_samples(samples, source):
    existing_samples = [(path, label) for path, label in samples if path.exists()]
    missing_count = len(samples) - len(existing_samples)
    if missing_count:
        print(f"Warning: skipped {missing_count} missing images listed by {source}")
    return existing_samples


class BinaryImageDataset(Dataset):
    def __init__(self, samples, transform):
        if not samples:
            raise ValueError("Dataset has no samples.")
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)


class FrozenCLIPBinaryClassifier(nn.Module):
    def __init__(self, backbone, dropout):
        super().__init__()
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, pixel_values):
        with torch.no_grad():
            outputs = self.backbone(pixel_values=pixel_values)
            features = outputs.pooler_output
            if features is None:
                features = outputs.last_hidden_state[:, 0]
        logits = self.classifier(self.dropout(features))
        return logits.squeeze(-1)


class RandomJpegCompression:
    def __init__(self, probability, quality_range):
        self.probability = probability
        self.quality_range = quality_range

    def __call__(self, image):
        if random.random() >= self.probability:
            return image

        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


def build_transforms(args):
    normalize = transforms.Normalize(CLIP_IMAGE_MEAN, CLIP_IMAGE_STD)
    val_transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    if not args.augment:
        return val_transform, val_transform

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                args.image_size,
                scale=tuple(args.rrc_scale),
                ratio=tuple(args.rrc_ratio),
            ),
            RandomJpegCompression(args.jpeg_prob, tuple(args.jpeg_quality)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, val_transform


def resolve_backbone_path(args):
    local_dir = args.backbone_root / DEFAULT_BACKBONE_DIR_NAME
    if (local_dir / "config.json").exists():
        return local_dir

    if args.offline:
        raise FileNotFoundError(
            f"Backbone not found at {local_dir}. Re-run without --offline to download it."
        )

    args.backbone_root.mkdir(parents=True, exist_ok=True)
    backbone = CLIPVisionModel.from_pretrained(args.backbone_name)
    backbone.save_pretrained(local_dir)
    return local_dir


def class_counts(samples):
    labels = [label for _, label in samples]
    return {0: labels.count(0), 1: labels.count(1)}


def build_loss(train_samples, device, use_pos_weight):
    if not use_pos_weight:
        return nn.BCEWithLogitsLoss()

    counts = class_counts(train_samples)
    if counts[1] == 0:
        return nn.BCEWithLogitsLoss()

    pos_weight = torch.tensor([counts[0] / counts[1]], dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def run_epoch(model, dataloader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    labels = []
    probabilities = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in tqdm(dataloader, leave=False):
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            labels.extend(targets.detach().cpu().numpy().tolist())
            probabilities.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())

    average_loss = total_loss / len(dataloader.dataset)
    predictions = [1 if prob >= 0.5 else 0 for prob in probabilities]
    accuracy = accuracy_score(labels, predictions)
    auc = roc_auc_score(labels, probabilities) if len(set(labels)) == 2 else float("nan")
    return {"loss": average_loss, "acc": accuracy, "auc": auc}


def save_checkpoint(path, model, optimizer, args, backbone_path, metrics, epoch):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "clip_fc",
            "backbone_name": args.backbone_name,
            "backbone_path": str(backbone_path),
            "image_size": args.image_size,
            "dropout": args.dropout,
            "augment": args.augment,
            "rrc_scale": list(args.rrc_scale),
            "rrc_ratio": list(args.rrc_ratio),
            "jpeg_prob": args.jpeg_prob,
            "jpeg_quality": list(args.jpeg_quality),
            "epoch": epoch,
            "metrics": metrics,
            "classifier_state_dict": model.classifier.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint_for_resume(checkpoint_path, model, optimizer, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.classifier.load_state_dict(checkpoint["classifier_state_dict"])

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
    else:
        print("Warning: checkpoint has no optimizer_state_dict; optimizer is reinitialized.")

    resume_epoch = int(checkpoint.get("epoch", 0))
    metrics = checkpoint.get("metrics", {})
    best_auc = metrics.get("val_auc", -1.0)
    if best_auc is None or np.isnan(best_auc):
        best_auc = -1.0

    print(f"Resumed from {checkpoint_path} at epoch {resume_epoch}.")
    return resume_epoch + 1, best_auc


def write_history(results_dir, history):
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "clip_fc_history.csv"
    json_path = results_dir / "clip_fc_history.json"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def plot_history(results_dir, history):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped training curve visualization.")
        return

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [row["train_acc"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_acc"] for row in history], label="val")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    axes[2].plot(epochs, [row["train_auc"] for row in history], label="train")
    axes[2].plot(epochs, [row["val_auc"] for row in history], label="val")
    axes[2].set_title("AUC")
    axes[2].legend()

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / "clip_fc_training_curves.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, val_transform = build_transforms(args)

    train_samples = build_train_samples(args.train_root)
    val_samples = build_val_samples(args.val_root)
    print(f"Train samples: {len(train_samples)}, class counts: {class_counts(train_samples)}")
    print(f"Val samples: {len(val_samples)}, class counts: {class_counts(val_samples)}")

    backbone_path = resolve_backbone_path(args)
    backbone = CLIPVisionModel.from_pretrained(backbone_path, local_files_only=True)
    model = FrozenCLIPBinaryClassifier(backbone, args.dropout).to(device)

    train_dataset = BinaryImageDataset(train_samples, train_transform)
    val_dataset = BinaryImageDataset(val_samples, val_transform)
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )

    criterion = build_loss(
        train_samples,
        device,
        use_pos_weight=not args.no_pos_weight,
    )
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_auc = -1.0
    best_path = args.output_dir / "clip_vit_large_patch14_fc_best.pt"
    latest_path = args.output_dir / "clip_vit_large_patch14_fc_latest.pt"
    history = []
    start_epoch = 1

    if args.resume_checkpoint is not None:
        start_epoch, best_auc = load_checkpoint_for_resume(
            args.resume_checkpoint,
            model,
            optimizer,
            device,
        )

    if start_epoch > args.epochs:
        print(
            f"Resume checkpoint epoch is {start_epoch - 1}, "
            f"which is already >= --epochs {args.epochs}. Nothing to train."
        )
        return

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "train_auc": train_metrics["auc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_auc": val_metrics["auc"],
        }
        history.append(row)
        print(
            "  "
            f"train loss={row['train_loss']:.4f} acc={row['train_acc']:.4f} "
            f"auc={row['train_auc']:.4f} | "
            f"val loss={row['val_loss']:.4f} acc={row['val_acc']:.4f} "
            f"auc={row['val_auc']:.4f}"
        )

        save_checkpoint(latest_path, model, optimizer, args, backbone_path, row, epoch)
        if not np.isnan(row["val_auc"]) and row["val_auc"] > best_auc:
            best_auc = row["val_auc"]
            save_checkpoint(best_path, model, optimizer, args, backbone_path, row, epoch)

    write_history(args.results_dir, history)
    plot_history(args.results_dir, history)
    print(f"Best checkpoint: {best_path}")
    print(f"Latest checkpoint: {latest_path}")
    print(f"Training logs: {args.results_dir}")


if __name__ == "__main__":
    main()
