import os
import argparse
import pandas as pd

from utils import FolderDataset
from utils import Runner

def get_opts():
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "--your-team-name",
        type=str,
    )
    arg.add_argument(
        "--data-folder",
        type=str,
    )
    arg.add_argument(
        "--model-weights",
        type=str,
    )
    arg.add_argument(
        "--result-path",
        type=str,
    )
    arg.add_argument(
        "--model-type",
        type=str,
        default="xception",
        choices=("xception", "clip_fc", "vit_fc"),
        help="Model architecture used for inference.",
    )
    arg.add_argument(
        "--backbone-dir",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__),
            "model",
            "backbone",
            "clip-vit-large-patch14",
        ),
        help="Local CLIP vision backbone directory used when --model-type clip_fc.",
    )
    arg.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input image size used when --model-type clip_fc.",
    )
    opts = arg.parse_args()
    return opts


def get_dataset(opts):
    ### tips: customize your transforms
    import torchvision.transforms as Transforms
    if opts.model_type in ("clip_fc", "vit_fc"):
        resize_size = (opts.image_size, opts.image_size)
        normalize = Transforms.Normalize(
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        )
    else:
        resize_size = (299, 299)
        normalize = Transforms.Normalize([0.5] * 3, [0.5] * 3)

    transforms = Transforms.Compose(
        [
            Transforms.Resize(resize_size),
            Transforms.ToTensor(),
            normalize,
        ]
    )

    # DO NOT change FolderDataset
    return FolderDataset(opts.data_folder, transforms) 


def get_clip_model(opts):
    import torch
    from torch import nn
    from transformers import CLIPVisionModel

    class FrozenCLIPBinaryClassifier(nn.Module):
        def __init__(self, backbone, dropout=0.1):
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
            logits = self.classifier(self.dropout(features)).squeeze(-1)
            return torch.sigmoid(logits)

    checkpoint = torch.load(opts.model_weights, map_location="cpu")
    backbone_dir = checkpoint.get("backbone_path", opts.backbone_dir)
    if not os.path.exists(backbone_dir):
        backbone_dir = opts.backbone_dir

    backbone = CLIPVisionModel.from_pretrained(backbone_dir, local_files_only=True)
    model = FrozenCLIPBinaryClassifier(
        backbone,
        dropout=checkpoint.get("dropout", 0.1),
    )
    model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
    return model


def get_model_runner(opts, dataset):
    ### tips: customize your model
    import torch
    if opts.model_type in ("clip_fc", "vit_fc"):
        model = get_clip_model(opts)
    else:
        from utils import Xception
        model = Xception()
        model.fc = torch.nn.Linear(2048, 1)
        model.load_state_dict(
            torch.load(opts.model_weights)
        )

    # DO NOT change Runner
    runner = Runner(model, dataset)
    return runner


if __name__ == "__main__":
    opts = get_opts()
    dataset = get_dataset(opts)
    runner = get_model_runner(opts, dataset)
    results = runner.run()

    os.makedirs(opts.result_path, exist_ok=True)
    writer = pd.ExcelWriter(os.path.join(opts.result_path, opts.your_team_name + ".xlsx"))
    prediction_frame = pd.DataFrame(
        data = {
            "img_names": results["predictions"].keys(),
            "predictions": results["predictions"].values(),
        }
    )
    time_frame = pd.DataFrame(
        data = {
            "Data Volume": [len(results["predictions"].keys())],
            "Time": [results["time"]],
        }
    )
    prediction_frame.to_excel(writer, sheet_name="predictions", index=False)
    time_frame.to_excel(writer, sheet_name="time", index=False)
    writer.close()
