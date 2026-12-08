import argparse
from pathlib import Path
import torch.nn.functional as F

import torch
import torch.nn as nn

from upscale import MultiScaleSR

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SharedFeatures(nn.Module):
    """Shared feature extraction from MultiScaleSR."""

    def __init__(self, model):
        super().__init__()
        self.conv_first = model.conv_first
        self.body = model.body
        self.conv_body = model.conv_body

    def forward(self, x):
        features = self.conv_first(x)
        features = features + self.conv_body(self.body(features))
        return features


class ScaleHead(nn.Module):
    def __init__(self, model, scale):
        super().__init__()
        self.head = model.heads[str(scale)]
        self.scale = scale

    def forward(self, x):
        # First 2x upsampling stage
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = F.leaky_relu(self.head.up1(x), 0.2)

        # Second 2x upsampling stage
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = F.leaky_relu(self.head.up2(x), 0.2)

        feat = F.leaky_relu(self.head.hr(x), 0.2)
        img = self.head.last(feat)

        if self.scale == 2:
            # Equivalent to 2x area downsampling for even dimensions
            return F.avg_pool2d(img.float(), kernel_size=2, stride=2)

        if self.scale == 8:
            for conv in self.head.extra:
                feat = F.interpolate(feat, scale_factor=2, mode="nearest")
                feat = F.leaky_relu(conv(feat), 0.2)

            big = F.interpolate(
                img.float(),
                scale_factor=2,
                mode="bicubic",
                align_corners=False,
            )
            return big + self.head.detail(feat)

        return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "models" / "onnx"),
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = MultiScaleSR(**checkpoint["model_cfg"])
    model.load_state_dict(checkpoint["params_ema"])
    model.eval()

    scales = model.scales

    if not all(scale in scales for scale in [2, 4, 8]):
        raise ValueError(f"Expected scales 2, 4, 8. Found: {scales}")

    print(f"Model loaded: {scales}")

    # 1. Export shared feature extractor
    print("Exporting shared feature extractor...")

    shared = SharedFeatures(model).eval()
    dummy_image = torch.randn(1, 3, 64, 64)

    torch.onnx.export(
        shared,
        dummy_image,
        output_dir / "shared_features.onnx",
        input_names=["image"],
        output_names=["features"],
        dynamic_axes={
            "image": {0: "batch", 2: "height", 3: "width"},
            "features": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=17,
        dynamo=False,
    )

    # 2. Export individual scale heads
    dummy_features = torch.randn(1, model.conv_first.out_channels, 64, 64)

    for scale in [2, 4, 8]:
        print(f"Exporting {scale}x head...")

        head = ScaleHead(model, scale).eval()

        torch.onnx.export(
            head,
            dummy_features,
            output_dir / f"head_{scale}x.onnx",
            input_names=["features"],
            output_names=["output"],
            dynamic_axes={
                "features": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "output_height", 3: "output_width"},
            },
            opset_version=17,
            dynamo=False,
        )

    print("\nONNX export completed!")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()


# uv run --project python python python/export_onnx.py --checkpoint "YOUR_ACTUAL_CHECKPOINT_PATH"
# uv run --project python python python/export_onnx.py --checkpoint "python\sr_model_sr-v1_step100000-42a0.pth"