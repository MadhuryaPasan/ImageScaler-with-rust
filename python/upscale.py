"""Run the trained 2x / 4x / 8x image model on your own computer.

Install:  pip install torch numpy pillow
Examples:
  python upscale.py photo.png                      (4x)
  python upscale.py photo.jpg -s 2 -o better.jpg
  python upscale.py my_folder -s 4                 (all images in a folder)
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


# ---------- model (must stay identical to the training notebook) ----------
class DenseBlock(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        for i in range(1, 6):
            setattr(
                self,
                f"conv{i}",
                nn.Conv2d(nf + (i - 1) * gc, gc if i < 5 else nf, 3, 1, 1),
            )

    def forward(self, x):
        feats = [x]
        for i in range(1, 5):
            feats.append(
                F.leaky_relu(getattr(self, f"conv{i}")(torch.cat(feats, 1)), 0.2)
            )
        return self.conv5(torch.cat(feats, 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(nf), DenseBlock(nf), DenseBlock(nf)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class UpHead(nn.Module):
    def __init__(self, nf, scale):
        super().__init__()
        self.scale = scale
        self.up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.last = nn.Conv2d(nf, 3, 3, 1, 1)
        n_extra = max(0, int(math.log2(scale)) - 2)
        self.extra = nn.ModuleList([nn.Conv2d(nf, nf, 3, 1, 1) for _ in range(n_extra)])
        if n_extra:
            self.detail = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(self, x):
        for conv in (self.up1, self.up2):
            x = F.leaky_relu(
                conv(F.interpolate(x, scale_factor=2, mode="nearest")), 0.2
            )
        feat = F.leaky_relu(self.hr(x), 0.2)
        img = self.last(feat)
        if self.scale < 4:
            return F.interpolate(img.float(), scale_factor=self.scale / 4, mode="area")
        if self.scale > 4:
            for conv in self.extra:
                feat = F.leaky_relu(
                    conv(F.interpolate(feat, scale_factor=2, mode="nearest")), 0.2
                )
            big = F.interpolate(
                img.float(),
                scale_factor=self.scale / 4,
                mode="bicubic",
                align_corners=False,
            )
            return big + self.detail(feat)
        return img


class MultiScaleSR(nn.Module):
    def __init__(self, scales, nf=64, nb=23):
        super().__init__()
        self.scales = list(scales)
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.heads = nn.ModuleDict({str(s): UpHead(nf, s) for s in scales})

    def forward(self, x, scale):
        f = self.conv_first(x)
        f = f + self.conv_body(self.body(f))
        return self.heads[str(scale)](f)


# ---------- using the model ----------
def pick_device(device_name):
    if device_name == "cpu":
        return torch.device("cpu")

    if device_name == "cuda":
        if not torch.cuda.is_available():
            sys.exit("CUDA was requested but is not available.")
        return torch.device("cuda")

    # Automatic selection
    if torch.cuda.is_available():
        return torch.device("cuda")

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "params_ema" not in ck:
        sys.exit(
            "This is not an exported model. Use the sr_model_....pth file, not a ckpt-....pt file."
        )
    net = MultiScaleSR(**ck["model_cfg"])
    net.load_state_dict(ck["params_ema"])
    print(f"Model: training step {ck['step']}, scales {net.scales}, device {device}")
    return net.to(device).eval()


@torch.inference_mode()
def run_tiled(net, pixels, scale, device, tile, pad, half):
    """Processes the image in overlapping squares so large images fit in memory.
    pixels and the result are 8-bit arrays (height, width, 3), which keeps RAM use low.
    """
    h, w, _ = pixels.shape
    out = np.empty((h * scale, w * scale, 3), dtype=np.uint8)
    total, done = math.ceil(h / tile) * math.ceil(w / tile), 0
    for top in range(0, h, tile):
        for left in range(0, w, tile):
            t0, l0 = max(0, top - pad), max(0, left - pad)
            t1, l1 = min(h, top + tile + pad), min(w, left + tile + pad)
            part = torch.from_numpy(pixels[t0:t1, l0:l1].copy()).permute(2, 0, 1)[None]
            part = part.to(device).float() / 255
            if half:
                with torch.autocast("cuda", dtype=torch.float16):
                    y = net(part, scale)
            else:
                y = net(part, scale)
            if not torch.isfinite(y).all():
                sys.exit("\nThe model produced invalid values. Run again with --fp32.")
            th, tw = min(tile, h - top) * scale, min(tile, w - left) * scale
            ot, ol = (top - t0) * scale, (left - l0) * scale
            y = y[0, :, ot : ot + th, ol : ol + tw].float().clamp(0, 1)
            out[top * scale : top * scale + th, left * scale : left * scale + tw] = (
                (y * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            )
            done += 1
            print(
                f"\r  {scale}x pass: {done}/{total} tiles ({100 * done // total}%)",
                end="",
                flush=True,
            )
    print()
    return out


def upscale(net, image, factor, device, tile=192, pad=32, half=False):
    """PIL image in, PIL image out. Keeps transparency."""
    image = ImageOps.exif_transpose(image)
    alpha = None
    if "A" in image.getbands() or "transparency" in image.info:
        image = image.convert("RGBA")
        alpha = image.getchannel("A")
    rgb = image.convert("RGB")
    target = (round(rgb.width * factor), round(rgb.height * factor))

    pixels = np.array(rgb)
    remaining = float(factor)
    while True:  # factors above the largest scale run the model more than once
        bigger = [s for s in net.scales if s >= remaining - 1e-6]
        s = min(bigger) if bigger else max(net.scales)
        pixels = run_tiled(net, pixels, s, device, tile, pad, half)
        remaining /= s
        if remaining <= 1 + 1e-6:
            break

    print("  assembling the image...", flush=True)
    out = Image.fromarray(pixels)
    del pixels
    if out.size != target:
        out = out.resize(target, Image.LANCZOS)
    if alpha is not None:
        out.putalpha(alpha.resize(target, Image.LANCZOS))
    return out


def save(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        if image.mode == "RGBA":  # JPG has no transparency: put it on white
            white = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(white, image)
        image.convert("RGB").save(path, quality=95)
    else:
        image.save(path)


def main():
    ap = argparse.ArgumentParser(
        description="Improve image quality with your trained model."
    )
    ap.add_argument("input", help="image file or folder")
    ap.add_argument(
        "-m",
        "--model",
        help="the .pth file (default: newest sr_model*.pth next to this script)",
    )
    ap.add_argument(
        "-s",
        "--scale",
        type=float,
        default=4,
        help="2, 4, 8 or other factors (default 4)",
    )
    ap.add_argument(
        "-o", "--output", help="output file, or output folder if the input is a folder"
    )
    ap.add_argument(
        "--tile", type=int, default=192, help="lower this (e.g. 96) if memory runs out"
    )
    ap.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="processing device (default: auto)",
    )
    ap.add_argument(
        "--fp32",
        action="store_true",
        help="full precision (use if output is black or broken)",
    )
    ap.add_argument(
        "--max-megapixels",
        type=float,
        default=80,
        help="safety limit for the output size",
    )
    args = ap.parse_args()
    if args.scale < 1 or args.tile < 16:
        sys.exit("Scale must be at least 1 and tile at least 16.")

    model = Path(args.model) if args.model else None
    if model is None:
        found = sorted(
            Path(__file__).resolve().parent.glob("sr_model*.pth"),
            key=lambda p: p.stat().st_mtime,
        )
        if not found:
            sys.exit(
                "No model found. Put the sr_model....pth file next to this script or use -m."
            )
        model = found[-1]
    if not model.is_file():
        sys.exit(f"Model file not found: {model}")

    source = Path(args.input)
    if source.is_dir():
        files = sorted(
            p
            for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_TYPES
        )
    elif source.is_file():
        files = [source]
    else:
        sys.exit(f"Input not found: {source}")
    if not files:
        sys.exit("No images found in that folder.")

    device = pick_device(args.device)
    net = load_model(model, device)
    half = device.type == "cuda" and not args.fp32
    label = f"{args.scale:g}x"
    used, failed = set(), 0

    for path in files:
        if source.is_dir():
            folder = Path(args.output) if args.output else source / "upscaled"
            target = folder / f"{path.stem}_{label}.png"
            if target in used:  # e.g. photo.jpg and photo.png
                target = folder / f"{path.stem}_{path.suffix[1:]}_{label}.png"
        else:
            target = (
                Path(args.output)
                if args.output
                else path.with_name(f"{path.stem}_{label}.png")
            )
        used.add(target)
        if target.resolve() == path.resolve():
            sys.exit("The output would overwrite the input. Choose another name.")
        try:
            with Image.open(path) as im:
                mp = im.width * im.height * args.scale**2 / 1e6
                if mp > args.max_megapixels:
                    raise ValueError(
                        f"output would be {mp:.2f} megapixels (limit {args.max_megapixels:g})"
                    )
                print(f"{path.name}: {im.width}x{im.height} -> {label} ...")
                result = upscale(net, im, args.scale, device, args.tile, half=half)
            print("  saving (large images can take a few minutes)...", flush=True)
            save(result, target)
            print(f"  saved {target}")
        except torch.cuda.OutOfMemoryError:
            sys.exit("GPU memory is full. Run again with --tile 96.")
        except MemoryError:
            sys.exit(
                "\nNot enough system RAM. Close other programs or use a smaller -s value."
            )
        except (OSError, ValueError) as e:
            failed += 1
            print(f"  skipped {path.name}: {e}")
    if failed:
        sys.exit(f"{failed} image(s) could not be processed.")


if __name__ == "__main__":
    main()


# python upscale.py photo.jpg \
#     --scale 4 \
#     --device cuda \
#     --tile 192 \
#     --output photo_upscaled.png
