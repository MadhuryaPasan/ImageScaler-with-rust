
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from upscale import MultiScaleSR
from export_onnx import SharedFeatures, ScaleHead


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def validate_onnx_file(path: Path):
    print(f"\nChecking {path.name}...")

    model = onnx.load(str(path))
    onnx.checker.check_model(model)

    print("  ONNX structure: OK")


def compare_outputs(name, pytorch_output, onnx_output):
    pytorch_output = pytorch_output.detach().cpu().numpy()

    max_error = np.max(np.abs(pytorch_output - onnx_output))
    mean_error = np.mean(np.abs(pytorch_output - onnx_output))

    print(f"  {name}:")
    print(f"    Max absolute error:  {max_error:.8f}")
    print(f"    Mean absolute error: {mean_error:.8f}")

    if not np.allclose(pytorch_output, onnx_output, rtol=1e-3, atol=1e-4):
        raise RuntimeError(f"{name} validation FAILED")

    print("    Result: OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--onnx-dir",
        default=str(PROJECT_ROOT / "models" / "onnx"),
    )
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir).resolve()

    print("Loading PyTorch checkpoint...")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model = MultiScaleSR(**checkpoint["model_cfg"])
    model.load_state_dict(checkpoint["params_ema"])
    model.eval()

    print("PyTorch model loaded.")

    # 1. Validate ONNX files
    model_files = [
        onnx_dir / "shared_features.onnx",
        onnx_dir / "head_2x.onnx",
        onnx_dir / "head_4x.onnx",
        onnx_dir / "head_8x.onnx",
    ]

    for path in model_files:
        if not path.exists():
            raise FileNotFoundError(path)

        validate_onnx_file(path)

    # 2. Create ONNX Runtime sessions
    print("\nLoading ONNX Runtime sessions...")

    shared_session = ort.InferenceSession(
        str(onnx_dir / "shared_features.onnx"),
        providers=["CPUExecutionProvider"],
    )

    head_sessions = {
        scale: ort.InferenceSession(
            str(onnx_dir / f"head_{scale}x.onnx"),
            providers=["CPUExecutionProvider"],
        )
        for scale in [2, 4, 8]
    }

    print("All ONNX Runtime sessions loaded.")

    # 3. Generate test input
    torch.manual_seed(42)

    test_image = torch.randn(1, 3, 64, 64)

    # 4. Validate shared feature extractor
    print("\nTesting shared feature extractor...")

    shared_model = SharedFeatures(model).eval()

    with torch.no_grad():
        expected_features = shared_model(test_image)

    actual_features = shared_session.run(
        ["features"],
        {"image": test_image.numpy()},
    )[0]

    compare_outputs(
        "Shared features",
        expected_features,
        actual_features,
    )

    # 5. Validate each scale head
    for scale in [2, 4, 8]:
        print(f"\nTesting {scale}x head...")

        head_model = ScaleHead(model, scale).eval()

        with torch.no_grad():
            expected_output = head_model(expected_features)

        actual_output = head_sessions[scale].run(
            ["output"],
            {"features": expected_features.numpy()},
        )[0]

        compare_outputs(
            f"{scale}x head",
            expected_output,
            actual_output,
        )

        # Compare the complete result against the original model.
        with torch.no_grad():
            original_output = model(test_image, scale)

        compare_outputs(
            f"{scale}x complete model",
            original_output,
            actual_output,
        )

        print(
            f"  Output shape: {actual_output.shape}"
        )

    print("\n================================")
    print("ALL ONNX VALIDATION TESTS PASSED")
    print("================================")


if __name__ == "__main__":
    main()



# uv run --project python python python/validate_onnx.py --checkpoint "python\sr_model_sr-v1_step100000-42a0.pth"