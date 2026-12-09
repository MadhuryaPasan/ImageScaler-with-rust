# Image Upscaler

A desktop AI image upscaling application built with **Rust**, **ONNX Runtime**, and a custom-trained deep learning model.

Image Upscaler supports 2×, 4×, and 8× image upscaling. The model is trained using Python and PyTorch, then exported to ONNX and integrated into a native Rust application for inference.

[**Download for Windows**](https://github.com/MadhuryaPasan/ImageScaler-with-rust/releases/latest) · [**GitHub Releases**](https://github.com/MadhuryaPasan/ImageScaler-with-rust/releases)

---

## Features

- **Multiple Upscaling Options:** 2×, 4×, and 8× image upscaling.
- **AI-Based Upscaling:** Uses a custom-trained deep learning model.
- **Tiled Processing:** Processes images in smaller regions to support larger images.
- **Native Rust Application:** Image processing and model inference run through Rust.
- **ONNX Runtime:** Runs the trained model without requiring a Python installation.
- **Cross-Platform Packaging:** Designed for Windows, Linux, and macOS.

## Screenshots
![Application Screenshot]\(screenshots/screenshot1.png)
![Application Screenshot]\(screenshots/screenshot2.png)

Test images used for the screenshots:

- Photo by [Johannes Bek](https://www.pexels.com/photo/stunning-aerial-view-of-omis-at-sunset-39883444/) on Pexels
- Photo by [Nathan J Hilton](https://www.pexels.com/photo/cozy-autumn-decor-with-ceramic-houses-and-pumpkins-39664517/) on Pexels

## How It Works

The project has two main parts:

### 1. Model Training

The model was trained using Python and PyTorch.

The architecture uses a shared feature extractor with separate output heads for 2×, 4×, and 8× upscaling.

Training details:

- Framework: PyTorch
- Training images: Approximately 64,000
- Training data: A mixture of images from multiple openly licensed datasets (CC0, public domain, and CC-BY)
- Training losses: L1, VGG19 perceptual loss, and GAN loss
- Evaluation metric: LPIPS (AlexNet backbone), along with PSNR and SSIM
- Upscaling factors: 2×, 4×, and 8×

### 2. Rust Application & ONNX Inference

After training, the model was exported to ONNX format and integrated into the Rust desktop application.

The application uses ONNX Runtime to perform inference without loading PyTorch or requiring a Python environment.

The model is separated into four ONNX files:

```text
models/
└── onnx/
    ├── shared_features.onnx
    ├── head_2x.onnx
    ├── head_4x.onnx
    └── head_8x.onnx
```

The shared feature extractor processes the input image, and the selected output head generates the upscaled result.

## Model Evaluation

The model was evaluated against bicubic interpolation using three metrics:

- **PSNR (Peak Signal-to-Noise Ratio):** Higher values indicate better pixel-level similarity.
- **SSIM (Structural Similarity Index):** Higher values indicate better structural similarity.
- **LPIPS (Learned Perceptual Image Patch Similarity):** Lower values indicate greater perceptual similarity.

### Evaluation Results

| Scale | Input   | PSNR (Model / Bicubic) | SSIM (Model / Bicubic) | LPIPS (Model / Bicubic) |
| ----- | ------- | ---------------------: | ---------------------: | ----------------------: |
| 2×    | Clean   |          33.51 / 31.47 |          0.918 / 0.902 |           0.040 / 0.183 |
| 2×    | Damaged |          27.78 / 25.82 |          0.786 / 0.722 |           0.145 / 0.469 |
| 4×    | Clean   |          27.94 / 26.81 |          0.787 / 0.775 |           0.114 / 0.382 |
| 4×    | Damaged |          25.40 / 24.30 |          0.708 / 0.621 |           0.224 / 0.652 |
| 8×    | Clean   |          24.44 / 23.71 |          0.683 / 0.665 |           0.228 / 0.553 |
| 8×    | Damaged |          22.70 / 21.99 |          0.635 / 0.615 |           0.323 / 0.700 |

The results show that the trained model performed better than bicubic interpolation across all reported metrics in these evaluation cases.

*Note: These are experimental evaluation results. Actual output quality depends on the input image, its resolution, degradation, and selected upscaling factor.*

## Technology Stack

| Area                | Technology          |
| ------------------- | ------------------- |
| Desktop application | Rust                |
| UI                  | GPUI Kit            |
| Model training      | Python, PyTorch     |
| Model inference     | ONNX Runtime        |
| Image processing    | Rust, `image` crate |
| Tensor operations   | `ndarray`           |
| Packaging           | Cargo Packager      |
| CI/CD               | GitHub Actions      |

## Installation

### Windows

1. Visit the [Latest Releases](https://github.com/MadhuryaPasan/ImageScaler-with-rust/releases/latest) page.
2. Download the Windows installer.
3. Run the installer and follow the installation instructions.
4. Launch Image Upscaler.

The ONNX model files are bundled with the application installer.

### Linux and macOS

Check the [GitHub Releases](https://github.com/MadhuryaPasan/ImageScaler-with-rust/releases) page for available platform packages.

## Limitations

This project is an experimental image upscaling application intended for basic and general-purpose image enhancement.

- It is not designed to replace professional image restoration software.
- Results can vary depending on image content and quality.
- Highly degraded images and complex textures may not be reconstructed accurately.
- Upscaling by larger factors does not guarantee additional real image details.
- The model may produce artifacts or unrealistic details in some cases.

## Project Status

This project is under development. Improvements to model quality, performance, and application features may be introduced in future versions.

## License

This project is licensed under the **PolyForm Noncommercial License 1.0.0**.

Commercial use is not permitted under this license. See the [LICENSE](LICENSE) file for the complete terms.

## Acknowledgements

- PyTorch for model training.
- ONNX Runtime for cross-platform model inference.
- The creators and contributors of the openly licensed datasets used for training.
- The LPIPS project for perceptual evaluation.

---

**Developed by [Madhurya Pasan](https://github.com/MadhuryaPasan)**

[GitHub Repository](https://github.com/MadhuryaPasan/ImageScaler-with-rust)
