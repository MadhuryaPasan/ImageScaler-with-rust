use anyhow::{Context, Result};
use std::path::PathBuf;
use ort::{environment::Environment, session::Session};
use std::path::Path;
use std::sync::OnceLock;
pub struct UpscaleModel {
    pub shared: Session,
    pub head_2x: Session,
    pub head_4x: Session,
    pub head_8x: Session,
    _environment: Environment,
}
static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();

impl UpscaleModel {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let environment = if let Some(environment) = ENVIRONMENT.get() {
            environment.clone()
        } else {
            let environment = ort::init().build()?;
            let _ = ENVIRONMENT.set(environment.clone());

            ENVIRONMENT.get().cloned().unwrap_or(environment)
        };

        let shared = Session::builder(&environment)?
            .commit_from_file(model_dir.join("shared_features.onnx"))?;

        let head_2x =
            Session::builder(&environment)?.commit_from_file(model_dir.join("head_2x.onnx"))?;

        let head_4x =
            Session::builder(&environment)?.commit_from_file(model_dir.join("head_4x.onnx"))?;

        let head_8x =
            Session::builder(&environment)?.commit_from_file(model_dir.join("head_8x.onnx"))?;

        Ok(Self {
            shared,
            head_2x,
            head_4x,
            head_8x,
            _environment: environment,
        })
    }
    pub fn upscale_image(
        &mut self,
        image: &crate::backend::image_processor::ImageTensor,
        scale: u32,
        tile_size: u32,
        pad: u32,
        on_progress: impl Fn(usize, usize), //callback
    ) -> Result<crate::backend::image_processor::ImageTensor> {
        use ort::value::Tensor;

        anyhow::ensure!([2, 4, 8].contains(&scale), "Unsupported scale: {scale}");

        anyhow::ensure!(
            (16..=1024).contains(&tile_size),
            "Tile size must be between 16 and 1024"
        );

        let width = image.width as usize;
        let height = image.height as usize;
        let tile_size = tile_size as usize;
        let pad = pad as usize;
        let scale = scale as usize;

        anyhow::ensure!(width > 0 && height > 0, "Image dimensions cannot be zero");

        let input_pixels = width * height;

        anyhow::ensure!(
            image.data.len() == input_pixels * 3,
            "Invalid input tensor dimensions"
        );

        let output_width = width * scale;
        let output_height = height * scale;

        let output_pixels = output_width * output_height;

        // Allocate final RGB output in NCHW layout.
        let mut output_data = vec![0.0_f32; output_pixels * 3];

        let total_tiles = height.div_ceil(tile_size) * width.div_ceil(tile_size);
        let mut completed_tiles = 0;

        for top in (0..height).step_by(tile_size) {
            for left in (0..width).step_by(tile_size) {
                // Tile boundaries including surrounding context.
                let t0 = top.saturating_sub(pad);
                let l0 = left.saturating_sub(pad);

                let t1 = (top + tile_size + pad).min(height);
                let l1 = (left + tile_size + pad).min(width);

                let tile_width = l1 - l0;
                let tile_height = t1 - t0;
                let tile_pixels = tile_width * tile_height;

                // Extract tile in NCHW layout.
                let mut tile_data = vec![0.0_f32; tile_pixels * 3];

                for channel in 0..3 {
                    for y in 0..tile_height {
                        let source_start = channel * input_pixels + (t0 + y) * width + l0;

                        let destination_start = channel * tile_pixels + y * tile_width;

                        tile_data[destination_start..destination_start + tile_width]
                            .copy_from_slice(&image.data[source_start..source_start + tile_width]);
                    }
                }

                let input = Tensor::from_array((
                    [1usize, 3, tile_height, tile_width],
                    tile_data.into_boxed_slice(),
                ))?;

                // Run shared feature extractor.
                let features = self.shared.run(ort::inputs![input])?;

                // Run selected scale head.
                let result = match scale {
                    2 => self.head_2x.run(ort::inputs![&features[0]])?,
                    4 => self.head_4x.run(ort::inputs![&features[0]])?,
                    8 => self.head_8x.run(ort::inputs![&features[0]])?,
                    _ => unreachable!(),
                };

                let (shape, tile_output) = result[0].try_extract_tensor::<f32>()?;

                let result_height = shape[2] as usize;
                let result_width = shape[3] as usize;

                anyhow::ensure!(
                    result_width == tile_width * scale && result_height == tile_height * scale,
                    "Unexpected tile output dimensions"
                );

                anyhow::ensure!(
                    tile_output.iter().all(|v| v.is_finite()),
                    "Model produced invalid values"
                );

                // Calculate central region to keep (exclude padding).
                let crop_x = (left - l0) * scale;
                let crop_y = (top - t0) * scale;

                let copy_width = (width - left).min(tile_size) * scale;
                let copy_height = (height - top).min(tile_size) * scale;

                let result_pixels = result_width * result_height;

                // Copy central region into final output.
                for channel in 0..3 {
                    for y in 0..copy_height {
                        let source_start =
                            channel * result_pixels + (crop_y + y) * result_width + crop_x;

                        let destination_start = channel * output_pixels
                            + (top * scale + y) * output_width
                            + left * scale;

                        output_data[destination_start..destination_start + copy_width]
                            .copy_from_slice(&tile_output[source_start..source_start + copy_width]);
                    }
                }

                completed_tiles += 1;
                // Report progress to the frontend.
                on_progress(completed_tiles, total_tiles);

                println!(
                    "\r{scale}x pass: {completed_tiles}/{total_tiles} tiles ({}%)",
                    completed_tiles * 100 / total_tiles
                );
            }
        }

        println!();

        Ok(crate::backend::image_processor::ImageTensor {
            width: output_width as u32,
            height: output_height as u32,
            data: output_data,
        })
    }
}



pub fn model_directory() -> Result<PathBuf> {
    // Development builds: use the project model directory.
    if cfg!(debug_assertions) {
        return Ok(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("models")
                .join("onnx"),
        );
    }

    // Windows packaged application: models are beside the executable.
    #[cfg(target_os = "windows")]
    {
        let exe_path = std::env::current_exe()
            .context("Failed to locate application executable")?;

        let install_dir = exe_path
            .parent()
            .context("Failed to locate application directory")?;

        let model_dir = install_dir.join("models").join("onnx");

        if model_dir.is_dir() {
            return Ok(model_dir);
        }

        anyhow::bail!(
            "Model directory not found: {}",
            model_dir.display()
        );
    }

    // Linux and macOS packaged applications.
    #[cfg(not(target_os = "windows"))]
    {
        let package_format =
            cargo_packager_resource_resolver::current_format()
                .context("Failed to detect application package format")?;

        let resource_dir =
            cargo_packager_resource_resolver::resources_dir(package_format)
                .context("Failed to locate application resources")?;

        Ok(resource_dir.join("models").join("onnx"))
    }
}
