use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use std::path::Path;

pub struct ImageTensor {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

pub fn load_rgb_tensor(path: &Path) -> Result<ImageTensor> {
    // laod image and convert to RGB
    let image = image::open(path)
        .with_context(|| format!("Failed to open image: {}", path.display()))?
        .to_rgb8();

    let (width, height) = image.dimensions();
    let pixel_count = (width * height) as usize;

    // allocate NCHW data: [1,3,height,width]
    let mut data = vec![0.0_f32; pixel_count * 3];

    for (x, y, pixel) in image.enumerate_pixels() {
        let index = (y * width + x) as usize;

        // Normalize RGB values from 0-255 to 0.0-1.0
        data[index] = pixel[0] as f32 / 255.0;
        data[pixel_count + index] = pixel[1] as f32 / 255.0;
        data[(pixel_count * 2) + index] = pixel[2] as f32 / 255.0;
    }
    Ok(ImageTensor {
        width,
        height,
        data,
    })
}

pub fn save_rgb_image(image: &ImageTensor, output_path: &std::path::Path) -> Result<()> {
    let pixel_count = (image.width * image.height) as usize;

    let mut output = RgbImage::new(image.width, image.height);

    for y in 0..image.height {
        for x in 0..image.width {
            let index = (y * image.width + x) as usize;

            let r = (image.data[index].clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (image.data[pixel_count + index].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (image.data[(pixel_count * 2) + index].clamp(0.0, 1.0) * 255.0).round() as u8;

            output.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    output.save(output_path)?;

    Ok(())
}
