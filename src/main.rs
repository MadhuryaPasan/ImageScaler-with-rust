use gpui_kit::base::Disableable;
use gpui_kit::component::Sizable;
use gpui_kit::component::input::{InputState, NumberInput};
use gpui_kit::component::progress::Progress;
use gpui_kit::component::theme::Theme;
use gpui_kit::*;
use gpui_kit::{
    base::Selectable,
    component::{
        button::{Button, ButtonVariants},
        h_flex,
        label::Label,
        v_flex,
    },
};
use std::path::PathBuf;

mod backend; // make python launcher accessible to UI code

#[derive(Clone, Copy, PartialEq)]
enum UpscaleScale {
    Two,
    Four,
    Eight,
}

impl UpscaleScale {
    fn label(self) -> &'static str {
        // ' : lifetime anotation - help to memorise the value wile app open
        match self {
            Self::Two => "2x",
            Self::Four => "4x",
            Self::Eight => "8x",
        }
    }
}

// #[derive(Clone, Copy, PartialEq)]
// enum ProcessingDevice {
//     Auto,
//     Cpu,
//     Cuda,
// }

// impl ProcessingDevice {
//     fn label(self) -> &'static str {
//         match self {
//             Self::Auto => "Auto",
//             Self::Cpu => "CPU",
//             Self::Cuda => "CUDA",
//         }
//     }
// }

#[derive(Clone)]
struct ComparisonDrag;

#[derive(Clone)]
struct PanDrag;

struct ImageUpscaler {
    scale: UpscaleScale,
    // device: ProcessingDevice,
    tile_size: Entity<InputState>,
    selected_image: Option<PathBuf>,
    image_dimensions: Option<(u32, u32)>,
    is_processing: bool,
    progress: f32,
    upscaled_image: Option<PathBuf>,
    comparison_position: f32,
    zoom: f32,
    pan_offset: (f32, f32),
    last_pan_pos: Option<(f32, f32)>,
    preview_bounds: Bounds<Pixels>,
}

impl ImageUpscaler {
    fn set_scale(&mut self, scale: UpscaleScale, cx: &mut Context<Self>) {
        //cx: connects the data self to the UI framework
        self.scale = scale;
        cx.notify(); // tells gpui to re render the view
    }

    // fn set_device(&mut self, device: ProcessingDevice, cx: &mut Context<Self>) {
    //     self.device = device;
    //     cx.notify();
    // }

    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let tile_size = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Tile size")
                .default_value("192")
                .step(16.)
                .min(16.)
                .max(1024.)
        });

        Self {
            scale: UpscaleScale::Two,
            // device: ProcessingDevice::Auto,
            tile_size,
            selected_image: None,
            image_dimensions: None,
            is_processing: false,
            progress: 0.0,
            upscaled_image: None,
            comparison_position: 50.0,
            zoom: 1.0,
            pan_offset: (0.0, 0.0),
            last_pan_pos: None,
            preview_bounds: Bounds::new(point(px(0.), px(0.)), size(px(800.), px(480.))),
        }
    }

    // file picker
    fn open_image(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open Image".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let dims = image::image_dimensions(&path).ok();
                    let _ = this.update(cx, |view, cx| {
                        view.selected_image = Some(path);
                        view.image_dimensions = dims;
                        view.upscaled_image = None;
                        view.progress = 0.0;
                        view.zoom = 1.0;
                        view.pan_offset = (0.0, 0.0);
                        view.last_pan_pos = None;
                        view.comparison_position = 50.0;
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn clear_image(&mut self, cx: &mut Context<Self>) {
        if self.is_processing {
            return;
        }

        self.selected_image = None;
        self.image_dimensions = None;
        self.upscaled_image = None;
        self.progress = 0.0;
        self.comparison_position = 50.0;
        self.zoom = 1.0;
        self.pan_offset = (0.0, 0.0);
        self.last_pan_pos = None;

        cx.notify();
    }

    // upscale handler
    fn start_upscale(&mut self, cx: &mut Context<Self>) {
        let Some(input_path) = self.selected_image.clone() else {
            return;
        };

        if self.is_processing {
            return;
        }

        let scale = match self.scale {
            UpscaleScale::Two => 2,
            UpscaleScale::Four => 4,
            UpscaleScale::Eight => 8,
        };

        let tile_size = self
            .tile_size
            .read(cx)
            .value()
            .parse::<u32>()
            .unwrap_or(192);

        if !(16..=1024).contains(&tile_size) {
            eprintln!("Tile size must be between 16 and 1024.");
            return;
        }
        self.progress = 0.0;
        self.is_processing = true;
        cx.notify();

        cx.spawn(async move |this, cx| {
            let (progress_tx, progress_rx) = async_channel::unbounded::<(usize, usize)>();

            let task = cx.background_spawn(async move {
                let model_dir = backend::model::model_directory()?;
                let mut model = backend::model::UpscaleModel::load(&model_dir)?;

                let image = backend::image_processor::load_rgb_tensor(&input_path)?;

                let output =
                    model.upscale_image(&image, scale, tile_size, 32, |completed, total| {
                        let _ = progress_tx.send_blocking((completed, total));
                    })?;

                let stem = input_path.file_stem().unwrap_or_default().to_string_lossy();

                let mut output_path = input_path.with_file_name(format!("{stem}_upscaled.png"));

                let mut counter = 1;

                while output_path.exists() {
                    output_path =
                        input_path.with_file_name(format!("{stem}_upscaled_{counter}.png"));
                    counter += 1;
                }

                backend::image_processor::save_rgb_image(&output, &output_path)?;

                Ok::<_, anyhow::Error>(output_path)
            });

            // Receive progress updates on the UI task.
            while let Ok((completed, total)) = progress_rx.recv().await {
                let _ = this.update(cx, |view, cx| {
                    view.progress = completed as f32 / total as f32 * 100.0;
                    cx.notify();
                });
            }

            let result = task.await;

            let _ = this.update(cx, |view, cx| {
                view.is_processing = false;

                match result {
                    Ok(path) => {
                        view.progress = 100.0;
                        view.upscaled_image = Some(path.clone());
                        println!("Upscaling completed: {}", path.display());
                    }
                    Err(error) => {
                        eprintln!("Upscaling failed: {error:#}");
                    }
                }

                cx.notify();
            });
        })
        .detach();
    }

    fn set_commparizon_position(&mut self, position: f32, cx: &mut Context<Self>) {
        self.comparison_position = position.clamp(0.0, 100.0);
        cx.notify();
    }

    fn fitted_and_display_size(&self) -> (f32, f32) {
        let vp_w = f32::from(self.preview_bounds.size.width).max(1.0);
        let vp_h = f32::from(self.preview_bounds.size.height).max(1.0);
        let (base_w, base_h) = match self.image_dimensions {
            Some((iw, ih)) if iw > 0 && ih > 0 => {
                let iw = iw as f32;
                let ih = ih as f32;
                let fit_scale = (vp_w / iw).min(vp_h / ih);
                (iw * fit_scale, ih * fit_scale)
            }
            _ => (vp_w, vp_h),
        };
        (
            (base_w * self.zoom).floor().max(1.0),
            (base_h * self.zoom).floor().max(1.0),
        )
    }

    fn clamp_pan(&mut self) {
        let vp_w = f32::from(self.preview_bounds.size.width).max(1.0);
        let vp_h = f32::from(self.preview_bounds.size.height).max(1.0);
        let (disp_w, disp_h) = self.fitted_and_display_size();
        let max_x = ((disp_w - vp_w) * 0.5).max(0.0);
        let max_y = ((disp_h - vp_h) * 0.5).max(0.0);
        self.pan_offset.0 = self.pan_offset.0.clamp(-max_x, max_x);
        self.pan_offset.1 = self.pan_offset.1.clamp(-max_y, max_y);
    }

    fn set_zoom(&mut self, new_zoom: f32, anchor: Option<Point<Pixels>>, cx: &mut Context<Self>) {
        let old_zoom = self.zoom;
        let new_zoom = new_zoom.clamp(0.25, 8.0);
        if (new_zoom - old_zoom).abs() < 0.001 {
            return;
        }

        let ratio = new_zoom / old_zoom;
        if let Some(pos) = anchor {
            let vp_center_x = f32::from(self.preview_bounds.origin.x)
                + f32::from(self.preview_bounds.size.width) * 0.5;
            let vp_center_y = f32::from(self.preview_bounds.origin.y)
                + f32::from(self.preview_bounds.size.height) * 0.5;
            let mx = f32::from(pos.x) - vp_center_x;
            let my = f32::from(pos.y) - vp_center_y;
            self.pan_offset.0 = mx - (mx - self.pan_offset.0) * ratio;
            self.pan_offset.1 = my - (my - self.pan_offset.1) * ratio;
        } else {
            self.pan_offset.0 *= ratio;
            self.pan_offset.1 *= ratio;
        }

        self.zoom = new_zoom;
        self.clamp_pan();
        cx.notify();
    }

    fn reset_zoom(&mut self, cx: &mut Context<Self>) {
        self.zoom = 1.0;
        self.pan_offset = (0.0, 0.0);
        self.last_pan_pos = None;
        cx.notify();
    }

    fn pan_by(&mut self, dx: f32, dy: f32, cx: &mut Context<Self>) {
        self.pan_offset.0 += dx;
        self.pan_offset.1 += dy;
        self.clamp_pan();
        cx.notify();
    }
}

impl Render for ImageUpscaler {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        use gpui_kit::component::{
            ActiveTheme as _, ElementExt as _, Icon, IconName, StyledExt as _,
            separator::Separator, tag::Tag,
        };
        use gpui_kit::prelude::FluentBuilder as _;

        let bg = cx.theme().background;
        let fg = cx.theme().foreground;
        let sidebar_bg = cx.theme().sidebar;
        let border = cx.theme().border;
        let muted = cx.theme().muted;
        let muted_fg = cx.theme().muted_foreground;
        let group_box = cx.theme().group_box;
        let primary = cx.theme().primary;
        let success = cx.theme().success;
        let radius = cx.theme().radius;
        let radius_lg = cx.theme().radius_lg;

        let selected_file_name = self
            .selected_image
            .as_ref()
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().to_string());
        let upscaled_file_name = self
            .upscaled_image
            .as_ref()
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().to_string());

        let status_color = if self.is_processing {
            primary
        } else if self.upscaled_image.is_some() {
            success
        } else {
            muted_fg.opacity(0.5)
        };
        let status_text = if self.is_processing {
            "Upscaling in progress..."
        } else if self.upscaled_image.is_some() {
            "Upscaling complete"
        } else if self.selected_image.is_some() {
            "Ready to upscale"
        } else {
            "Idle"
        };

        h_flex()
            .size_full()
            .items_stretch()
            .bg(bg)
            .text_color(fg)
            // Left sidebar
            // .child(
            //     v_flex()
            //         .w_64()
            //         .p_4()
            //         .gap_4()
            //         .child("IMAGE UPSCALER")
            //         .child(
            //             Button::new("workspace")
            //                 .label("Workspace")
            //                 .on_click(|_, _, _| println!("Workspace clicked!")),
            //         )
            //         .child(
            //             Button::new("history")
            //                 .label("History")
            //                 .on_click(|_, _, _| println!("History clicked!")),
            //         )
            //         .child(
            //             Button::new("settings")
            //                 .label("Settings")
            //                 .on_click(|_, _, _| println!("Settings clicked!")),
            //         ),
            // )
            // Main workspace
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .bg(bg)
                    // Top header bar
                    .child(
                        h_flex()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .px_6()
                            .py_4()
                            .border_b_1()
                            .border_color(border)
                            .child(
                                h_flex()
                                    .items_center()
                                    .gap_3()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .size(px(34.))
                                            .flex_shrink_0()
                                            .rounded(radius)
                                            .bg(primary.opacity(0.12))
                                            .text_color(primary)
                                            .child(Icon::new(IconName::Maximize).small()),
                                    )
                                    .child(
                                        v_flex()
                                            .gap_0p5()
                                            .min_w_0()
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_2()
                                                    .child(
                                                        Label::new("Image Upscaler")
                                                            .text_base()
                                                            .font_semibold()
                                                            .text_color(fg),
                                                    )
                                                    .when_some(
                                                        selected_file_name.clone(),
                                                        |this, name| {
                                                            this.child(
                                                                Tag::secondary()
                                                                    .outline()
                                                                    .small()
                                                                    .child(
                                                                        div()
                                                                            .max_w(px(240.))
                                                                            .overflow_hidden()
                                                                            .whitespace_nowrap()
                                                                            .text_ellipsis()
                                                                            .child(name),
                                                                    ),
                                                            )
                                                        },
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(muted_fg)
                                                    .child("Enhance resolution and detail locally with AI"),
                                            ),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .items_center()
                                    .gap_2()
                                    .flex_shrink_0()
                                    .child(
                                        Button::new("choose-new-image")
                                            .outline()
                                            .small()
                                            .icon(IconName::FolderOpen)
                                            .label(if self.selected_image.is_some() {
                                                "Change Image"
                                            } else {
                                                "Open Image"
                                            })
                                            .disabled(self.is_processing)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.open_image(cx);
                                            })),
                                    )
                                    .child(
                                        Button::new("clear-image")
                                            .ghost()
                                            .small()
                                            .icon(IconName::Close)
                                            .label("Clear")
                                            .disabled(
                                                self.selected_image.is_none() || self.is_processing,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.clear_image(cx);
                                            })),
                                    ),
                            ),
                    )
                    // Preview stage
                    .child({
                        let vp_w = f32::from(self.preview_bounds.size.width).max(1.0);
                        let vp_h = f32::from(self.preview_bounds.size.height).max(1.0);
                        let (disp_w, disp_h) = self.fitted_and_display_size();
                        let max_pan_x = ((disp_w - vp_w) * 0.5).max(0.0);
                        let max_pan_y = ((disp_h - vp_h) * 0.5).max(0.0);
                        let pan_x = self.pan_offset.0.clamp(-max_pan_x, max_pan_x);
                        let pan_y = self.pan_offset.1.clamp(-max_pan_y, max_pan_y);
                        let img_left = (vp_w - disp_w) * 0.5 + pan_x;
                        let img_top = (vp_h - disp_h) * 0.5 + pan_y;
                        let split_px = (disp_w * (self.comparison_position / 100.0)).round();
                        let handle_y =
                            (vp_h * 0.5 - img_top).clamp(24.0, (disp_h - 24.0).max(24.0));
                        let can_pan = self.zoom > 1.0 && (max_pan_x > 0.5 || max_pan_y > 0.5);
                        let is_default_zoom = (self.zoom - 1.0).abs() < 0.01
                            && pan_x.abs() < 0.5
                            && pan_y.abs() < 0.5;
                        let entity = cx.entity();

                        v_flex()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .p_5()
                            .pb_3()
                            .child(
                                v_flex()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .rounded(radius_lg)
                                    .border_1()
                                    .border_color(border)
                                    .bg(muted.opacity(0.35))
                                    .overflow_hidden()
                                    // Preview toolbar (shown when an image is loaded)
                                    .when(self.selected_image.is_some(), |this| {
                                        this.child(
                                            h_flex()
                                                .w_full()
                                                .items_center()
                                                .justify_between()
                                                .px_3()
                                                .py_2()
                                                .border_b_1()
                                                .border_color(border)
                                                .bg(bg.opacity(0.85))
                                                .child(
                                                    if self.upscaled_image.is_some() {
                                                        h_flex()
                                                            .items_center()
                                                            .gap_2()
                                                            .child(
                                                                Tag::primary()
                                                                    .outline()
                                                                    .small()
                                                                    .child("Upscaled"),
                                                            )
                                                            .child(
                                                                Tag::secondary()
                                                                    .small()
                                                                    .child(self.scale.label()),
                                                            )
                                                            .child(
                                                                Tag::secondary()
                                                                    .outline()
                                                                    .small()
                                                                    .child("Original"),
                                                            )
                                                            .child(
                                                                div()
                                                                    .text_xs()
                                                                    .text_color(muted_fg)
                                                                    .child(format!(
                                                                        "Split {:.0}% • Drag divider",
                                                                        self.comparison_position
                                                                    )),
                                                            )
                                                    } else {
                                                        h_flex()
                                                            .items_center()
                                                            .gap_2()
                                                            .child(
                                                                Tag::secondary()
                                                                    .outline()
                                                                    .small()
                                                                    .child("Source Preview"),
                                                            )
                                                            .when_some(
                                                                self.image_dimensions,
                                                                |row, (w, h)| {
                                                                    row.child(
                                                                        div()
                                                                            .text_xs()
                                                                            .text_color(muted_fg)
                                                                            .child(format!(
                                                                                "{w} × {h} px"
                                                                            )),
                                                                    )
                                                                },
                                                            )
                                                    },
                                                )
                                                .child(
                                                    h_flex()
                                                        .items_center()
                                                        .gap_1()
                                                        .child(
                                                            Button::new("zoom-out")
                                                                .ghost()
                                                                .xsmall()
                                                                .icon(IconName::Minus)
                                                                .disabled(self.zoom <= 0.25)
                                                                .on_click(cx.listener(
                                                                    |this, _, _, cx| {
                                                                        this.set_zoom(
                                                                            this.zoom / 1.25,
                                                                            None,
                                                                            cx,
                                                                        );
                                                                    },
                                                                )),
                                                        )
                                                        .child(
                                                            div()
                                                                .min_w(px(46.))
                                                                .text_center()
                                                                .text_xs()
                                                                .font_medium()
                                                                .text_color(fg)
                                                                .child(format!(
                                                                    "{:.0}%",
                                                                    self.zoom * 100.0
                                                                )),
                                                        )
                                                        .child(
                                                            Button::new("zoom-in")
                                                                .ghost()
                                                                .xsmall()
                                                                .icon(IconName::Plus)
                                                                .disabled(self.zoom >= 8.0)
                                                                .on_click(cx.listener(
                                                                    |this, _, _, cx| {
                                                                        this.set_zoom(
                                                                            this.zoom * 1.25,
                                                                            None,
                                                                            cx,
                                                                        );
                                                                    },
                                                                )),
                                                        )
                                                        .child(
                                                            Button::new("zoom-fit")
                                                                .outline()
                                                                .xsmall()
                                                                .label("Fit")
                                                                .disabled(is_default_zoom)
                                                                .on_click(cx.listener(
                                                                    |this, _, _, cx| {
                                                                        this.reset_zoom(cx);
                                                                    },
                                                                )),
                                                        ),
                                                ),
                                        )
                                    })
                                    // Inner viewport sized to full container
                                    .child(
                                        v_flex()
                                            .flex_1()
                                            .min_h_0()
                                            .w_full()
                                            .p_2()
                                            .child(
                                                div()
                                                    .id("preview-viewport")
                                                    .relative()
                                                    .flex_1()
                                                    .min_h_0()
                                                    .w_full()
                                                    .overflow_hidden()
                                                    .when(can_pan, |this| this.cursor_grab())
                                                    .on_prepaint(move |bounds, _window, cx| {
                                                        let w = f32::from(bounds.size.width);
                                                        let h = f32::from(bounds.size.height);
                                                        if w > 1.0 && h > 1.0 {
                                                            entity.update(cx, |this, cx| {
                                                                if (f32::from(this.preview_bounds.size.width) - w).abs() > 0.5
                                                                    || (f32::from(this.preview_bounds.size.height) - h).abs() > 0.5
                                                                    || (f32::from(this.preview_bounds.origin.x) - f32::from(bounds.origin.x)).abs() > 0.5
                                                                    || (f32::from(this.preview_bounds.origin.y) - f32::from(bounds.origin.y)).abs() > 0.5
                                                                {
                                                                    this.preview_bounds = bounds;
                                                                    this.clamp_pan();
                                                                    cx.notify();
                                                                }
                                                            });
                                                        }
                                                    })
                                                    .when(self.selected_image.is_some(), |this| {
                                                        this.on_scroll(cx.listener(
                                                            |this, event: &ScrollEvent, _, cx| {
                                                                let dy = match event.delta {
                                                                    ScrollDelta::Lines(delta) => delta.y,
                                                                    ScrollDelta::Pixels(delta) => {
                                                                        f32::from(delta.y) / 40.0
                                                                    }
                                                                };
                                                                if dy.abs() > f32::EPSILON {
                                                                    let factor = 1.15_f32
                                                                        .powf(dy.clamp(-4.0, 4.0));
                                                                    this.set_zoom(
                                                                        this.zoom * factor,
                                                                        Some(event.position),
                                                                        cx,
                                                                    );
                                                                }
                                                            },
                                                        ))
                                                        .on_pinch(cx.listener(
                                                            |this, event: &PinchEvent, _, cx| {
                                                                if event.delta.abs() > f32::EPSILON {
                                                                    this.set_zoom(
                                                                        this.zoom
                                                                            * (1.0 + event.delta),
                                                                        Some(event.position),
                                                                        cx,
                                                                    );
                                                                }
                                                            },
                                                        ))
                                                        .on_mouse_down(
                                                            MouseButton::Left,
                                                            cx.listener(|this, event: &MouseDownEvent, _, _| {
                                                                this.last_pan_pos = Some((
                                                                    f32::from(event.position.x),
                                                                    f32::from(event.position.y),
                                                                ));
                                                            }),
                                                        )
                                                        .on_mouse_up(
                                                            MouseButton::Left,
                                                            cx.listener(|this, _, _, _| {
                                                                this.last_pan_pos = None;
                                                            }),
                                                        )
                                                        .when(can_pan, |this| {
                                                            this.on_drag(PanDrag, |_, _, _, cx| {
                                                                cx.new(|_| gpui::Empty)
                                                            })
                                                            .on_drag_move(cx.listener(
                                                                |this,
                                                                 event: &DragMoveEvent<PanDrag>,
                                                                 _,
                                                                 cx| {
                                                                    let curr = (
                                                                        f32::from(
                                                                            event.event.position.x,
                                                                        ),
                                                                        f32::from(
                                                                            event.event.position.y,
                                                                        ),
                                                                    );
                                                                    if let Some((lx, ly)) =
                                                                        this.last_pan_pos
                                                                    {
                                                                        let dx = curr.0 - lx;
                                                                        let dy = curr.1 - ly;
                                                                        this.last_pan_pos =
                                                                            Some(curr);
                                                                        this.pan_by(dx, dy, cx);
                                                                    } else {
                                                                        this.last_pan_pos =
                                                                            Some(curr);
                                                                    }
                                                                },
                                                            ))
                                                        })
                                                    })
                                                    .children(
                                                        if let (Some(original), Some(upscaled)) = (
                                                            self.selected_image.clone(),
                                                            self.upscaled_image.clone(),
                                                        ) {
                                                            vec![
                                                                div()
                                                                    .id("comparison-preview")
                                                                    .absolute()
                                                                    .left(px(img_left))
                                                                    .top(px(img_top))
                                                                    .w(px(disp_w))
                                                                    .h(px(disp_h))
                                                                    .overflow_hidden()
                                                                    .rounded(radius)
                                                                    .bg(bg)
                                                                    .on_drag_move(cx.listener(
                                                                        |this,
                                                                         event: &DragMoveEvent<ComparisonDrag>,
                                                                         _,
                                                                         cx| {
                                                                            let width = f32::from(
                                                                                event.bounds.size.width,
                                                                            );
                                                                            if width <= 0.0 {
                                                                                return;
                                                                            }
                                                                            let mouse_x = f32::from(
                                                                                event.event.position.x
                                                                                    - event.bounds.left(),
                                                                            );
                                                                            this.set_commparizon_position(
                                                                                mouse_x / width * 100.0,
                                                                                cx,
                                                                            );
                                                                        },
                                                                    ))
                                                                    // Original image underneath (exact same bounds as upscaled)
                                                                    .child(
                                                                        img(original)
                                                                            .absolute()
                                                                            .top_0()
                                                                            .left_0()
                                                                            .w(px(disp_w))
                                                                            .h(px(disp_h))
                                                                            .object_fit(ObjectFit::Contain),
                                                                    )
                                                                    // Upscaled image on top, clipped to comparison position
                                                                    .child(
                                                                        div()
                                                                            .absolute()
                                                                            .top_0()
                                                                            .left_0()
                                                                            .w(px(split_px))
                                                                            .h(px(disp_h))
                                                                            .overflow_hidden()
                                                                            .child(
                                                                                img(upscaled)
                                                                                    .w(px(disp_w))
                                                                                    .h(px(disp_h))
                                                                                    .object_fit(
                                                                                        ObjectFit::Contain,
                                                                                    ),
                                                                            ),
                                                                    )
                                                                    // Divider
                                                                    // Wider invisible drag area
                                                                    .child(
                                                                        div()
                                                                            .id("comparison-divider-hitbox")
                                                                            .absolute()
                                                                            .top_0()
                                                                            .left(px(split_px - 16.0))
                                                                            .w(px(32.))
                                                                            .h(px(disp_h))
                                                                            .cursor_col_resize()
                                                                            .on_drag(ComparisonDrag, |_, _, _, cx| {
                                                                                cx.new(|_| gpui::Empty)
                                                                            })
                                                                            // Visible 2px divider line
                                                                            .child(
                                                                                div()
                                                                                    .absolute()
                                                                                    .top_0()
                                                                                    .left(px(15.))
                                                                                    .w(px(2.))
                                                                                    .h(px(disp_h))
                                                                                    .bg(gpui::white())
                                                                                    .shadow_sm(),
                                                                            )
                                                                            // Center handle
                                                                            .child(
                                                                                div()
                                                                                    .absolute()
                                                                                    .top(px(handle_y - 13.0))
                                                                                    .left(px(3.))
                                                                                    .size(px(26.))
                                                                                    .rounded_full()
                                                                                    .bg(gpui::white())
                                                                                    .border_1()
                                                                                    .border_color(border)
                                                                                    .shadow_md()
                                                                                    .flex()
                                                                                    .items_center()
                                                                                    .justify_center()
                                                                                    .gap(px(2.))
                                                                                    .child(
                                                                                        div()
                                                                                            .w(px(2.))
                                                                                            .h(px(10.))
                                                                                            .rounded_full()
                                                                                            .bg(muted_fg),
                                                                                    )
                                                                                    .child(
                                                                                        div()
                                                                                            .w(px(2.))
                                                                                            .h(px(10.))
                                                                                            .rounded_full()
                                                                                            .bg(muted_fg),
                                                                                    ),
                                                                            ),
                                                                    )
                                                                    .into_any_element(),
                                                            ]
                                                        } else if let Some(path) =
                                                            self.selected_image.clone()
                                                        {
                                                            vec![
                                                                div()
                                                                    .absolute()
                                                                    .left(px(img_left))
                                                                    .top(px(img_top))
                                                                    .w(px(disp_w))
                                                                    .h(px(disp_h))
                                                                    .overflow_hidden()
                                                                    .rounded(radius)
                                                                    .child(
                                                                        img(path)
                                                                            .w(px(disp_w))
                                                                            .h(px(disp_h))
                                                                            .object_fit(ObjectFit::Contain),
                                                                    )
                                                                    .into_any_element(),
                                                            ]
                                                        } else {
                                                            vec![
                                                                v_flex()
                                                                    .size_full()
                                                                    .items_center()
                                                                    .justify_center()
                                                                    .child(
                                                                        v_flex()
                                                                            .items_center()
                                                                            .justify_center()
                                                                            .gap_4()
                                                                            .px_10()
                                                                            .py_8()
                                                                            .rounded(radius_lg)
                                                                            .border_1()
                                                                            .border_dashed()
                                                                            .border_color(border)
                                                                            .bg(bg)
                                                                            .child(
                                                                                div()
                                                                                    .flex()
                                                                                    .items_center()
                                                                                    .justify_center()
                                                                                    .size(px(48.))
                                                                                    .rounded_full()
                                                                                    .bg(muted)
                                                                                    .text_color(muted_fg)
                                                                                    .child(
                                                                                        Icon::new(
                                                                                            IconName::Frame,
                                                                                        )
                                                                                        .large(),
                                                                                    ),
                                                                            )
                                                                            .child(
                                                                                v_flex()
                                                                                    .items_center()
                                                                                    .gap_1()
                                                                                    .child(
                                                                                        div()
                                                                                            .text_sm()
                                                                                            .font_semibold()
                                                                                            .text_color(fg)
                                                                                            .child(
                                                                                                "No image selected",
                                                                                            ),
                                                                                    )
                                                                                    .child(
                                                                                        div()
                                                                                            .text_xs()
                                                                                            .text_color(
                                                                                                muted_fg,
                                                                                            )
                                                                                            .text_center()
                                                                                            .child("Choose a PNG, JPG, or WebP image to preview and upscale"),
                                                                                    ),
                                                                            )
                                                                            .child(
                                                                                Button::new("choose-image")
                                                                                    .primary()
                                                                                    .icon(IconName::FolderOpen)
                                                                                    .label("Choose Image")
                                                                                    .on_click(cx.listener(
                                                                                        |this, _, _, cx| {
                                                                                            this.open_image(
                                                                                                cx,
                                                                                            );
                                                                                        },
                                                                                    )),
                                                                            ),
                                                                    )
                                                                    .into_any_element(),
                                                            ]
                                                        },
                                                    ),
                                            ),
                                    ),
                            )
                    })
                    // Status and progress footer
                    .child(
                        v_flex().px_6().pb_5().child(
                            v_flex()
                                .gap_2()
                                .px_4()
                                .py_3()
                                .rounded(radius)
                                .border_1()
                                .border_color(border)
                                .bg(group_box.opacity(0.6))
                                .child(
                                    h_flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            h_flex()
                                                .items_center()
                                                .gap_2()
                                                .min_w_0()
                                                .child(
                                                    div()
                                                        .size(px(8.))
                                                        .flex_shrink_0()
                                                        .rounded_full()
                                                        .bg(status_color),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .font_medium()
                                                        .text_color(fg)
                                                        .child(status_text),
                                                )
                                                .when_some(upscaled_file_name, |this, name| {
                                                    this.child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(muted_fg)
                                                            .overflow_hidden()
                                                            .whitespace_nowrap()
                                                            .text_ellipsis()
                                                            .child(format!("— Saved as {}", name)),
                                                    )
                                                }),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_medium()
                                                .text_color(muted_fg)
                                                .flex_shrink_0()
                                                .child(format!("{:.0}%", self.progress)),
                                        ),
                                )
                                .child(
                                    Progress::new("upscale-progress")
                                        .value(self.progress)
                                        .small(),
                                ),
                        ),
                    ),
            )
            // Right settings panel
            .child(
                v_flex()
                    .w_80()
                    .h_full()
                    .flex_shrink_0()
                    .bg(sidebar_bg)
                    .border_l_1()
                    .border_color(border)
                    .justify_between()
                    .child(
                        v_flex()
                            .p_5()
                            .gap_5()
                            // Panel Header
                            .child(
                                v_flex()
                                    .gap_3()
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .gap_2()
                                            .child(
                                                Icon::new(IconName::Settings2)
                                                    .small()
                                                    .text_color(muted_fg),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .font_semibold()
                                                    .text_color(muted_fg)
                                                    .child("UPSCALE SETTINGS"),
                                            ),
                                    )
                                    .child(Separator::horizontal()),
                            )
                            // Scale Factor
                            .child(
                                v_flex()
                                    .gap_2()
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_sm()
                                                    .font_medium()
                                                    .text_color(fg)
                                                    .child("Scale Factor"),
                                            )
                                            .child(
                                                Tag::secondary()
                                                    .small()
                                                    .child(self.scale.label()),
                                            ),
                                    )
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .gap_1()
                                            .p_1()
                                            .rounded(radius)
                                            .bg(muted)
                                            .border_1()
                                            .border_color(border)
                                            .children(
                                                [
                                                    (UpscaleScale::Two, "scale-2"),
                                                    (UpscaleScale::Four, "scale-4"),
                                                    (UpscaleScale::Eight, "scale-8"),
                                                ]
                                                .into_iter()
                                                .map(|(scale, id)| {
                                                    let is_selected = self.scale == scale;
                                                    Button::new(id)
                                                        .flex_1()
                                                        .small()
                                                        .label(scale.label())
                                                        .selected(is_selected)
                                                        .disabled(self.is_processing)
                                                        .when(is_selected, |this| this.primary())
                                                        .when(!is_selected, |this| this.ghost())
                                                        .on_click(cx.listener(move |this, _, _, cx| {
                                                            this.set_scale(scale, cx);
                                                        }))
                                                }),
                                            ),
                                    ),
                            )
                            // Device Selection (disabled & grayed out)
                            .child(
                                v_flex()
                                    .gap_2p5()
                                    .p_3()
                                    .rounded(radius)
                                    .border_1()
                                    .border_color(border)
                                    .bg(muted.opacity(0.45))
                                    .opacity(0.6)
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_1p5()
                                                    .child(
                                                        Icon::new(IconName::Cpu)
                                                            .small()
                                                            .text_color(muted_fg),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_sm()
                                                            .font_medium()
                                                            .text_color(muted_fg)
                                                            .child("Device"),
                                                    ),
                                            )
                                            .child(
                                                Tag::secondary()
                                                    .outline()
                                                    .small()
                                                    .child("Coming soon"),
                                            ),
                                    )
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .gap_1()
                                            .p_1()
                                            .rounded(radius)
                                            .bg(muted)
                                            .border_1()
                                            .border_color(border)
                                            .children(
                                                [
                                                    ("device-auto", "Auto", false),
                                                    ("device-cpu", "CPU", true),
                                                    ("device-cuda", "CUDA", false),
                                                ]
                                                .into_iter()
                                                .map(|(id, label, is_default)| {
                                                    Button::new(id)
                                                        .flex_1()
                                                        .small()
                                                        .label(label)
                                                        .selected(is_default)
                                                        .disabled(true)
                                                        .when(is_default, |this| this.secondary())
                                                        .when(!is_default, |this| this.ghost())
                                                }),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(muted_fg)
                                            .child("Coming soon — defaulted to CPU for now."),
                                    ),
                            )
                            // Tile Size
                            .child(
                                v_flex()
                                    .gap_2()
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_sm()
                                                    .font_medium()
                                                    .text_color(fg)
                                                    .child("Tile Size"),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(muted_fg)
                                                    .child("16 – 1024 px"),
                                            ),
                                    )
                                    .child(
                                        NumberInput::new(&self.tile_size)
                                            .small()
                                            .disabled(self.is_processing),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(muted_fg)
                                            .child("Smaller tiles reduce memory usage during processing."),
                                    ),
                            )
                            // Output Format
                            .child(
                                h_flex()
                                    .items_center()
                                    .justify_between()
                                    .px_3()
                                    .py_2()
                                    .rounded(radius)
                                    .border_1()
                                    .border_color(border)
                                    .bg(bg)
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_medium()
                                            .text_color(fg)
                                            .child("Output Format"),
                                    )
                                    .child(Tag::secondary().outline().small().child("PNG")),
                            ),
                    )
                    // Bottom sticky action footer
                    .child(
                        v_flex()
                            .p_5()
                            .pt_4()
                            .gap_2()
                            .border_t_1()
                            .border_color(border)
                            .bg(sidebar_bg)
                            .child(
                                Button::new("Start Upscaling")
                                    .primary()
                                    .w_full()
                                    .icon(IconName::Play)
                                    .loading(self.is_processing)
                                    .label(if self.is_processing {
                                        "Processing..."
                                    } else {
                                        "Start Upscaling"
                                    })
                                    .disabled(self.selected_image.is_none() || self.is_processing)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.start_upscale(cx);
                                    })),
                            )
                            .when(self.selected_image.is_none(), |this| {
                                this.child(
                                    div()
                                        .text_xs()
                                        .text_color(muted_fg)
                                        .text_center()
                                        .child("Select an image to enable upscaling"),
                                )
                            }),
                    ),
            )
    }
}

fn main() {
    application().with_assets(assets::Assets).run(|cx| {
        init(cx);

        open_window(WindowOptions::default(), cx, |window, cx| {
            // Match the application theme to the OS appearance.
            Theme::sync_system_appearance(Some(window), cx);
            cx.new(|cx| ImageUpscaler::new(window, cx))
        })
        .expect("Failed to open window");
    });
}
