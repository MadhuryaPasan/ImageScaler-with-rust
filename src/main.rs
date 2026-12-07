use gpui_kit::base::Disableable;
use gpui_kit::component::Sizable;
use gpui_kit::component::input::{InputState, NumberInput};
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

#[derive(Clone, Copy, PartialEq)]
enum ProcessingDevice {
    Auto,
    Cpu,
    Cuda,
}

impl ProcessingDevice {
    fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
        }
    }
}

struct ImageUpscaler {
    scale: UpscaleScale,
    device: ProcessingDevice,
    tile_size: Entity<InputState>,
    selected_image: Option<PathBuf>,
    is_processing: bool,
}

impl ImageUpscaler {
    fn set_scale(&mut self, scale: UpscaleScale, cx: &mut Context<Self>) {
        //cx: connects the data self to the UI framework
        self.scale = scale;
        cx.notify(); // tells gpui to re render the view
    }

    fn set_device(&mut self, device: ProcessingDevice, cx: &mut Context<Self>) {
        self.device = device;
        cx.notify();
    }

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
            scale: UpscaleScale::Four,
            device: ProcessingDevice::Auto,
            tile_size,
            selected_image: None,
            is_processing: false,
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
                    let _ = this.update(cx, |view, cx| {
                        view.selected_image = Some(path);
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    // upscale handler
    fn start_upscale(&mut self, cx: &mut Context<Self>) {
        if self.selected_image.is_none() || self.is_processing {
            return;
        }

        self.is_processing = true;
        cx.notify();

        println!("Starting upscale...");
        println!("Scale: {}", self.scale.label());
        println!("Device:{}", self.device.label());
    }
}

impl Render for ImageUpscaler {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        h_flex()
            .size_full()
            .items_stretch()
            // Left sidebar
            .child(
                v_flex()
                    .w_64()
                    .p_4()
                    .gap_4()
                    .child("IMAGE UPSCALER")
                    .child(
                        Button::new("workspace")
                            .label("Workspace")
                            .on_click(|_, _, _| println!("Workspace clicked!")),
                    )
                    .child(
                        Button::new("history")
                            .label("History")
                            .on_click(|_, _, _| println!("History clicked!")),
                    )
                    .child(
                        Button::new("settings")
                            .label("Settings")
                            .on_click(|_, _, _| println!("Settings clicked!")),
                    ),
            )
            // Main workspace
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .p_6()
                    .gap_4()
                    .child(Label::new("Image Upscaler"))
                    .child(Label::new("Enhance your image with AI"))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .items_center()
                            .justify_center()
                            .gap_3()
                            .children(if let Some(path) = self.selected_image.clone() {
                                vec![
                                    img(path)
                                        .size_full()
                                        .object_fit(ObjectFit::Contain)
                                        .into_any_element(),
                                ]
                            } else {
                                vec![
                                    Label::new("No image selected").into_any_element(),
                                    Label::new("Select an image to get started").into_any_element(),
                                    Button::new("chose-image")
                                        .primary()
                                        .label("Choose Image")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.open_image(cx);
                                        }))
                                        .into_any_element(),
                                ]
                            }),
                    )
                    .child(if self.is_processing {
                        "Processing status: Processing..."
                    } else {
                        "Processing status: Idle"
                    }),
            )
            //Right settings panel
            .child(
                v_flex()
                    .w_80()
                    .flex_shrink_0()
                    .p_4()
                    .gap_4()
                    .child("UPSCALE SETTINGS")
                    .child("Scale")
                    .child(
                        h_flex()
                            .child(
                                Button::new("scale-2")
                                    .label("2x")
                                    .selected(self.scale == UpscaleScale::Two)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_scale(UpscaleScale::Two, cx);
                                    })),
                            )
                            .child(
                                Button::new("scale-4")
                                    .label("4x")
                                    .selected(self.scale == UpscaleScale::Four)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_scale(UpscaleScale::Four, cx);
                                    })),
                            )
                            .child(
                                Button::new("scale-8")
                                    .selected(self.scale == UpscaleScale::Eight)
                                    .label("8x")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_scale(UpscaleScale::Eight, cx);
                                    })),
                            ),
                    )
                    .child(format!("Selected: {}", self.scale.label()))
                    .child("Device")
                    .child(
                        h_flex()
                            .gap_2()
                            .child(
                                Button::new("device-auto")
                                    .label("Auto")
                                    .selected(self.device == ProcessingDevice::Auto)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_device(ProcessingDevice::Auto, cx);
                                    })),
                            )
                            .child(
                                Button::new("device-cpu")
                                    .label("CPU")
                                    .selected(self.device == ProcessingDevice::Cpu)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_device(ProcessingDevice::Cpu, cx);
                                    })),
                            )
                            .child(
                                Button::new("device-cuda")
                                    .label("CUDA")
                                    .selected(self.device == ProcessingDevice::Cuda)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_device(ProcessingDevice::Cuda, cx);
                                    })),
                            ),
                    )
                    .child(format!("Selected: {}", self.device.label()))
                    .child("Tile Size")
                    .child(NumberInput::new(&self.tile_size).small())
                    .child("Output")
                    .child("PNG")
                    .child(
                        Button::new("Start Upscaling")
                            .primary()
                            .label(if self.is_processing {
                                "Processing..."
                            } else {
                                "Start Upscaling"
                            })
                            .disabled(self.selected_image.is_none() || self.is_processing)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.start_upscale(cx);
                            })),
                    ),
            )
    }
}

fn main() {
    application().with_assets(assets::Assets).run(|cx| {
        init(cx);

        open_window(WindowOptions::default(), cx, |window, cx| {
            // cx.new(|_| ImageUpscaler {
            //     scale: UpscaleScale::Two,
            //     device: ProcessingDevice::Auto,
            // })
            cx.new(|cx| ImageUpscaler::new(window, cx))
        })
        .expect("Failed to open window");
    });
}
