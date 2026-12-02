//! Panel building blocks shared by the tabs, so their layout stays alike.

/// How every pane writes a missing value.
pub const MISSING: &str = "–";

/// Two-column label/value grid with the panels' spacing.
pub fn grid(id: &str) -> egui::Grid {
    egui::Grid::new(id).num_columns(2).spacing([8.0, 4.0])
}

/// A grid row whose label and widget share the tooltip, so hovering either
/// explains the value.
pub fn row(
    ui: &mut egui::Ui,
    label: &str,
    tip: &str,
    widget: impl FnOnce(&mut egui::Ui) -> egui::Response,
) {
    ui.label(label).on_hover_text(tip);
    widget(ui).on_hover_text(tip);
    ui.end_row();
}

/// Combo over `options`, shown by `label`, each with `tip` if given.
pub fn pick<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    id: &str,
    value: &mut T,
    options: &[T],
    label: impl Fn(&T) -> &str,
    tip: Option<fn(T) -> &'static str>,
) -> egui::Response {
    egui::ComboBox::from_id_salt(id)
        .selected_text(label(value))
        .show_ui(ui, |ui| {
            for option in options {
                let item = ui.selectable_value(value, *option, label(option));
                if let Some(tip) = tip {
                    item.on_hover_text(tip(*option));
                }
            }
        })
        .response
}

/// Tooltip for a value shown read-only outside Onebody, which owns it.
pub fn set_in_onebody(tip: &str) -> String {
    format!("{tip}\n\nSet in Onebody.")
}

/// Lower right, clear of the low-q rise and g(r)'s contact peak; shared so the
/// tabs' plots read alike.
pub fn curve_legend() -> egui_plot::Legend {
    egui_plot::Legend::default().position(egui_plot::Corner::RightBottom)
}

/// Refits `plot` to its data when `reset` is set, then clears it. Only then:
/// auto-bounds follows growing curves in between, so the user can still pan.
pub fn refit<'a>(plot: egui_plot::Plot<'a>, reset: &mut bool) -> egui_plot::Plot<'a> {
    if std::mem::take(reset) {
        plot.reset()
    } else {
        plot
    }
}

/// egui_plot has no log axes, so log scales plot log₁₀ of the data;
/// non-positive values have no logarithm and are dropped.
pub fn log_scaled(v: f64, log: bool) -> Option<f64> {
    match log {
        false => Some(v),
        true => (v > 0.0).then(|| v.log10()),
    }
}

/// The tabs' main curve colour, so their plots read alike.
pub fn curve_color(dark_mode: bool) -> egui::Color32 {
    if dark_mode {
        egui::Color32::from_rgb(100, 150, 255)
    } else {
        egui::Color32::from_rgb(30, 60, 180)
    }
}

/// Centred hint where a window's content would be.
pub fn placeholder(ui: &mut egui::Ui, text: &str) {
    ui.centered_and_justified(|ui| ui.weak(text));
}

/// Gap and rule between panel sections.
pub fn section(ui: &mut egui::Ui) {
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(2.0);
}

/// Draws `add` once without a window or renderer, to check a pane lays out.
#[cfg(test)]
pub fn headless(add: impl FnMut(&mut egui::Ui)) {
    frame(add);
}

/// Every text `add` paints in one headless frame, to check what it shows.
#[cfg(test)]
pub fn painted_texts(add: impl FnMut(&mut egui::Ui)) -> Vec<String> {
    fn collect(shape: &egui::Shape, out: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
            egui::Shape::Vec(v) => v.iter().for_each(|s| collect(s, out)),
            _ => {}
        }
    }
    let mut texts = Vec::new();
    for clipped in &frame(add).shapes {
        collect(&clipped.shape, &mut texts);
    }
    texts
}

#[cfg(test)]
fn frame(mut add: impl FnMut(&mut egui::Ui)) -> egui::FullOutput {
    let ctx = egui::Context::default();
    let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
        egui::CentralPanel::default().show(ui, |ui| add(ui));
    });
    // No renderer here to take the font atlas.
    output.textures_delta.clear();
    output
}

/// A value shown at its default until edited; ↺ returns to tracking the
/// default. A grid row: label, then field and button.
pub struct Overridable<'a> {
    pub label: &'a str,
    pub unit: &'a str,
    /// Shown = stored × scale.
    pub scale: f64,
    /// In shown units.
    pub range: [f64; 2],
    pub decimals: usize,
    pub hover: &'a str,
}

impl Overridable<'_> {
    pub fn ui(&self, ui: &mut egui::Ui, choice: &mut Option<f64>, default: Option<f64>) {
        ui.label(self.label).on_hover_text(self.hover);
        ui.horizontal(|ui| {
            let mut shown = choice.or(default).map_or(0.0, |v| v * self.scale);
            let [lo, hi] = self.range;
            let speed = shown.abs().max(lo) * 0.01;
            let edited = ui
                .add(
                    egui::DragValue::new(&mut shown)
                        .range(lo..=hi)
                        // Else a default outside the range is clamped, which
                        // counts as an edit and stores an override.
                        .clamp_existing_to_range(false)
                        .speed(speed)
                        .max_decimals(self.decimals)
                        .suffix(format!(" {}", self.unit)),
                )
                .on_hover_text(self.hover)
                .changed();
            if edited {
                *choice = Some(shown / self.scale);
            }
            let back = default.map_or("Back to the default".into(), |d| {
                let d = d * self.scale;
                format!("Back to the default, {d:.*} {}", self.decimals, self.unit)
            });
            let reset = ui
                .add_enabled(choice.is_some(), egui::Button::new("↺").small())
                .on_hover_text(back)
                .on_disabled_hover_text("Showing the default");
            if reset.clicked() {
                *choice = None;
            }
        });
        ui.end_row();
    }
}
