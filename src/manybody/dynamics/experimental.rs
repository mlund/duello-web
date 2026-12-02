//! The Experimental pane's table: results in the units experiments report,
//! with 95% intervals and the ratio to infinite dilution.

use duello::dmc::{DynamicReport, Estimate};

pub(super) use crate::widgets::MISSING;

/// Unit conversions from the report's Å²/ns, 1/ns and Pa·s.
const UM2_PER_S_IN_A2_PER_NS: f64 = 10.0;
const E7_PER_S_IN_PER_NS: f64 = 100.0;
const MPA_S_IN_PA_S: f64 = 1e3;

const TRANSLATION: &str = "Translational self-diffusion: how fast one molecule's centre \
    wanders, from its mean-square displacement. Dilute value D_t⁰ from hydrodynamics";
const ROTATION_TIME: &str = "Rotational correlation time, from the decay of P₂ (C₂). Dilute \
    value 1/(6·D_r⁰)";
const ROTATION: &str = "Rotational self-diffusion, isotropic, from how one molecule's \
    orientation decorrelates. Dilute value D_r⁰ from hydrodynamics";
const MICROVISCOSITY: &str = "The viscosity Stokes–Einstein would infer from the slowdown, \
    η·D_t⁰/D_t, next to the solvent's";
const CONCENTRATION: &str = "Protein concentration of the simulated box";

/// One quantity; `dilute` is its infinite-dilution value in the same unit,
/// and `ratio` the value over it.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub label: &'static str,
    pub tip: &'static str,
    pub value: String,
    pub interval: String,
    pub dilute: String,
    pub ratio: String,
}

pub fn rows(report: &DynamicReport) -> Vec<Row> {
    let (x, r) = (&report.experimental, &report.reference);
    let solvent = r.viscosity.map(|eta| eta * MPA_S_IN_PA_S);
    let eta_ratio = x
        .microviscosity
        .zip(solvent)
        .and_then(|(e, eta)| per(e.value, eta));
    vec![
        row(
            ("D_t (µm²/s)", TRANSLATION),
            x.d_self,
            Some(r.d_t * UM2_PER_S_IN_A2_PER_NS),
            x.d_self_ratio.map(|e| e.value),
        ),
        row(
            ("τ_c (ns)", ROTATION_TIME),
            x.tau_c,
            per(1.0, 6.0 * r.d_r),
            x.tau_c_ratio.map(|e| e.value),
        ),
        row(
            ("D_r (10⁷ s⁻¹)", ROTATION),
            report.d_rot.map(|e| scaled(e, E7_PER_S_IN_PER_NS)),
            Some(r.d_r * E7_PER_S_IN_PER_NS),
            d_r_ratio(report).map(|e| e.value),
        ),
        row(
            ("η_micro (mPa·s)", MICROVISCOSITY),
            x.microviscosity,
            solvent,
            eta_ratio,
        ),
        Row {
            label: "c (mg/mL)",
            tip: CONCENTRATION,
            value: significant(x.concentration),
            interval: String::new(),
            dilute: String::new(),
            ratio: String::new(),
        },
    ]
}

/// D_r/D_r⁰; the report gives the other ratios.
pub fn d_r_ratio(report: &DynamicReport) -> Option<Estimate> {
    let d_r = report.reference.d_r;
    let unit = per(1.0, d_r)?;
    report.d_rot.map(|e| scaled(e, unit))
}

/// `x` over a reference, which a zero or unknown reference has no value for.
pub fn per(x: f64, reference: f64) -> Option<f64> {
    (reference > 0.0).then(|| x / reference)
}

pub fn scaled(e: Estimate, factor: f64) -> Estimate {
    Estimate {
        value: e.value * factor,
        ci95: e.ci95.map(|[lo, hi]| [lo * factor, hi * factor]),
    }
}

fn row(
    (label, tip): (&'static str, &'static str),
    estimate: Option<Estimate>,
    dilute: Option<f64>,
    ratio: Option<f64>,
) -> Row {
    let text = |x: Option<f64>| x.map_or(MISSING.into(), significant);
    Row {
        label,
        tip,
        value: value_text(estimate),
        interval: interval_text(estimate),
        dilute: text(dilute),
        ratio: text(ratio),
    }
}

pub fn value_text(estimate: Option<Estimate>) -> String {
    estimate.map_or(MISSING.into(), |e| significant(e.value))
}

pub fn interval_text(estimate: Option<Estimate>) -> String {
    let interval = estimate.and_then(|e| e.ci95);
    interval.map_or(MISSING.into(), |[lo, hi]| {
        format!("[{}, {}]", significant(lo), significant(hi))
    })
}

/// Three significant figures: what the bootstrap intervals support.
/// A non-finite value, which only a bug upstream could give, shows as missing.
pub fn significant(x: f64) -> String {
    if !x.is_finite() {
        return MISSING.into();
    }
    if x == 0.0 {
        return "0".into();
    }
    let decimals = (2 - x.abs().log10().floor() as i32).max(0) as usize;
    format!("{x:.decimals$}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is shown is what was saved: rows are text from the report alone.
    #[test]
    fn rows_give_value_interval_dilute_value_and_ratio_in_one_unit() {
        let report = super::super::sample_record().report;
        let rows = rows(&report);
        let row = |label: &str| rows.iter().find(|r| r.label == label).unwrap().clone();
        // D_t⁰ = 10.98 Å²/ns = 109.8 µm²/s.
        assert_eq!(
            row("D_t (µm²/s)"),
            Row {
                label: "D_t (µm²/s)",
                tip: TRANSLATION,
                value: "41.4".into(),
                interval: "[41.1, 41.7]".into(),
                dilute: "110".into(),
                ratio: "0.377".into(),
            }
        );
        // τ_c⁰ = 1/(6·0.02 /ns).
        let tau = row("τ_c (ns)");
        assert_eq!((tau.dilute.as_str(), tau.ratio.as_str()), ("8.33", "2.10"));
        // D_r⁰ = 0.02 /ns = 2 × 10⁷ s⁻¹.
        assert_eq!(
            row("D_r (10⁷ s⁻¹)"),
            Row {
                label: "D_r (10⁷ s⁻¹)",
                tip: ROTATION,
                value: "1.00".into(),
                interval: "[0.900, 1.10]".into(),
                dilute: "2.00".into(),
                ratio: "0.500".into(),
            }
        );
        // Against the solvent: 2.36 / 0.890 mPa·s.
        let eta = row("η_micro (mPa·s)");
        assert_eq!(eta.interval, MISSING);
        assert_eq!((eta.dilute.as_str(), eta.ratio.as_str()), ("0.890", "2.65"));
        assert_eq!(row("c (mg/mL)").value, "286");
    }

    #[test]
    fn missing_estimates_show_as_dashes() {
        let mut report = super::super::sample_record().report;
        report.experimental = Default::default();
        report.d_rot = None;
        for row in rows(&report).iter().filter(|r| r.label != "c (mg/mL)") {
            assert_eq!(
                (row.value.as_str(), row.interval.as_str()),
                (MISSING, MISSING)
            );
        }
    }

    /// No D_r⁰ means no dilute τ_c and no D_r ratio: shown as missing.
    #[test]
    fn zero_rotational_dilute_value_shows_dashes_not_infinities() {
        let mut report = super::super::sample_record().report;
        report.reference.d_r = 0.0;
        let rows = rows(&report);
        let row = |label: &str| rows.iter().find(|r| r.label == label).unwrap().clone();
        assert_eq!(row("τ_c (ns)").dilute, MISSING);
        assert_eq!(row("D_r (10⁷ s⁻¹)").ratio, MISSING);
    }

    /// A zero solvent viscosity has no ratio to give.
    #[test]
    fn zero_solvent_viscosity_shows_a_dash_ratio() {
        let mut report = super::super::sample_record().report;
        report.reference.viscosity = Some(0.0);
        let eta = rows(&report)
            .into_iter()
            .find(|r| r.label == "η_micro (mPa·s)")
            .unwrap();
        assert_eq!(eta.ratio, MISSING);
    }
}
