//! What `audio_level` reads: how loud a source is over a short window, overall or in a frequency
//! band, as a fraction of its loudest window. A source is analysed once, in order, keeping only a
//! level per hop, and a frame looks a value up.

use std::{collections::BTreeMap, f64::consts::PI, sync::Arc};

use super::{AUDIO_SAMPLE_RATE, seconds_to_sample};
use crate::{
    composition::Composition,
    error::MediaError,
    expr::{BuiltinFn, ExprNode, ExpressionValue, UnaryOp, functions::visit},
    media::MediaStore,
    node::Node,
};

/// The highest frequency a 48 kHz source holds, and the default top of a band.
pub const NYQUIST_HZ: f64 = AUDIO_SAMPLE_RATE as f64 / 2.0;

/// Samples between levels: 10 ms.
const HOP: usize = 480;
/// Hops a level's window spans, centred on its own: 50 ms.
const WINDOW_HOPS: usize = 5;
/// Frames decoded at once while a render analyses a source.
const CHUNK_FRAMES: usize = AUDIO_SAMPLE_RATE as usize;

/// A frequency band in Hz, `low < high`. A `low` of 0 or a `high` of [`NYQUIST_HZ`] leaves that
/// side unfiltered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    pub low: f64,
    pub high: f64,
}

impl Band {
    pub const FULL: Self = Self {
        low: 0.0,
        high: NYQUIST_HZ,
    };
}

/// Levels of one source in each band analysed, one per hop.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceLevels {
    frames: u64,
    bands: Vec<(Band, Vec<f32>)>,
}

impl SourceLevels {
    /// Whether `band` was analysed.
    pub fn has(&self, band: Band) -> bool {
        self.bands.iter().any(|(analysed, _)| *analysed == band)
    }

    /// The level of `band` at `seconds` into the source, in `0..=1`, linear between hops. 0
    /// outside the source and for a band that wasn't analysed.
    pub fn at(&self, band: Band, seconds: f64) -> f64 {
        let sample = seconds * f64::from(AUDIO_SAMPLE_RATE);
        let Some((_, levels)) = self.bands.iter().find(|(analysed, _)| *analysed == band) else {
            return 0.0;
        };
        if !(sample >= 0.0 && sample < self.frames as f64) || levels.is_empty() {
            return 0.0;
        }
        // Level k is centred on the middle of hop k.
        let x = (sample / HOP as f64 - 0.5).clamp(0.0, (levels.len() - 1) as f64);
        let index = x.floor() as usize;
        let next = levels.get(index + 1).unwrap_or(&levels[index]);
        let t = x - index as f64;
        f64::from(levels[index]) * (1.0 - t) + f64::from(*next) * t
    }
}

/// Takes a source's 48 kHz stereo frames in order and keeps each band's energy per hop.
pub struct LevelAnalyser {
    bands: Vec<BandEnergy>,
    in_hop: usize,
    frames: u64,
}

struct BandEnergy {
    band: Band,
    /// Per channel, the high-pass and low-pass the band needs.
    filters: [Vec<Biquad>; 2],
    energy: f64,
    hops: Vec<f64>,
}

impl LevelAnalyser {
    pub fn new(bands: &[Band]) -> Self {
        let bands = bands
            .iter()
            .map(|&band| {
                let mut filters = Vec::new();
                if band.low > 0.0 {
                    filters.push(Biquad::high_pass(band.low));
                }
                if band.high < NYQUIST_HZ {
                    filters.push(Biquad::low_pass(band.high));
                }
                BandEnergy {
                    band,
                    filters: [filters.clone(), filters],
                    energy: 0.0,
                    hops: Vec::new(),
                }
            })
            .collect();
        Self {
            bands,
            in_hop: 0,
            frames: 0,
        }
    }

    pub fn push(&mut self, frame: [f32; 2]) {
        for band in &mut self.bands {
            let mut power = 0.0;
            for (sample, filters) in frame.iter().zip(&mut band.filters) {
                let value = filters
                    .iter_mut()
                    .fold(f64::from(*sample), |value, filter| filter.run(value));
                power += value * value;
            }
            // Channels add as power, so stereo in opposite phase doesn't cancel.
            band.energy += power / 2.0;
        }
        self.frames += 1;
        self.in_hop += 1;
        if self.in_hop == HOP {
            self.end_hop();
        }
    }

    fn end_hop(&mut self) {
        for band in &mut self.bands {
            band.hops.push(std::mem::take(&mut band.energy));
        }
        self.in_hop = 0;
    }

    pub fn finish(mut self) -> SourceLevels {
        if self.in_hop > 0 {
            self.end_hop();
        }
        let window = (WINDOW_HOPS * HOP) as f64;
        let bands = self.bands.into_iter().map(|band| {
            let hops = &band.hops;
            let mut levels: Vec<f64> = (0..hops.len())
                .map(|k| {
                    let around = k.saturating_sub(WINDOW_HOPS / 2)..(k + WINDOW_HOPS / 2 + 1);
                    let energy: f64 = hops[around.start..around.end.min(hops.len())].iter().sum();
                    (energy / window).sqrt()
                })
                .collect();
            let loudest = levels.iter().copied().fold(0.0, f64::max);
            if loudest > 0.0 {
                levels.iter_mut().for_each(|level| *level /= loudest);
            }
            (
                band.band,
                levels.into_iter().map(|level| level as f32).collect(),
            )
        });
        SourceLevels {
            frames: self.frames,
            bands: bands.collect(),
        }
    }
}

/// A second-order Butterworth section.
#[derive(Clone)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    state: [f64; 2],
}

impl Biquad {
    fn low_pass(hz: f64) -> Self {
        let (cos, alpha) = Self::angle(hz);
        Self::new(
            [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0],
            cos,
            alpha,
        )
    }

    fn high_pass(hz: f64) -> Self {
        let (cos, alpha) = Self::angle(hz);
        Self::new(
            [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
            cos,
            alpha,
        )
    }

    fn angle(hz: f64) -> (f64, f64) {
        let w = 2.0 * PI * hz / f64::from(AUDIO_SAMPLE_RATE);
        (w.cos(), w.sin() * std::f64::consts::FRAC_1_SQRT_2)
    }

    fn new(b: [f64; 3], cos: f64, alpha: f64) -> Self {
        let a0 = 1.0 + alpha;
        Self {
            b: b.map(|b| b / a0),
            a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
            state: [0.0; 2],
        }
    }

    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.state[0];
        self.state[0] = self.b[1] * x - self.a[0] * y + self.state[1];
        self.state[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// The source and band of an `audio_level` call, which the parser has checked are literals.
pub(crate) fn level_call(args: &[ExpressionValue]) -> Option<(&str, Band)> {
    let number = |index: usize, default: f64| match args.get(index) {
        Some(ExpressionValue::Number(value)) => Some(*value),
        Some(_) => None,
        None => Some(default),
    };
    match args.first()? {
        ExpressionValue::String(source) => Some((
            source,
            Band {
                low: number(2, 0.0)?,
                high: number(3, NYQUIST_HZ)?,
            },
        )),
        _ => None,
    }
}

/// Each source the `audio_level` calls of `composition` read, with the bands they read it in.
pub fn level_requests(composition: &Composition) -> BTreeMap<String, Vec<Band>> {
    fn literal(node: &ExprNode) -> Option<ExpressionValue> {
        match node {
            ExprNode::Literal(value) => Some(value.clone()),
            ExprNode::Unary(UnaryOp::Neg, value) => {
                Some(ExpressionValue::Number(-literal(value)?.as_f64()?))
            }
            _ => None,
        }
    }
    let mut requests: BTreeMap<String, Vec<Band>> = BTreeMap::new();
    let parts = composition.parts();
    let graphs = std::iter::once(&parts.scene.graph).chain(
        parts
            .compositions
            .values()
            .map(|template| &template.scene.graph),
    );
    for node in graphs.flat_map(|graph| graph.nodes.values()) {
        node.for_each_expression(&mut |expression| {
            visit(expression.ast(), &mut |part| {
                let ExprNode::Builtin(BuiltinFn::AudioLevel, args) = part else {
                    return;
                };
                // The time is all a call may compute.
                let time = ExpressionValue::Number(0.0);
                let values = (args.iter().enumerate())
                    .map(|(index, arg)| {
                        if index == 1 {
                            Some(time.clone())
                        } else {
                            literal(arg)
                        }
                    })
                    .collect::<Option<Vec<_>>>();
                if let Some((source, band)) = values.as_deref().and_then(level_call) {
                    let bands = requests.entry(source.to_string()).or_default();
                    if !bands.contains(&band) {
                        bands.push(band);
                    }
                }
            });
        });
    }
    requests
}

/// The levels of every source `composition` reads with `audio_level`, each decoded once from
/// `store` for all its bands. Once `stop` says so, it ends without the sources it hasn't finished.
pub fn analyse_levels(
    composition: &Composition,
    store: &dyn MediaStore,
    stop: impl Fn() -> bool,
) -> Result<BTreeMap<String, Arc<SourceLevels>>, MediaError> {
    let mut analysed = BTreeMap::new();
    for (source, bands) in level_requests(composition) {
        let (_, audio) = store.audio(&source)?;
        let end = (audio.duration_seconds()).map(|seconds| seconds_to_sample(seconds) as u64);
        let mut analyser = LevelAnalyser::new(&bands);
        let mut start = 0;
        while end.is_none_or(|end| start < end) {
            if stop() {
                return Ok(analysed);
            }
            let wanted = end.map_or(CHUNK_FRAMES, |end| CHUNK_FRAMES.min((end - start) as usize));
            let chunk = audio.resolve_range(start, wanted)?;
            let channels = chunk.channels();
            let (Some(left), right) = (channels.first(), channels.get(1)) else {
                break;
            };
            let right = right.unwrap_or(left);
            for (left, right) in left.iter().zip(right) {
                analyser.push([*left, *right]);
            }
            start += left.len() as u64;
            if left.len() < wanted {
                break;
            }
        }
        analysed.insert(source, Arc::new(analyser.finish()));
    }
    Ok(analysed)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{Band, LevelAnalyser, NYQUIST_HZ};

    const RATE: f64 = 48_000.0;

    #[test]
    fn levels_follow_tone_bursts_in_their_bands() {
        // Two seconds: 60 Hz in 0.4..0.6 s, and 8 kHz in 1.2..1.4 s with the right channel in
        // opposite phase, both at half scale.
        let low = Band {
            low: 20.0,
            high: 200.0,
        };
        let high = Band {
            low: 4_000.0,
            high: NYQUIST_HZ,
        };
        let mut analyser = LevelAnalyser::new(&[low, high, Band::FULL]);
        for n in 0..2 * RATE as usize {
            let t = n as f64 / RATE;
            let tone = |hz: f64, from: f64| {
                ((from..from + 0.2).contains(&t)).then(|| 0.5 * (2.0 * PI * hz * t).sin() as f32)
            };
            use std::f64::consts::PI;
            let frame = match (tone(60.0, 0.4), tone(8_000.0, 1.2)) {
                (Some(kick), _) => [kick, kick],
                (_, Some(hat)) => [hat, -hat],
                _ => [0.0; 2],
            };
            analyser.push(frame);
        }
        let levels = analyser.finish();
        let at = |band, seconds| levels.at(band, seconds);
        assert!(
            at(low, 0.5) > 0.95 && at(low, 1.3) < 0.02,
            "{}",
            at(low, 1.3)
        );
        assert!(
            at(high, 1.3) > 0.95 && at(high, 0.5) < 0.02,
            "{}",
            at(high, 0.5)
        );
        assert!(at(Band::FULL, 0.5) > 0.95 && at(Band::FULL, 1.3) > 0.95);
        // A window centred on the start of a burst holds half of it.
        let onset = at(Band::FULL, 0.4);
        assert!((0.6..0.8).contains(&onset), "{onset}");
        for seconds in [0.3, 1.0, 1.9] {
            assert!(at(Band::FULL, seconds) < 1e-3, "{seconds}");
        }
        for seconds in [-0.01, 2.0, f64::NAN] {
            assert_eq!(at(Band::FULL, seconds), 0.0);
        }
        let other = Band {
            low: 100.0,
            high: 200.0,
        };
        assert_eq!(at(other, 0.5), 0.0, "a band not analysed reads 0");
    }

    #[test]
    fn check_reports_what_audio_level_cannot_read() {
        let document = |paint: &str| {
            json!({
                "timeline": { "fps": 30, "duration_frames": 30 },
                "render_settings": { "width": 8, "height": 8 },
                "assets": { "song": "audio", "film": "video", "logo": "image" },
                "nodes": [
                    { "id": 1, "type": "background", "params": { "paint": paint } },
                    { "id": 2, "type": "media_output" }
                ],
                "connections": [{ "from_node": 1, "to_node": 2, "to_port": "source" }]
            })
        };
        let check = |paint: &str| -> Vec<String> {
            crate::json::check_value(&document(paint), None, None)
                .into_iter()
                .filter(|diagnostic| diagnostic.severity == crate::diagnostic::Severity::Error)
                .map(|diagnostic| diagnostic.message)
                .collect()
        };
        for good in [
            "=rgb(255 * audio_level('song'), 0, 0)",
            "=rgb(255 * audio_level('film', time - 2, 30, 150), 0, 0)",
            "=rgb(255 * audio_level('song', 1, 4000), 0, 0)",
        ] {
            assert_eq!(check(good), Vec::<String>::new(), "{good}");
        }
        for (paint, problem) in [
            (
                "=rgb(255 * audio_level('track'), 0, 0)",
                "`track` is not a declared asset",
            ),
            (
                "=rgb(255 * audio_level('logo'), 0, 0)",
                "`logo` is declared as an image, and this reads audio",
            ),
            (
                "=rgb(255 * audio_level(concat('so', 'ng')), 0, 0)",
                "`source` must be an asset's name written as a literal",
            ),
            (
                "=rgb(255 * audio_level('song', time, 150, 30), 0, 0)",
                "the band from 150 Hz to 30 Hz is empty",
            ),
            (
                "=rgb(255 * audio_level('song', time, 30, 30000), 0, 0)",
                "must be numbers from 0 to 24000",
            ),
            (
                "=rgb(255 * audio_level('song', time, 30, 150 + frame), 0, 0)",
                "must be numbers from 0 to 24000 written as literals",
            ),
        ] {
            let found = check(paint);
            assert!(
                found.len() == 1 && found[0].contains(problem),
                "{paint}: {found:?}"
            );
        }
        let mut timed = document("#000000");
        timed["timeline"]["duration_frames"] = json!("=30 * audio_level('song', 1)");
        let found = crate::json::check_value(&timed, None, None);
        assert!(
            found[0].message.contains("calls `audio_level`"),
            "{found:?}"
        );
    }
}
