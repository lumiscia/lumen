//! Plays an [`AudioPlan`] from its sources: [`AudioMixer`] reads them through a [`MediaStore`] as
//! a render goes, and [`PlanMixer`] holds them decoded, whole or as the excerpts its plan plays,
//! as the browser preview does. Both play each segment with [`play_segment`], so they mix alike.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    convert::Infallible,
    f64::consts::FRAC_PI_2,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    sync::Arc,
};

use super::{
    AUDIO_CHANNELS, AudioBuffer, AudioPlan, AudioResolver, AudioSegment, AudioVoice, Envelope,
    FadeCurve, plan, plan::SpanIndex,
};
use crate::{
    composition::Composition,
    error::MediaError,
    media::{AssetKind, MediaIdentity, MediaStore},
};

/// Samples each clip ramps over at its start and end, and where a window cuts it, so it never
/// starts or stops on a click.
const CLIP_EDGE_FADE_SAMPLES: f64 = 384.0;
/// Sources are read in aligned blocks of this many samples, so consecutive reads continue each
/// other and a source position read twice comes from the same decode.
const BLOCK_FRAMES: u64 = 4_096;
/// Blocks kept between reads, a few seconds of audio.
const MAX_BLOCKS: usize = 64;
/// Spooled blocks kept in memory across all spools, about 20 seconds of audio. The rest go to a
/// temporary file.
const SPOOL_MEMORY_BLOCKS: usize = 256;
/// Excerpts of one source closer than this, a second, are decoded as one.
const WINDOW_JOIN_FRAMES: u64 = super::AUDIO_SAMPLE_RATE as u64;
/// Half-width of the windows [`peak_gains`] takes the minimum and the average over, 5 ms. The
/// minimum then spans the half-period of 50 Hz, so a sine down to there that goes over full scale
/// is turned down by a steady gain without distorting it, and a click dips the mix for 20 ms.
const PEAK_HALF_WIDTH: usize = 240;
/// Samples of the mix on each side of a sample that its gain depends on.
const PEAK_REACH: usize = 2 * PEAK_HALF_WIDTH;
/// A gain of 1 in the fixed point [`peak_gains`] averages in, so that it sums exactly.
const GAIN_ONE: u64 = 1 << 24;

/// A cached block: its source, the id of the spool it was read from if any, and its index.
type BlockKey = (String, Option<u64>, u64);

pub struct AudioMixer<'a, P: MediaStore> {
    composition: &'a Composition,
    provider: &'a P,
    /// Each source's resolver and the identity it was resolved with.
    resolvers: HashMap<String, (MediaIdentity, Box<dyn AudioResolver>)>,
    blocks: HashMap<BlockKey, Arc<AudioBuffer>>,
    /// The cached blocks, oldest first.
    order: VecDeque<BlockKey>,
    spools: Spools,
    /// The mix before its peaks are turned down, of the last samples mixed from the root sample
    /// given, which a call that carries on from there reuses.
    carry: Option<(u64, Vec<Vec<f32>>)>,
}

impl<'a, P: MediaStore> AudioMixer<'a, P> {
    pub fn new(composition: &'a Composition, provider: &'a P) -> Self {
        Self {
            composition,
            provider,
            resolvers: HashMap::new(),
            blocks: HashMap::new(),
            order: VecDeque::new(),
            spools: Spools::default(),
            carry: None,
        }
    }

    /// The mix of root samples `[start_sample, start_sample + frames)`, turned down around peaks
    /// over full scale by [`peak_gains`]. It mixes [`PEAK_REACH`] samples more on each side, and
    /// reuses those the call before mixed when this one carries on from it.
    pub fn mix_range(&mut self, start_sample: u64, frames: usize) -> crate::Result<AudioBuffer> {
        let first = start_sample.saturating_sub(PEAK_REACH as u64);
        let end = start_sample
            .saturating_add(frames as u64)
            .saturating_add(PEAK_REACH as u64);
        let carried = (self.carry.as_ref())
            .filter(|(at, mix)| *at <= first && first < at + mix[0].len() as u64)
            .map(|(at, mix)| at + mix[0].len() as u64)
            .map_or(first, |carried| carried.min(end));
        let tail = self.mix_unlimited(carried, end)?;
        // Mixing the tail drops the carry if a source it read changed.
        let head = match self.carry.take() {
            Some((at, mut mix)) if carried > first => {
                for channel in &mut mix {
                    channel.truncate((carried - at) as usize);
                    channel.drain(..(first - at) as usize);
                }
                mix
            }
            _ => self.mix_unlimited(first, carried)?,
        };
        let lead = PEAK_REACH - (start_sample - first) as usize;
        let mix: Vec<Vec<f32>> = head
            .into_iter()
            .zip(tail)
            .map(|(head, tail)| [vec![0.0; lead], head, tail].concat())
            .collect();
        let keep = mix[0].len().saturating_sub(2 * PEAK_REACH).max(lead);
        self.carry = Some((
            first + (keep - lead) as u64,
            mix.iter().map(|channel| channel[keep..].to_vec()).collect(),
        ));
        let peaks: Vec<f32> = (mix[0].iter().zip(&mix[1]))
            .map(|(left, right)| left.abs().max(right.abs()))
            .collect();
        let gains = peak_gains(&peaks);
        let output = mix
            .into_iter()
            .map(|channel| {
                let mut channel = channel[PEAK_REACH..PEAK_REACH + frames].to_vec();
                if let Some(gains) = &gains {
                    for (sample, gain) in channel.iter_mut().zip(gains) {
                        *sample = (f64::from(*sample) * gain) as f32;
                    }
                }
                clamp_mix(&mut channel);
                channel
            })
            .collect();
        Ok(AudioBuffer::from_channels(output))
    }

    /// The mix of root samples `[start, end)` on each channel, silent from the end of the timeline,
    /// with its peaks as they are.
    fn mix_unlimited(&mut self, start_sample: u64, end: u64) -> crate::Result<Vec<Vec<f32>>> {
        if end <= start_sample {
            return Ok(vec![Vec::new(); AUDIO_CHANNELS]);
        }
        let frames = (end - start_sample) as usize;
        let media: &dyn MediaStore = self.provider;
        let plan = plan(self.composition, Some(media), start_sample, frames as u64)?;
        let mut resolved = HashSet::new();
        for segment in &plan.segments {
            let voice = &plan.voices[segment.voice];
            if resolved.insert(voice.source.as_str()) {
                self.resolve(&voice.source).map_err(|error| {
                    error.media_used_as(&[AssetKind::Audio], || voice.at.clone())
                })?;
            }
        }
        let playing: HashSet<_> = plan
            .segments
            .iter()
            .map(|segment| &plan.voices[segment.voice])
            .filter_map(|voice| Some((voice.source.as_str(), SpoolRange::of(voice)?.first)))
            .collect();
        self.spools
            .retain(|source, first| playing.contains(&(source, first)));
        let mut output = vec![vec![0.0_f32; frames]; AUDIO_CHANNELS];
        let end = end.min(plan.end);
        for segment in &plan.segments {
            let first = start_sample.saturating_sub(segment.start);
            let last = end
                .min(segment.start.saturating_add(segment.frames))
                .saturating_sub(segment.start);
            let voice = &plan.voices[segment.voice];
            let spool = SpoolRange::of(voice);
            let envelope = segment.envelope.map(|index| &plan.envelopes[index]);
            let mut cursor = None;
            play_segment(
                voice,
                segment,
                envelope,
                first..last,
                |at| {
                    self.frame(&voice.source, spool, &mut cursor, at)
                        .map_err(|error| {
                            error.media_used_as(&[AssetKind::Audio], || voice.at.clone())
                        })
                },
                |i, value| {
                    let index = (segment.start + i - start_sample) as usize;
                    for (channel, value) in value.into_iter().enumerate() {
                        output[channel][index] += value as f32;
                    }
                },
            )?;
        }
        Ok(output)
    }

    /// Source sample `at` of `source` on each channel, silent before its start and past its end,
    /// read from `spool` where it covers `at`. `cursor` keeps the block last read, so reading on
    /// through it looks nothing up.
    fn frame(
        &mut self,
        source: &str,
        spool: Option<SpoolRange>,
        cursor: &mut Option<(u64, Arc<AudioBuffer>)>,
        at: i64,
    ) -> crate::Result<[f64; AUDIO_CHANNELS]> {
        let Ok(at) = u64::try_from(at) else {
            return Ok([0.0; AUDIO_CHANNELS]);
        };
        let block = at / BLOCK_FRAMES;
        if cursor.as_ref().is_none_or(|(read, _)| *read != block) {
            let buffer = match spool {
                Some(range) if block >= range.first => self.spooled_block(source, range, block)?,
                _ => self.block(source, block)?,
            };
            *cursor = Some((block, buffer));
        }
        let (_, buffer) = cursor.as_ref().expect("the block was read above");
        let offset = (at - block * BLOCK_FRAMES) as usize;
        if buffer.channel_count() == 0 || offset >= buffer.frames() {
            return Ok([0.0; AUDIO_CHANNELS]);
        }
        let channels = buffer.channels();
        Ok(std::array::from_fn(|channel| {
            f64::from(channels[channel.min(channels.len() - 1)][offset])
        }))
    }

    /// Resolves `source` again, and forgets what was read of it if its identity changed.
    fn resolve(&mut self, source: &str) -> crate::Result<()> {
        let (identity, resolver) = self.provider.audio(source)?;
        if self
            .resolvers
            .get(source)
            .is_some_and(|(kept, _)| *kept == identity)
        {
            return Ok(());
        }
        self.blocks.retain(|(read, _, _), _| read != source);
        self.order.retain(|(read, _, _)| read != source);
        self.spools.retain(|read, _| read != source);
        if self.resolvers.contains_key(source) {
            self.carry = None;
        }
        self.resolvers
            .insert(source.to_string(), (identity, resolver));
        Ok(())
    }

    fn block(&mut self, source: &str, block: u64) -> crate::Result<Arc<AudioBuffer>> {
        let key = (source.to_string(), None, block);
        if let Some(buffer) = self.blocks.get(&key) {
            return Ok(Arc::clone(buffer));
        }
        let (_, resolver) = self
            .resolvers
            .get(source)
            .expect("mix_range resolves each source it reads");
        let buffer = resolver.resolve_range(block * BLOCK_FRAMES, BLOCK_FRAMES as usize)?;
        self.keep(key, &buffer);
        Ok(buffer)
    }

    /// Block `block` of `source` as `range`'s spool decoded it.
    fn spooled_block(
        &mut self,
        source: &str,
        range: SpoolRange,
        block: u64,
    ) -> crate::Result<Arc<AudioBuffer>> {
        let (_, resolver) = self
            .resolvers
            .get(source)
            .expect("mix_range resolves each source it reads");
        let (id, spooled) = self.spools.block(source, resolver.as_ref(), range, block)?;
        let (offset, frames) = match spooled {
            Spooled::Memory(buffer) => return Ok(buffer),
            Spooled::File { offset, frames } => (offset, frames),
        };
        let key = (source.to_string(), Some(id), block);
        if let Some(buffer) = self.blocks.get(&key) {
            return Ok(Arc::clone(buffer));
        }
        let buffer = self
            .spools
            .read(offset, frames)
            .map_err(|error| spool_failure(source, &error))?;
        self.keep(key, &buffer);
        Ok(buffer)
    }

    fn keep(&mut self, key: BlockKey, buffer: &Arc<AudioBuffer>) {
        if self.order.len() >= MAX_BLOCKS
            && let Some(oldest) = self.order.pop_front()
        {
            self.blocks.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.blocks.insert(key, Arc::clone(buffer));
    }
}

/// The blocks of a source a reversed voice reads, from `first` on, decoded through at least
/// `through` the first time any is read.
#[derive(Clone, Copy)]
struct SpoolRange {
    first: u64,
    through: u64,
}

impl SpoolRange {
    /// The range `voice` reads backwards, if it plays reversed. A loop is spooled whole at once,
    /// as it reads its end again after its start.
    fn of(voice: &AudioVoice) -> Option<Self> {
        if !voice.reverse {
            return None;
        }
        // Interpolation reads up to a sample before the range.
        let first = (voice.source_start - 1.0).floor().max(0.0) as u64 / BLOCK_FRAMES;
        let through = match voice.range_length {
            Some(length) if voice.loops => {
                ((voice.source_start + length).ceil() as u64).saturating_sub(1) / BLOCK_FRAMES
            }
            _ => first,
        };
        Some(Self { first, through })
    }
}

/// Source ranges that reversed voices play, each decoded forwards in one pass from its first
/// block. Read a block at a time backwards, nearly every block would seek, and in containers with
/// coarse timestamps a seek lands only near its target, so blocks wouldn't join up and a render
/// that starts elsewhere wouldn't match.
#[derive(Default)]
struct Spools {
    /// Each by its source and first block.
    ranges: HashMap<(String, u64), Spool>,
    next_id: u64,
    memory_blocks: usize,
    /// Where blocks past [`SPOOL_MEMORY_BLOCKS`] go, and its length.
    file: Option<(File, u64)>,
}

struct Spool {
    /// Tells this spool's blocks apart in the mixer's cache from those of one it replaces.
    id: u64,
    blocks: Vec<Spooled>,
    /// Whether the source ended within the last block.
    ended: bool,
}

#[derive(Clone)]
enum Spooled {
    Memory(Arc<AudioBuffer>),
    /// Interleaved stereo f32 at `offset` in the spool file.
    File {
        offset: u64,
        frames: usize,
    },
}

impl Spools {
    /// Keeps the spools `keep` is true for, by source and first block.
    fn retain(&mut self, keep: impl Fn(&str, u64) -> bool) {
        self.ranges
            .retain(|(source, first), _| keep(source.as_str(), *first));
        let blocks = || self.ranges.values().flat_map(|spool| &spool.blocks);
        self.memory_blocks = blocks()
            .filter(|block| matches!(block, Spooled::Memory(_)))
            .count();
        if !blocks().any(|block| matches!(block, Spooled::File { .. })) {
            self.file = None;
        }
    }

    /// The id of `range`'s spool of `source`, and its block `block`, decoding forwards through it
    /// first if need be.
    fn block(
        &mut self,
        source: &str,
        resolver: &dyn AudioResolver,
        range: SpoolRange,
        block: u64,
    ) -> crate::Result<(u64, Spooled)> {
        let spool = self
            .ranges
            .entry((source.to_string(), range.first))
            .or_insert_with(|| {
                self.next_id += 1;
                Spool {
                    id: self.next_id,
                    blocks: Vec::new(),
                    ended: false,
                }
            });
        let through = block.max(range.through) - range.first;
        while !spool.ended && spool.blocks.len() as u64 <= through {
            let start = (range.first + spool.blocks.len() as u64) * BLOCK_FRAMES;
            let buffer = resolver.resolve_range(start, BLOCK_FRAMES as usize)?;
            spool.ended = buffer.frames() < BLOCK_FRAMES as usize;
            let spooled = if self.memory_blocks < SPOOL_MEMORY_BLOCKS {
                self.memory_blocks += 1;
                Spooled::Memory(buffer)
            } else {
                append(&mut self.file, &buffer).map_err(|error| spool_failure(source, &error))?
            };
            spool.blocks.push(spooled);
        }
        let spooled = spool
            .blocks
            .get((block - range.first) as usize)
            .cloned()
            .unwrap_or_else(|| Spooled::Memory(Arc::new(AudioBuffer::from_channels(Vec::new()))));
        Ok((spool.id, spooled))
    }

    fn read(&mut self, offset: u64, frames: usize) -> io::Result<Arc<AudioBuffer>> {
        let (file, _) = self
            .file
            .as_mut()
            .expect("a spool's file outlives its blocks");
        let mut bytes = vec![0; frames * AUDIO_CHANNELS * 4];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut bytes)?;
        let mut channels: Vec<Vec<f32>> = (0..AUDIO_CHANNELS)
            .map(|_| Vec::with_capacity(frames))
            .collect();
        for (index, sample) in bytes.as_chunks::<4>().0.iter().enumerate() {
            channels[index % AUDIO_CHANNELS].push(f32::from_le_bytes(*sample));
        }
        Ok(Arc::new(AudioBuffer::from_channels(channels)))
    }
}

/// Writes `buffer` to the end of the spool file, made on first use.
fn append(file: &mut Option<(File, u64)>, buffer: &AudioBuffer) -> io::Result<Spooled> {
    let (file, end) = match file {
        Some(file) => file,
        None => file.insert((spool_file()?, 0)),
    };
    // A mono block plays on both channels, as `AudioMixer::frame` reads it.
    let channels = buffer.channels();
    let (Some(left), Some(right)) = (channels.first(), channels.last()) else {
        return Ok(Spooled::File {
            offset: *end,
            frames: 0,
        });
    };
    let mut bytes = Vec::with_capacity(left.len() * AUDIO_CHANNELS * 4);
    for (left, right) in left.iter().zip(right) {
        bytes.extend_from_slice(&left.to_le_bytes());
        bytes.extend_from_slice(&right.to_le_bytes());
    }
    let frames = bytes.len() / (AUDIO_CHANNELS * 4);
    file.seek(SeekFrom::Start(*end))?;
    file.write_all(&bytes)?;
    let offset = *end;
    *end += bytes.len() as u64;
    Ok(Spooled::File { offset, frames })
}

#[cfg(any(feature = "render", test))]
fn spool_file() -> io::Result<File> {
    tempfile::tempfile()
}

#[cfg(not(any(feature = "render", test)))]
fn spool_file() -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "no temporary files without the render feature",
    ))
}

fn spool_failure(source: &str, error: &io::Error) -> MediaError {
    MediaError::decode(source, format!("spooling reversed audio failed: {error}"))
}

/// Plays samples `range` of `segment`, inside the placements of `envelope`, reading source
/// samples through `frame`, and hands each sample that sounds to `add` with its stereo value,
/// panned and at its gain.
fn play_segment<E>(
    voice: &AudioVoice,
    segment: &AudioSegment,
    envelope: Option<&Envelope>,
    range: std::ops::Range<u64>,
    mut frame: impl FnMut(i64) -> Result<[f64; AUDIO_CHANNELS], E>,
    mut add: impl FnMut(u64, [f64; AUDIO_CHANNELS]),
) -> Result<(), E> {
    let pan = Pan::new(voice.pan);
    for i in range {
        let Some((position, mut gain)) = voice_sample(voice, segment, i) else {
            continue;
        };
        if let Some(Envelope(fades)) = envelope {
            let at = (segment.start + i) as f64;
            for placed in fades {
                gain *= fade(at - placed.start, placed.fade_in, placed.fade_in_curve)
                    * fade(
                        placed.start + placed.duration - at,
                        placed.fade_out,
                        placed.fade_out_curve,
                    );
            }
        }
        let (whole, next, fraction) = source_taps(voice, position);
        let at = frame(whole)?;
        let value = if fraction == 0.0 {
            at
        } else {
            let after = frame(next)?;
            [0, 1].map(|channel| at[channel] * (1.0 - fraction) + after[channel] * fraction)
        };
        add(i, pan.apply(value).map(|value| value * gain));
    }
    Ok(())
}

/// The gains that keep the louder channel of a mix within full scale, for all but the first and
/// last [`PEAK_REACH`] of `peaks`, the louder channel's magnitude at each sample, or `None` if no
/// peak passes full scale. At each sample it takes the gain that would bring the peak there to
/// full scale, takes the least of those within [`PEAK_HALF_WIDTH`], and averages that over a
/// triangle as wide, so no sample passes full scale and the gain is exactly 1 away from peaks. It
/// depends on nothing but the window, so a sample gets the same gain whatever range it is in.
fn peak_gains(peaks: &[f32]) -> Option<Vec<f64>> {
    if peaks.len() <= 2 * PEAK_REACH || !peaks.iter().any(|peak| *peak > 1.0) {
        return None;
    }
    // Rounded down, and summed in integers, so sums are exact and never above the gain needed.
    let fixed: Vec<u64> = (peaks.iter())
        .map(|&peak| {
            if peak > 1.0 {
                (GAIN_ONE as f64 / f64::from(peak)).floor() as u64
            } else {
                GAIN_ONE
            }
        })
        .collect();
    // The least of each window, from the least so far within blocks of its width, both ways.
    let width = 2 * PEAK_HALF_WIDTH + 1;
    let mut forward = fixed.clone();
    for i in 1..forward.len() {
        if i % width != 0 {
            forward[i] = forward[i].min(forward[i - 1]);
        }
    }
    let mut backward = fixed;
    for i in (0..backward.len() - 1).rev() {
        if (i + 1) % width != 0 {
            backward[i] = backward[i].min(backward[i + 1]);
        }
    }
    let least: Vec<u64> = (0..=backward.len() - width)
        .map(|i| backward[i].min(forward[i + width - 1]))
        .collect();
    // Two running sums over `PEAK_HALF_WIDTH + 1` samples make a triangle of that half-width.
    let length = PEAK_HALF_WIDTH + 1;
    let average = |values: &[u64]| -> Vec<u64> {
        let mut sum: u64 = values[..length].iter().sum();
        let mut sums = vec![sum];
        for i in length..values.len() {
            sum = sum + values[i] - values[i - length];
            sums.push(sum);
        }
        sums
    };
    let scale = (length * length) as f64 * GAIN_ONE as f64;
    Some(
        (average(&average(&least)).into_iter())
            .map(|sum| sum as f64 / scale)
            .collect(),
    )
}

/// Silences NaN and clamps the rest of a mix to `[-1, 1]`.
fn clamp_mix(samples: &mut [f32]) {
    for sample in samples {
        *sample = if sample.is_nan() {
            0.0
        } else {
            sample.clamp(-1.0, 1.0)
        };
    }
}

/// Stereo samples for an in-memory preview, including sources held outside the WASM heap.
pub trait PlanSource {
    /// The stereo frame, or silence beyond the source.
    fn frame(&self, at: usize) -> [f32; 2];
    /// How many frames it holds.
    fn frames(&self) -> usize;
}

impl PlanSource for Vec<f32> {
    fn frame(&self, at: usize) -> [f32; 2] {
        if at >= self.len() / AUDIO_CHANNELS {
            return [0.0; AUDIO_CHANNELS];
        }
        [self[at * AUDIO_CHANNELS], self[at * AUDIO_CHANNELS + 1]]
    }

    fn frames(&self) -> usize {
        self.len() / AUDIO_CHANNELS
    }
}

/// Source samples `[start, end)`, held from `samples`, which may end sooner.
struct Window<S> {
    start: u64,
    end: u64,
    samples: S,
}

/// What a [`PlanMixer`] holds of a source.
enum Held<S> {
    Whole(S),
    /// Of a source `frames` long, the windows decoded so far, apart and in order. Elsewhere it
    /// is silent.
    Windows {
        frames: u64,
        windows: Vec<Window<S>>,
    },
}

impl<S: PlanSource> Held<S> {
    fn frame(&self, at: u64) -> [f32; 2] {
        match self {
            Self::Whole(samples) => usize::try_from(at).map_or([0.0; 2], |at| samples.frame(at)),
            Self::Windows { windows, .. } => {
                let after = windows.partition_point(|window| window.start <= at);
                match after.checked_sub(1).map(|index| &windows[index]) {
                    Some(window) if at < window.end => {
                        window.samples.frame((at - window.start) as usize)
                    }
                    _ => [0.0; AUDIO_CHANNELS],
                }
            }
        }
    }
}

/// Plays a whole [`AudioPlan`] from sources held decoded in memory, as interleaved stereo at
/// [`super::AUDIO_SAMPLE_RATE`]. The browser preview mixes with it, so it mixes as
/// [`AudioMixer`] does, and a range mixes alike in one call or split across several. A source is
/// held whole, or as just the windows of it the plan reads, which [`Self::missing_windows`] names.
pub struct PlanMixer<S = Vec<f32>> {
    plan: AudioPlan,
    /// The samples each segment of the plan plays, first to last.
    spans: SpanIndex,
    /// The source samples the plan reads, as `[start, end)` windows by source, apart and in
    /// order. They may run past the end of a source.
    wanted: HashMap<String, Vec<[u64; 2]>>,
    sources: HashMap<String, Held<S>>,
}

impl<S> Default for PlanMixer<S> {
    fn default() -> Self {
        Self {
            plan: AudioPlan::default(),
            spans: SpanIndex::new([]),
            wanted: HashMap::new(),
            sources: HashMap::new(),
        }
    }
}

impl<S: PlanSource> PlanMixer<S> {
    /// Plays `plan` from now on, and returns whether it differs from the one before. Held windows
    /// it reads none of are dropped, and the rest play until the windows it wants replace them.
    pub fn set_plan(&mut self, plan: AudioPlan) -> bool {
        // Locations belong to diagnostics. An edit to a label must not restart playback.
        for (old, new) in self.plan.voices.iter_mut().zip(&plan.voices) {
            old.at.clone_from(&new.at);
        }
        if plan == self.plan {
            return false;
        }
        self.spans = SpanIndex::new(plan.segments.iter().map(|segment| {
            let start = segment.start as f64;
            (start, start + segment.frames as f64 - 1.0)
        }));
        self.wanted = plan.source_windows();
        self.plan = plan;
        for (id, held) in &mut self.sources {
            if let Held::Windows { frames, windows } = held {
                let wanted: Vec<_> = Self::wanted_windows(&self.wanted, id, *frames).collect();
                windows.retain(|window| {
                    let after = wanted.partition_point(|pair| pair[1] <= window.start);
                    wanted.get(after).is_some_and(|pair| pair[0] < window.end)
                });
            }
        }
        true
    }

    pub fn plan(&self) -> &AudioPlan {
        &self.plan
    }

    /// Holds `samples`, interleaved stereo, as the whole of source `id`, replacing what it held.
    /// A last odd sample is ignored.
    pub fn set_source(&mut self, id: String, samples: S) {
        self.sources.insert(id, Held::Whole(samples));
    }

    /// Holds nothing yet of source `id`, which is `frames` long, replacing what it held. The
    /// windows [`Self::missing_windows`] names arrive with [`Self::add_window`].
    pub fn open_source(&mut self, id: String, frames: u64) {
        let windows = Vec::new();
        self.sources.insert(id, Held::Windows { frames, windows });
    }

    /// Holds `samples` as source samples `[start, end)` of `id`, in place of the windows it
    /// overlaps, if the plan reads that very window. Returns whether it was held.
    pub fn add_window(&mut self, id: &str, start: u64, end: u64, samples: S) -> bool {
        let Some(Held::Windows { frames, windows }) = self.sources.get_mut(id) else {
            return false;
        };
        if !Self::wanted_windows(&self.wanted, id, *frames).any(|window| window == [start, end]) {
            return false;
        }
        windows.retain(|window| window.end <= start || end <= window.start);
        let at = windows.partition_point(|window| window.start < start);
        let window = Window {
            start,
            end,
            samples,
        };
        windows.insert(at, window);
        true
    }

    /// The windows of open source `id` that the plan reads and that aren't held, as `[start,
    /// end)` source samples in order.
    pub fn missing_windows(&self, id: &str) -> Vec<[u64; 2]> {
        let Some(Held::Windows { frames, windows }) = self.sources.get(id) else {
            return Vec::new();
        };
        let held = |[start, end]: [u64; 2]| {
            (windows.iter()).any(|window| window.start == start && window.end == end)
        };
        (Self::wanted_windows(&self.wanted, id, *frames))
            .filter(|&window| !held(window))
            .collect()
    }

    /// Asks for all of source `id`, as one window, in place of the parts the plan plays.
    pub fn want_whole(&mut self, id: &str) {
        self.wanted.insert(id.to_string(), vec![[0, u64::MAX]]);
    }

    /// The length of source `id` and its frames, when all of it is held.
    pub fn whole_source(&self, id: &str) -> Option<(u64, impl Fn(u64) -> [f32; 2] + '_)> {
        let held = self.sources.get(id)?;
        let frames = match held {
            Held::Whole(samples) => samples.frames() as u64,
            Held::Windows { frames, windows } => match windows.as_slice() {
                [window] if window.start == 0 && window.end >= *frames => *frames,
                _ => return None,
            },
        };
        Some((frames, |at| held.frame(at)))
    }

    /// The length of source `id` in frames, whatever of it is held.
    pub fn source_frames(&self, id: &str) -> Option<u64> {
        self.sources.get(id).map(|held| match held {
            Held::Whole(samples) => samples.frames() as u64,
            Held::Windows { frames, .. } => *frames,
        })
    }

    /// The frames held of source `id`.
    #[cfg(test)]
    pub(super) fn held_frames(&self, id: &str) -> usize {
        match self.sources.get(id) {
            Some(Held::Whole(samples)) => samples.frames(),
            Some(Held::Windows { windows, .. }) => {
                windows.iter().map(|window| window.samples.frames()).sum()
            }
            None => 0,
        }
    }

    /// Drops source `id`, whose voices then play silent.
    pub fn remove_source(&mut self, id: &str) {
        self.sources.remove(id);
    }

    /// Adds root samples `[start, start + frames)` of the plan to `output`, interleaved stereo,
    /// from its frame `at`, with peaks as they are, silent from the end of the timeline. Panics if
    /// `output` is shorter than that.
    pub fn add(&self, output: &mut [f32], at: usize, start: u64, frames: usize) {
        let output = &mut output[at * AUDIO_CHANNELS..(at + frames) * AUDIO_CHANNELS];
        let end = start.saturating_add(frames as u64).min(self.plan.end);
        if end <= start {
            return;
        }
        let mut looked_at = 0;
        for index in self
            .spans
            .overlapping(start as f64, (end - 1) as f64, &mut looked_at)
        {
            let segment = &self.plan.segments[index];
            let voice = &self.plan.voices[segment.voice];
            let Some(source) = self.sources.get(&voice.source) else {
                continue;
            };
            let envelope = segment.envelope.map(|index| &self.plan.envelopes[index]);
            let first = start.saturating_sub(segment.start);
            let last = end.min(segment.start + segment.frames) - segment.start;
            let read = |at: i64| {
                Ok::<_, Infallible>(
                    u64::try_from(at)
                        .map(|at| source.frame(at).map(f64::from))
                        .unwrap_or_default(),
                )
            };
            let Ok(()) = play_segment(voice, segment, envelope, first..last, read, |i, value| {
                let index = (segment.start + i - start) as usize * AUDIO_CHANNELS;
                output[index] += value[0] as f32;
                output[index + 1] += value[1] as f32;
            });
        }
    }

    /// Mixes root samples `[start, start + frames)` as [`AudioMixer::mix_range`] does, interleaved.
    pub fn mix(&self, start: u64, frames: usize) -> Vec<f32> {
        self.mix_pieces(&[[0, start, frames as u64]], frames)
    }

    /// Mixes `pieces` into `frames` frames of interleaved stereo: each piece is `[at, start,
    /// frames]`, root samples `[start, start + frames)` at output frame `at`, turned down around
    /// peaks as [`AudioMixer::mix_range`] turns them down. Pieces may overlap, and the sum is
    /// clamped once all are in. Panics on a piece past the end of the output.
    pub fn mix_pieces(&self, pieces: &[[u64; 3]], frames: usize) -> Vec<f32> {
        let mut output = vec![0.0; frames * AUDIO_CHANNELS];
        for &[at, start, count] in pieces {
            let (at, count) = (at as usize, count as usize);
            let first = start.saturating_sub(PEAK_REACH as u64);
            let lead = PEAK_REACH - (start - first) as usize;
            let mut mix = vec![0.0; (count + 2 * PEAK_REACH) * AUDIO_CHANNELS];
            self.add(&mut mix, lead, first, count + 2 * PEAK_REACH - lead);
            let peaks: Vec<f32> = (mix.as_chunks::<2>().0.iter())
                .map(|[left, right]| left.abs().max(right.abs()))
                .collect();
            let gains = peak_gains(&peaks);
            let mix = &mix[PEAK_REACH * AUDIO_CHANNELS..(PEAK_REACH + count) * AUDIO_CHANNELS];
            let output = &mut output[at * AUDIO_CHANNELS..(at + count) * AUDIO_CHANNELS];
            for (i, (sum, sample)) in output.iter_mut().zip(mix).enumerate() {
                let gain = gains
                    .as_ref()
                    .map_or(1.0, |gains| gains[i / AUDIO_CHANNELS]);
                *sum += (f64::from(*sample) * gain) as f32;
            }
        }
        clamp_mix(&mut output);
        output
    }
    /// The windows of `wanted` for source `id`, cut to its `frames`.
    fn wanted_windows<'a>(
        wanted: &'a HashMap<String, Vec<[u64; 2]>>,
        id: &str,
        frames: u64,
    ) -> impl Iterator<Item = [u64; 2]> + 'a {
        (wanted.get(id).into_iter().flatten())
            .map(move |&[start, end]| [start, end.min(frames)])
            .filter(|[start, end]| start < end)
    }
}

impl AudioPlan {
    /// The source samples each source's voices read over the whole plan, interpolation taps
    /// included, as `[start, end)` windows in order, joined where they are closer than
    /// [`WINDOW_JOIN_FRAMES`].
    fn source_windows(&self) -> HashMap<String, Vec<[u64; 2]>> {
        let mut reads: HashMap<&str, Vec<[u64; 2]>> = HashMap::new();
        for segment in &self.segments {
            let voice = &self.voices[segment.voice];
            let first = segment.from.max(segment.position);
            let last = segment.to.min(segment.position + segment.frames as f64);
            if first.partial_cmp(&last) != Some(std::cmp::Ordering::Less) {
                continue;
            }
            for [start, end] in voice.source_windows(first, last) {
                let (start, end) = (start.floor().max(0.0) as u64, end.ceil().max(0.0) as u64);
                if start < end {
                    reads.entry(&voice.source).or_default().push([start, end]);
                }
            }
        }
        reads
            .into_iter()
            .map(|(source, mut windows)| {
                windows.sort_unstable();
                let mut joined: Vec<[u64; 2]> = Vec::with_capacity(windows.len());
                for [start, end] in windows {
                    match joined.last_mut() {
                        Some(last) if start <= last[1].saturating_add(WINDOW_JOIN_FRAMES) => {
                            last[1] = last[1].max(end);
                        }
                        _ => joined.push([start, end]),
                    }
                }
                (source.to_string(), joined)
            })
            .collect()
    }
}

impl AudioVoice {
    /// The source samples this voice reads, taps included, for clip positions `[first, last)`: one
    /// `[start, end)` range, or two where a loop wraps round, all of a loop read once over.
    fn source_windows(&self, first: f64, last: f64) -> Vec<[f64; 2]> {
        let Some(length) = self.range_length.filter(|_| self.loops) else {
            // Unlooped, the source position moves one way, so the ends read the furthest.
            let (from, from_next, _) = source_taps(self, first);
            let (to, to_next, _) = source_taps(self, last);
            return vec![[from.min(to) as f64, (from_next.max(to_next) + 1) as f64]];
        };
        // As `source_taps` reads a loop, unwrapped: forwards `along`, backwards `length - 1 - along`,
        // with a frame or two to spare for rounding unwrapped.
        let (a, b) = (first * self.speed, last * self.speed);
        let (low, high) = if self.reverse {
            (length - 1.0 - b, length - 1.0 - a)
        } else {
            (a, b)
        };
        let (low, high) = (low.floor() - 2.0, high.floor() + 4.0);
        let start = self.source_start;
        if high - low >= length {
            return vec![[start, start + length]];
        }
        let from = low.rem_euclid(length);
        let to = from + (high - low);
        if to <= length {
            vec![[start + from, start + to]]
        } else {
            vec![[start + from, start + length], [start, start + to - length]]
        }
    }
}

/// The clip position sample `i` of `segment` plays and its gain, or `None` where it is silent.
fn voice_sample(voice: &AudioVoice, segment: &AudioSegment, i: u64) -> Option<(f64, f64)> {
    let position = segment.position + i as f64;
    if !(position >= segment.from && position < segment.to) {
        return None;
    }
    let along = i as f64 / segment.frames as f64;
    let gain = segment.gain[0] + (segment.gain[1] - segment.gain[0]) * along;
    let envelope = edge_fade(position - segment.from, segment.to - segment.from)
        * fade(position, voice.fade_in, voice.fade_in_curve)
        * fade(
            voice.duration - position,
            voice.fade_out,
            voice.fade_out_curve,
        );
    Some((position, gain * envelope))
}

/// The two source samples clip position `position` reads between, and how far it is from the
/// first to the second. A loop wraps both into its range, so its end reads on into its start.
/// Played backwards, source sample `n` of the range plays where `length - 1 - n` would: the
/// range to its end, or without one the source the clip covers. A range that isn't looped holds
/// its last sample rather than reading past it.
fn source_taps(voice: &AudioVoice, position: f64) -> (i64, i64, f64) {
    let along = position * voice.speed;
    let looped = voice.range_length.filter(|_| voice.loops);
    let Some(length) = looped else {
        let offset = if voice.reverse {
            voice.range_length.unwrap_or(voice.duration * voice.speed) - 1.0 - along
        } else {
            along
        };
        let position = voice.source_start + offset;
        let whole = position.floor();
        let next = match voice.range_length {
            Some(length) => (whole + 1.0).min(voice.source_start + length - 1.0),
            None => whole + 1.0,
        };
        return (whole as i64, next as i64, position - whole);
    };
    let along = along % length;
    let offset = if voice.reverse {
        length - 1.0 - along
    } else {
        along
    };
    let whole = offset.floor();
    let tap = |at: f64| (voice.source_start + at.rem_euclid(length)) as i64;
    (tap(whole), tap(whole + 1.0), offset - whole)
}

/// Equal-power stereo panning as the Web Audio stereo panner pans a stereo source: panned by
/// `p` towards one side, the far channel keeps `cos(p · π/2)` of itself and the near channel takes
/// in the rest, `sin(p · π/2)` of it.
#[derive(Clone, Copy)]
struct Pan {
    pan: f64,
    keep: f64,
    give: f64,
}

impl Pan {
    fn new(pan: f64) -> Self {
        let angle = pan.abs() * FRAC_PI_2;
        Self {
            pan,
            keep: angle.cos(),
            give: angle.sin(),
        }
    }

    fn apply(&self, [left, right]: [f64; 2]) -> [f64; 2] {
        if self.pan < 0.0 {
            [left + right * self.give, right * self.keep]
        } else if self.pan > 0.0 {
            [left * self.keep, right + left * self.give]
        } else {
            [left, right]
        }
    }
}

/// A linear ramp over the first and last [`CLIP_EDGE_FADE_SAMPLES`] of `length`, or half of it.
fn edge_fade(offset: f64, length: f64) -> f64 {
    let fade = CLIP_EDGE_FADE_SAMPLES.min((length / 2.0).floor());
    if fade <= 0.0 {
        return 1.0;
    }
    if offset < fade {
        return offset / fade;
    }
    let remaining = length - offset;
    if remaining < fade {
        remaining / fade
    } else {
        1.0
    }
}

/// A fade of `length` samples on `curve`, at `distance` samples from its silent end.
fn fade(distance: f64, length: f64, curve: FadeCurve) -> f64 {
    if length > 0.0 && distance < length {
        curve.gain(distance.max(0.0) / length)
    } else {
        1.0
    }
}
