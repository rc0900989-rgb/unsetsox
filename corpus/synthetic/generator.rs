//! Deterministic synthetic audio corpus generator (`corpus/synthetic`).

use std::f64::consts::TAU;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_bipolar_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let unit = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        unit * 2.0 - 1.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SignalKind {
    Sine {
        freq_hz: f64,
        amplitude: f64,
    },
    Sweep {
        start_hz: f64,
        end_hz: f64,
        amplitude: f64,
    },
    Impulse {
        offset_frame: usize,
        amplitude: f64,
    },
    WhiteNoise {
        seed: u64,
        amplitude: f64,
    },
    Silence,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalSpec {
    pub name: &'static str,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: usize,
    pub kind: SignalKind,
}

#[must_use]
pub fn generate_f64(spec: &SignalSpec) -> Vec<f64> {
    let ch = usize::from(spec.channels);
    let mut out = vec![0.0_f64; spec.frames * ch];
    let sr = f64::from(spec.sample_rate);

    match spec.kind {
        SignalKind::Silence => {}
        SignalKind::Impulse {
            offset_frame,
            amplitude,
        } => {
            if offset_frame < spec.frames {
                for c in 0..ch {
                    let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
                    out[offset_frame * ch + c] = (amplitude * sign).clamp(-1.0, 1.0);
                }
            }
        }
        SignalKind::Sine { freq_hz, amplitude } => {
            for frame in 0..spec.frames {
                let t = (frame as f64) / sr;
                for c in 0..ch {
                    let phase = (c as f64) * 0.25;
                    out[frame * ch + c] =
                        (amplitude * (TAU * freq_hz * t + phase).sin()).clamp(-1.0, 1.0);
                }
            }
        }
        SignalKind::Sweep {
            start_hz,
            end_hz,
            amplitude,
        } => {
            let duration = if spec.frames > 0 {
                (spec.frames as f64) / sr
            } else {
                1.0
            };
            let k = (end_hz - start_hz) / duration;
            for frame in 0..spec.frames {
                let t = (frame as f64) / sr;
                let base_phase = TAU * (start_hz * t + 0.5 * k * t * t);
                for c in 0..ch {
                    let offset = (c as f64) * 0.125;
                    out[frame * ch + c] =
                        (amplitude * (base_phase + offset).sin()).clamp(-1.0, 1.0);
                }
            }
        }
        SignalKind::WhiteNoise { seed, amplitude } => {
            let mut rng = SplitMix64::new(seed);
            for sample in &mut out {
                *sample = (rng.next_bipolar_f64() * amplitude).clamp(-1.0, 1.0);
            }
        }
    }
    out
}

#[must_use]
pub fn encode_wav_pcm16(sample_rate: u32, channels: u16, samples: &[f64]) -> Vec<u8> {
    let bits_per_sample: u16 = 16;
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;

    let mut buf = Vec::with_capacity(44 + samples.len() * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let scaled = (s.clamp(-1.0, 1.0) * 32_767.0).round();
        let pcm = scaled.clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        buf.extend_from_slice(&pcm.to_le_bytes());
    }
    buf
}

pub fn write_wav_fixture(spec: &SignalSpec, path: &Path) -> io::Result<()> {
    let samples = generate_f64(spec);
    let bytes = encode_wav_pcm16(spec.sample_rate, spec.channels, &samples);
    let mut file = File::create(path)?;
    file.write_all(&bytes)
}
