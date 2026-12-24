//! Zero-heap-allocation hot-path verification using a counting `GlobalAlloc`.
//!
//! Note: `unsetsox-core` itself remains `#![forbid(unsafe_code)]`. Only this
//! test harness wraps `std::alloc::System` to intercept and count every heap
//! allocation during DSP kernel execution. All assertions run inside a single
//! `#[test]` entry point so no sibling test thread can race on the global
//! allocator counter under `cargo test`'s default parallel runner.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use unsetsox_core::dsp::{biquad_process_in_place, gain_process_in_place, PolyphaseResampler};
use unsetsox_core::pipeline::{f64_to_signed_pcm, signed_pcm_to_f64};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn assert_zero_allocs<F: FnOnce()>(label: &str, f: F) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(
        (count, bytes),
        (0, 0),
        "DSP hot path '{label}' performed {count} heap allocation(s) ({bytes} bytes); expected 0"
    );
}

#[test]
fn all_dsp_hot_paths_zero_heap_allocations() {
    // 1. Polyphase sinc resampler (mono, stereo, 6ch rational, and non-rational interpolated)
    let cases = [
        (
            "stereo_48k_to_44k1_rational",
            48_000u32,
            44_100u32,
            2usize,
            4800usize,
        ),
        ("mono_48k_to_16k_rational", 48_000, 16_000, 1, 4800),
        ("6ch_44k1_to_48k_rational", 44_100, 48_000, 6, 2205),
        ("stereo_48k_to_44101_interpolated", 48_000, 44_101, 2, 2400),
    ];

    for (label, in_sr, out_sr, ch, in_frames) in cases {
        let resampler = PolyphaseResampler::new(in_sr, out_sr).expect("build resampler");
        let out_frames = resampler.output_frames(in_frames);
        let src: Vec<f64> = (0..in_frames * ch)
            .map(|i| (i as f64 * 0.01).sin() * 0.5)
            .collect();
        let mut dst = vec![0.0_f64; out_frames * ch];

        assert_zero_allocs(label, || {
            resampler
                .process_into(&src, ch, &mut dst)
                .expect("resample into");
        });

        assert!(
            dst.iter().any(|&v| v.abs() > 1e-4),
            "{label}: output unexpectedly silent"
        );
    }

    // 2. Biquad filters (mono, stereo, 6ch)
    for (label, ch) in [
        ("biquad_mono", 1usize),
        ("biquad_stereo", 2),
        ("biquad_6ch", 6),
    ] {
        let mut buf: Vec<f64> = (0..4800 * ch)
            .map(|i| (i as f64 * 0.03).sin() * 0.7)
            .collect();
        assert_zero_allocs(label, || {
            biquad_process_in_place(&mut buf, ch, 0.25, 0.5, 0.25, -0.3, 0.15);
        });
        assert!(buf.iter().all(|v| v.is_finite()));
    }

    // 3. Linear gain scaling & PCM quantization hot loops
    let mut buf: Vec<f64> = (0..96_000).map(|i| (i as f64 * 0.005).sin()).collect();
    assert_zero_allocs("gain_in_place", || {
        gain_process_in_place(&mut buf, std::f64::consts::FRAC_1_SQRT_2);
    });

    let mut acc = 0.0_f64;
    assert_zero_allocs("pcm_quant_roundtrip", || {
        for &bits in &[8u32, 16, 24, 32] {
            for &s in &buf[..4096] {
                let q = f64_to_signed_pcm(s, bits);
                acc += signed_pcm_to_f64(q, bits);
            }
        }
    });
    assert!(acc.is_finite());

    // 4. Full O(1) streaming WAV decode -> StreamChain (gain + highpass) -> WAV encode hot loop
    {
        use unsetsox_core::{
            encode_file, AudioBuffer, AudioFormat, FileFormatOptions, StreamChain, WavStreamReader,
            WavStreamWriter, STREAM_CHUNK_FRAMES,
        };
        let dir =
            std::env::temp_dir().join(format!("unsetsox_zero_alloc_stream_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let in_wav = dir.join("in.wav");
        let out_wav = dir.join("out.wav");

        let fmt = AudioFormat::try_new(48_000, 2).expect("valid fmt");
        let frames = STREAM_CHUNK_FRAMES * 3 + 123;
        let samples: Vec<f64> = (0..frames * 2)
            .map(|i| (i as f64 * 0.01).sin() * 0.5)
            .collect();
        let abuf = AudioBuffer::from_interleaved(fmt, samples).expect("buf");
        encode_file(&in_wav, &abuf, &FileFormatOptions::default()).expect("encode in.wav");

        let mut reader = WavStreamReader::open(&in_wav).expect("open stream reader");
        let mut writer = WavStreamWriter::create(
            &out_wav,
            fmt,
            &FileFormatOptions::default(),
            Some(frames as u64),
        )
        .expect("create stream writer");
        let mut chain = StreamChain::try_build(
            &[
                ("gain".to_string(), vec!["-3".to_string()]),
                ("highpass".to_string(), vec!["120".to_string()]),
            ],
            48_000,
        )
        .expect("build stream chain")
        .expect("streaming capable");
        let mut chunk_buf = vec![0.0_f64; STREAM_CHUNK_FRAMES * 2];

        let mut total_frames = 0usize;
        assert_zero_allocs("streaming_wav_decode_dsp_encode_hot_loop", || loop {
            let n = reader.read_chunk_into(&mut chunk_buf).expect("read chunk");
            if n == 0 {
                break;
            }
            let active = &mut chunk_buf[..n * 2];
            chain.process_in_place(active, 2);
            writer.write_chunk(active).expect("write chunk");
            total_frames += n;
        });
        assert_eq!(total_frames, frames);
        writer.finish().expect("finish writer");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
