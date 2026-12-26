# WILD_CORPUS_REPORT.md — Real-World Multi-Format Verification (`unsetsox` vs `ffmpeg`)

- **Total Cases**: 33 | **Passed**: 33 | **Failed**: 0 | **Elapsed**: 3.83s
- **Reference Decoder**: Local `ffmpeg` (`pcm_f32le` pipe)
- **Reproduce**: `python scripts/verify_wild_corpus.py --report WILD_CORPUS_REPORT.md`

| Case | SR | Ch | Frames | Frame Diff | SNR (dB) | RMS Diff (dB) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `wav_u8_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `wav_s16_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `wav_s24_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `wav_s32_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `wav_f32_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `wav_f64_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `flac_lvl0_16b_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `flac_lvl5_16b_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `flac_lvl8_16b_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `flac_lvl8_24b_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `flac_lvl8_16b_16k_mono` | 16000 | 1 | 32000 | 0 | 180.0 | 0.0000 | **PASS** |
| `flac_lvl5_16b_48k_6ch` | 48000 | 6 | 48000 | 0 | 180.0 | 0.0000 | **PASS** |
| `aiff_s16_44k_stereo` | 44100 | 2 | 88200 | 0 | 180.0 | 0.0000 | **PASS** |
| `aiff_s24_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `mp3_cbr128_44k_id3` | 44100 | 2 | 88200 | 0 | 124.0 | 0.0000 | **PASS** |
| `mp3_vbr_v0_48k_stereo` | 48000 | 2 | 96000 | 0 | 124.1 | 0.0000 | **PASS** |
| `mp3_vbr_v4_16k_mono` | 16000 | 1 | 32529 | 0 | 121.7 | 0.0000 | **PASS** |
| `mp3_cbr64_8k_mono` | 8000 | 1 | 16529 | 0 | 121.8 | 0.0000 | **PASS** |
| `ogg_vorbis_q0_44k` | 44100 | 2 | 88200 | 0 | 138.5 | 0.0000 | **PASS** |
| `ogg_vorbis_q5_48k` | 48000 | 2 | 96000 | 0 | 137.4 | 0.0000 | **PASS** |
| `ogg_vorbis_q9_48k` | 48000 | 2 | 96000 | 0 | 137.4 | 0.0000 | **PASS** |
| `m4a_aac_128k_48k` | 48000 | 2 | 96000 | 0 | 132.4 | 0.0000 | **PASS** |
| `m4a_alac_48k_stereo` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `stream_wav_s16` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `stream_flac_l8` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `stream_mp3_vbr0` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `stream_ogg_q5` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `stream_m4a_aac_elst` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `stream_m4a_alac` | 48000 | 2 | 96000 | 0 | 180.0 | 0.0000 | **PASS** |
| `corrupt_empty_wav` | 0 | 0 | 0 | 0 | 0.0 | 0.0000 | **PASS (clean-error)** |
| `corrupt_trunc_flac` | 0 | 0 | 0 | 0 | 0.0 | 0.0000 | **PASS (clean-error)** |
| `corrupt_garbage_mp3` | 0 | 0 | 0 | 0 | 0.0 | 0.0000 | **PASS (clean-error)** |
| `corrupt_trunc_m4a` | 0 | 0 | 0 | 0 | 0.0 | 0.0000 | **PASS (clean-error)** |
