# `corpus/cve/`

Malformed, truncated, and historical SoX CVE crash reproducers for Milestone M4 (`AGENTS.md` §6, §2.5).
All fixtures are tiny (< 100 bytes), deterministic, and safe to commit to git.

| Fixture | Failure Class / Historical SoX CVE Pattern | Expected `unsetsox` / `unsetsoxi` Behavior |
|---|---|---|
| `cve_01_empty.wav` | 0-byte empty file | Non-zero exit, typed error, 0 panics |
| `cve_02_truncated_riff.wav` | Truncated RIFF header (8 bytes) | Non-zero exit, typed error, 0 panics |
| `cve_03_wav_zero_channels.wav` | 0 channels (div-by-zero / CVE-2017-11358 class) | Non-zero exit, typed error, 0 panics |
| `cve_04_wav_65535_channels.wav` | 65,535 channels (CVE-2017-15371 OOM class) | Non-zero exit, bounded memory, 0 panics |
| `cve_05_wav_zero_samplerate.wav` | 0 Hz sample rate (div-by-zero) | Non-zero exit, typed error, 0 panics |
| `cve_06_wav_4gb_oom_bomb.wav` | `0xFFFFFFFF` chunk size (CVE-2019-8354 OOM bomb) | Non-zero exit, bounded memory, 0 panics |
| `cve_07_wav_zero_bits.wav` | 0-bit PCM sample width | Non-zero exit, typed error, 0 panics |
| `cve_08_wav_adpcm_unsupported.wav` | Unsupported IMA ADPCM tag `0x0011` (CVE-2017-15370 class) | Non-zero exit, unsupported error, 0 panics |
| `cve_09_aiff_nan_sr_oom.aiff` | AIFF 80-bit NaN sample rate + 4B frames (CVE-2017-15372 class) | Non-zero exit, bounded memory, 0 panics |
| `cve_10_aiff_truncated.aiff` | Truncated AIFF `COMM` chunk | Non-zero exit, typed error, 0 panics |
| `cve_11_flac_truncated.flac` | Truncated FLAC `STREAMINFO` | Non-zero exit, typed error, 0 panics |
| `cve_12_flac_zero_sr_oom.flac` | FLAC 0 Hz sample rate + huge total samples | Non-zero exit, bounded memory, 0 panics |
| `cve_13_flac_corrupt_frame.flac` | Valid FLAC header + corrupted audio frame sync | Non-zero exit on decode, typed error, 0 panics |
| `cve_14_mp3_corrupt.mp3` | Truncated/corrupt MPEG frame | Non-zero exit, typed error, 0 panics |
| `cve_15_ogg_corrupt.ogg` | Truncated/corrupt OGG Vorbis page | Non-zero exit, typed error, 0 panics |
| `cve_16_random_garbage.wav` | Non-audio garbage with `.wav` extension | Non-zero exit, typed error, 0 panics |
