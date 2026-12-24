# `corpus/cve/`

Malformed, truncated, and historical SoX CVE crash reproducers for Milestone M4 (`AGENTS.md` §6, §2.5).
All fixtures are tiny (<= 108 bytes), deterministic, and safe to commit to git.

| Fixture | Failure Class / Historical SoX CVE Pattern | Original `sox v14.4.2` | Expected `unsetsox` / `unsetsoxi` Behavior |
|---|---|---|---|
| `cve_01_empty.wav` | 0-byte empty file | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_02_truncated_riff.wav` | Truncated RIFF header (8 bytes) | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_03_wav_zero_channels.wav` | 0 channels (div-by-zero / CVE-2017-11358 class) | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_04_wav_65535_channels.wav` | 65,535 channels (CVE-2017-15371 OOM class) | exit 0 | Non-zero exit, bounded memory, 0 panics |
| `cve_05_wav_zero_samplerate.wav` | 0 Hz sample rate (div-by-zero) | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_06_wav_4gb_oom_bomb.wav` | `0xFFFFFFFF` chunk size (CVE-2019-8354 OOM bomb) | exit 0 | Non-zero exit, bounded memory, 0 panics |
| `cve_07_wav_zero_bits.wav` | 0-bit PCM sample width | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_08_wav_adpcm_unsupported.wav` | Unsupported IMA ADPCM tag `0x0011` (CVE-2017-15370 class) | clean-fail (2) | Non-zero exit, unsupported error, 0 panics |
| `cve_09_aiff_nan_sr_oom.aiff` | AIFF 80-bit NaN sample rate + 4B frames (CVE-2017-15372 class) | clean-fail (2) | Non-zero exit, bounded memory, 0 panics |
| `cve_10_aiff_truncated.aiff` | Truncated AIFF `COMM` chunk | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_11_flac_truncated.flac` | Truncated FLAC `STREAMINFO` | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_12_flac_zero_sr_oom.flac` | FLAC 0 Hz sample rate + huge total samples | clean-fail (2) | Non-zero exit, bounded memory, 0 panics |
| `cve_13_flac_corrupt_frame.flac` | Valid FLAC header + corrupted audio frame sync | exit 0 | Non-zero exit on decode, typed error, 0 panics |
| `cve_14_mp3_corrupt.mp3` | Truncated/corrupt MPEG frame | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_15_ogg_corrupt.ogg` | Truncated/corrupt OGG Vorbis page | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_16_random_garbage.wav` | Non-audio garbage with `.wav` extension | clean-fail (2) | Non-zero exit, typed error, 0 panics |
| `cve_17_wav_32768ch_sigfpe.wav` | 32,768 ch × 16-bit PCM (`wBlockAlign` uint16 wrap to 0 in `wavwritehdr`, EDB-51034 / CVE-2021-33844 class) | **CRASH (SIGFPE)** | Non-zero exit (2), bounded memory, 0 panics |
| `cve_18_wav_8192ch_f64_sigfpe.wav` | 8,192 ch × 64-bit IEEE float (`wBlockAlign` uint16 wrap to 0 in `wavwritehdr`) | **CRASH (SIGFPE)** | Non-zero exit (2), bounded memory, 0 panics |
| `cve_19_aiff_16384ch_sigfpe.aiff` | AIFF 16,384 ch × 32-bit PCM (`wBlockAlign` uint16 wrap to 0 on WAV transcode) | **CRASH (SIGFPE)** | Non-zero exit (2), bounded memory, 0 panics |
