# PLAN.md — unsetsox v0.1 Scope and Execution Plan

This is the execution plan for **unsetsox** v0.1. `AGENTS.md` is the engineering constitution and acceptance bar. Work proceeds milestone by milestone. A later milestone does not start while the previous milestone’s exit criteria are red, unless the owner explicitly reorders this plan.

Original `sox` / `soxi` is the behavioral specification for every in-scope item. `unsetsox-oracle` is the proof.

---

## 1. v0.1 goal

Ship a pure-Rust, static, zero-C-dependency `unsetsox` / `unsetsoxi` that is drop-in compatible with original SoX on the core surface below, proven by a green `ORACLE_REPORT.md`.

v0.1 is a **core surface rewrite**. It is not a full clone of every SoX format, effect, and device backend.

---

## 2. Strict scope boundary

### 2.1 In scope

**Binaries**

- `unsetsox` — process audio with the SoX positional grammar.
- `unsetsoxi` — full original `soxi` flag parity.

**Formats**

| Format | v0.1 capability |
|---|---|
| WAV | Read/write. 16/24/32-bit PCM and 32-bit float. |
| FLAC | Read/write. |
| AIFF | Read/write. |
| RAW | Read/write. Headerless; format options required as in SoX. |
| MP3 | **Read-only decode.** |
| OGG | **Read-only decode** (Vorbis). |

**Inspector (`unsetsoxi`)**

Full `soxi` flag parity, including at least:

- `-t` file type, `-r` sample rate, `-c` channels
- `-s` samples, `-d` duration, `-D` duration seconds
- `-b` bits, `-B` bits (IEC), `-p` precision
- `-e` encoding, `-a` annotations
- `-V` verbosity, combined short flags, multi-file invocation
- default summary output when no field flags are given

**Processor (`unsetsox`) — 10 core effects**

| Effect | Notes |
|---|---|
| `rate` | Resampling. Metadata frame count ±2 vs oracle. DSP gates apply. |
| `channels` / `remix` | Channel count and remix matrices. Exact-effect gates. |
| `trim` | Exact-effect gates. |
| `pad` | Exact-effect gates. |
| `fade` | DSP gates. |
| `gain` / `norm` | Non-dithered `gain` uses exact-effect gates. `norm` matches SoX peak/level behavior under DSP-class comparison unless the oracle classifies a given invocation as exact. |
| `silence` | DSP / detection gates as in `AGENTS.md` §6.3. |
| `highpass` / `lowpass` / `equalizer` | Biquad filters. DSP gates. |
| `stats` | Report effect. Field comparison against original `sox stats`. |

**Also in scope for the processor**

- Global options required to drive the core surface (including verbosity and common SoX processing flags needed for drop-in argv).
- Per-file format options: `-t`, `-r`, `-c`, `-b`, `-e`, endianness.
- Single input → single output. Combining (`sox in1 in2 out`) is out of scope unless required to keep a listed effect testable; default is one infile.
- stdin/stdout (`-`) where original SoX supports it for in-scope formats.
- Deterministic synthetic corpus, CVE corpus, oracle harness, and 1,000-file batch benchmark.

### 2.2 Out of scope for v0.1

Do not implement these in v0.1. Return a clear unsupported error if invoked.

- Live audio-device playback and recording (`play`, `rec`, ALSA/Pulse/CoreAudio/WASAPI backends).
- 1990s and other obscure legacy formats (VOC, 8SVX, AVR, CDR, CVS, DAT, GSM, HPC, MAUD, PRC, SF, SMP, SND, TXW, VMS, WVE, XA, and similar).
- Additional modern formats beyond the table above (AAC, Opus encode/decode, WavPack, MP2, etc.).
- MP3 or OGG **encode**.
- The long tail of SoX effects not listed in §2.1 (`reverb`, `chorus`, `flanger`, `synth`, `spectrogram`, `dither` as a standalone deep feature, `tempo`, `pitch`, `bend`, `ladspa`, and others).
- SoX plugin / LADSPA / dynamic effect loading.
- Network streaming protocols.
- GUI, language bindings, or `libsox` C ABI compatibility.
- Matching every historical SoX bug. Compatibility means matching correct original behavior on the v0.1 surface, plus surviving inputs that crash original SoX.

If a requested task is out of scope, stop and point to this section. Do not expand v0.1 silently.

---

## 3. Target workspace (created in M0)

```
crates/unsetsox-core      f64 pipeline, codecs, Effect trait, effect chain
crates/unsetsox-cli       unsetsox + unsetsoxi, custom positional parser
crates/unsetsox-oracle    differential harness vs system sox/soxi
corpus/synthetic          deterministic signal generator
corpus/cve                malformed / truncated / CVE reproducers
benches                   1,000-file throughput and peak-RSS comparison
```

Parser rule: `unsetsox` uses a position-sensitive state machine for

```text
[global-opts] [in-opts] infile [out-opts] outfile [effect args...]
```

Naive `clap` derive is not an acceptable CLI implementation. See `AGENTS.md` §2.2.

---

## 4. Milestones

Each milestone has a single exit package: code for that slice, mandatory local verification, and oracle evidence. Exit criteria are binary.

Mandatory local verification at every milestone exit:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

plus `unsetsox-oracle` on the surface that milestone claims.

### M0 — Workspace skeleton, oracle harness, synthetic generator

**Build**

- Cargo workspace with `unsetsox-core`, `unsetsox-cli`, `unsetsox-oracle`.
- Placeholder binaries that compile and print a clear not-yet-implemented diagnostic (non-zero). No fake SoX compatibility.
- `unsetsox-oracle` that can locate system `sox`/`soxi`, run a trivial identity probe, and write `ORACLE_REPORT.md`.
- Deterministic `corpus/synthetic` generator for: sine, sweep, impulse, white noise, silence, multi-channel, edge durations.
- `.gitignore` rules so generated audio and large fixtures stay out of git.

**Exit criteria**

- Workspace builds on a clean checkout with `cargo test`.
- Generator is seeded and byte-stable across two runs.
- Oracle fails loudly if system `sox`/`soxi` is absent.
- Oracle can emit a well-formed `ORACLE_REPORT.md` (even if product cases are still empty / not implemented).
- No C/C++ FFI in the dependency graph of production crates.
- `AGENTS.md` verification commands pass.

### M1 — `unsetsoxi` parity and first green report

**Build**

- Full original `soxi` flag parity on WAV: `-t -r -c -s -d -D -b -B -p -e -a -V`, combined short flags, default summary, multi-file invocation.
- WAV metadata reader sufficient for every `soxi` field above.
- Custom, tested parsing for `soxi` argv.
- Oracle inspect cases: field flags, combined flags, default summary, multi-file, error on missing/truncated headers.
- Remaining in-scope formats stay listed as pending oracle cases: FLAC/AIFF/RAW close in M2, MP3/OGG close in M3.

**Exit criteria**

- For every M1 inspect case, `unsetsoxi` matches `soxi` on stdout fields and exit class.
- Truncated/malformed inspect inputs exit non-zero with no panic.
- First **green** `ORACLE_REPORT.md` covering the M1 inspect suite (100% of M1 cases).
- The report states that `unsetsox` processing is unimplemented and claims inspect parity for WAV.

### M2 — Lossless I/O, exact effects, 1,000+ randomized differential cases

**Build**

- WAV / FLAC / AIFF / RAW read and write.
- `unsetsoxi` parity extended to FLAC, AIFF, and RAW.
- Exact effects: `trim`, `pad`, `channels` / `remix`, non-dithered `gain`.
- Lossless WAV and FLAC round-trip paths.
- Custom positional parser for `unsetsox` covering global opts, in-opts, out-opts, and exact-effect argv.
- Oracle suite with **1,000+** seeded randomized differential cases across the M2 surface (formats × exact effects × channel/rate/duration combinations).

**Exit criteria**

- Metadata parity (`AGENTS.md` §6.1) on all successful M2 cases.
- `unsetsoxi` matches `soxi` on WAV, FLAC, AIFF, and RAW.
- Exact-effect and lossless round-trip gates (`AGENTS.md` §6.2): max abs error `< 1e-6`, or `<= 1 LSB` for 16-bit PCM.
- Frame counts match exactly (no `rate` in M2).
- 1,000+ randomized cases pass; failing seeds are fixed, not deleted.
- `ORACLE_REPORT.md` regenerated and green for the M2 suite.
- Production paths contain no `.unwrap()` / `.expect()`.

### M3 — DSP effects and MP3/OGG read-only decode

**Build**

- DSP effects: `rate`, `silence`, `fade`, biquad `highpass` / `lowpass` / `equalizer`, `stats`.
- `norm` as specified in §2.1.
- MP3 and OGG (Vorbis) **read-only** decode into the `f64` pipeline.
- Oracle cases for each DSP effect against original `sox`, including resample endpoint tolerance.
- Negative cases: MP3/OGG encode attempts fail as unsupported.

**Exit criteria**

- DSP gates (`AGENTS.md` §6.3): SNR `> 90 dB`, RMS diff `< 0.05 dB`, peak diff `< 0.1 dB`.
- `rate` frame count within ±2 of original `sox`; all other M3 effects keep exact frame-count parity unless SoX itself changes length (`silence`, `fade` tails) — in that case match SoX frame count exactly.
- MP3 and OGG decode: metadata parity vs `soxi`, and decoded audio within the DSP-class gates vs `sox` decode of the same file.
- `unsetsoxi` parity covers WAV, FLAC, AIFF, RAW, MP3, and OGG.
- Full in-scope effect list from §2.1 is oracle-covered.
- `ORACLE_REPORT.md` regenerated and green for M1–M3.

### M4 — CVE corpus, batch benchmark, static release, final report

**Build**

- `corpus/cve/`: malformed files, truncated files, and historical SoX CVE crash reproducers for in-scope handlers.
- Harness timeout, panic detection, and peak-memory observation for each CVE case.
- `benches/`: 1,000-file batch comparing original `sox` vs `unsetsox` throughput and peak RSS.
- Static single-binary release build for `unsetsox` and `unsetsoxi` (no dynamic C audio libraries).
- Final full-suite oracle run.

**Exit criteria**

- Every `corpus/cve/` case: unsetsox exits non-zero, zero panics, bounded memory (`AGENTS.md` §6.4). Report logs original `sox` segfault/abort/hang/clean-fail.
- 1,000-file benchmark numbers recorded (throughput and peak RSS for both tools). Correctness gates still apply to the bench outputs on a sampled subset.
- Release binaries are static with respect to C audio dependencies; `ldd` / equivalent shows no `libsox`, `libsndfile`, `libFLAC`, `libmad`, `libvorbis`, or `ffmpeg`.
- Final `ORACLE_REPORT.md` includes: total cases, pass rate, worst-case error per effect, speed comparison, CVE crash-free table.
- v0.1 ship gate: **100%** in-scope oracle pass, CVE corpus crash-free, mandatory local verification green.

---

## 5. Milestone dependency order

```text
M0 skeleton + oracle + generator
 └─► M1 unsetsoxi parity + first green report
      └─► M2 WAV/FLAC/AIFF/RAW + exact effects + 1,000+ random cases
           └─► M3 DSP effects + MP3/OGG read-only
                └─► M4 CVE corpus + 1,000-file bench + static release + final report
```

Allowed overlap: writing oracle cases for the next milestone before that milestone’s implementation, so gates exist before code. Forbidden overlap: declaring a later milestone done while an earlier exit criterion is red.

---

## 6. Suggested implementation order inside each milestone

**M0:** workspace → error types → oracle skeleton → synthetic generator → report writer.

**M1:** WAV/AIFF/FLAC/RAW metadata readers → `unsetsoxi` formatter matching `soxi` text → inspect oracle cases.

**M2:** decode to `f64` → encode from `f64` → identity round-trip → `trim`/`pad` → `channels`/`remix` → `gain` → positional processor CLI → randomized oracle expansion.

**M3:** `fade` → biquads → `rate` → `silence` → `stats`/`norm` → MP3 decode → OGG decode → DSP oracle cases.

**M4:** CVE corpus → crash/memory harness → benches → static release → final report.

This order is guidance. Exit criteria, not the internal order, decide whether a milestone is done.

---

## 7. Oracle and corpus rules during execution

- Synthetic audio is generated, not stored as large git blobs.
- Randomized cases are seeded; the seed list is part of the harness.
- System `sox`/`soxi` is required for oracle runs.
- Tolerances live in `AGENTS.md`. The harness implements them; it does not invent looser ones.
- `ORACLE_REPORT.md` is generated at M1 (inspect), updated at M2 and M3, and finalized at M4.

---

## 8. v0.1 done

v0.1 is done only when M0–M4 exit criteria are all true, `AGENTS.md` §7 definition of done holds for the release commit, and the owner can run:

```bash
unsetsoxi file.wav
unsetsox in.wav out.flac rate 48000 gain -3 highpass 80
```

and obtain oracle-green results against original SoX on the v0.1 surface.

Anything outside §2.1 waits for a later plan revision.
