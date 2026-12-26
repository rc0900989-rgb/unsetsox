#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use unsetsox::parser::{parse_audit_args, parse_batch_args, parse_sox_args, BatchCommand};
use unsetsox_core::{
    audit_file, build_effect, combine_buffers, decode_bytes, decode_file, encode_bytes,
    encode_file, try_stream_wav_to_wav, AudioAuditReport, AudioBuffer, EffectChain, FileFormat,
    FileFormatOptions,
};

/// Maximum bytes accepted from stdin to keep memory bounded on untrusted pipes (256 MiB).
const MAX_STDIN_BYTES: u64 = 256 * 1024 * 1024;

enum CliOutcome {
    Ok,
    BrokenPipe,
    BatchPartialFailure,
    AuditFailed,
}

enum BatchFileOutcome {
    Processed,
    Skipped,
}

fn is_supported_audio_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "wav" | "rf64" | "flac" | "aif" | "aiff" | "mp3" | "ogg" | "oga" | "m4a" | "mp4" | "raw"
    )
}

fn collect_audio_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        entries.push(entry.path());
    }
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_audio_files(root, &path, out)?;
        } else if path.is_file() && is_supported_audio_ext(&path) {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_path_buf());
            }
        }
    }
    Ok(())
}

fn collect_audit_targets(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut targets = Vec::new();
    for path in inputs {
        if path.is_dir() {
            let mut rels = Vec::new();
            collect_audio_files(path, path, &mut rels)
                .map_err(|e| format!("failed scanning '{}': {e}", path.display()))?;
            for rel in rels {
                targets.push(path.join(rel));
            }
        } else if path.is_file() {
            targets.push(path.clone());
        } else {
            return Err(format!("audit target does not exist: '{}'", path.display()));
        }
    }
    targets.sort();
    Ok(targets)
}

fn output_extension_for(fmt: FileFormat) -> &'static str {
    match fmt {
        FileFormat::Wav => "wav",
        FileFormat::Flac => "flac",
        FileFormat::Aiff => "aiff",
        FileFormat::Raw => "raw",
        FileFormat::Mp3 => "mp3",
        FileFormat::Ogg => "ogg",
        FileFormat::M4a => "m4a",
    }
}

fn apply_output_format_overrides(
    buffer: AudioBuffer,
    out_opts: &FileFormatOptions,
) -> std::result::Result<AudioBuffer, String> {
    let mut post_chain = EffectChain::new();
    let mut needs_post = false;
    if let Some(target_sr) = out_opts.sample_rate {
        if target_sr != buffer.format().sample_rate {
            let eff = build_effect("rate", &[target_sr.to_string()]).map_err(|e| e.to_string())?;
            post_chain.push(eff);
            needs_post = true;
        }
    }
    if let Some(target_ch) = out_opts.channels {
        if target_ch != buffer.format().channels {
            let eff =
                build_effect("channels", &[target_ch.to_string()]).map_err(|e| e.to_string())?;
            post_chain.push(eff);
            needs_post = true;
        }
    }
    if needs_post {
        post_chain.process_all(buffer).map_err(|e| e.to_string())
    } else {
        Ok(buffer)
    }
}

fn process_single_batch_file(
    batch: &BatchCommand,
    rel_path: &Path,
) -> std::result::Result<BatchFileOutcome, String> {
    let in_path = batch.in_dir.join(rel_path);
    let mut out_path = batch.out_dir.join(rel_path);
    if let Some(target_fmt) = batch.output_opts.file_format {
        out_path.set_extension(output_extension_for(target_fmt));
    }

    if batch.skip_existing && out_path.exists() {
        return Ok(BatchFileOutcome::Skipped);
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed creating output dir: {e}"))?;
    }

    let in_opts = FileFormatOptions::default();
    let (in_meta, buffer) = decode_file(&in_path, &in_opts).map_err(|e| e.to_string())?;

    let mut chain = EffectChain::new();
    for spec in &batch.effects {
        let eff = build_effect(&spec.name, &spec.args).map_err(|e| e.to_string())?;
        chain.push(eff);
    }
    let processed = chain.process_all(buffer).map_err(|e| e.to_string())?;
    let processed = apply_output_format_overrides(processed, &batch.output_opts)?;

    let mut out_opts = batch.output_opts.clone();
    if out_opts.bits_per_sample.is_none() {
        out_opts.bits_per_sample = Some(match in_meta.bits_per_sample {
            16 | 24 | 32 => in_meta.bits_per_sample,
            _ => 16,
        });
    }
    if out_opts.metadata_annotations.is_empty() {
        out_opts.metadata_annotations = in_meta.annotations;
    }
    if out_opts.aiff_extra_chunks.is_empty() {
        out_opts.aiff_extra_chunks = in_meta.aiff_extra_chunks;
    }

    // All writes go through `encode_file` -> `write_atomic_with` (sibling temp + sync_all + rename).
    encode_file(&out_path, &processed, &out_opts).map_err(|e| e.to_string())?;
    Ok(BatchFileOutcome::Processed)
}

fn run_batch(args: &[String]) -> Result<CliOutcome, String> {
    let batch = parse_batch_args(args)?;
    if !batch.in_dir.is_dir() {
        return Err(format!(
            "batch input directory does not exist or is not a directory: '{}'",
            batch.in_dir.display()
        ));
    }
    // Validate effect specifications up front before spawning workers
    for spec in &batch.effects {
        let _ = build_effect(&spec.name, &spec.args).map_err(|e| e.to_string())?;
    }

    fs::create_dir_all(&batch.out_dir).map_err(|e| {
        format!(
            "failed creating batch output directory '{}': {e}",
            batch.out_dir.display()
        )
    })?;

    let mut rel_files = Vec::new();
    collect_audio_files(&batch.in_dir, &batch.in_dir, &mut rel_files)
        .map_err(|e| format!("failed scanning '{}': {e}", batch.in_dir.display()))?;

    let total = rel_files.len();
    let default_jobs = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let jobs = batch.jobs.unwrap_or(default_jobs).max(1);
    let worker_count = jobs.min(total.max(1));

    let start = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let succeeded = AtomicUsize::new(0);
    let skipped = AtomicUsize::new(0);
    let failures: Mutex<Vec<(PathBuf, String)>> = Mutex::new(Vec::new());

    if total > 0 {
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let rel = &rel_files[idx];
                    match process_single_batch_file(&batch, rel) {
                        Ok(BatchFileOutcome::Processed) => {
                            succeeded.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(BatchFileOutcome::Skipped) => {
                            skipped.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(err) => {
                            if let Ok(mut guard) = failures.lock() {
                                guard.push((rel.clone(), err));
                            }
                        }
                    }
                });
            }
        });
    }

    let elapsed = start.elapsed().as_secs_f64();
    let ok_count = succeeded.load(Ordering::Relaxed);
    let skip_count = skipped.load(Ordering::Relaxed);
    let mut err_list = failures
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    err_list.sort_by(|a, b| a.0.cmp(&b.0));
    let fail_count = err_list.len();

    for (rel, err) in &err_list {
        let _ = writeln!(
            io::stderr(),
            "unsetsox batch FAIL '{}': {err}",
            rel.display()
        );
    }

    let mut out = io::stdout().lock();
    let summary_res = if batch.skip_existing || skip_count > 0 {
        writeln!(
            out,
            "unsetsox batch: processed={total} succeeded={ok_count} skipped={skip_count} failed={fail_count} jobs={worker_count} elapsed={elapsed:.3}s"
        )
    } else {
        writeln!(
            out,
            "unsetsox batch: processed={total} succeeded={ok_count} failed={fail_count} jobs={worker_count} elapsed={elapsed:.3}s"
        )
    };
    if let Err(e) = summary_res {
        if e.kind() == ErrorKind::BrokenPipe {
            return Ok(CliOutcome::BrokenPipe);
        }
        return Err(format!("failed writing batch summary: {e}"));
    }

    if fail_count > 0 {
        Ok(CliOutcome::BatchPartialFailure)
    } else {
        Ok(CliOutcome::Ok)
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(val: f64, decimals: usize) -> String {
    if val.is_finite() {
        format!("{val:.decimals$}")
    } else {
        "null".to_string()
    }
}

enum AuditEntryResult {
    Ok(AudioAuditReport),
    Err(String),
}

fn run_audit(args: &[String]) -> Result<CliOutcome, String> {
    let cmd = parse_audit_args(args)?;
    let targets = collect_audit_targets(&cmd.paths)?;
    let total = targets.len();

    let default_jobs = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let jobs = cmd.jobs.unwrap_or(default_jobs).max(1);
    let worker_count = jobs.min(total.max(1));

    let start = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, PathBuf, AuditEntryResult)>> =
        Mutex::new(Vec::with_capacity(total));

    if total > 0 {
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let path = &targets[idx];
                    let res = match audit_file(path, &cmd.thresholds) {
                        Ok(rep) => AuditEntryResult::Ok(rep),
                        Err(e) => AuditEntryResult::Err(e.to_string()),
                    };
                    if let Ok(mut guard) = results.lock() {
                        guard.push((idx, path.clone(), res));
                    }
                });
            }
        });
    }

    let elapsed = start.elapsed().as_secs_f64();
    let mut entries = results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    entries.sort_by_key(|(idx, _, _)| *idx);

    let mut passed_count = 0usize;
    let mut flagged_count = 0usize;
    let mut error_count = 0usize;
    let mut sample_rates: BTreeSet<u32> = BTreeSet::new();

    for (_, _, res) in &entries {
        match res {
            AuditEntryResult::Ok(rep) => {
                sample_rates.insert(rep.sample_rate);
                if rep.passed {
                    passed_count += 1;
                } else {
                    flagged_count += 1;
                }
            }
            AuditEntryResult::Err(_) => {
                error_count += 1;
            }
        }
    }

    let mut out = io::stdout().lock();
    if cmd.json {
        let mut buf = String::new();
        let sr_list: Vec<String> = sample_rates.iter().map(u32::to_string).collect();
        let _ = writeln!(buf, "{{");
        let _ = writeln!(
            buf,
            "  \"summary\": {{\"total\": {total}, \"passed\": {passed_count}, \"flagged\": {flagged_count}, \"errors\": {error_count}, \"sample_rates\": [{}], \"elapsed_secs\": {elapsed:.3}}},",
            sr_list.join(", ")
        );
        let _ = writeln!(buf, "  \"files\": [");
        for (i, (_, path, res)) in entries.iter().enumerate() {
            let comma = if i + 1 < entries.len() { "," } else { "" };
            let p_json = json_escape(&path.to_string_lossy());
            match res {
                AuditEntryResult::Ok(rep) => {
                    let status = if rep.passed { "pass" } else { "flagged" };
                    let issues_json: Vec<String> = rep
                        .issues
                        .iter()
                        .map(|iss| json_escape(iss.code()))
                        .collect();
                    let _ = writeln!(
                        buf,
                        "    {{\"path\": {p_json}, \"status\": \"{status}\", \"sample_rate\": {}, \"channels\": {}, \"bits_per_sample\": {}, \"frames\": {}, \"duration_secs\": {:.4}, \"integrated_lufs\": {}, \"true_peak_dbtp\": {}, \"peak_db\": {}, \"rms_db\": {}, \"dc_offset\": {:.6}, \"clipped_samples\": {}, \"issues\": [{}]}}{comma}",
                        rep.sample_rate,
                        rep.channels,
                        rep.bits_per_sample,
                        rep.frames,
                        rep.duration_secs,
                        json_f64(rep.integrated_lufs, 2),
                        json_f64(rep.true_peak_dbtp, 2),
                        json_f64(rep.peak_db, 2),
                        json_f64(rep.rms_db, 2),
                        rep.dc_offset,
                        rep.clipped_samples,
                        issues_json.join(", ")
                    );
                }
                AuditEntryResult::Err(err) => {
                    let _ = writeln!(
                        buf,
                        "    {{\"path\": {p_json}, \"status\": \"error\", \"issues\": [\"decode_error\"], \"error\": {}}}{comma}",
                        json_escape(err)
                    );
                }
            }
        }
        let _ = writeln!(buf, "  ]");
        let _ = writeln!(buf, "}}");
        if let Err(e) = out.write_all(buf.as_bytes()) {
            if e.kind() == ErrorKind::BrokenPipe {
                return Ok(CliOutcome::BrokenPipe);
            }
            return Err(format!("failed writing audit json: {e}"));
        }
    } else {
        for (_, path, res) in &entries {
            let line = match res {
                AuditEntryResult::Ok(rep) => {
                    let status = if rep.passed { "PASS" } else { "FLAG" };
                    let lufs_s = if rep.integrated_lufs.is_finite() {
                        format!("{:6.1} LUFS", rep.integrated_lufs)
                    } else {
                        "  -inf LUFS".to_string()
                    };
                    let tp_s = if rep.true_peak_dbtp.is_finite() {
                        format!("{:6.2} dBTP", rep.true_peak_dbtp)
                    } else {
                        "  -inf dBTP".to_string()
                    };
                    let issues_s = if rep.issues.is_empty() {
                        "ok".to_string()
                    } else {
                        rep.issues
                            .iter()
                            .map(|i| i.code())
                            .collect::<Vec<_>>()
                            .join(",")
                    };
                    format!(
                        "[{status}] {} | {}Hz {}ch {}bit | {lufs_s} | {tp_s} | dc={:.4} | clip={} | {issues_s}",
                        path.display(),
                        rep.sample_rate,
                        rep.channels,
                        rep.bits_per_sample,
                        rep.dc_offset,
                        rep.clipped_samples
                    )
                }
                AuditEntryResult::Err(err) => {
                    format!("[ERR ] {} | {err}", path.display())
                }
            };
            if let Err(e) = writeln!(out, "{line}") {
                if e.kind() == ErrorKind::BrokenPipe {
                    return Ok(CliOutcome::BrokenPipe);
                }
                return Err(format!("failed writing audit output: {e}"));
            }
        }
        if let Err(e) = writeln!(
            out,
            "unsetsox audit: total={total} passed={passed_count} flagged={flagged_count} errors={error_count} jobs={worker_count} elapsed={elapsed:.3}s"
        ) {
            if e.kind() == ErrorKind::BrokenPipe {
                return Ok(CliOutcome::BrokenPipe);
            }
            return Err(format!("failed writing audit summary: {e}"));
        }
    }

    if cmd.strict && (flagged_count > 0 || error_count > 0) {
        Ok(CliOutcome::AuditFailed)
    } else {
        Ok(CliOutcome::Ok)
    }
}

fn run() -> Result<CliOutcome, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--batch") {
        return run_batch(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("audit") {
        return run_audit(&args[1..]);
    }

    let cmd = parse_sox_args(args)?;
    if cmd.show_help {
        let mut out = io::stdout().lock();
        if let Err(e) = writeln!(
            out,
            "Usage: unsetsox [global-opts] ([in-opts] infile)+ [out-opts] outfile [effect [args]...]\n       unsetsox --batch <in_dir> <out_dir> [--jobs N] [--preset whisper|broadcast|sample] [--skip-existing] [out-opts] [effect [args]...]\n       unsetsox audit <path>... [--jobs N] [--json] [--strict] [--max-tp dBTP] [--max-dc V] [--silence-db dBFS] [--min-lufs L] [--max-lufs L]"
        ) {
            if e.kind() == ErrorKind::BrokenPipe {
                return Ok(CliOutcome::BrokenPipe);
            }
            return Err(format!("failed writing stdout: {e}"));
        }
        return Ok(CliOutcome::Ok);
    }

    // Fast O(1) constant-memory streaming path for regular single-input WAV/RF64 -> WAV/RF64
    if cmd.inputs.len() == 1
        && cmd.input_path.as_os_str() != "-"
        && cmd.output_path.as_os_str() != "-"
        && cmd.output_path.as_os_str() != "-n"
    {
        let effect_pairs: Vec<(String, Vec<String>)> = cmd
            .effects
            .iter()
            .map(|e| (e.name.clone(), e.args.clone()))
            .collect();
        if try_stream_wav_to_wav(
            &cmd.input_path,
            &cmd.input_opts,
            &cmd.output_path,
            &cmd.output_opts,
            &effect_pairs,
        )
        .map_err(|e| e.to_string())?
        {
            return Ok(CliOutcome::Ok);
        }
    }

    let mut decoded_buffers = Vec::with_capacity(cmd.inputs.len());
    let mut first_meta = None;
    for input in &cmd.inputs {
        let (meta, buf) = if input.path.as_os_str() == "-" {
            let mut raw = Vec::new();
            let mut limited = io::stdin().take(MAX_STDIN_BYTES + 1);
            limited
                .read_to_end(&mut raw)
                .map_err(|e| format!("failed reading stdin: {e}"))?;
            if (raw.len() as u64) > MAX_STDIN_BYTES {
                return Err(format!("stdin exceeds {MAX_STDIN_BYTES} byte safety limit"));
            }
            decode_bytes(&raw, &input.opts).map_err(|e| e.to_string())?
        } else {
            decode_file(&input.path, &input.opts).map_err(|e| e.to_string())?
        };
        if first_meta.is_none() {
            first_meta = Some(meta);
        }
        decoded_buffers.push(buf);
    }
    let in_meta = first_meta.ok_or_else(|| "missing input file".to_string())?;
    let buffer = if decoded_buffers.len() == 1 {
        decoded_buffers
            .into_iter()
            .next()
            .ok_or_else(|| "missing decoded buffer".to_string())?
    } else {
        combine_buffers(&decoded_buffers, cmd.combine_mode).map_err(|e| e.to_string())?
    };

    let mut chain = EffectChain::new();
    for spec in &cmd.effects {
        let eff = build_effect(&spec.name, &spec.args).map_err(|e| e.to_string())?;
        chain.push(eff);
    }

    let processed = chain.process_all(buffer).map_err(|e| e.to_string())?;
    let processed = apply_output_format_overrides(processed, &cmd.output_opts)?;

    let mut out_opts = cmd.output_opts.clone();
    if out_opts.bits_per_sample.is_none() {
        out_opts.bits_per_sample = Some(match in_meta.bits_per_sample {
            16 | 24 | 32 => in_meta.bits_per_sample,
            _ => 16,
        });
    }
    if out_opts.metadata_annotations.is_empty() {
        out_opts.metadata_annotations = in_meta.annotations;
    }
    if out_opts.aiff_extra_chunks.is_empty() {
        out_opts.aiff_extra_chunks = in_meta.aiff_extra_chunks;
    }

    if cmd.output_path.as_os_str() == "-n" {
        return Ok(CliOutcome::Ok);
    }

    if cmd.output_path.as_os_str() == "-" {
        if out_opts.file_format.is_none() {
            return Err("writing to stdout ('-') requires an explicit -t <format>".to_string());
        }
        let out_bytes = encode_bytes(&processed, &out_opts).map_err(|e| e.to_string())?;
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        if let Err(e) = handle.write_all(&out_bytes) {
            if e.kind() == ErrorKind::BrokenPipe {
                return Ok(CliOutcome::BrokenPipe);
            }
            return Err(format!("failed writing stdout: {e}"));
        }
        if let Err(e) = handle.flush() {
            if e.kind() == ErrorKind::BrokenPipe {
                return Ok(CliOutcome::BrokenPipe);
            }
            return Err(format!("failed flushing stdout: {e}"));
        }
        return Ok(CliOutcome::Ok);
    }

    encode_file(&cmd.output_path, &processed, &out_opts).map_err(|e| e.to_string())?;
    Ok(CliOutcome::Ok)
}

fn main() -> ExitCode {
    match run() {
        Ok(CliOutcome::Ok | CliOutcome::BrokenPipe) => ExitCode::SUCCESS,
        Ok(CliOutcome::BatchPartialFailure | CliOutcome::AuditFailed) => ExitCode::from(2),
        Err(err) => {
            let _ = writeln!(io::stderr(), "unsetsox FAIL: {err}");
            ExitCode::from(2)
        }
    }
}
