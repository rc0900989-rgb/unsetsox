#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use unsetsox_cli::parser::parse_sox_args;
use unsetsox_core::{build_effect, decode_file, encode_file, EffectChain};

/// Maximum bytes accepted from stdin to keep memory/disk bounded on untrusted pipes (256 MiB).
const MAX_STDIN_BYTES: u64 = 256 * 1024 * 1024;

fn unique_pipe_temp(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    env::temp_dir().join(format!(
        "unsetsox_pipe_{tag}_{}_{nanos}.tmp",
        std::process::id()
    ))
}

struct TempGuard(Option<PathBuf>);

impl Drop for TempGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

enum CliOutcome {
    Ok,
    BrokenPipe,
}

fn run() -> Result<CliOutcome, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = parse_sox_args(args)?;
    if cmd.show_help {
        let mut out = io::stdout().lock();
        if let Err(e) = writeln!(
            out,
            "Usage: unsetsox [global-opts] [in-opts] infile [out-opts] outfile [effect [args]...]"
        ) {
            if e.kind() == ErrorKind::BrokenPipe {
                return Ok(CliOutcome::BrokenPipe);
            }
            return Err(format!("failed writing stdout: {e}"));
        }
        return Ok(CliOutcome::Ok);
    }

    let mut in_guard = TempGuard(None);
    let effective_in = if cmd.input_path.as_os_str() == "-" {
        if cmd.input_opts.file_format.is_none() {
            return Err("reading from stdin ('-') requires an explicit -t <format>".to_string());
        }
        let tmp_in = unique_pipe_temp("in");
        in_guard.0 = Some(tmp_in.clone());
        let mut f = File::create(&tmp_in).map_err(|e| format!("stdin temp create failed: {e}"))?;
        let mut limited = io::stdin().take(MAX_STDIN_BYTES + 1);
        let copied =
            io::copy(&mut limited, &mut f).map_err(|e| format!("failed reading stdin: {e}"))?;
        if copied > MAX_STDIN_BYTES {
            return Err(format!("stdin exceeds {MAX_STDIN_BYTES} byte safety limit"));
        }
        tmp_in
    } else {
        cmd.input_path.clone()
    };

    let (in_meta, buffer) =
        decode_file(&effective_in, &cmd.input_opts).map_err(|e| e.to_string())?;

    let mut chain = EffectChain::new();
    for spec in &cmd.effects {
        let eff = build_effect(&spec.name, &spec.args).map_err(|e| e.to_string())?;
        chain.push(eff);
    }

    let processed = chain.process_all(buffer).map_err(|e| e.to_string())?;

    let mut out_opts = cmd.output_opts.clone();
    if out_opts.bits_per_sample.is_none() {
        out_opts.bits_per_sample = Some(match in_meta.bits_per_sample {
            16 | 24 | 32 => in_meta.bits_per_sample,
            _ => 16,
        });
    }

    if cmd.output_path.as_os_str() == "-n" {
        return Ok(CliOutcome::Ok);
    }

    if cmd.output_path.as_os_str() == "-" {
        if out_opts.file_format.is_none() {
            return Err("writing to stdout ('-') requires an explicit -t <format>".to_string());
        }
        let tmp_out = unique_pipe_temp("out");
        let _out_guard = TempGuard(Some(tmp_out.clone()));
        encode_file(&tmp_out, &processed, &out_opts).map_err(|e| e.to_string())?;
        let mut f = File::open(&tmp_out).map_err(|e| format!("stdout temp read failed: {e}"))?;
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        if let Err(e) = io::copy(&mut f, &mut handle) {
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
        Err(err) => {
            let _ = writeln!(io::stderr(), "unsetsox FAIL: {err}");
            ExitCode::from(2)
        }
    }
}
