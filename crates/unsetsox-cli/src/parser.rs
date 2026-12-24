//! Position-sensitive state-machine CLI parser for `unsetsox` (`AGENTS.md` §2.2).
//!
//! Grammar:
//! `[global-opts] [in-opts] infile [out-opts] outfile [effect [args]...]`

use std::path::PathBuf;

use unsetsox_core::{Encoding, Endianness, FileFormat, FileFormatOptions};

/// A single effect invocation parsed in argv order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectSpec {
    pub name: String,
    pub args: Vec<String>,
}

/// Complete parsed `unsetsox` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoxCommand {
    pub no_dither: bool,
    pub verbosity: Option<u8>,
    pub show_help: bool,
    pub input_opts: FileFormatOptions,
    pub input_path: PathBuf,
    pub output_opts: FileFormatOptions,
    pub output_path: PathBuf,
    pub effects: Vec<EffectSpec>,
}

/// Parsed multi-threaded directory batch command (`unsetsox --batch ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchCommand {
    pub in_dir: PathBuf,
    pub out_dir: PathBuf,
    pub jobs: Option<usize>,
    pub no_dither: bool,
    pub output_opts: FileFormatOptions,
    pub effects: Vec<EffectSpec>,
}

const KNOWN_EFFECTS: &[&str] = &[
    "trim",
    "pad",
    "gain",
    "channels",
    "remix",
    "rate",
    "silence",
    "fade",
    "highpass",
    "lowpass",
    "equalizer",
    "stats",
    "norm",
    "loudnorm",
    "reverb",
    "chorus",
    "flanger",
    "synth",
    "spectrogram",
    "dither",
    "tempo",
    "pitch",
    "bend",
    "ladspa",
];

fn is_effect_name(token: &str) -> bool {
    KNOWN_EFFECTS.contains(&token)
}

fn parse_format_opt(
    flag: &str,
    iter: &mut std::vec::IntoIter<String>,
    opts: &mut FileFormatOptions,
) -> std::result::Result<bool, String> {
    match flag {
        "-t" | "--type" => {
            let v = iter
                .next()
                .ok_or_else(|| format!("option {flag} requires a format argument"))?;
            opts.file_format = Some(FileFormat::from_sox_name(&v).map_err(|e| e.to_string())?);
            Ok(true)
        }
        "-r" | "--rate" => {
            let v = iter
                .next()
                .ok_or_else(|| format!("option {flag} requires a sample rate"))?;
            let sr: u32 = v
                .parse()
                .map_err(|_| format!("invalid sample rate '{v}' for {flag}"))?;
            opts.sample_rate = Some(sr);
            Ok(true)
        }
        "-c" | "--channels" => {
            let v = iter
                .next()
                .ok_or_else(|| format!("option {flag} requires a channel count"))?;
            let ch: u32 = v
                .parse()
                .map_err(|_| format!("invalid channel count '{v}' for {flag}"))?;
            opts.channels = Some(ch);
            Ok(true)
        }
        "-b" | "--bits" => {
            let v = iter
                .next()
                .ok_or_else(|| format!("option {flag} requires a bit depth"))?;
            let bps: u32 = v
                .parse()
                .map_err(|_| format!("invalid bit depth '{v}' for {flag}"))?;
            opts.bits_per_sample = Some(bps);
            Ok(true)
        }
        "-e" | "--encoding" => {
            let v = iter
                .next()
                .ok_or_else(|| format!("option {flag} requires an encoding name"))?;
            opts.encoding = Some(Encoding::from_sox_name(&v).map_err(|e| e.to_string())?);
            Ok(true)
        }
        "-L" | "--endian-little" => {
            opts.endianness = Some(Endianness::Little);
            Ok(true)
        }
        "-B" | "--endian-big" => {
            opts.endianness = Some(Endianness::Big);
            Ok(true)
        }
        "-x" | "--reverse-bytes" => Err("byte-swap flag -x is not yet supported in M2".to_string()),
        _ => Ok(false),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    GlobalOrInOpts,
    OutOpts,
    Effects,
}

/// Parses `unsetsox` argv strictly respecting flag position.
pub fn parse_sox_args<I, S>(args: I) -> std::result::Result<SoxCommand, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut iter = raw.into_iter();

    let mut state = ParseState::GlobalOrInOpts;
    let mut no_dither = false;
    let mut verbosity = None;
    let mut show_help = false;
    let mut input_opts = FileFormatOptions::default();
    let mut output_opts = FileFormatOptions::default();
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut effects: Vec<EffectSpec> = Vec::new();
    let mut end_of_flags = false;

    while let Some(tok) = iter.next() {
        if state == ParseState::GlobalOrInOpts {
            if !end_of_flags && (tok == "-h" || tok == "--help") {
                show_help = true;
                break;
            }
            if !end_of_flags && tok == "--" {
                end_of_flags = true;
                continue;
            }
            if !end_of_flags && (tok == "-D" || tok == "--no-dither") {
                no_dither = true;
                continue;
            }
            if !end_of_flags && (tok == "-q" || tok == "-S" || tok == "--no-show-progress") {
                continue;
            }
            if !end_of_flags && tok.starts_with("-V") {
                let rest = &tok[2..];
                if rest.is_empty() {
                    verbosity = Some(2);
                } else {
                    verbosity = rest.parse::<u8>().ok().or(Some(2));
                }
                continue;
            }
            if !end_of_flags && parse_format_opt(&tok, &mut iter, &mut input_opts)? {
                continue;
            }
            if !end_of_flags && tok.starts_with('-') && tok != "-" {
                return Err(format!("unknown global/input option: '{tok}'"));
            }
            input_path = Some(PathBuf::from(tok));
            state = ParseState::OutOpts;
            continue;
        }

        if state == ParseState::OutOpts {
            if !end_of_flags && tok == "--" {
                end_of_flags = true;
                continue;
            }
            if !end_of_flags && (tok == "-D" || tok == "--no-dither") {
                no_dither = true;
                continue;
            }
            if !end_of_flags && parse_format_opt(&tok, &mut iter, &mut output_opts)? {
                continue;
            }
            if !end_of_flags && tok.starts_with('-') && tok != "-" && tok != "-n" {
                return Err(format!("unknown output option: '{tok}'"));
            }
            output_path = Some(PathBuf::from(tok));
            state = ParseState::Effects;
            continue;
        }

        // Effects state: collect ordered effect specs (separated by known effect names or `:`)
        if tok == ":" {
            continue;
        }
        if effects.is_empty() || is_effect_name(&tok) {
            effects.push(EffectSpec {
                name: tok,
                args: Vec::new(),
            });
        } else if let Some(last) = effects.last_mut() {
            last.args.push(tok);
        }
    }

    if show_help {
        return Ok(SoxCommand {
            no_dither,
            verbosity,
            show_help: true,
            input_opts,
            input_path: PathBuf::new(),
            output_opts,
            output_path: PathBuf::new(),
            effects,
        });
    }

    let input_path = input_path.ok_or_else(|| "missing input file".to_string())?;
    let output_path = output_path.ok_or_else(|| "missing output file".to_string())?;

    Ok(SoxCommand {
        no_dither,
        verbosity,
        show_help: false,
        input_opts,
        input_path,
        output_opts,
        output_path,
        effects,
    })
}

/// Parses `unsetsox --batch <in_dir> <out_dir> [--jobs N] [out-opts] [effects...]`,
/// receiving the tokens after `--batch`.
pub fn parse_batch_args<I, S>(args: I) -> std::result::Result<BatchCommand, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut iter = raw.into_iter();

    let mut in_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut jobs: Option<usize> = None;
    let mut no_dither = false;
    let mut output_opts = FileFormatOptions::default();
    let mut effects: Vec<EffectSpec> = Vec::new();
    let mut in_effects = false;

    while let Some(tok) = iter.next() {
        if !in_effects {
            if tok == "--jobs" || tok == "-j" {
                let v = iter
                    .next()
                    .ok_or_else(|| format!("option {tok} requires a positive integer"))?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid worker count '{v}' for {tok}"))?;
                if n == 0 {
                    return Err(format!("option {tok} must be >= 1"));
                }
                jobs = Some(n);
                continue;
            }
            if let Some(v) = tok.strip_prefix("--jobs=") {
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid worker count '{v}' for --jobs"))?;
                if n == 0 {
                    return Err("option --jobs must be >= 1".to_string());
                }
                jobs = Some(n);
                continue;
            }
            if tok == "-D" || tok == "--no-dither" {
                no_dither = true;
                continue;
            }
            if in_dir.is_none() {
                if tok.starts_with('-') {
                    return Err(format!("unknown batch option before <in_dir>: '{tok}'"));
                }
                in_dir = Some(PathBuf::from(tok));
                continue;
            }
            if out_dir.is_none() {
                if tok.starts_with('-') {
                    return Err(format!("unknown batch option before <out_dir>: '{tok}'"));
                }
                out_dir = Some(PathBuf::from(tok));
                continue;
            }
            if parse_format_opt(&tok, &mut iter, &mut output_opts)? {
                continue;
            }
            if tok.starts_with('-') {
                return Err(format!("unknown batch output option: '{tok}'"));
            }
            in_effects = true;
        }

        if tok == ":" {
            continue;
        }
        if effects.is_empty() || is_effect_name(&tok) {
            effects.push(EffectSpec {
                name: tok,
                args: Vec::new(),
            });
        } else if let Some(last) = effects.last_mut() {
            last.args.push(tok);
        }
    }

    let in_dir = in_dir.ok_or_else(|| {
        "missing <in_dir>: Usage: unsetsox --batch <in_dir> <out_dir> [--jobs N] [out-opts] [effects...]"
            .to_string()
    })?;
    let out_dir = out_dir.ok_or_else(|| {
        "missing <out_dir>: Usage: unsetsox --batch <in_dir> <out_dir> [--jobs N] [out-opts] [effects...]"
            .to_string()
    })?;

    Ok(BatchCommand {
        in_dir,
        out_dir,
        jobs,
        no_dither,
        output_opts,
        effects,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binds_in_opts_and_out_opts_separately() {
        let cmd = match parse_sox_args([
            "-D",
            "-t",
            "raw",
            "-r",
            "48000",
            "-c",
            "2",
            "-b",
            "16",
            "-e",
            "signed-integer",
            "-L",
            "in.raw",
            "-b",
            "24",
            "-B",
            "out.aiff",
            "trim",
            "100s",
            "500s",
            "gain",
            "-3",
        ]) {
            Ok(c) => c,
            Err(e) => {
                assert!(e.is_empty(), "parse failed: {e}");
                return;
            }
        };

        assert!(cmd.no_dither);
        assert_eq!(cmd.input_opts.file_format, Some(FileFormat::Raw));
        assert_eq!(cmd.input_opts.sample_rate, Some(48_000));
        assert_eq!(cmd.input_opts.bits_per_sample, Some(16));
        assert_eq!(cmd.input_opts.endianness, Some(Endianness::Little));
        assert_eq!(cmd.output_opts.bits_per_sample, Some(24));
        assert_eq!(cmd.output_opts.endianness, Some(Endianness::Big));
        assert_eq!(cmd.effects.len(), 2);
        assert_eq!(cmd.effects[0].name, "trim");
        assert_eq!(cmd.effects[0].args, vec!["100s", "500s"]);
        assert_eq!(cmd.effects[1].name, "gain");
        assert_eq!(cmd.effects[1].args, vec!["-3"]);
    }

    #[test]
    fn allows_negative_gain_and_remix_args() {
        let cmd = match parse_sox_args(["in.wav", "out.wav", "remix", "-a", "1,2", "gain", "-6.5"])
        {
            Ok(c) => c,
            Err(e) => {
                assert!(e.is_empty(), "parse failed: {e}");
                return;
            }
        };
        assert_eq!(cmd.effects.len(), 2);
        assert_eq!(cmd.effects[0].args, vec!["-a", "1,2"]);
        assert_eq!(cmd.effects[1].args, vec!["-6.5"]);
    }
}
