//! Position-sensitive state-machine CLI parser for `unsetsox` (`AGENTS.md` §2.2).
//!
//! Grammar:
//! `[global-opts] [in-opts] infile [out-opts] outfile [effect [args]...]`

use std::path::PathBuf;

use unsetsox_core::{
    AuditThresholds, CombineMode, Encoding, Endianness, FileFormat, FileFormatOptions,
};

/// A single effect invocation parsed in argv order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectSpec {
    pub name: String,
    pub args: Vec<String>,
}

/// A single input file with its preceding per-file format options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputFileSpec {
    pub opts: FileFormatOptions,
    pub path: PathBuf,
}

/// Complete parsed `unsetsox` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoxCommand {
    pub no_dither: bool,
    pub verbosity: Option<u8>,
    pub show_help: bool,
    pub combine_mode: CombineMode,
    pub inputs: Vec<InputFileSpec>,
    pub input_opts: FileFormatOptions,
    pub input_path: PathBuf,
    pub output_opts: FileFormatOptions,
    pub output_path: PathBuf,
    pub effects: Vec<EffectSpec>,
}

/// Built-in production presets for `unsetsox --batch --preset <name>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchPreset {
    /// 16 kHz mono 16-bit WAV + 80 Hz highpass (Whisper / ASR / speech ML).
    Whisper,
    /// 48 kHz 24-bit + EBU R128 loudnorm (-14.0 LUFS, -1.0 dBTP).
    Broadcast,
    /// 48 kHz 24-bit WAV + 20 Hz highpass + trim leading/trailing silence + -1 dBFS norm.
    Sample,
}

impl BatchPreset {
    pub fn parse(name: &str) -> std::result::Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "whisper" | "asr" => Ok(Self::Whisper),
            "broadcast" | "podcast" => Ok(Self::Broadcast),
            "sample" | "oneshot" => Ok(Self::Sample),
            other => Err(format!(
                "unknown preset '{other}'; expected 'whisper', 'broadcast', or 'sample'"
            )),
        }
    }

    fn apply(self, out_opts: &mut FileFormatOptions, user_effects: &mut Vec<EffectSpec>) {
        let eff = |name: &str, args: &[&str]| EffectSpec {
            name: name.to_string(),
            args: args.iter().map(|s| (*s).to_string()).collect(),
        };
        let mut preset_effects = match self {
            Self::Whisper => {
                out_opts.file_format.get_or_insert(FileFormat::Wav);
                out_opts.sample_rate.get_or_insert(16_000);
                out_opts.channels.get_or_insert(1);
                out_opts.bits_per_sample.get_or_insert(16);
                vec![eff("highpass", &["80"])]
            }
            Self::Broadcast => {
                out_opts.sample_rate.get_or_insert(48_000);
                out_opts.bits_per_sample.get_or_insert(24);
                vec![eff("loudnorm", &["-14.0", "-1.0"])]
            }
            Self::Sample => {
                out_opts.file_format.get_or_insert(FileFormat::Wav);
                out_opts.sample_rate.get_or_insert(48_000);
                out_opts.bits_per_sample.get_or_insert(24);
                vec![
                    eff("highpass", &["20"]),
                    eff("silence", &["1", "0.002", "0.1%"]),
                    eff("reverse", &[]),
                    eff("silence", &["1", "0.002", "0.1%"]),
                    eff("reverse", &[]),
                    eff("norm", &["-1"]),
                ]
            }
        };
        preset_effects.append(user_effects);
        *user_effects = preset_effects;
    }
}

/// Parsed multi-threaded directory batch command (`unsetsox --batch ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchCommand {
    pub in_dir: PathBuf,
    pub out_dir: PathBuf,
    pub jobs: Option<usize>,
    pub no_dither: bool,
    pub skip_existing: bool,
    pub preset: Option<BatchPreset>,
    pub output_opts: FileFormatOptions,
    pub effects: Vec<EffectSpec>,
}

/// Parsed multi-threaded audio quality audit command (`unsetsox audit ...`).
#[derive(Debug, Clone, PartialEq)]
pub struct AuditCommand {
    pub paths: Vec<PathBuf>,
    pub jobs: Option<usize>,
    pub json: bool,
    pub strict: bool,
    pub thresholds: AuditThresholds,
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
    "dcshift",
    "compand",
    "speed",
    "tempo",
    "pitch",
    "reverse",
    "vol",
    "bend",
    "ladspa",
];

fn is_effect_name(token: &str) -> bool {
    KNOWN_EFFECTS.contains(&token)
}

fn looks_like_file_path(token: &str) -> bool {
    token == "-"
        || token == "-n"
        || token.contains('.')
        || token.contains('/')
        || token.contains('\\')
        || std::path::Path::new(token).exists()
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

/// Parses `unsetsox` argv strictly respecting flag position and multi-input synthesis
/// (`[global-opts] ([in-opts] infile)+ [out-opts] outfile [effect [args]...]`).
pub fn parse_sox_args<I, S>(args: I) -> std::result::Result<SoxCommand, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut iter = raw.into_iter();

    let mut in_effects = false;
    let mut no_dither = false;
    let mut verbosity = None;
    let mut show_help = false;
    let mut combine_mode = CombineMode::Concatenate;
    let mut pending_opts = FileFormatOptions::default();
    let mut has_pending_opts = false;
    let mut files: Vec<InputFileSpec> = Vec::new();
    let mut effects: Vec<EffectSpec> = Vec::new();
    let mut end_of_flags = false;

    while let Some(tok) = iter.next() {
        if !in_effects {
            if !end_of_flags && files.is_empty() && (tok == "-h" || tok == "--help") {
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
            if !end_of_flags
                && files.is_empty()
                && (tok == "-q" || tok == "-S" || tok == "--no-show-progress")
            {
                continue;
            }
            if !end_of_flags && files.is_empty() && tok == "-m" {
                combine_mode = CombineMode::Mix;
                continue;
            }
            if !end_of_flags && files.is_empty() && tok == "-M" {
                combine_mode = CombineMode::Merge;
                continue;
            }
            if !end_of_flags && files.is_empty() && tok == "--combine" {
                let v = iter
                    .next()
                    .ok_or_else(|| "option --combine requires a mode argument".to_string())?;
                combine_mode = CombineMode::from_sox_name(&v).map_err(|e| e.to_string())?;
                continue;
            }
            if !end_of_flags && files.is_empty() {
                if let Some(v) = tok.strip_prefix("--combine=") {
                    combine_mode = CombineMode::from_sox_name(v).map_err(|e| e.to_string())?;
                    continue;
                }
            }
            if !end_of_flags && files.is_empty() && tok.starts_with("-V") {
                let rest = &tok[2..];
                if rest.is_empty() {
                    verbosity = Some(2);
                } else {
                    verbosity = rest.parse::<u8>().ok().or(Some(2));
                }
                continue;
            }
            if !end_of_flags && parse_format_opt(&tok, &mut iter, &mut pending_opts)? {
                has_pending_opts = true;
                continue;
            }
            if !end_of_flags && tok.starts_with('-') && tok != "-" && tok != "-n" {
                if files.is_empty() {
                    return Err(format!("unknown global/input option: '{tok}'"));
                }
                return Err(format!("unknown output option: '{tok}'"));
            }

            // Once we have at least 1 input + 1 output and no pending file options,
            // transition into Effects if this token is an effect name (or not a file path).
            if files.len() >= 2
                && !has_pending_opts
                && (is_effect_name(&tok) || !looks_like_file_path(&tok))
            {
                in_effects = true;
            } else {
                files.push(InputFileSpec {
                    opts: std::mem::take(&mut pending_opts),
                    path: PathBuf::from(tok),
                });
                has_pending_opts = false;
                continue;
            }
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
            combine_mode,
            inputs: Vec::new(),
            input_opts: FileFormatOptions::default(),
            input_path: PathBuf::new(),
            output_opts: FileFormatOptions::default(),
            output_path: PathBuf::new(),
            effects,
        });
    }

    if files.is_empty() {
        return Err("missing input file".to_string());
    }
    if files.len() < 2 {
        return Err("missing output file".to_string());
    }
    let output = files
        .pop()
        .ok_or_else(|| "missing output file".to_string())?;
    let first_input = files[0].clone();

    Ok(SoxCommand {
        no_dither,
        verbosity,
        show_help: false,
        combine_mode,
        inputs: files,
        input_opts: first_input.opts,
        input_path: first_input.path,
        output_opts: output.opts,
        output_path: output.path,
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
    let mut skip_existing = false;
    let mut preset: Option<BatchPreset> = None;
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
            if tok == "--preset" {
                let v = iter.next().ok_or_else(|| {
                    "option --preset requires a name (whisper|broadcast|sample)".to_string()
                })?;
                preset = Some(BatchPreset::parse(&v)?);
                continue;
            }
            if let Some(v) = tok.strip_prefix("--preset=") {
                preset = Some(BatchPreset::parse(v)?);
                continue;
            }
            if tok == "--skip-existing" {
                skip_existing = true;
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
        "missing <in_dir>: Usage: unsetsox --batch <in_dir> <out_dir> [--jobs N] [--preset whisper|broadcast|sample] [--skip-existing] [out-opts] [effects...]"
            .to_string()
    })?;
    let out_dir = out_dir.ok_or_else(|| {
        "missing <out_dir>: Usage: unsetsox --batch <in_dir> <out_dir> [--jobs N] [--preset whisper|broadcast|sample] [--skip-existing] [out-opts] [effects...]"
            .to_string()
    })?;

    if let Some(p) = preset {
        p.apply(&mut output_opts, &mut effects);
    }

    Ok(BatchCommand {
        in_dir,
        out_dir,
        jobs,
        no_dither,
        skip_existing,
        preset,
        output_opts,
        effects,
    })
}

/// Parses `unsetsox audit <path>... [--jobs N] [--json] [--strict] [--max-tp dBTP] [--max-dc V] [--silence-db dBFS] [--min-lufs L] [--max-lufs L]`,
/// receiving the tokens after `audit`.
pub fn parse_audit_args<I, S>(args: I) -> std::result::Result<AuditCommand, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut iter = raw.into_iter();

    let mut paths: Vec<PathBuf> = Vec::new();
    let mut jobs: Option<usize> = None;
    let mut json = false;
    let mut strict = false;
    let mut thresholds = AuditThresholds::default();

    let parse_f64_opt = |flag: &str, v: &str| -> std::result::Result<f64, String> {
        let n: f64 = v
            .parse()
            .map_err(|_| format!("invalid numeric value '{v}' for {flag}"))?;
        if !n.is_finite() {
            return Err(format!("value for {flag} must be finite"));
        }
        Ok(n)
    };

    while let Some(tok) = iter.next() {
        if tok == "--json" {
            json = true;
            continue;
        }
        if tok == "--strict" {
            strict = true;
            continue;
        }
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
        if tok == "--max-tp" {
            let v = iter
                .next()
                .ok_or_else(|| "option --max-tp requires a dBTP value".to_string())?;
            thresholds.max_true_peak_dbtp = parse_f64_opt("--max-tp", &v)?;
            continue;
        }
        if let Some(v) = tok.strip_prefix("--max-tp=") {
            thresholds.max_true_peak_dbtp = parse_f64_opt("--max-tp", v)?;
            continue;
        }
        if tok == "--max-dc" {
            let v = iter
                .next()
                .ok_or_else(|| "option --max-dc requires a value in [0, 1]".to_string())?;
            thresholds.max_dc_offset = parse_f64_opt("--max-dc", &v)?;
            continue;
        }
        if let Some(v) = tok.strip_prefix("--max-dc=") {
            thresholds.max_dc_offset = parse_f64_opt("--max-dc", v)?;
            continue;
        }
        if tok == "--silence-db" {
            let v = iter
                .next()
                .ok_or_else(|| "option --silence-db requires a dBFS value".to_string())?;
            thresholds.silence_rms_db = parse_f64_opt("--silence-db", &v)?;
            continue;
        }
        if let Some(v) = tok.strip_prefix("--silence-db=") {
            thresholds.silence_rms_db = parse_f64_opt("--silence-db", v)?;
            continue;
        }
        if tok == "--min-lufs" {
            let v = iter
                .next()
                .ok_or_else(|| "option --min-lufs requires a LUFS value".to_string())?;
            thresholds.min_lufs = Some(parse_f64_opt("--min-lufs", &v)?);
            continue;
        }
        if let Some(v) = tok.strip_prefix("--min-lufs=") {
            thresholds.min_lufs = Some(parse_f64_opt("--min-lufs", v)?);
            continue;
        }
        if tok == "--max-lufs" {
            let v = iter
                .next()
                .ok_or_else(|| "option --max-lufs requires a LUFS value".to_string())?;
            thresholds.max_lufs = Some(parse_f64_opt("--max-lufs", &v)?);
            continue;
        }
        if let Some(v) = tok.strip_prefix("--max-lufs=") {
            thresholds.max_lufs = Some(parse_f64_opt("--max-lufs", v)?);
            continue;
        }
        if tok.starts_with('-') {
            return Err(format!("unknown audit option: '{tok}'"));
        }
        paths.push(PathBuf::from(tok));
    }

    if paths.is_empty() {
        return Err(
            "missing <path>: Usage: unsetsox audit <path>... [--jobs N] [--json] [--strict] [--max-tp dBTP] [--max-dc V] [--silence-db dBFS]"
                .to_string(),
        );
    }

    Ok(AuditCommand {
        paths,
        jobs,
        json,
        strict,
        thresholds,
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
