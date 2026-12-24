//! `unsetsoxi` — SoX-compatible metadata inspector (M2: WAV, FLAC, AIFF, RAW).

use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use unsetsox_core::{
    inspect_file, AudioMetadata, Encoding, Endianness, FileFormat, FileFormatOptions,
};

/// Individual `soxi` output fields selected by short flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoxiField {
    FileType,
    SampleRate,
    Channels,
    Samples,
    Duration,
    DurationSeconds,
    BitsPerSample,
    BitRate,
    Precision,
    Encoding,
    Annotations,
}

/// Parsed command-line options for `unsetsoxi`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoxiArgs {
    /// Original `soxi` treats field flags as mutually overriding (last flag wins).
    pub field: Option<SoxiField>,
    pub verbosity: Option<u8>,
    pub show_help: bool,
    pub json: bool,
    pub format_opts: FileFormatOptions,
    pub files: Vec<PathBuf>,
}

/// Hand-written `soxi` argument scanner supporting combined short flags,
/// `-V[n]`, `--`, format hints (`-t -r -c -b -e -L -B`), and multi-file invocation.
pub fn parse_args<I, S>(args: I) -> std::result::Result<SoxiArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut iter = raw.into_iter();
    let mut field = None;
    let mut verbosity = None;
    let mut show_help = false;
    let mut json = false;
    let mut format_opts = FileFormatOptions::default();
    let mut files = Vec::new();
    let mut end_of_flags = false;

    while let Some(arg) = iter.next() {
        if end_of_flags {
            files.push(PathBuf::from(arg));
            continue;
        }
        if arg == "--" {
            end_of_flags = true;
            continue;
        }
        if arg == "--help" || arg == "-h" {
            show_help = true;
            continue;
        }
        if arg == "--json" {
            json = true;
            continue;
        }
        if arg.as_str() == "-T" {
            let v = iter
                .next()
                .ok_or_else(|| "option -T requires a format argument".to_string())?;
            format_opts.file_format =
                Some(FileFormat::from_sox_name(&v).map_err(|e| e.to_string())?);
            continue;
        }
        if let Some(short) = arg.strip_prefix('-') {
            if short.is_empty() {
                files.push(PathBuf::from(arg));
                continue;
            }
            let bytes = short.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                match bytes[i] {
                    b't' => field = Some(SoxiField::FileType),
                    b'r' => field = Some(SoxiField::SampleRate),
                    b'c' => field = Some(SoxiField::Channels),
                    b's' => field = Some(SoxiField::Samples),
                    b'd' => field = Some(SoxiField::Duration),
                    b'D' => field = Some(SoxiField::DurationSeconds),
                    b'b' => field = Some(SoxiField::BitsPerSample),
                    b'B' => field = Some(SoxiField::BitRate),
                    b'p' => field = Some(SoxiField::Precision),
                    b'e' => field = Some(SoxiField::Encoding),
                    b'a' => field = Some(SoxiField::Annotations),
                    b'L' => format_opts.endianness = Some(Endianness::Little),
                    b'V' => {
                        if let Some(&next) = bytes.get(i + 1) {
                            if next.is_ascii_digit() {
                                verbosity = Some(next - b'0');
                                i += 1;
                            } else {
                                verbosity = Some(2);
                            }
                        } else {
                            verbosity = Some(2);
                        }
                    }
                    other => {
                        return Err(format!("invalid option: -{}", other as char));
                    }
                }
                i += 1;
            }
            continue;
        }

        files.push(PathBuf::from(arg));
    }

    Ok(SoxiArgs {
        field,
        verbosity,
        show_help,
        json,
        format_opts,
        files,
    })
}

/// Formats a byte or bit-rate value using SoX's 3-significant-figure SI suffix.
#[must_use]
pub fn format_sig_figs(value: f64) -> String {
    let (scaled, suffix) = if value >= 1_000_000_000.0 {
        (value / 1_000_000_000.0, "G")
    } else if value >= 1_000_000.0 {
        (value / 1_000_000.0, "M")
    } else if value >= 1_000.0 {
        (value / 1_000.0, "k")
    } else {
        return format!("{value:.0}");
    };

    if scaled >= 100.0 {
        format!("{scaled:.0}{suffix}")
    } else if scaled >= 10.0 {
        format!("{scaled:.1}{suffix}")
    } else {
        format!("{scaled:.2}{suffix}")
    }
}

/// Formats duration in `HH:MM:SS.cc` matching original `soxi -d`.
#[must_use]
pub fn format_duration_hms(frames: u64, sample_rate: u32) -> String {
    if sample_rate == 0 {
        return "00:00:00.00".to_string();
    }
    format_seconds_hms((frames as f64) / f64::from(sample_rate))
}

fn format_seconds_hms(total_seconds: f64) -> String {
    let total_centis = (total_seconds * 100.0).round() as u64;
    let centis = total_centis % 100;
    let whole_secs = total_centis / 100;
    let secs = whole_secs % 60;
    let mins = (whole_secs / 60) % 60;
    let hours = whole_secs / 3600;
    format!("{hours:02}:{mins:02}:{secs:02}.{centis:02}")
}

/// Formats duration in seconds matching original `soxi -D`.
#[must_use]
pub fn format_duration_seconds(frames: u64, sample_rate: u32) -> String {
    if sample_rate == 0 {
        return "0.000000".to_string();
    }
    let secs = (frames as f64) / f64::from(sample_rate);
    format!("{secs:.6}")
}

fn compute_bitrate_bps(meta: &AudioMetadata) -> f64 {
    match meta.total_frames {
        Some(frames) if frames > 0 && meta.sample_rate > 0 => {
            let duration = (frames as f64) / f64::from(meta.sample_rate);
            (meta.file_size as f64) * 8.0 / duration
        }
        _ => {
            f64::from(meta.sample_rate) * f64::from(meta.channels) * f64::from(meta.bits_per_sample)
        }
    }
}

fn format_cdda_sectors(frames: u64, sample_rate: u32) -> String {
    if sample_rate == 0 {
        return "~ 0 CDDA sectors".to_string();
    }
    let sectors = (frames as f64) * 75.0 / f64::from(sample_rate);
    let op = if sample_rate == 44_100 { '=' } else { '~' };
    let rounded = sectors.round();
    if (sectors - rounded).abs() < 1e-6 {
        format!("{op} {rounded:.0} CDDA sectors")
    } else {
        let mut s = format!("{sectors:.2}");
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
        format!("{op} {s} CDDA sectors")
    }
}

/// Renders a single `soxi` field value.
#[must_use]
pub fn format_field(field: SoxiField, meta: &AudioMetadata) -> String {
    match field {
        SoxiField::FileType => meta.file_format.as_sox_name().to_string(),
        SoxiField::SampleRate => meta.sample_rate.to_string(),
        SoxiField::Channels => meta.channels.to_string(),
        SoxiField::Samples => meta.total_frames.unwrap_or(0).to_string(),
        SoxiField::Duration => {
            format_duration_hms(meta.total_frames.unwrap_or(0), meta.sample_rate)
        }
        SoxiField::DurationSeconds => {
            format_duration_seconds(meta.total_frames.unwrap_or(0), meta.sample_rate)
        }
        SoxiField::BitsPerSample => meta.bits_per_sample.to_string(),
        SoxiField::BitRate => format_sig_figs(compute_bitrate_bps(meta)),
        SoxiField::Precision => meta.precision_bits.to_string(),
        SoxiField::Encoding => meta.encoding.as_soxi_name().to_string(),
        SoxiField::Annotations => meta
            .annotations
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// Renders the default multi-line summary matching `soxi <file>`.
#[must_use]
pub fn format_summary(path: &Path, meta: &AudioMetadata) -> String {
    let frames = meta.total_frames.unwrap_or(0);
    let hms = format_duration_hms(frames, meta.sample_rate);
    let cdda = format_cdda_sectors(frames, meta.sample_rate);
    let file_size = format_sig_figs(meta.file_size as f64);
    let bit_rate = format_sig_figs(compute_bitrate_bps(meta));

    let enc_line = match meta.encoding {
        Encoding::Flac => format!("{}-bit FLAC", meta.bits_per_sample),
        Encoding::Alac => format!("{}-bit ALAC", meta.bits_per_sample),
        Encoding::Mp3 | Encoding::Vorbis | Encoding::Aac => {
            meta.encoding.as_soxi_name().to_string()
        }
        other => format!("{}-bit {}", meta.bits_per_sample, other.as_soxi_name()),
    };

    let mut lines = vec![
        format!("Input File     : '{}'", path.display()),
        format!("Channels       : {}", meta.channels),
        format!("Sample Rate    : {}", meta.sample_rate),
        format!("Precision      : {}-bit", meta.precision_bits),
        format!("Duration       : {hms} = {frames} samples {cdda}"),
        format!("File Size      : {file_size}"),
        format!("Bit Rate       : {bit_rate}"),
        format!("Sample Encoding: {enc_line}"),
    ];

    if !meta.annotations.is_empty() {
        for (idx, (k, v)) in meta.annotations.iter().enumerate() {
            if idx == 0 {
                lines.push(format!("Comments       : {k}={v}"));
            } else {
                lines.push(format!("                 {k}={v}"));
            }
        }
    }

    lines.join("\n")
}

/// RFC 8259 JSON string escaping (zero external dependencies).
fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats a single file's metadata as a structured JSON object (`unsetsoxi --json`).
#[must_use]
pub fn format_json_object(path: &Path, meta: &AudioMetadata) -> String {
    let samples = meta.total_frames.unwrap_or(0);
    let duration_secs = if meta.sample_rate > 0 {
        (samples as f64) / f64::from(meta.sample_rate)
    } else {
        0.0
    };
    let bitrate = compute_bitrate_bps(meta).round() as u64;
    let path_str = path.to_string_lossy();
    format!(
        "{{\n  \"path\": {},\n  \"format\": {},\n  \"sample_rate\": {},\n  \"channels\": {},\n  \"bits_per_sample\": {},\n  \"samples\": {},\n  \"duration_secs\": {:.6},\n  \"bitrate\": {},\n  \"encoding\": {}\n}}",
        json_escape(&path_str),
        json_escape(meta.file_format.as_sox_name()),
        meta.sample_rate,
        meta.channels,
        meta.bits_per_sample,
        samples,
        duration_secs,
        bitrate,
        json_escape(meta.encoding.as_soxi_name()),
    )
}

/// Writes a line to stdout without panicking on `BrokenPipe` (`EPIPE`).
/// Returns `Ok(false)` if downstream closed the pipe.
fn write_stdout_line(line: &str) -> io::Result<bool> {
    let mut out = io::stdout().lock();
    match writeln!(out, "{line}") {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(false),
        Err(e) => Err(e),
    }
}

/// Entry point for the `unsetsoxi` binary.
pub fn run<I, S>(args: I) -> ExitCode
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let parsed = match parse_args(args) {
        Ok(a) => a,
        Err(err) => {
            let _ = writeln!(io::stderr(), "unsetsoxi FAIL soxi: {err}");
            return ExitCode::from(1);
        }
    };

    if parsed.show_help {
        let _ = write_stdout_line(
            "Usage: unsetsoxi [--json] [-V[0-6]] [-t|-r|-c|-s|-d|-D|-b|-B|-p|-e|-a] infile1 [...]",
        );
        return ExitCode::SUCCESS;
    }

    if parsed.files.is_empty() {
        let _ = writeln!(
            io::stderr(),
            "unsetsoxi FAIL soxi: no input files specified"
        );
        return ExitCode::from(1);
    }

    if parsed.json {
        let mut failed = false;
        let mut items = Vec::with_capacity(parsed.files.len());
        for path in &parsed.files {
            match inspect_file(path, &parsed.format_opts) {
                Ok(meta) => items.push(format_json_object(path, &meta)),
                Err(err) => {
                    let _ = writeln!(
                        io::stderr(),
                        "unsetsoxi FAIL formats: can't open input file '{}': {err}",
                        path.display()
                    );
                    failed = true;
                }
            }
        }
        let payload = if parsed.files.len() == 1 {
            items.into_iter().next().unwrap_or_default()
        } else {
            let indented: Vec<String> = items
                .into_iter()
                .map(|obj| {
                    obj.lines()
                        .map(|l| format!("  {l}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .collect();
            if indented.is_empty() {
                "[]".to_string()
            } else {
                format!("[\n{}\n]", indented.join(",\n"))
            }
        };
        if !payload.is_empty() {
            match write_stdout_line(&payload) {
                Ok(true) => {}
                Ok(false) => return ExitCode::SUCCESS,
                Err(e) => {
                    let _ = writeln!(io::stderr(), "unsetsoxi FAIL stdout: {e}");
                    return ExitCode::from(2);
                }
            }
        }
        return if failed {
            ExitCode::from(2)
        } else {
            ExitCode::SUCCESS
        };
    }

    let mut failed = false;
    let mut total_duration_secs = 0.0_f64;
    let mut succeeded_count = 0usize;

    for path in &parsed.files {
        match inspect_file(path, &parsed.format_opts) {
            Ok(meta) => {
                succeeded_count += 1;
                if let (Some(frames), sr) = (meta.total_frames, meta.sample_rate) {
                    if sr > 0 {
                        total_duration_secs += (frames as f64) / f64::from(sr);
                    }
                }
                let write_res = match parsed.field {
                    None => write_stdout_line(&format!("\n{}\n", format_summary(path, &meta))),
                    Some(field) => {
                        let rendered = format_field(field, &meta);
                        if field == SoxiField::Annotations && rendered.is_empty() {
                            continue;
                        }
                        write_stdout_line(&rendered)
                    }
                };
                match write_res {
                    Ok(true) => {}
                    Ok(false) => return ExitCode::SUCCESS,
                    Err(e) => {
                        let _ = writeln!(io::stderr(), "unsetsoxi FAIL stdout: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            Err(err) => {
                let _ = writeln!(
                    io::stderr(),
                    "unsetsoxi FAIL formats: can't open input file '{}': {err}",
                    path.display()
                );
                failed = true;
            }
        }
    }

    if parsed.field.is_none() && parsed.files.len() > 1 && succeeded_count == parsed.files.len() {
        let line = format!(
            "Total Duration of {} files: {}",
            parsed.files.len(),
            format_seconds_hms(total_duration_secs)
        );
        if let Err(e) = write_stdout_line(&line) {
            let _ = writeln!(io::stderr(), "unsetsoxi FAIL stdout: {e}");
            return ExitCode::from(2);
        }
    }

    if failed {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    }
}
