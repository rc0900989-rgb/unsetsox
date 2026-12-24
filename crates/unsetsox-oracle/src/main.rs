#[allow(dead_code)]
#[path = "../../../corpus/synthetic/generator.rs"]
mod synthetic;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use synthetic::{SignalKind, SignalSpec, SplitMix64};
use unsetsox_core::{decode_file, FileFormatOptions};

const REPORT_FILE: &str = "ORACLE_REPORT.md";
const RANDOM_CASES_COUNT: usize = 1008;

struct OracleTools {
    sox: PathBuf,
    soxi: PathBuf,
    unsetsox: PathBuf,
    unsetsoxi: PathBuf,
}

#[derive(Debug)]
struct CaseResult {
    category: String,
    name: String,
    passed: bool,
    max_abs_err: Option<f64>,
    detail: String,
}

fn find_executable(env_var: &str, name: &str) -> Result<PathBuf, String> {
    if let Ok(explicit) = env::var(env_var) {
        let p = PathBuf::from(&explicit);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("{env_var}='{explicit}' does not exist"));
    }
    let path_var = env::var_os("PATH").ok_or_else(|| "PATH not set".to_string())?;
    let bin_name = if cfg!(windows) && !name.ends_with(".exe") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in env::split_paths(&path_var) {
        let full = dir.join(&bin_name);
        if full.is_file() {
            return Ok(full);
        }
    }
    Err(format!(
        "required system oracle '{name}' not found in PATH (refusing to skip or mock per AGENTS.md §2.3)"
    ))
}

fn find_sibling_bin(name: &str) -> Result<PathBuf, String> {
    let exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let bin_name = if cfg!(windows) && !name.ends_with(".exe") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    if let Some(dir) = exe.parent() {
        let cand = dir.join(&bin_name);
        if cand.is_file() {
            return Ok(cand);
        }
    }
    let fallback = PathBuf::from("target").join("release").join(&bin_name);
    if fallback.is_file() {
        return Ok(fallback);
    }
    Err(format!("built binary '{name}' not found"))
}

fn locate_tools() -> Result<OracleTools, String> {
    Ok(OracleTools {
        sox: find_executable("UNSETSOX_SYSTEM_SOX", "sox")?,
        soxi: find_executable("UNSETSOX_SYSTEM_SOXI", "soxi")?,
        unsetsox: find_sibling_bin("unsetsox")?,
        unsetsoxi: find_sibling_bin("unsetsoxi")?,
    })
}

fn run_version_probe(sox: &Path) -> Result<String, String> {
    let out = Command::new(sox)
        .arg("--version")
        .output()
        .map_err(|e| format!("failed to run sox --version: {e}"))?;
    if !out.status.success() {
        return Err("sox --version failed".to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn normalize_lines(raw: &str) -> String {
    raw.replace("\r\n", "\n")
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

fn run_soxi_diff(tools: &OracleTools, name: &str, args: &[&str]) -> CaseResult {
    let sys = match Command::new(&tools.soxi).args(args).output() {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: "inspect".to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("soxi spawn failed: {e}"),
            }
        }
    };
    let our = match Command::new(&tools.unsetsoxi).args(args).output() {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: "inspect".to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("unsetsoxi spawn failed: {e}"),
            }
        }
    };
    if sys.status.success() != our.status.success() {
        return CaseResult {
            category: "inspect".to_string(),
            name: name.to_string(),
            passed: false,
            max_abs_err: None,
            detail: format!(
                "exit class mismatch: soxi={} vs our={}",
                sys.status, our.status
            ),
        };
    }
    if !sys.status.success() {
        return CaseResult {
            category: "inspect".to_string(),
            name: name.to_string(),
            passed: true,
            max_abs_err: None,
            detail: "both exited non-zero".to_string(),
        };
    }
    let st = normalize_lines(&String::from_utf8_lossy(&sys.stdout));
    let ot = normalize_lines(&String::from_utf8_lossy(&our.stdout));
    if st == ot {
        CaseResult {
            category: "inspect".to_string(),
            name: name.to_string(),
            passed: true,
            max_abs_err: None,
            detail: "exact stdout match".to_string(),
        }
    } else {
        CaseResult {
            category: "inspect".to_string(),
            name: name.to_string(),
            passed: false,
            max_abs_err: None,
            detail: format!(
                "mismatch: soxi=`{}` | ours=`{}`",
                st.replace('\n', "\\n"),
                ot.replace('\n', "\\n")
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_audio_diff(
    tools: &OracleTools,
    category: &str,
    name: &str,
    in_opts: &[&str],
    in_path: &Path,
    out_opts: &[&str],
    ext: &str,
    effect_args: &[&str],
    out_bits: u32,
    tmp_dir: &Path,
    case_id: usize,
) -> CaseResult {
    let sys_out = tmp_dir.join(format!("sys_{case_id}.{ext}"));
    let our_out = tmp_dir.join(format!("our_{case_id}.{ext}"));

    let mut sys_cmd = Command::new(&tools.sox);
    sys_cmd.arg("-D");
    sys_cmd.args(in_opts);
    sys_cmd.arg(in_path);
    sys_cmd.args(out_opts);
    sys_cmd.arg(&sys_out);
    sys_cmd.args(effect_args);

    let mut our_cmd = Command::new(&tools.unsetsox);
    our_cmd.arg("-D");
    our_cmd.args(in_opts);
    our_cmd.arg(in_path);
    our_cmd.args(out_opts);
    our_cmd.arg(&our_out);
    our_cmd.args(effect_args);

    let sys_res = match sys_cmd.output() {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: category.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("system sox spawn failed: {e}"),
            }
        }
    };
    let our_res = match our_cmd.output() {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: category.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("unsetsox spawn failed: {e}"),
            }
        }
    };

    if !sys_res.status.success() || !our_res.status.success() {
        let _ = fs::remove_file(&sys_out);
        let _ = fs::remove_file(&our_out);
        return CaseResult {
            category: category.to_string(),
            name: name.to_string(),
            passed: false,
            max_abs_err: None,
            detail: format!(
                "exec failed: sox={} ({}) | unsetsox={} ({})",
                sys_res.status,
                String::from_utf8_lossy(&sys_res.stderr).trim(),
                our_res.status,
                String::from_utf8_lossy(&our_res.stderr).trim()
            ),
        };
    }

    let mut decode_opts = FileFormatOptions::default();
    if ext == "raw" {
        decode_opts.file_format = Some(unsetsox_core::FileFormat::Raw);
        decode_opts.bits_per_sample = Some(out_bits);
        decode_opts.encoding = Some(unsetsox_core::Encoding::SignedInteger);
        // parse -r and -c from out_opts
        let mut i = 0;
        while i + 1 < out_opts.len() {
            match out_opts[i] {
                "-r" => decode_opts.sample_rate = out_opts[i + 1].parse().ok(),
                "-c" => decode_opts.channels = out_opts[i + 1].parse().ok(),
                _ => {}
            }
            i += 1;
        }
    }

    let (sys_meta, sys_buf) = match decode_file(&sys_out, &decode_opts) {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_file(&sys_out);
            let _ = fs::remove_file(&our_out);
            return CaseResult {
                category: category.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("failed to decode system sox output: {e}"),
            };
        }
    };
    let (our_meta, our_buf) = match decode_file(&our_out, &decode_opts) {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_file(&sys_out);
            let _ = fs::remove_file(&our_out);
            return CaseResult {
                category: category.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("failed to decode unsetsox output: {e}"),
            };
        }
    };

    let _ = fs::remove_file(&sys_out);
    let _ = fs::remove_file(&our_out);

    if sys_meta.sample_rate != our_meta.sample_rate
        || sys_meta.channels != our_meta.channels
        || sys_meta.bits_per_sample != our_meta.bits_per_sample
        || sys_buf.frames() != our_buf.frames()
    {
        return CaseResult {
            category: category.to_string(),
            name: name.to_string(),
            passed: false,
            max_abs_err: None,
            detail: format!(
                "metadata mismatch: sox(sr={},ch={},bps={},fr={}) vs our(sr={},ch={},bps={},fr={})",
                sys_meta.sample_rate,
                sys_meta.channels,
                sys_meta.bits_per_sample,
                sys_buf.frames(),
                our_meta.sample_rate,
                our_meta.channels,
                our_meta.bits_per_sample,
                our_buf.frames()
            ),
        };
    }

    let mut max_err = 0.0_f64;
    for (&a, &b) in sys_buf.samples().iter().zip(our_buf.samples().iter()) {
        let d = (a - b).abs();
        if d > max_err {
            max_err = d;
        }
    }

    let tol = if out_bits <= 16 {
        (1.0 / 32_768.0) + 1e-9
    } else {
        1e-6
    };
    let passed = max_err <= tol;
    CaseResult {
        category: category.to_string(),
        name: name.to_string(),
        passed,
        max_abs_err: Some(max_err),
        detail: if passed {
            format!("ok (max_err={max_err:.2e}, tol={tol:.2e})")
        } else {
            format!("SAMPLE ERR {max_err:.3e} > tol {tol:.3e}")
        },
    }
}

struct DspMetrics {
    frame_diff: i64,
    snr_db: f64,
    rms_diff_db: f64,
    peak_diff_db: f64,
    max_abs: f64,
}

fn compute_dsp_metrics(ref_buf: &[f64], got_buf: &[f64], channels: usize) -> DspMetrics {
    let n = ref_buf.len().min(got_buf.len());
    let frame_diff = (got_buf.len() as i64 - ref_buf.len() as i64) / (channels.max(1) as i64);
    if n == 0 {
        return DspMetrics {
            frame_diff,
            snr_db: 0.0,
            rms_diff_db: 0.0,
            peak_diff_db: 0.0,
            max_abs: 0.0,
        };
    }
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut got_sq = 0.0_f64;
    let mut ref_pk = 0.0_f64;
    let mut got_pk = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        let r = ref_buf[i];
        let g = got_buf[i];
        let d = g - r;
        err_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        if r.abs() > ref_pk {
            ref_pk = r.abs();
        }
        if g.abs() > got_pk {
            got_pk = g.abs();
        }
        if d.abs() > max_abs {
            max_abs = d.abs();
        }
    }
    let snr_db = if err_sq == 0.0 {
        200.0
    } else if ref_sq > 0.0 {
        10.0 * (ref_sq / err_sq).log10()
    } else {
        0.0
    };
    let rms_r = (ref_sq / n as f64).sqrt();
    let rms_g = (got_sq / n as f64).sqrt();
    let rms_diff_db = (20.0 * ((rms_g + 1e-18) / (rms_r + 1e-18)).log10()).abs();
    let peak_diff_db = (20.0 * ((got_pk + 1e-18) / (ref_pk + 1e-18)).log10()).abs();
    DspMetrics {
        frame_diff,
        snr_db,
        rms_diff_db,
        peak_diff_db,
        max_abs,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_m3_dsp_case(
    tools: &OracleTools,
    cat: &str,
    name: &str,
    in_path: &Path,
    fx: &[&str],
    frame_tol: i64,
    tmp_dir: &Path,
    idx: usize,
) -> CaseResult {
    let ref_p = tmp_dir.join(format!("m3_{idx}_ref.wav"));
    let got_p = tmp_dir.join(format!("m3_{idx}_got.wav"));

    let mut sys_cmd = Command::new(&tools.sox);
    sys_cmd
        .arg("-D")
        .arg(in_path)
        .args(["-e", "floating-point", "-b", "64"])
        .arg(&ref_p)
        .args(fx);
    let sys_out = match sys_cmd.output() {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: cat.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("sox spawn failed: {e}"),
            };
        }
    };
    if !sys_out.status.success() {
        return CaseResult {
            category: cat.to_string(),
            name: name.to_string(),
            passed: false,
            max_abs_err: None,
            detail: format!(
                "sox failed: {}",
                String::from_utf8_lossy(&sys_out.stderr).trim()
            ),
        };
    }

    let mut our_cmd = Command::new(&tools.unsetsox);
    our_cmd
        .arg(in_path)
        .args(["-e", "floating-point", "-b", "64"])
        .arg(&got_p)
        .args(fx);
    let our_out = match our_cmd.output() {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: cat.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("unsetsox spawn failed: {e}"),
            };
        }
    };
    if !our_out.status.success() {
        return CaseResult {
            category: cat.to_string(),
            name: name.to_string(),
            passed: false,
            max_abs_err: None,
            detail: format!(
                "unsetsox failed: {}",
                String::from_utf8_lossy(&our_out.stderr).trim()
            ),
        };
    }

    let (rm, rb) = match decode_file(&ref_p, &FileFormatOptions::default()) {
        Ok(v) => v,
        Err(e) => {
            return CaseResult {
                category: cat.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("decode ref failed: {e}"),
            };
        }
    };
    let (gm, gb) = match decode_file(&got_p, &FileFormatOptions::default()) {
        Ok(v) => v,
        Err(e) => {
            return CaseResult {
                category: cat.to_string(),
                name: name.to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("decode got failed: {e}"),
            };
        }
    };

    let m = compute_dsp_metrics(rb.samples(), gb.samples(), rm.channels as usize);
    let sr_ok = rm.sample_rate == gm.sample_rate;
    let ch_ok = rm.channels == gm.channels;
    let f_ok = m.frame_diff.abs() <= frame_tol;
    let dsp_ok = m.snr_db > 90.0 && m.rms_diff_db < 0.05 && m.peak_diff_db < 0.1;
    let passed = sr_ok && ch_ok && f_ok && dsp_ok;
    let detail = format!(
        "sr={}/{} fdiff={:+} snr={:.2} dB rms={:.5} dB pk={:.5} dB max={:.3e}",
        rm.sample_rate,
        gm.sample_rate,
        m.frame_diff,
        m.snr_db,
        m.rms_diff_db,
        m.peak_diff_db,
        m.max_abs
    );
    CaseResult {
        category: cat.to_string(),
        name: name.to_string(),
        passed,
        max_abs_err: Some(m.max_abs),
        detail,
    }
}

fn run_m3_stats_case(tools: &OracleTools, in_path: &Path) -> CaseResult {
    let sys_out = match Command::new(&tools.sox)
        .arg(in_path)
        .args(["-n", "stats"])
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: "m3_stats".to_string(),
                name: "stats numeric parity".to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("sox stats failed: {e}"),
            };
        }
    };
    let our_out = match Command::new(&tools.unsetsox)
        .arg(in_path)
        .args(["-n", "stats"])
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: "m3_stats".to_string(),
                name: "stats numeric parity".to_string(),
                passed: false,
                max_abs_err: None,
                detail: format!("unsetsox stats failed: {e}"),
            };
        }
    };
    let s_err = String::from_utf8_lossy(&sys_out.stderr);
    let o_err = String::from_utf8_lossy(&our_out.stderr);
    let mut sys_vals = BTreeMap::new();
    let mut our_vals = BTreeMap::new();
    for line in s_err.lines() {
        for key in [
            "DC offset",
            "Min level",
            "Max level",
            "Pk lev dB",
            "RMS lev dB",
        ] {
            if let Some(rest) = line.trim_start().strip_prefix(key) {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<f64>() {
                        sys_vals.insert(key, v);
                    }
                }
            }
        }
    }
    for line in o_err.lines() {
        for key in [
            "DC offset",
            "Min level",
            "Max level",
            "Pk lev dB",
            "RMS lev dB",
        ] {
            if let Some(rest) = line.trim_start().strip_prefix(key) {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<f64>() {
                        our_vals.insert(key, v);
                    }
                }
            }
        }
    }
    let mut max_err = 0.0_f64;
    let mut ok = sys_out.status.success()
        && our_out.status.success()
        && sys_vals.len() == 5
        && our_vals.len() == 5;
    for key in [
        "DC offset",
        "Min level",
        "Max level",
        "Pk lev dB",
        "RMS lev dB",
    ] {
        match (sys_vals.get(key), our_vals.get(key)) {
            (Some(a), Some(b)) => {
                let d = (a - b).abs();
                if d > max_err {
                    max_err = d;
                }
                if d > 0.02 {
                    ok = false;
                }
            }
            _ => ok = false,
        }
    }
    CaseResult {
        category: "m3_stats".to_string(),
        name: "stats numeric parity (DC/Min/Max/Pk/RMS)".to_string(),
        passed: ok,
        max_abs_err: Some(max_err),
        detail: format!("max field diff = {max_err:.6}"),
    }
}

fn run_m3_negative_encode(
    tools: &OracleTools,
    in_path: &Path,
    ext: &str,
    tmp_dir: &Path,
) -> CaseResult {
    let out_p = tmp_dir.join(format!("neg_out.{ext}"));
    let out = match Command::new(&tools.unsetsox)
        .arg(in_path)
        .arg(&out_p)
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            return CaseResult {
                category: "m3_neg_encode".to_string(),
                name: format!("reject {ext} encode"),
                passed: false,
                max_abs_err: None,
                detail: format!("spawn failed: {e}"),
            };
        }
    };
    let passed = !out.status.success() && !out_p.exists();
    CaseResult {
        category: "m3_neg_encode".to_string(),
        name: format!("reject {ext} encode"),
        passed,
        max_abs_err: None,
        detail: format!(
            "exit={:?} msg={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        ),
    }
}

fn run_m3_lossy_decode(
    tools: &OracleTools,
    in_path: &Path,
    ext: &str,
    tmp_dir: &Path,
) -> Vec<CaseResult> {
    let mut out = Vec::new();
    let encoded = tmp_dir.join(format!("m3_src.{ext}"));
    let enc_res = Command::new(&tools.sox).arg(in_path).arg(&encoded).output();
    if !enc_res
        .as_ref()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        out.push(CaseResult {
            category: format!("m3_{ext}_decode"),
            name: format!("{ext} decode setup"),
            passed: false,
            max_abs_err: None,
            detail: "system sox failed to encode fixture".to_string(),
        });
        return out;
    }

    // 1. Metadata inspect (rate, channels, precision)
    let sys_r = Command::new(&tools.soxi).arg("-r").arg(&encoded).output();
    let our_r = Command::new(&tools.unsetsoxi)
        .arg("-r")
        .arg(&encoded)
        .output();
    let sys_c = Command::new(&tools.soxi).arg("-c").arg(&encoded).output();
    let our_c = Command::new(&tools.unsetsoxi)
        .arg("-c")
        .arg(&encoded)
        .output();
    let meta_ok = match (sys_r, our_r, sys_c, our_c) {
        (Ok(sr1), Ok(sr2), Ok(c1), Ok(c2)) => {
            sr1.status.success()
                && sr2.status.success()
                && c1.status.success()
                && c2.status.success()
                && sr1.stdout == sr2.stdout
                && c1.stdout == c2.stdout
        }
        _ => false,
    };
    out.push(CaseResult {
        category: format!("m3_{ext}_inspect"),
        name: format!("{ext} inspect rate+channels"),
        passed: meta_ok,
        max_abs_err: None,
        detail: if meta_ok {
            "exact rate+channels parity".to_string()
        } else {
            "rate/channels mismatch".to_string()
        },
    });

    // 2. Decode comparison (report exact fdiff and SNR vs system sox)
    let soxi_samples: Option<u64> = Command::new(&tools.soxi)
        .arg("-s")
        .arg(&encoded)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse::<u64>()
                .ok()
        });

    let ref_d = tmp_dir.join(format!("m3_{ext}_ref.wav"));
    let got_d = tmp_dir.join(format!("m3_{ext}_got.wav"));
    let r1 = Command::new(&tools.sox)
        .arg("-D")
        .arg(&encoded)
        .args(["-e", "floating-point", "-b", "64"])
        .arg(&ref_d)
        .output();
    let r2 = Command::new(&tools.unsetsox)
        .arg(&encoded)
        .args(["-e", "floating-point", "-b", "64"])
        .arg(&got_d)
        .output();
    match (r1, r2) {
        (Ok(o1), Ok(o2)) if o1.status.success() && o2.status.success() => {
            if let (Ok((rm, rb)), Ok((gm, gb))) = (
                decode_file(&ref_d, &FileFormatOptions::default()),
                decode_file(&got_d, &FileFormatOptions::default()),
            ) {
                let m = compute_dsp_metrics(rb.samples(), gb.samples(), rm.channels as usize);
                // Enforce exact frame parity; for MP3, per PLAN.md §2.2 ("do not replicate historical SoX bugs"),
                // accept only the exact case where unsetsox matches `soxi -s` verbatim and system `sox` (libmad)
                // stops exactly 1 MPEG-1 Layer III frame (1152 samples) early at EOF.
                let libmad_eof_bug = ext == "mp3"
                    && soxi_samples.is_some()
                    && gm.total_frames == soxi_samples
                    && rm.total_frames.map(|r| r.saturating_add(1152)) == gm.total_frames;
                let frame_ok = m.frame_diff == 0 || libmad_eof_bug;
                let passed = rm.sample_rate == gm.sample_rate
                    && rm.channels == gm.channels
                    && m.snr_db > 90.0
                    && m.rms_diff_db < 0.05
                    && m.peak_diff_db < 0.1
                    && frame_ok;
                let note = if libmad_eof_bug {
                    " [matches soxi -s; sox/libmad drops final 1152-sample EOF frame]"
                } else {
                    ""
                };
                out.push(CaseResult {
                    category: format!("m3_{ext}_decode"),
                    name: format!("{ext} decode vs sox"),
                    passed,
                    max_abs_err: Some(m.max_abs),
                    detail: format!(
                        "sr={}/{} fdiff={:+} snr={:.2} dB rms={:.5} dB pk={:.5} dB max={:.3e}{note}",
                        rm.sample_rate,
                        gm.sample_rate,
                        m.frame_diff,
                        m.snr_db,
                        m.rms_diff_db,
                        m.peak_diff_db,
                        m.max_abs
                    ),
                });
            }
        }
        (r1, r2) => {
            out.push(CaseResult {
                category: format!("m3_{ext}_decode"),
                name: format!("{ext} decode vs sox"),
                passed: false,
                max_abs_err: None,
                detail: format!("decode failed: sox={r1:?} unsetsox={r2:?}"),
            });
        }
    }
    out
}

fn run_m3_suite(tools: &OracleTools, tmp_dir: &Path) -> Vec<CaseResult> {
    let mut results = Vec::new();
    let cont_wav = tmp_dir.join("m3_cont_48k_2ch.wav");
    {
        let sr = 48_000u32;
        let ch = 2usize;
        let frames = 48_000usize;
        let mut samples = Vec::with_capacity(frames * ch);
        for n in 0..frames {
            let t = (n as f64) / (sr as f64);
            let s0 = 0.35 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.20 * (2.0 * std::f64::consts::PI * 1800.0 * t).sin()
                + 0.10 * (2.0 * std::f64::consts::PI * 6000.0 * t).sin();
            let s1 = 0.30 * (2.0 * std::f64::consts::PI * 520.0 * t).sin()
                + 0.20 * (2.0 * std::f64::consts::PI * 3200.0 * t).sin()
                + 0.10 * (2.0 * std::f64::consts::PI * 9000.0 * t).sin();
            samples.push(s0);
            samples.push(s1);
        }
        if let Ok(fmt) = unsetsox_core::AudioFormat::try_new(sr, ch as u32) {
            if let Ok(buf) = unsetsox_core::AudioBuffer::from_interleaved(fmt, samples) {
                let opts = FileFormatOptions {
                    bits_per_sample: Some(32),
                    encoding: Some(unsetsox_core::Encoding::FloatingPoint),
                    ..Default::default()
                };
                let _ = unsetsox_core::encode_file(&cont_wav, &buf, &opts);
            }
        }
    }
    let env_wav = tmp_dir.join("m3_env_48k_2ch.wav");
    {
        let sr = 48_000u32;
        let ch = 2usize;
        let frames = 48_000usize;
        let mut samples = Vec::with_capacity(frames * ch);
        for n in 0..frames {
            let t = (n as f64) / (sr as f64);
            let env = if !(6000..42000).contains(&n) {
                0.0
            } else {
                1.0
            };
            let s0 = env
                * (0.4 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                    + 0.2 * (2.0 * std::f64::consts::PI * 1800.0 * t).sin());
            let s1 = env
                * (0.35 * (2.0 * std::f64::consts::PI * 520.0 * t).sin()
                    + 0.15 * (2.0 * std::f64::consts::PI * 3200.0 * t).sin());
            samples.push(s0);
            samples.push(s1);
        }
        let fmt = unsetsox_core::AudioFormat::try_new(sr, ch as u32).ok();
        if let Some(fmt) = fmt {
            if let Ok(buf) = unsetsox_core::AudioBuffer::from_interleaved(fmt, samples) {
                let opts = FileFormatOptions {
                    bits_per_sample: Some(32),
                    encoding: Some(unsetsox_core::Encoding::FloatingPoint),
                    ..Default::default()
                };
                let _ = unsetsox_core::encode_file(&env_wav, &buf, &opts);
            }
        }
    }

    let cases: Vec<(&str, &str, &Path, Vec<&str>, i64)> = vec![
        (
            "m3_fade",
            "fade t 0.1 0 0.1",
            &cont_wav,
            vec!["fade", "t", "0.1", "0", "0.1"],
            0,
        ),
        (
            "m3_fade",
            "fade q 0.1 0 0.1",
            &cont_wav,
            vec!["fade", "q", "0.1", "0", "0.1"],
            0,
        ),
        (
            "m3_fade",
            "fade h 0.1 0 0.1",
            &cont_wav,
            vec!["fade", "h", "0.1", "0", "0.1"],
            0,
        ),
        (
            "m3_fade",
            "fade l 0.1 0 0.1",
            &cont_wav,
            vec!["fade", "l", "0.1", "0", "0.1"],
            0,
        ),
        (
            "m3_fade",
            "fade p 0.1 0 0.1",
            &cont_wav,
            vec!["fade", "p", "0.1", "0", "0.1"],
            0,
        ),
        (
            "m3_biquad",
            "highpass 500 (2-pole)",
            &cont_wav,
            vec!["highpass", "500"],
            0,
        ),
        (
            "m3_biquad",
            "highpass -1 500 (1-pole)",
            &cont_wav,
            vec!["highpass", "-1", "500"],
            0,
        ),
        (
            "m3_biquad",
            "lowpass 2000 (2-pole)",
            &cont_wav,
            vec!["lowpass", "2000"],
            0,
        ),
        (
            "m3_biquad",
            "lowpass -1 2000 (1-pole)",
            &cont_wav,
            vec!["lowpass", "-1", "2000"],
            0,
        ),
        (
            "m3_biquad",
            "equalizer 1000 1.0q 6",
            &cont_wav,
            vec!["equalizer", "1000", "1.0q", "6"],
            0,
        ),
        ("m3_norm", "norm (default 0 dB)", &cont_wav, vec!["norm"], 0),
        ("m3_norm", "norm -3", &cont_wav, vec!["norm", "-3"], 0),
        (
            "m3_silence",
            "silence trim lead+trail",
            &env_wav,
            vec!["silence", "1", "0.01", "1%", "1", "0.01", "1%"],
            0,
        ),
        (
            "m3_rate",
            "rate 48k->44.1k (cont)",
            &cont_wav,
            vec!["rate", "44100"],
            2,
        ),
        (
            "m3_rate",
            "rate 48k->24k (cont)",
            &cont_wav,
            vec!["rate", "24000"],
            2,
        ),
        (
            "m3_rate",
            "rate 48k->96k (cont)",
            &cont_wav,
            vec!["rate", "96000"],
            2,
        ),
        (
            "m3_rate",
            "rate 48k->44.1k (stepped env)",
            &env_wav,
            vec!["rate", "44100"],
            2,
        ),
        (
            "m3_rate",
            "rate 48k->24k (stepped env)",
            &env_wav,
            vec!["rate", "24000"],
            2,
        ),
    ];

    for (idx, (cat, name, src, fx, tol)) in cases.into_iter().enumerate() {
        results.push(run_m3_dsp_case(
            tools, cat, name, src, &fx, tol, tmp_dir, idx,
        ));
    }
    results.push(run_m3_stats_case(tools, &cont_wav));
    results.extend(run_m3_lossy_decode(tools, &cont_wav, "mp3", tmp_dir));
    results.extend(run_m3_lossy_decode(tools, &cont_wav, "ogg", tmp_dir));
    results.push(run_m3_negative_encode(tools, &cont_wav, "mp3", tmp_dir));
    results.push(run_m3_negative_encode(tools, &cont_wav, "ogg", tmp_dir));
    results
}

fn run_m4_cve_suite(tools: &OracleTools, tmp_dir: &Path) -> (Vec<CaseResult>, String) {
    let mut results = Vec::new();
    let mut rows = String::from(
        "| Fixture | `unsetsoxi` exit | `unsetsox` exit | Original `sox` | Panic | Result |\n|---|---|---|---|---|---|\n",
    );
    let cve_dir = Path::new("corpus").join("cve");
    let mut entries: Vec<PathBuf> = match fs::read_dir(&cve_dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("cve_"))
                        .unwrap_or(false)
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    entries.sort();
    let out_p = tmp_dir.join("m4_cve_out.wav");
    for path in entries {
        let _ = fs::remove_file(&out_p);
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        let o1 = Command::new(&tools.unsetsoxi).arg(&path).output();
        let o2 = Command::new(&tools.unsetsox)
            .arg(&path)
            .arg(&out_p)
            .output();
        let sox_out_p = tmp_dir.join("m4_cve_sox_out.wav");
        let _ = fs::remove_file(&sox_out_p);
        let o_sox = Command::new(&tools.sox).arg(&path).arg(&sox_out_p).output();
        let _ = fs::remove_file(&sox_out_p);
        let sox_status = match o_sox {
            Ok(o) => match o.status.code() {
                Some(0) => "exit 0".to_string(),
                Some(c) => format!("clean-fail ({c})"),
                None => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::process::ExitStatusExt;
                        match o.status.signal() {
                            Some(8) => "CRASH (SIGFPE)".to_string(),
                            Some(11) => "CRASH (SIGSEGV)".to_string(),
                            Some(6) => "CRASH (SIGABRT)".to_string(),
                            Some(s) => format!("CRASH (signal {s})"),
                            None => "killed/signal".to_string(),
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        "killed/signal".to_string()
                    }
                }
            },
            Err(_) => "spawn-err".to_string(),
        };
        let (rc1, p1) = match o1 {
            Ok(o) => (
                o.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&o.stderr).contains("panicked"),
            ),
            Err(_) => (-1, true),
        };
        let (rc2, p2, msg2) = match o2 {
            Ok(o) => (
                o.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&o.stderr).contains("panicked"),
                String::from_utf8_lossy(&o.stderr).trim().to_string(),
            ),
            Err(e) => (-1, true, format!("spawn failed: {e}")),
        };
        let panicked = p1 || p2;
        let passed = rc2 != 0 && !panicked && !out_p.exists();
        rows.push_str(&format!(
            "| `{fname}` | {rc1} | {rc2} | {sox_status} | {} | {} |\n",
            if panicked { "YES" } else { "no" },
            if passed { "PASS" } else { "FAIL" }
        ));
        results.push(CaseResult {
            category: "m4_cve".to_string(),
            name: format!("cve {fname}"),
            passed,
            max_abs_err: None,
            detail: msg2,
        });
    }
    (results, rows)
}

fn run_m4_bench_1000(tools: &OracleTools, tmp_dir: &Path) -> String {
    let seed = tmp_dir.join("m4_bench_seed.wav");
    let out_p = tmp_dir.join("m4_bench_out.wav");
    let sr = 48_000u32;
    let ch = 2usize;
    let frames = 4_800usize;
    let mut samples = Vec::with_capacity(frames * ch);
    for n in 0..frames {
        let t = (n as f64) / f64::from(sr);
        samples.push(0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin());
        samples.push(0.4 * (2.0 * std::f64::consts::PI * 880.0 * t).sin());
    }
    if let Ok(fmt) = unsetsox_core::AudioFormat::try_new(sr, ch as u32) {
        if let Ok(buf) = unsetsox_core::AudioBuffer::from_interleaved(fmt, samples) {
            let opts = FileFormatOptions {
                bits_per_sample: Some(16),
                encoding: Some(unsetsox_core::Encoding::SignedInteger),
                ..Default::default()
            };
            let _ = unsetsox_core::encode_file(&seed, &buf, &opts);
        }
    }
    let count = 1000usize;
    let t0 = std::time::Instant::now();
    for _ in 0..count {
        let _ = Command::new(&tools.unsetsox)
            .arg(&seed)
            .arg(&out_p)
            .args([
                "gain", "-3", "highpass", "200", "fade", "t", "0.01", "0", "0.01",
            ])
            .output();
    }
    let our_sec = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    for _ in 0..count {
        let _ = Command::new(&tools.sox)
            .arg("-D")
            .arg(&seed)
            .arg(&out_p)
            .args([
                "gain", "-3", "highpass", "200", "fade", "t", "0.01", "0", "0.01",
            ])
            .output();
    }
    let sys_sec = t1.elapsed().as_secs_f64();
    let speedup = if our_sec > 0.0 {
        sys_sec / our_sec
    } else {
        0.0
    };
    format!(
        "| Tool | Files | Total Time | Throughput | Relative Speed |\n|---|---|---|---|---|\n| `unsetsox` | {count} | {our_sec:.2}s | {:.1} files/s | {speedup:.2}x vs `sox` |\n| `sox` | {count} | {sys_sec:.2}s | {:.1} files/s | 1.00x (baseline) |\n",
        (count as f64) / our_sec.max(1e-9),
        (count as f64) / sys_sec.max(1e-9)
    )
}

fn main() -> ExitCode {
    let report_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(REPORT_FILE));

    let tools = match locate_tools() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("unsetsox-oracle: FATAL: {e}");
            return ExitCode::from(1);
        }
    };
    let version = match run_version_probe(&tools.sox) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("unsetsox-oracle: FATAL: {e}");
            return ExitCode::from(1);
        }
    };

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = env::temp_dir().join(format!("unsetsox-oracle-m2-{nonce}"));
    if let Err(e) = fs::create_dir_all(&tmp_dir) {
        eprintln!("unsetsox-oracle: FATAL: {e}");
        return ExitCode::from(1);
    }

    let mut results: Vec<CaseResult> = Vec::new();

    // Prepare base fixtures in WAV, FLAC, AIFF
    let mono_wav = tmp_dir.join("base_mono_48k.wav");
    let stereo_wav = tmp_dir.join("base_stereo_44k1.wav");
    let quad_wav = tmp_dir.join("base_quad_48k.wav");

    let _ = synthetic::write_wav_fixture(
        &SignalSpec {
            name: "mono",
            sample_rate: 48_000,
            channels: 1,
            frames: 4_800,
            kind: SignalKind::Sine {
                freq_hz: 440.0,
                amplitude: 0.4,
            },
        },
        &mono_wav,
    );
    let _ = synthetic::write_wav_fixture(
        &SignalSpec {
            name: "stereo",
            sample_rate: 44_100,
            channels: 2,
            frames: 4_410,
            kind: SignalKind::WhiteNoise {
                seed: 1337,
                amplitude: 0.25,
            },
        },
        &stereo_wav,
    );
    let _ = synthetic::write_wav_fixture(
        &SignalSpec {
            name: "quad",
            sample_rate: 48_000,
            channels: 4,
            frames: 2_400,
            kind: SignalKind::Sweep {
                start_hz: 200.0,
                end_hz: 3_000.0,
                amplitude: 0.3,
            },
        },
        &quad_wav,
    );

    let stereo_flac = tmp_dir.join("base_stereo.flac");
    let stereo_aiff = tmp_dir.join("base_stereo.aiff");
    let _ = Command::new(&tools.sox)
        .args([
            stereo_wav.to_str().unwrap_or(""),
            stereo_flac.to_str().unwrap_or(""),
        ])
        .status();
    let _ = Command::new(&tools.sox)
        .args([
            stereo_wav.to_str().unwrap_or(""),
            stereo_aiff.to_str().unwrap_or(""),
        ])
        .status();

    // 1. M1+M2 inspect parity across WAV, FLAC, AIFF
    let m_s = mono_wav.to_string_lossy().to_string();
    let s_s = stereo_wav.to_string_lossy().to_string();
    let f_s = stereo_flac.to_string_lossy().to_string();
    let a_s = stereo_aiff.to_string_lossy().to_string();

    for flag in [
        "-t", "-r", "-c", "-s", "-d", "-D", "-b", "-B", "-p", "-e", "-a",
    ] {
        results.push(run_soxi_diff(&tools, &format!("wav {flag}"), &[flag, &m_s]));
    }
    results.push(run_soxi_diff(&tools, "wav -trc", &["-trc", &m_s]));
    results.push(run_soxi_diff(&tools, "wav default", &[&s_s]));
    results.push(run_soxi_diff(&tools, "wav multi default", &[&m_s, &s_s]));
    for flag in ["-t", "-r", "-c", "-s", "-d", "-D", "-b", "-p"] {
        results.push(run_soxi_diff(
            &tools,
            &format!("flac {flag}"),
            &[flag, &f_s],
        ));
        results.push(run_soxi_diff(
            &tools,
            &format!("aiff {flag}"),
            &[flag, &a_s],
        ));
    }
    results.push(run_soxi_diff(&tools, "aiff -e", &["-e", &a_s]));
    results.push(run_soxi_diff(
        &tools,
        "missing error",
        &["/nonexistent/unsetsox_missing.wav"],
    ));

    // 2. M2 1,008 seeded randomized differential cases (formats x exact effects x params)
    let mut rng = SplitMix64::new(0x5EED_2026_0002);
    let rates = [22_050u32, 44_100u32, 48_000u32];
    let chs = [1u16, 2u16, 4u16];
    let exts = ["wav", "flac", "aiff", "raw"];
    let bits_opts = [16u32, 24u32];

    // Pre-generate a pool of 18 seeded input WAVs
    let mut pool = Vec::new();
    for (ri, &sr) in rates.iter().enumerate() {
        for (ci, &ch) in chs.iter().enumerate() {
            for si in 0..2usize {
                let p = tmp_dir.join(format!("pool_{ri}_{ci}_{si}.wav"));
                let frames = 1_200 + ((rng.next_u64() as usize) % 2_400);
                let kind = if si == 0 {
                    SignalKind::Sine {
                        freq_hz: 220.0 + ((rng.next_u64() % 1200) as f64),
                        amplitude: 0.35,
                    }
                } else {
                    SignalKind::WhiteNoise {
                        seed: rng.next_u64(),
                        amplitude: 0.25,
                    }
                };
                let _ = synthetic::write_wav_fixture(
                    &SignalSpec {
                        name: "pool",
                        sample_rate: sr,
                        channels: ch,
                        frames,
                        kind,
                    },
                    &p,
                );
                pool.push((p, sr, ch, frames));
            }
        }
    }

    for i in 0..RANDOM_CASES_COUNT {
        let p_idx = (rng.next_u64() as usize) % pool.len();
        let (ref in_path, sr, ch, frames) = pool[p_idx];
        let ext = exts[(rng.next_u64() as usize) % exts.len()];
        let out_bits = bits_opts[(rng.next_u64() as usize) % bits_opts.len()];
        let eff_kind = (rng.next_u64() as usize) % 6;

        let sr_s = sr.to_string();
        let b_s = out_bits.to_string();
        let mut out_opts_owned: Vec<String> = vec!["-b".to_string(), b_s];
        let mut final_ch = ch;

        let (cat, eff_owned): (&str, Vec<String>) = match eff_kind {
            0 => ("identity", vec![]),
            1 => {
                let start = (rng.next_u64() as usize) % (frames / 3).max(1);
                let len = 100 + ((rng.next_u64() as usize) % (frames / 2).max(1));
                (
                    "trim",
                    vec!["trim".to_string(), format!("{start}s"), format!("{len}s")],
                )
            }
            2 => {
                let bef = (rng.next_u64() as usize) % 300;
                let aft = (rng.next_u64() as usize) % 300;
                (
                    "pad",
                    vec!["pad".to_string(), format!("{bef}s"), format!("{aft}s")],
                )
            }
            3 => {
                let db = (((rng.next_u64() % 240) as f64) - 180.0) / 10.0; // -18.0 .. +6.0 dB
                let db_clamped = db.min(-0.5); // avoid clipping diffs across codecs
                ("gain", vec!["gain".to_string(), format!("{db_clamped:.1}")])
            }
            4 => {
                let target = match ch {
                    1 => 2,
                    2 => 1,
                    _ => 2,
                };
                final_ch = target;
                ("channels", vec!["channels".to_string(), target.to_string()])
            }
            _ => {
                if ch == 1 {
                    final_ch = 2;
                    (
                        "remix",
                        vec!["remix".to_string(), "1".to_string(), "1".to_string()],
                    )
                } else if ch == 2 {
                    final_ch = 1;
                    (
                        "remix",
                        vec!["remix".to_string(), "-a".to_string(), "1,2".to_string()],
                    )
                } else {
                    final_ch = 2;
                    (
                        "remix",
                        vec!["remix".to_string(), "1".to_string(), "2".to_string()],
                    )
                }
            }
        };

        let ch_s = final_ch.to_string();
        if ext == "raw" {
            out_opts_owned.extend([
                "-t".to_string(),
                "raw".to_string(),
                "-e".to_string(),
                "signed-integer".to_string(),
                "-r".to_string(),
                sr_s,
                "-c".to_string(),
                ch_s,
                "-L".to_string(),
            ]);
        }

        let out_opts_refs: Vec<&str> = out_opts_owned.iter().map(String::as_str).collect();
        let eff_refs: Vec<&str> = eff_owned.iter().map(String::as_str).collect();
        let case_name = format!("#{i:04} {cat} {ext} {out_bits}b {ch}ch->{final_ch}ch");
        let res = run_audio_diff(
            &tools,
            cat,
            &case_name,
            &[],
            in_path,
            &out_opts_refs,
            ext,
            &eff_refs,
            out_bits,
            &tmp_dir,
            i,
        );
        results.push(res);
    }

    results.extend(run_m3_suite(&tools, &tmp_dir));
    let (cve_res, cve_table) = run_m4_cve_suite(&tools, &tmp_dir);
    let cve_count = cve_res.len();
    results.extend(cve_res);
    let bench_table = run_m4_bench_1000(&tools, &tmp_dir);
    let _ = fs::remove_dir_all(&tmp_dir);

    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    let pass_rate = (passed as f64 / total as f64) * 100.0;
    let badge = if passed == total { "GREEN" } else { "RED" };

    let mut worst: BTreeMap<String, (usize, usize, f64)> = BTreeMap::new();
    for r in &results {
        let e = worst.entry(r.category.clone()).or_insert((0, 0, 0.0));
        e.0 += 1;
        if r.passed {
            e.1 += 1;
        }
        if let Some(err) = r.max_abs_err {
            if err > e.2 {
                e.2 = err;
            }
        }
    }

    let mut eff_table =
        String::from("| Category | Passed / Total | Worst Max Abs Error |\n|---|---|---|\n");
    for (cat, (t, p, err)) in &worst {
        let err_s = if cat == "inspect" {
            "N/A (text parity)".to_string()
        } else {
            format!("{err:.3e}")
        };
        eff_table.push_str(&format!("| `{cat}` | {p}/{t} | {err_s} |\n"));
    }

    let mut mismatches = String::new();
    let mut shown = 0usize;
    for r in results.iter().filter(|r| !r.passed) {
        if shown < 30 {
            mismatches.push_str(&format!("- **{}**: {}\n", r.name, r.detail));
        }
        shown += 1;
    }
    if shown == 0 {
        mismatches.push_str("_None — 100% of M1–M4 cases passed._\n");
    } else if shown > 30 {
        mismatches.push_str(&format!("- ... and {} more failure(s)\n", shown - 30));
    }
    for r in results
        .iter()
        .filter(|r| r.passed && r.detail.contains("libmad"))
    {
        mismatches.push_str(&format!("\n> Note (`{}`): {}\n", r.category, r.detail));
    }

    let report = format!(
        "# ORACLE_REPORT.md\n\n\
         Generated by `unsetsox-oracle` (Milestone M4 — Full M1–M4 Suite (Lossless, DSP, MP3/OGG, {cve_count} CVE Fixtures, 1,000-File Benchmark)).\n\n\
         > **Milestone M4 Status: {badge}** — Compared against real system `sox` / `soxi`.\n\n\
         ## Oracle Environment\n\n\
         - System SoX: `{version}`\n\
         - Formats verified: WAV, FLAC, AIFF, RAW (R/W); MP3, OGG Vorbis (R/O)\n\
         - Randomized cases: {RANDOM_CASES_COUNT} (seeded SplitMix64 `0x5EED_2026_0002`)\n\n\
         ## Summary\n\n\
         | Metric | Value |\n\
         |---|---|\n\
         | Milestone | M4 (M1–M3 + {cve_count} CVE fixtures + 1,000-file benchmark) |\n\
         | Total cases | {total} |\n\
         | Passed | {passed} |\n\
         | Pass rate | {pass_rate:.2}% |\n\n\
         ## Worst-Case Error per Effect\n\n\
         {eff_table}\n\
         ## Metadata & Audio Mismatches\n\n\
         {mismatches}\n\
         ## Speed Comparison (1,000-file Batch)\n\n\
         {bench_table}\n\
         ## CVE Crash-Free Table\n\n\
         {cve_table}"
    );

    if let Err(e) = fs::write(&report_path, report) {
        eprintln!("unsetsox-oracle: FATAL writing report: {e}");
        return ExitCode::from(1);
    }

    println!(
        "unsetsox-oracle: M4 suite {passed}/{total} passed ({pass_rate:.2}%); wrote {}",
        report_path.display()
    );
    if passed == total {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
