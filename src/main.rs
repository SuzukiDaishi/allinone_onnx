use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use ndarray::{
    s, Array1, Array2, Array3, Array4, Array5, ArrayD, Axis, Ix1, Ix2, Ix3, Ix4, Ix5, IxDyn, Zip,
};
use ort::session::Session;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::env;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};

const HARMONIX_LABELS: [&str; 10] = [
    "start",
    "end",
    "intro",
    "outro",
    "break",
    "bridge",
    "inst",
    "solo",
    "verse",
    "chorus",
];

const STEMS: [&str; 4] = ["bass", "drums", "other", "vocals"];

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DemixBackend {
    Onnx,
    Pytorch,
}

#[derive(Parser, Debug)]
#[command(about = "Run allin1 ONNX model without PyTorch.")]
struct Args {
    #[arg(long, value_name = "PATH")]
    input: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    stems_dir: Option<PathBuf>,
    #[arg(long, value_name = "PATH")]
    spec_path: Option<PathBuf>,
    #[arg(long, value_name = "DIR", default_value = "spec_onnx")]
    spec_dir: PathBuf,
    #[arg(long, value_name = "PATH", required = true, num_args = 1..)]
    onnx_model: Vec<PathBuf>,
    #[arg(long, value_name = "PATH", required = true, num_args = 1..)]
    config_json: Vec<PathBuf>,
    #[arg(long, value_name = "DIR", default_value = "output")]
    output_dir: PathBuf,
    #[arg(long, value_name = "PATH")]
    analysis_json: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    debug_dir: Option<PathBuf>,
    #[arg(long)]
    debug_preproc: bool,
    #[arg(long)]
    keep_spec: bool,
    #[arg(long, value_name = "PATH")]
    demo_wav: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    viz_dir: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    sonif_dir: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    demix_dir: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "onnx")]
    demix_backend: DemixBackend,
    #[arg(long, default_value = "htdemucs")]
    demix_model: String,
    #[arg(long)]
    demix_model_name: Option<String>,
    #[arg(
        long,
        value_name = "PATH",
        default_value = "onnx/htdemucs.onnx"
    )]
    demucs_onnx_model: PathBuf,
    #[arg(long)]
    demucs_shift: Option<usize>,
    #[arg(long)]
    demix_device: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
pub(crate) struct Config {
    sample_rate: usize,
    hop_size: usize,
    fps: usize,
    window_size: usize,
    num_bands: usize,
    fmin: f32,
    fmax: f32,
    min_hops_per_beat: usize,
    export_frames: Option<usize>,
    threshold_downbeat: Option<f32>,
    best_threshold_downbeat: Option<f32>,
}

#[derive(Debug, Serialize)]
pub(crate) struct Segment {
    start: f32,
    end: f32,
    label: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct Analysis {
    bpm: Option<i32>,
    beats: Vec<f32>,
    downbeats: Vec<f32>,
    beat_positions: Vec<i32>,
    segments: Vec<Segment>,
    path: String,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{:#}", err);
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
    let config_paths = normalize_config_paths(&args.config_json, args.onnx_model.len())?;
    let cfgs = load_configs(&config_paths)?;
    let cfg = merge_configs(&cfgs)?;

    let demix_dir = args.demix_dir.clone().unwrap_or_else(|| match args.demix_backend {
        DemixBackend::Onnx => PathBuf::from("demix_onnx"),
        DemixBackend::Pytorch => PathBuf::from("demix"),
    });

    let debug_dir = args.debug_dir.clone();
    let debug_preproc = args.debug_preproc;
    if let Some(debug_dir) = &debug_dir {
        fs::create_dir_all(debug_dir)?;
    }
    let mut created_spec = false;
    let mut stems_dir = args.stems_dir.clone();
    let input_path = args.input.clone();
    let mut spec_path = args.spec_path.clone();
    let mut spec: Option<Array3<f32>> = None;

    if spec_path.is_none() {
        if stems_dir.is_none() {
            let input_path = input_path
                .as_ref()
                .context("Provide --spec-path, --stems-dir, or --input")?;
            let demix_name = resolve_demix_model_name(&args);
            stems_dir = find_stems_dir(input_path, &demix_dir, &demix_name)?;
            if stems_dir.is_none() {
                match args.demix_backend {
                    DemixBackend::Onnx => {
                        demix_audio_onnx(
                            input_path,
                            &demix_dir,
                            &args.demucs_onnx_model,
                            &demix_name,
                            args.demucs_shift,
                        )?;
                    }
                    DemixBackend::Pytorch => {
                        bail!("Pytorch demix is not supported in the Rust pipeline.");
                    }
                }
                stems_dir = find_stems_dir(input_path, &demix_dir, &demix_name)?;
                if stems_dir.is_none() {
                    bail!(
                        "Could not locate stems for {}. Pass --stems-dir explicitly.",
                        input_path.display()
                    );
                }
            }
        }
        let stems_dir = stems_dir.as_ref().expect("stems_dir required");
        spec_path = Some(args.spec_dir.join(format!(
            "{}.npy",
            stems_dir.file_name().unwrap().to_string_lossy()
        )));
        let spec_path_ref = spec_path.as_ref().unwrap();
        spec = Some(extract_spectrogram(
            stems_dir,
            spec_path_ref,
            &cfg,
            debug_dir.as_deref(),
            debug_preproc,
        )?);
        created_spec = true;
    }
    let spec_path = spec_path.context("spec_path should be set")?;
    let spec = match spec {
        Some(spec) => spec,
        None => {
            let spec = read_npy_f32(&spec_path).context("Failed to load spectrogram .npy")?;
            spec.into_dimensionality::<Ix3>()?
        }
    };
    if let Some(debug_dir) = &debug_dir {
        fs::create_dir_all(debug_dir)?;
        write_npy_f32(&debug_dir.join("spec_rust.npy"), &spec.clone().into_dyn())?;
    }

    let original_frames = spec.len_of(Axis(1));
    let export_frames = cfg.export_frames.unwrap_or(original_frames);
    let spec = if original_frames < export_frames {
        let mut padded = Array3::<f32>::zeros((
            spec.len_of(Axis(0)),
            export_frames,
            spec.len_of(Axis(2)),
        ));
        padded
            .slice_mut(s![.., 0..original_frames, ..])
            .assign(&spec);
        padded
    } else {
        spec
    };

    let spec = spec.insert_axis(Axis(0));
    if let Some(debug_dir) = &debug_dir {
        write_npy_f32(
            &debug_dir.join("spec_rust_onnx.npy"),
            &spec.clone().into_dyn(),
        )?;
    }
    let mut logits = run_onnx(&args.onnx_model, &spec)?;
    if original_frames < export_frames {
        logits = trim_logits(&logits, original_frames)?;
    }
    if let Some(debug_dir) = &debug_dir {
        for (name, value) in &logits {
            let filename = format!("{}.npy", name);
            write_npy_f32(&debug_dir.join(filename), &value.clone())?;
        }
    }

    let mut result = postprocess(&logits, &cfg)?;
    if let Some(ref input_path) = input_path {
        result.path = input_path.to_string_lossy().to_string();
    } else if let Some(ref stems_dir) = stems_dir {
        result.path = stems_dir.to_string_lossy().to_string();
    } else {
        result.path = spec_path.to_string_lossy().to_string();
    }

    fs::create_dir_all(&args.output_dir)?;
    let analysis_path = args
        .analysis_json
        .clone()
        .unwrap_or_else(|| args.output_dir.join("analysis.json"));
    let output = serde_json::to_string_pretty(&result)?;
    fs::write(&analysis_path, output)?;

    if let Some(demo_path) = args.demo_wav.as_ref() {
        let input_path = input_path
            .as_ref()
            .context("--demo-wav requires --input to decode audio")?;
        render_click_demo(input_path, &result, demo_path)?;
        println!("Wrote demo audio: {}", demo_path.display());
    }

    if let Some(viz_dir) = args.viz_dir.as_ref() {
        let input_path = input_path
            .as_ref()
            .context("--viz-dir requires --input to render visualization")?;
        let out_path = viz_dir.join(format!(
            "{}.svg",
            input_path.file_stem().unwrap().to_string_lossy()
        ));
        render_visualization_svg(input_path, &result, &out_path)?;
        println!("Wrote visualization: {}", out_path.display());
    }

    if let Some(sonif_dir) = args.sonif_dir.as_ref() {
        let input_path = input_path
            .as_ref()
            .context("--sonif-dir requires --input to render sonification")?;
        let out_path = render_sonification(input_path, &result, sonif_dir)?;
        println!("Wrote sonification: {}", out_path.display());
    }

    if created_spec && !args.keep_spec {
        let _ = fs::remove_file(&spec_path);
    }

    println!("Wrote analysis: {}", analysis_path.display());
    Ok(())
}

fn render_click_demo(input_path: &Path, analysis: &Analysis, out_path: &Path) -> Result<()> {
    render_sonification_to_path(input_path, analysis, out_path)
}

fn render_sonification(input_path: &Path, analysis: &Analysis, out_dir: &Path) -> Result<PathBuf> {
    let suffix = input_path
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_else(|| ".wav".to_string());
    let out_path = out_dir.join(format!(
        "{}.sonif{}",
        input_path.file_stem().unwrap().to_string_lossy(),
        suffix
    ));
    render_sonification_to_path(input_path, analysis, &out_path)?;
    Ok(out_path)
}

fn render_sonification_to_path(
    input_path: &Path,
    analysis: &Analysis,
    out_path: &Path,
) -> Result<()> {
    ensure_ffmpeg_shared_on_path();
    let (mut audio, sr) =
        demucs::load_audio_ffmpeg(input_path, demucs::SUPPORTED_SAMPLE_RATE as u32, 2)?;
    let sr = sr as usize;
    let length = audio.len_of(Axis(1));

    let metronome = sonify_metronome(analysis, length, sr);
    let boundaries = sonify_boundaries(&analysis.segments, length, sr);

    for ch in 0..audio.len_of(Axis(0)) {
        for i in 0..length {
            let mut value = audio[[ch, i]] + metronome[i] + boundaries[i];
            if value > 1.0 {
                value = 1.0;
            } else if value < -1.0 {
                value = -1.0;
            }
            audio[[ch, i]] = value;
        }
    }

    write_audio_ffmpeg(out_path, &audio, sr as u32)?;
    Ok(())
}

fn sonify_metronome(analysis: &Analysis, length: usize, sr: usize) -> Vec<f32> {
    let mut beats = analysis.beats.clone();
    if !analysis.downbeats.is_empty() {
        let mut filtered = Vec::with_capacity(beats.len());
        for beat in beats.drain(..) {
            let mut min_dist = f32::INFINITY;
            for &downbeat in &analysis.downbeats {
                let dist = (downbeat - beat).abs();
                if dist < min_dist {
                    min_dist = dist;
                }
            }
            if min_dist > 0.03 {
                filtered.push(beat);
            }
        }
        beats = filtered;
    }

    let clicks_beat = librosa_clicks(&beats, sr, 1500.0, 0.1, length);
    let clicks_downbeat = librosa_clicks(&analysis.downbeats, sr, 3000.0, 0.1, length);

    let mut mixed = vec![0.0f32; length];
    for i in 0..length {
        mixed[i] = clicks_beat[i] + clicks_downbeat[i];
    }
    mixed
}

fn sonify_boundaries(segments: &[Segment], length: usize, sr: usize) -> Vec<f32> {
    let riser_freq_start = 40.0;
    let riser_freq_end = 4000.0;
    let riser_duration = 4.0;
    let num_clicks = 25;

    let click_offsets = geomspace(riser_duration, 0.1, num_clicks, false);
    let mut boundaries = Vec::new();
    for seg in segments {
        if seg.label != "start" && seg.label != "end" {
            boundaries.push(seg.start);
        }
    }

    let click_freqs = geomspace(riser_freq_start, riser_freq_end, num_clicks, true);
    let mut click_times = Vec::new();
    let mut click_freqs_out = Vec::new();
    for &boundary in &boundaries {
        for (&offset, &freq) in click_offsets.iter().zip(click_freqs.iter()) {
            let time = boundary - offset;
            if time > 0.0 {
                click_times.push(time);
                click_freqs_out.push(freq);
            }
        }
    }

    let mut y = vec![0.0f32; length];
    for (&time, &freq) in click_times.iter().zip(click_freqs_out.iter()) {
        let click = synthesize_click(sr, freq, 0.1);
        let start = (time * sr as f32) as isize;
        if start < 0 {
            continue;
        }
        let start = start as usize;
        if start >= length {
            continue;
        }
        let end = (start + click.len()).min(length);
        for i in start..end {
            y[i] += click[i - start];
        }
    }

    for seg in segments {
        if seg.label == "start" || seg.label == "end" {
            continue;
        }
        let drop = synthesize_drop(sr, 4000.0, 40.0, 0.5);
        let start = (seg.start * sr as f32) as isize;
        if start < 0 {
            continue;
        }
        let start = start as usize;
        if start >= length {
            continue;
        }
        let end = (start + drop.len()).min(length);
        for i in start..end {
            y[i] += drop[i - start];
        }
    }

    y
}

fn librosa_clicks(
    times: &[f32],
    sr: usize,
    click_freq: f32,
    click_duration: f32,
    length: usize,
) -> Vec<f32> {
    let click = synthesize_click(sr, click_freq, click_duration);
    let mut y = vec![0.0f32; length];
    for &time in times {
        if !time.is_finite() {
            continue;
        }
        let start = (time * sr as f32) as isize;
        if start < 0 {
            continue;
        }
        let start = start as usize;
        if start >= length {
            continue;
        }
        let end = (start + click.len()).min(length);
        for i in start..end {
            y[i] += click[i - start];
        }
    }
    y
}

fn synthesize_click(sr: usize, click_freq: f32, click_duration: f32) -> Vec<f32> {
    if click_duration <= 0.0 || click_freq <= 0.0 || sr == 0 {
        return Vec::new();
    }
    let len = (sr as f32 * click_duration).round() as usize;
    if len == 0 {
        return Vec::new();
    }
    let angular_freq = 2.0 * std::f32::consts::PI * click_freq / sr as f32;
    let envelope = logspace(0.0, -10.0, len, 2.0);
    let mut click = Vec::with_capacity(len);
    for (i, env) in envelope.into_iter().enumerate() {
        let value = (angular_freq * i as f32).sin() * env;
        click.push(value);
    }
    click
}

fn synthesize_drop(
    sr: usize,
    start_freq: f32,
    end_freq: f32,
    duration: f32,
) -> Vec<f32> {
    if duration <= 0.0 || sr == 0 {
        return Vec::new();
    }
    let len = (sr as f32 * duration).round() as usize;
    if len == 0 {
        return Vec::new();
    }
    let freqs = geomspace(start_freq, end_freq, len, true);
    let envelope = logspace(0.0, -4.0, len, 2.0);
    let mut phase = 0.0f32;
    let mut drop = Vec::with_capacity(len);
    for (freq, env) in freqs.into_iter().zip(envelope.into_iter()) {
        phase += 2.0 * std::f32::consts::PI * freq / sr as f32;
        drop.push(phase.sin() * env);
    }
    drop
}

fn logspace(start: f32, end: f32, num: usize, base: f32) -> Vec<f32> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![base.powf(start)];
    }
    let step = (end - start) / (num - 1) as f32;
    (0..num)
        .map(|i| base.powf(start + step * i as f32))
        .collect()
}

fn geomspace(start: f32, end: f32, num: usize, endpoint: bool) -> Vec<f32> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    if start == 0.0 || end == 0.0 {
        return vec![start; num];
    }
    let log_start = start.abs().ln();
    let log_end = end.abs().ln();
    let denom = if endpoint { (num - 1) as f32 } else { num as f32 };
    let step = (log_end - log_start) / denom;
    let mut values = Vec::with_capacity(num);
    for i in 0..num {
        let value = (log_start + step * i as f32).exp();
        values.push(value);
    }
    values
}

fn write_audio_ffmpeg(path: &Path, audio: &Array2<f32>, sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let channels = audio.len_of(Axis(0));
    let samples = audio.len_of(Axis(1));

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-f",
        "f32le",
        "-ac",
        &channels.to_string(),
        "-ar",
        &sample_rate.to_string(),
        "-i",
        "-",
        "-y",
        path.to_string_lossy().as_ref(),
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    let mut child = cmd.spawn().context("Failed to run ffmpeg for output")?;
    if let Some(mut stdin) = child.stdin.take() {
        for i in 0..samples {
            for ch in 0..channels {
                stdin.write_all(&audio[[ch, i]].to_le_bytes())?;
            }
        }
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffmpeg failed: {}", stderr.trim());
    }
    Ok(())
}

fn render_visualization_svg(
    input_path: &Path,
    analysis: &Analysis,
    out_path: &Path,
) -> Result<()> {
    let (audio, _sr) =
        demucs::load_audio_ffmpeg(input_path, demucs::SUPPORTED_SAMPLE_RATE as u32, 1)?;
    let mono: Vec<f32> = audio.row(0).to_vec();
    let rms = compute_rms(&mono, 4096, 1024);

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let width = 1200.0;
    let height = 200.0;
    let margin_left = 60.0;
    let margin_right = 20.0;
    let margin_top = 10.0;
    let margin_bottom = 25.0;
    let gap = 8.0;
    let available = height - margin_top - margin_bottom - gap;
    let top_h = available * 2.0 / 3.0;
    let bottom_h = available - top_h;

    let top_y0 = margin_top;
    let top_y1 = margin_top + top_h;
    let bottom_y0 = top_y1 + gap;
    let bottom_y1 = bottom_y0 + bottom_h;

    let rms_max = rms
        .iter()
        .copied()
        .fold(0.0f32, |a, b| if b > a { b } else { a })
        .max(1e-6);

    let rms_len = rms.len().max(1) as f32;
    let rms_x_max = rms_len - 1.0;
    let rms_scale_x = (width - margin_left - margin_right) / rms_x_max.max(1.0);
    let rms_scale_y = top_h / rms_max;

    let total_time = analysis
        .segments
        .last()
        .map(|s| s.end)
        .unwrap_or(0.0)
        .max(1e-3);
    let time_scale_x = (width - margin_left - margin_right) / total_time;

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"#,
    );

    let title = input_path.file_name().unwrap().to_string_lossy();
    let _ = writeln!(
        svg,
        r#"<text x="{x}" y="{y}" font-size="12" font-family="Arial" fill="black">{}</text>"#,
        title,
        x = margin_left,
        y = margin_top + 10.0
    );

    let mut points = String::new();
    for (i, &value) in rms.iter().enumerate() {
        let x = margin_left + i as f32 * rms_scale_x;
        let y = top_y1 - value * rms_scale_y;
        let _ = write!(points, "{:.2},{:.2} ", x, y);
    }
    let _ = writeln!(
        svg,
        r#"<polyline fill="none" stroke="black" stroke-width="1" points="{}" />"#,
        points.trim_end()
    );

    let _ = writeln!(
        svg,
        r#"<text x="{x}" y="{y}" font-size="10" font-family="Arial" fill="black">RMS</text>"#,
        x = 8.0,
        y = top_y0 + top_h * 0.6
    );

    for seg in &analysis.segments {
        let x0 = margin_left + seg.start * time_scale_x;
        let x1 = margin_left + seg.end * time_scale_x;
        let color = segment_color(&seg.label);
        let _ = writeln!(
            svg,
            r#"<rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}" fill="{color}" />"#,
            x = x0,
            y = bottom_y0,
            w = (x1 - x0).max(0.0),
            h = bottom_h,
            color = color
        );
        let _ = writeln!(
            svg,
            r#"<line x1="{x:.2}" y1="{y0:.2}" x2="{x:.2}" y2="{y1:.2}" stroke="black" stroke-width="1" />"#,
            x = x0,
            y0 = bottom_y0,
            y1 = bottom_y1
        );
        if seg.label != "start" && seg.label != "end" {
            let text_x = (x0 + x1) / 2.0;
            let text_y = bottom_y0 + bottom_h / 2.0 + 4.0;
            let text_color = text_contrast_color(&color);
            let _ = writeln!(
                svg,
                r#"<text x="{x:.2}" y="{y:.2}" font-size="12" font-family="Arial" fill="{color}" text-anchor="middle">{label}</text>"#,
                x = text_x,
                y = text_y,
                color = text_color,
                label = seg.label
            );
        }
    }

    for seg in &analysis.segments {
        if seg.label == "start" {
            continue;
        }
        let x = margin_left + seg.start * time_scale_x;
        let _ = writeln!(
            svg,
            r#"<line x1="{x:.2}" y1="{y0:.2}" x2="{x:.2}" y2="{y1:.2}" stroke="black" stroke-width="1" />"#,
            x = x,
            y0 = bottom_y1,
            y1 = bottom_y1 + 4.0
        );
        let minutes = (seg.start / 60.0).floor() as i32;
        let seconds = (seg.start % 60.0).round() as i32;
        let _ = writeln!(
            svg,
            r#"<text x="{x:.2}" y="{y:.2}" font-size="10" font-family="Arial" fill="black" text-anchor="middle">{:02}:{:02}</text>"#,
            minutes,
            seconds,
            x = x,
            y = bottom_y1 + 16.0
        );
    }

    let _ = writeln!(
        svg,
        r#"<text x="{x}" y="{y}" font-size="10" font-family="Arial" fill="black">Time (min:sec)</text>"#,
        x = margin_left,
        y = height - 4.0
    );

    let _ = writeln!(svg, "</svg>");

    fs::write(out_path, svg)?;
    Ok(())
}

fn compute_rms(y: &[f32], frame_length: usize, hop_length: usize) -> Vec<f32> {
    if y.is_empty() || frame_length == 0 || hop_length == 0 {
        return Vec::new();
    }
    let pad = frame_length / 2;
    let mut padded = vec![0.0f32; pad + y.len() + pad];
    padded[pad..pad + y.len()].copy_from_slice(y);
    let frames = 1 + (padded.len().saturating_sub(frame_length)) / hop_length;
    let mut rms = Vec::with_capacity(frames);
    for i in 0..frames {
        let start = i * hop_length;
        let end = start + frame_length;
        let mut sum = 0.0f32;
        for &v in &padded[start..end] {
            sum += v * v;
        }
        rms.push((sum / frame_length as f32).sqrt());
    }
    rms
}

fn segment_color(label: &str) -> String {
    if label == "start" || label == "end" {
        return "#000000".to_string();
    }
    let value = match label {
        "intro" | "outro" => 1.0,
        "break" | "bridge" => 2.0,
        "inst" | "solo" => 3.0,
        "verse" => 4.0,
        "chorus" => 5.0,
        _ => 3.0,
    };
    let t = (value - 1.0) / (5.0 - 1.0);
    viridis_hex(t)
}

fn viridis_hex(t: f32) -> String {
    let stops = [
        (0.0, [0x44, 0x01, 0x54]),
        (0.25, [0x3b, 0x52, 0x8b]),
        (0.5, [0x21, 0x90, 0x8d]),
        (0.75, [0x5d, 0xc8, 0x63]),
        (1.0, [0xfd, 0xe7, 0x25]),
    ];
    let clamped = t.clamp(0.0, 1.0);
    let mut lower = stops[0];
    let mut upper = stops[stops.len() - 1];
    for window in stops.windows(2) {
        if clamped >= window[0].0 && clamped <= window[1].0 {
            lower = window[0];
            upper = window[1];
            break;
        }
    }
    let span = (upper.0 - lower.0).max(1e-6);
    let local = (clamped - lower.0) / span;
    let mut rgb = [0u8; 3];
    for i in 0..3 {
        let start = lower.1[i] as f32;
        let end = upper.1[i] as f32;
        rgb[i] = (start + (end - start) * local).round() as u8;
    }
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn text_contrast_color(hex: &str) -> String {
    let (r, g, b) = parse_hex_color(hex);
    let luminance = 0.299 * r + 0.587 * g + 0.114 * b;
    if luminance > 0.5 {
        "#000000".to_string()
    } else {
        "#ffffff".to_string()
    }
}

fn parse_hex_color(hex: &str) -> (f32, f32, f32) {
    let hex = hex.trim_start_matches('#');
    if hex.len() != 6 {
        return (0.0, 0.0, 0.0);
    }
    let r = u8::from_str_radix(&hex[0..2], 16).unwrap_or(0) as f32 / 255.0;
    let g = u8::from_str_radix(&hex[2..4], 16).unwrap_or(0) as f32 / 255.0;
    let b = u8::from_str_radix(&hex[4..6], 16).unwrap_or(0) as f32 / 255.0;
    (r, g, b)
}

fn load_config(path: &Path) -> Result<Config> {
    let text = fs::read_to_string(path)?;
    let cfg = serde_json::from_str(&text)?;
    Ok(cfg)
}

fn normalize_config_paths(
    configs: &[PathBuf],
    model_count: usize,
) -> Result<Vec<PathBuf>> {
    if configs.is_empty() {
        bail!("At least one --config-json is required.");
    }
    if configs.len() == 1 && model_count > 1 {
        return Ok(vec![configs[0].clone(); model_count]);
    }
    if configs.len() != model_count {
        bail!(
            "Expected 1 config or {} configs (one per model), got {}.",
            model_count,
            configs.len()
        );
    }
    Ok(configs.to_vec())
}

fn load_configs(paths: &[PathBuf]) -> Result<Vec<Config>> {
    let mut cfgs = Vec::with_capacity(paths.len());
    for path in paths {
        cfgs.push(load_config(path)?);
    }
    Ok(cfgs)
}

fn merge_configs(configs: &[Config]) -> Result<Config> {
    let first = configs
        .first()
        .cloned()
        .context("No configs provided")?;
    for cfg in configs.iter().skip(1) {
        if cfg.sample_rate != first.sample_rate
            || cfg.hop_size != first.hop_size
            || cfg.fps != first.fps
            || cfg.window_size != first.window_size
            || cfg.num_bands != first.num_bands
            || (cfg.fmin - first.fmin).abs() > f32::EPSILON
            || (cfg.fmax - first.fmax).abs() > f32::EPSILON
            || cfg.min_hops_per_beat != first.min_hops_per_beat
            || cfg.export_frames != first.export_frames
        {
            bail!("Config mismatch across ensemble models.");
        }
    }

    let mut merged = first;
    let mut thresholds = Vec::new();
    for cfg in configs {
        if let Some(v) = cfg.best_threshold_downbeat {
            thresholds.push(v);
        }
    }
    if !thresholds.is_empty() {
        let sum: f32 = thresholds.iter().sum();
        merged.best_threshold_downbeat = Some(sum / thresholds.len() as f32);
    }
    Ok(merged)
}

fn resolve_demix_model_name(args: &Args) -> String {
    if let Some(name) = &args.demix_model_name {
        return name.clone();
    }
    match args.demix_backend {
        DemixBackend::Onnx => args
            .demucs_onnx_model
            .file_stem()
            .unwrap_or_else(|| std::ffi::OsStr::new("htdemucs"))
            .to_string_lossy()
            .to_string(),
        DemixBackend::Pytorch => args.demix_model.clone(),
    }
}

fn find_stem_file(stems_dir: &Path, stem: &str) -> Result<Option<PathBuf>> {
    let candidate = stems_dir.join(format!("{}.wav", stem));
    if candidate.is_file() {
        return Ok(Some(candidate));
    }
    if stems_dir.is_dir() {
        for entry in fs::read_dir(stems_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with(&format!("{}.", stem)) {
                bail!(
                    "Stem {} found but is not WAV: {}. Convert stems to PCM WAV first.",
                    stem,
                    name
                );
            }
        }
    }
    Ok(None)
}

fn find_stems_dir(input_path: &Path, demix_dir: &Path, model_name: &str) -> Result<Option<PathBuf>> {
    let mut candidates = Vec::new();
    candidates.push(
        demix_dir
            .join(model_name)
            .join(input_path.file_stem().unwrap()),
    );
    candidates.push(
        PathBuf::from("demix_onnx")
            .join(model_name)
            .join(input_path.file_stem().unwrap()),
    );
    candidates.push(
        PathBuf::from("demix_onnx")
            .join("htdemucs")
            .join(input_path.file_stem().unwrap()),
    );
    candidates.push(
        PathBuf::from("demix")
            .join("htdemucs")
            .join(input_path.file_stem().unwrap()),
    );
    candidates.push(
        PathBuf::from("output")
            .join("htdemucs")
            .join(input_path.file_stem().unwrap()),
    );
    candidates.push(PathBuf::from("demix").join(input_path.file_stem().unwrap()));

    for candidate in candidates {
        if candidate.is_dir() {
            let mut ok = true;
            for stem in STEMS {
                if find_stem_file(&candidate, stem)?.is_none() {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Ok(Some(candidate));
            }
        }
    }
    Ok(None)
}

pub(crate) fn extract_spectrogram(
    stems_dir: &Path,
    spec_path: &Path,
    cfg: &Config,
    debug_dir: Option<&Path>,
    debug_preproc: bool,
) -> Result<Array3<f32>> {
    if let Some(parent) = spec_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if let Some(debug_dir) = debug_dir {
        fs::create_dir_all(debug_dir)?;
    }

    let mut stem_paths = HashMap::new();
    for stem in STEMS {
        let path = find_stem_file(stems_dir, stem)?;
        if let Some(path) = path {
            stem_paths.insert(stem, path);
        } else {
            bail!("Missing stems in {}: {}", stems_dir.display(), stem);
        }
    }

    let num_bins = cfg.window_size / 2;
    let bin_freqs = dsp::fft_frequencies(num_bins, cfg.sample_rate as u32);
    let filterbank = dsp::logarithmic_filterbank(
        &bin_freqs,
        cfg.num_bands,
        cfg.fmin,
        cfg.fmax,
        true,
        true,
    );
    let window = dsp::hann_window(cfg.window_size);

    let write_debug = |name: &str, array: ArrayD<f32>| -> Result<()> {
        if let Some(debug_dir) = debug_dir {
            write_npy_f32(&debug_dir.join(name), &array)?;
        }
        Ok(())
    };

    if debug_preproc {
        write_debug(
            "preproc_bin_freqs.npy",
            Array1::from(bin_freqs.clone()).into_dyn(),
        )?;
        write_debug(
            "preproc_filterbank.npy",
            filterbank.clone().into_dyn(),
        )?;
        write_debug("preproc_window.npy", Array1::from(window.clone()).into_dyn())?;
    }

    let band_count = filterbank.len_of(Axis(1));
    let mut specs = Vec::new();
    for stem in STEMS {
        let path = stem_paths.get(stem).expect("stem path");
        let (audio, sr) = dsp::read_wav_mono(path, Some(cfg.sample_rate as u32))?;
        if sr as usize != cfg.sample_rate {
            bail!(
                "Expected {} Hz but got {} Hz for {}",
                cfg.sample_rate,
                sr,
                path.display()
            );
        }
        let frames = dsp::frame_signal(&audio, cfg.window_size, cfg.hop_size as f32, 0, "normal")?;
        let spectrum = dsp::stft_magnitude(&frames, cfg.window_size, &window)?;
        let filtered = spectrum.dot(&filterbank);
        let logged = dsp::log_spectrogram(&filtered, 1.0, 1.0);
        if debug_preproc {
            write_debug(
                &format!("preproc_{stem}_audio.npy"),
                Array1::from(audio.clone()).into_dyn(),
            )?;
            write_debug(
                &format!("preproc_{stem}_frames.npy"),
                frames.clone().into_dyn(),
            )?;
            write_debug(
                &format!("preproc_{stem}_stft.npy"),
                spectrum.clone().into_dyn(),
            )?;
            write_debug(
                &format!("preproc_{stem}_filtered.npy"),
                filtered.clone().into_dyn(),
            )?;
            write_debug(
                &format!("preproc_{stem}_logspec.npy"),
                logged.clone().into_dyn(),
            )?;
        }
        specs.push(logged);
    }

    let frames = specs[0].len_of(Axis(0));
    let mut spec = Array3::<f32>::zeros((STEMS.len(), frames, band_count));
    for (idx, stem_spec) in specs.into_iter().enumerate() {
        spec.slice_mut(s![idx, .., ..]).assign(&stem_spec);
    }

    write_npy_f32(spec_path, &spec.clone().into_dyn())?;
    Ok(spec)
}

fn run_onnx(model_paths: &[PathBuf], spec: &Array4<f32>) -> Result<HashMap<String, ArrayD<f32>>> {
    if model_paths.is_empty() {
        bail!("At least one --onnx-model is required.");
    }
    let mut accum: HashMap<String, ArrayD<f32>> = HashMap::new();
    for model_path in model_paths {
        let mut session = Session::builder()?.commit_from_file(model_path)?;
        let input = TensorRef::from_array_view(spec)?;
        let outputs = session.run(ort::inputs![input])?;

        let mut logits = HashMap::new();
        for (name, value) in outputs.iter() {
            let arr = value.try_extract_array::<f32>()?.to_owned().into_dyn();
            logits.insert(name.to_string(), arr);
        }

        if accum.is_empty() {
            accum = logits;
        } else {
            for (name, value) in logits {
                let entry = accum
                    .get_mut(&name)
                    .with_context(|| format!("Missing logit {name} in ensemble accumulator"))?;
                add_inplace(entry, &value)?;
            }
        }
    }

    if model_paths.len() > 1 {
        let scale = 1.0 / model_paths.len() as f32;
        for value in accum.values_mut() {
            value.mapv_inplace(|v| v * scale);
        }
    }

    Ok(accum)
}

fn add_inplace(target: &mut ArrayD<f32>, other: &ArrayD<f32>) -> Result<()> {
    if target.shape() != other.shape() {
        bail!(
            "Logit shape mismatch: {:?} vs {:?}",
            target.shape(),
            other.shape()
        );
    }
    Zip::from(target)
        .and(other)
        .for_each(|a, b| *a += *b);
    Ok(())
}

fn read_npy_f32(path: &Path) -> Result<ArrayD<f32>> {
    let mut file = fs::File::open(path)?;
    let mut magic = [0u8; 6];
    file.read_exact(&mut magic)?;
    if &magic != b"\x93NUMPY" {
        bail!("Invalid npy file: {}", path.display());
    }
    let mut version = [0u8; 2];
    file.read_exact(&mut version)?;
    let header_len = match version {
        [1, 0] => file.read_u16::<LittleEndian>()? as usize,
        [2, 0] => file.read_u32::<LittleEndian>()? as usize,
        _ => bail!("Unsupported npy version {:?}",
            version
        ),
    };
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)?;
    let header = String::from_utf8_lossy(&header_bytes);

    let descr = extract_header_quoted(&header, "descr")?;
    if descr != "<f4" {
        bail!("Unsupported npy dtype: {}", descr);
    }
    let fortran_order = extract_header_bool(&header, "fortran_order")?;
    if fortran_order {
        bail!("Fortran-ordered npy arrays are not supported");
    }
    let shape = extract_header_shape(&header)?;
    let count: usize = shape.iter().product();
    let mut data_bytes = vec![0u8; count * 4];
    file.read_exact(&mut data_bytes)?;
    let mut data = Vec::with_capacity(count);
    for chunk in data_bytes.chunks_exact(4) {
        data.push(f32::from_le_bytes([
            chunk[0],
            chunk[1],
            chunk[2],
            chunk[3],
        ]));
    }
    let array = ArrayD::from_shape_vec(IxDyn(&shape), data)?;
    Ok(array)
}

fn write_npy_f32(path: &Path, array: &ArrayD<f32>) -> Result<()> {
    let shape = array.shape();
    let mut shape_str = shape
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    if shape.len() == 1 {
        shape_str.push(',');
    }
    let header_dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({shape_str}), }}"
    );
    let header_len = header_dict.len() + 1;
    let pad_len = (16 - ((10 + header_len) % 16)) % 16;
    let header = format!("{header_dict}{}\n", " ".repeat(pad_len));
    let header_len = header.len();

    let mut file = fs::File::create(path)?;
    file.write_all(b"\x93NUMPY")?;
    file.write_all(&[1, 0])?;
    file.write_u16::<LittleEndian>(header_len as u16)?;
    file.write_all(header.as_bytes())?;

    let array = array.as_standard_layout();
    for v in array.iter() {
        file.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn extract_header_quoted(header: &str, key: &str) -> Result<String> {
    let pattern = format!("'{}':", key);
    let start = header.find(&pattern).context("Missing header key")? + pattern.len();
    let rest = header[start..].trim_start();
    if !rest.starts_with('\'') {
        bail!("Invalid npy header for key {}", key);
    }
    let rest = &rest[1..];
    let end = rest.find('\'').context("Invalid npy header string")?;
    Ok(rest[..end].to_string())
}

fn extract_header_bool(header: &str, key: &str) -> Result<bool> {
    let pattern = format!("'{}':", key);
    let start = header.find(&pattern).context("Missing header key")? + pattern.len();
    let rest = header[start..].trim_start();
    if rest.starts_with("True") {
        Ok(true)
    } else if rest.starts_with("False") {
        Ok(false)
    } else {
        bail!("Invalid npy header bool for key {}", key);
    }
}

fn extract_header_shape(header: &str) -> Result<Vec<usize>> {
    let pattern = "'shape':";
    let start = header.find(pattern).context("Missing header shape")? + pattern.len();
    let rest = header[start..].trim_start();
    let open = rest.find('(').context("Invalid npy header shape")?;
    let close = rest.find(')').context("Invalid npy header shape")?;
    let inner = &rest[open + 1..close];
    let mut shape = Vec::new();
    for part in inner.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        shape.push(part.parse::<usize>()?);
    }
    if shape.is_empty() {
        bail!("Invalid npy header shape");
    }
    Ok(shape)
}
fn squeeze_batch(arr: ArrayD<f32>) -> ArrayD<f32> {
    if arr.ndim() > 1 && arr.shape()[0] == 1 {
        arr.index_axis_move(Axis(0), 0).into_dyn()
    } else {
        arr
    }
}

fn trim_logits(logits: &HashMap<String, ArrayD<f32>>, frames: usize) -> Result<HashMap<String, ArrayD<f32>>> {
    let mut trimmed = HashMap::new();
    for (name, value) in logits {
        let sliced = match value.ndim() {
            3 => {
                let view = value.view().into_dimensionality::<Ix3>()?;
                view.slice(s![.., .., 0..frames]).to_owned().into_dyn()
            }
            2 => {
                let view = value.view().into_dimensionality::<Ix2>()?;
                view.slice(s![.., 0..frames]).to_owned().into_dyn()
            }
            1 => {
                let view = value.view().into_dimensionality::<Ix1>()?;
                view.slice(s![0..frames]).to_owned().into_dyn()
            }
            _ => value.clone(),
        };
        trimmed.insert(name.clone(), sliced);
    }
    Ok(trimmed)
}

fn sigmoid(arr: &Array1<f32>) -> Array1<f32> {
    arr.mapv(|x| 1.0 / (1.0 + (-x).exp()))
}

fn softmax_axis0(arr: &Array2<f32>) -> Array2<f32> {
    let (rows, cols) = arr.dim();
    let mut out = Array2::<f32>::zeros((rows, cols));
    for col in 0..cols {
        let mut max_val = f32::NEG_INFINITY;
        for row in 0..rows {
            max_val = max_val.max(arr[[row, col]]);
        }
        let mut sum = 0.0;
        for row in 0..rows {
            let val = (arr[[row, col]] - max_val).exp();
            out[[row, col]] = val;
            sum += val;
        }
        if sum > 0.0 {
            for row in 0..rows {
                out[[row, col]] /= sum;
            }
        }
    }
    out
}

fn local_maxima(arr: &Array1<f32>, filter_size: usize) -> Result<Array1<f32>> {
    if filter_size % 2 == 0 {
        bail!("filter_size must be odd.");
    }
    let pad = filter_size / 2;
    let n = arr.len();
    let mut padded = vec![f32::NEG_INFINITY; n + 2 * pad];
    for i in 0..n {
        padded[pad + i] = arr[i];
    }

    let mut output = Array1::<f32>::zeros(n);
    for i in 0..n {
        let window = &padded[i..i + filter_size];
        let mut max_val = f32::NEG_INFINITY;
        for &v in window {
            max_val = max_val.max(v);
        }
        if window[pad] == max_val {
            output[i] = arr[i];
        }
    }
    Ok(output)
}

fn peak_picking(boundary: &Array1<f32>, window_past: usize, window_future: usize) -> Result<Array1<f32>> {
    let window_size = window_past + window_future;
    if window_size % 2 != 0 {
        bail!("window_past + window_future must be even.");
    }
    let window_size = window_size + 1;
    let n = boundary.len();

    let mut padded = vec![0.0f32; n + window_past + window_future];
    for i in 0..n {
        padded[window_past + i] = boundary[i];
    }

    let mut local_maxima = vec![false; n];
    for i in 0..n {
        let window = &padded[i..i + window_size];
        let mut max_val = f32::NEG_INFINITY;
        for &v in window {
            max_val = max_val.max(v);
        }
        if boundary[i] == max_val && boundary[i] > 0.0 {
            local_maxima[i] = true;
        }
    }

    let mut prefix = vec![0.0f32; padded.len() + 1];
    for i in 0..padded.len() {
        prefix[i + 1] = prefix[i] + padded[i];
    }

    let mut strength_values = vec![0.0f32; n];
    for i in 0..n {
        let past_start = i;
        let past_end = i + window_past;
        let future_start = i + window_past + 1;
        let future_end = future_start + window_future;

        let past_mean = if window_past > 0 {
            (prefix[past_end] - prefix[past_start]) / window_past as f32
        } else {
            0.0
        };
        let future_mean = if window_future > 0 {
            (prefix[future_end] - prefix[future_start]) / window_future as f32
        } else {
            0.0
        };

        strength_values[i] = boundary[i] - ((past_mean + future_mean) / 2.0);
    }

    let mut strength_activations = Array1::<f32>::zeros(n);
    for i in 0..n {
        if local_maxima[i] {
            strength_activations[i] = strength_values[i];
        }
    }
    Ok(strength_activations)
}

fn event_frames_to_time(frames: &[bool], sample_rate: usize, hop_size: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for (idx, &flag) in frames.iter().enumerate() {
        if flag {
            out.push(idx as f32 * hop_size as f32 / sample_rate as f32);
        }
    }
    out
}

fn estimate_tempo_from_beats(beats: &[f32]) -> Option<i32> {
    if beats.len() < 2 {
        return None;
    }
    let mut bpm_values = Vec::new();
    for i in 1..beats.len() {
        let diff = beats[i] - beats[i - 1];
        if diff > 0.0 {
            let bpm = (60.0 / diff).round() as usize;
            bpm_values.push(bpm);
        }
    }
    if bpm_values.is_empty() {
        return None;
    }
    let max_bpm = *bpm_values.iter().max().unwrap();
    let mut counts = vec![0usize; max_bpm + 1];
    for bpm in bpm_values {
        if bpm < counts.len() {
            counts[bpm] += 1;
        }
    }
    let mut best_bpm = None;
    let mut best_count = 0usize;
    for (bpm, &count) in counts.iter().enumerate() {
        if count > best_count {
            best_count = count;
            best_bpm = Some(bpm as i32);
        }
    }
    best_bpm
}

fn to_1d(arr: ArrayD<f32>) -> Result<Array1<f32>> {
    match arr.ndim() {
        1 => Ok(arr.into_dimensionality::<Ix1>()?),
        2 => {
            let arr2 = arr.into_dimensionality::<Ix2>()?;
            if arr2.nrows() == 1 {
                Ok(arr2.index_axis(Axis(0), 0).to_owned())
            } else if arr2.ncols() == 1 {
                Ok(arr2.column(0).to_owned())
            } else {
                bail!("Expected 1D array, got 2D with shape {:?}", arr2.dim());
            }
        }
        _ => bail!("Expected 1D array, got {}D", arr.ndim()),
    }
}

fn to_2d(arr: ArrayD<f32>) -> Result<Array2<f32>> {
    match arr.ndim() {
        2 => Ok(arr.into_dimensionality::<Ix2>()?),
        3 => {
            let arr3 = arr.into_dimensionality::<Ix3>()?;
            if arr3.len_of(Axis(0)) == 1 {
                Ok(arr3.index_axis(Axis(0), 0).to_owned())
            } else {
                bail!("Expected 2D array, got 3D with shape {:?}", arr3.dim());
            }
        }
        _ => bail!("Expected 2D array, got {}D", arr.ndim()),
    }
}

pub(crate) fn postprocess(logits: &HashMap<String, ArrayD<f32>>, cfg: &Config) -> Result<Analysis> {
    let logits_beat = squeeze_batch(
        logits
            .get("logits_beat")
            .context("Missing logits_beat")?
            .clone(),
    );
    let logits_downbeat = squeeze_batch(
        logits
            .get("logits_downbeat")
            .context("Missing logits_downbeat")?
            .clone(),
    );
    let logits_section = squeeze_batch(
        logits
            .get("logits_section")
            .context("Missing logits_section")?
            .clone(),
    );
    let logits_function = squeeze_batch(
        logits
            .get("logits_function")
            .context("Missing logits_function")?
            .clone(),
    );

    let logits_beat = to_1d(logits_beat)?;
    let logits_downbeat = to_1d(logits_downbeat)?;
    let logits_section = to_1d(logits_section)?;
    let logits_function = to_2d(logits_function)?;

    let raw_prob_beats = sigmoid(&logits_beat);
    let raw_prob_downbeats = sigmoid(&logits_downbeat);

    let activations_beat = raw_prob_beats.clone();
    let activations_downbeat = raw_prob_downbeats.clone();
    let activations_no = (&Array1::from_elem(activations_beat.len(), 1.0) - &activations_beat
        + &Array1::from_elem(activations_downbeat.len(), 1.0) - &activations_downbeat)
        / 2.0;
    let mut activations_xbeat = &activations_beat - &activations_downbeat;
    activations_xbeat.mapv_inplace(|v| v.max(1e-8));

    let frames = activations_beat.len();
    let mut activations_combined = Array2::<f32>::zeros((frames, 3));
    for i in 0..frames {
        activations_combined[[i, 0]] = activations_xbeat[i];
        activations_combined[[i, 1]] = activations_downbeat[i];
        activations_combined[[i, 2]] = activations_no[i];
        let sum = activations_combined.row(i).sum();
        if sum > 0.0 {
            for j in 0..3 {
                activations_combined[[i, j]] /= sum;
            }
        }
    }

    let threshold = cfg
        .best_threshold_downbeat
        .or(cfg.threshold_downbeat)
        .unwrap_or(0.19);

    let postprocessor = dbn::DBNDownBeatTrackingProcessor::new(&[3, 4], threshold, cfg.fps)?;
    let pred_downbeat_times =
        postprocessor.process(&activations_combined.slice(s![.., 0..2]).to_owned());

    let mut beats = Vec::new();
    let mut beat_positions = Vec::new();
    let mut downbeats = Vec::new();
    for (time, beat_pos) in pred_downbeat_times {
        beats.push(time);
        beat_positions.push(beat_pos as i32);
        if (beat_pos - 1.0).abs() < f32::EPSILON {
            downbeats.push(time);
        }
    }

    let raw_prob_sections = sigmoid(&logits_section);
    let raw_prob_functions = softmax_axis0(&logits_function);

    let filter_size = 4 * cfg.min_hops_per_beat + 1;
    let prob_sections = local_maxima(&raw_prob_sections, filter_size)?;
    let prob_functions = raw_prob_functions;

    let boundary_candidates = peak_picking(&prob_sections, 12 * cfg.fps, 12 * cfg.fps)?;
    let boundary: Vec<bool> = boundary_candidates.iter().map(|&v| v > 0.0).collect();

    let duration = prob_sections.len() as f32 * cfg.hop_size as f32 / cfg.sample_rate as f32;
    let mut pred_boundary_times = event_frames_to_time(&boundary, cfg.sample_rate, cfg.hop_size);
    if pred_boundary_times.is_empty() || pred_boundary_times[0] != 0.0 {
        pred_boundary_times.insert(0, 0.0);
    }
    if pred_boundary_times.last().copied().unwrap_or(0.0) != duration {
        pred_boundary_times.push(duration);
    }

    let mut pred_boundaries = Vec::new();
    for idx in 0..pred_boundary_times.len() - 1 {
        pred_boundaries.push((pred_boundary_times[idx], pred_boundary_times[idx + 1]));
    }

    let mut boundary_indices = Vec::new();
    for (idx, &flag) in boundary.iter().enumerate() {
        if flag && idx > 0 {
            boundary_indices.push(idx);
        }
    }

    let mut labels = Vec::new();
    let mut start = 0usize;
    for &end in &boundary_indices {
        if end > start {
            let segment = prob_functions.slice(s![.., start..end]);
            let mean = segment.mean_axis(Axis(1)).unwrap();
            labels.push(argmax(&mean) as usize);
        }
        start = end;
    }
    if start < prob_functions.len_of(Axis(1)) {
        let segment = prob_functions.slice(s![.., start..]);
        let mean = segment.mean_axis(Axis(1)).unwrap();
        labels.push(argmax(&mean) as usize);
    }
    let segments = pred_boundaries
        .into_iter()
        .zip(labels.into_iter())
        .map(|((start, end), label)| Segment {
            start,
            end,
            label: HARMONIX_LABELS
                .get(label)
                .unwrap_or(&"unknown")
                .to_string(),
        })
        .collect::<Vec<_>>();

    let bpm = estimate_tempo_from_beats(&beats);

    Ok(Analysis {
        bpm,
        beats,
        downbeats,
        beat_positions,
        segments,
        path: String::new(),
    })
}

fn argmax(arr: &Array1<f32>) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in arr.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

fn ensure_ffmpeg_shared_on_path() {
    if let Some(ffmpeg_path) = which_in_path("ffmpeg.exe").or_else(|| which_in_path("ffmpeg")) {
        if let Some(dir) = ffmpeg_path.parent() {
            if has_shared_ffmpeg_dlls(dir) {
                return;
            }
        }
    }

    let local_appdata = env::var_os("LOCALAPPDATA");
    let Some(local_appdata) = local_appdata else {
        return;
    };
    let packages_dir = PathBuf::from(local_appdata)
        .join("Microsoft")
        .join("WinGet")
        .join("Packages");
    if !packages_dir.exists() {
        return;
    }

    for entry in walkdir::WalkDir::new(packages_dir) {
        let Ok(entry) = entry else {
            continue;
        };
        if !entry.file_type().is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("avcodec-") && name.ends_with(".dll") {
            if let Some(dir) = entry.path().parent() {
                prepend_path(dir);
            }
            return;
        }
    }
}

fn which_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn has_shared_ffmpeg_dlls(dir: &Path) -> bool {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("avcodec-") && name.ends_with(".dll") {
                return true;
            }
        }
    }
    false
}

fn prepend_path(dir: &Path) {
    let mut new_path = dir.as_os_str().to_owned();
    new_path.push(";");
    if let Some(current) = env::var_os("PATH") {
        new_path.push(current);
    }
    unsafe {
        env::set_var("PATH", new_path);
    }
}

fn demix_audio_onnx(
    input_path: &Path,
    demix_dir: &Path,
    model_path: &Path,
    model_name: &str,
    shift_offset: Option<usize>,
) -> Result<()> {
    ensure_ffmpeg_shared_on_path();
    let (audio, sr) = demucs::load_audio_ffmpeg(input_path, demucs::SUPPORTED_SAMPLE_RATE as u32, 2)?;
    if sr as usize != demucs::SUPPORTED_SAMPLE_RATE {
        bail!("Demucs ONNX expects 44100 Hz audio, got {}", sr);
    }

    let mut model = demucs::DemucsOnnx::new(model_path)?;
    let stems = model.separate(&audio, shift_offset)?;

    let out_dir = demix_dir
        .join(model_name)
        .join(input_path.file_stem().unwrap());
    fs::create_dir_all(&out_dir)?;
    for (stem_name, stem_audio) in model.sources().iter().zip(stems.outer_iter()) {
        let path = out_dir.join(format!("{}.wav", stem_name));
        demucs::write_wav(&path, &stem_audio.to_owned(), sr as u32)?;
    }

    Ok(())
}
pub(crate) mod dsp {
    use super::*;
    use byteorder::{LittleEndian, ReadBytesExt};
    use realfft::RealFftPlanner;
    use std::io::Cursor;

    pub(crate) fn read_wav_mono(path: &Path, expected_sr: Option<u32>) -> Result<(Vec<f32>, u32)> {
        let mut file = fs::File::open(path)?;
        let mut header = [0u8; 12];
        file.read_exact(&mut header)?;
        if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
            bail!("Unsupported WAV header: {}", path.display());
        }

        let mut fmt_chunk: Option<Vec<u8>> = None;
        let mut data_offset: Option<u64> = None;
        let mut data_size: Option<usize> = None;

        loop {
            let mut chunk_header = [0u8; 8];
            if file.read_exact(&mut chunk_header).is_err() {
                break;
            }
            let mut cursor = Cursor::new(chunk_header);
            let mut chunk_id = [0u8; 4];
            cursor.read_exact(&mut chunk_id)?;
            let chunk_size = cursor.read_u32::<LittleEndian>()? as usize;

            if &chunk_id == b"fmt " {
                let mut buf = vec![0u8; chunk_size];
                file.read_exact(&mut buf)?;
                fmt_chunk = Some(buf);
            } else if &chunk_id == b"data" {
                data_offset = Some(file.stream_position()?);
                data_size = Some(chunk_size);
                file.seek(SeekFrom::Current(chunk_size as i64))?;
            } else {
                file.seek(SeekFrom::Current(chunk_size as i64))?;
            }

            if chunk_size % 2 == 1 {
                file.seek(SeekFrom::Current(1))?;
            }
        }

        let fmt_chunk = fmt_chunk.context("Missing fmt chunk in WAV")?;
        let data_offset = data_offset.context("Missing data chunk in WAV")?;
        let data_size = data_size.context("Missing data chunk size")?;

        if fmt_chunk.len() < 16 {
            bail!("Incomplete fmt chunk in WAV: {}", path.display());
        }

        let mut cursor = Cursor::new(&fmt_chunk);
        let mut audio_format = cursor.read_u16::<LittleEndian>()?;
        let num_channels = cursor.read_u16::<LittleEndian>()? as usize;
        let sample_rate = cursor.read_u32::<LittleEndian>()?;
        let _byte_rate = cursor.read_u32::<LittleEndian>()?;
        let _block_align = cursor.read_u16::<LittleEndian>()?;
        let bits_per_sample = cursor.read_u16::<LittleEndian>()?;

        if audio_format == 0xFFFE && fmt_chunk.len() >= 40 {
            let subformat = &fmt_chunk[24..40];
            audio_format = u16::from_le_bytes([subformat[0], subformat[1]]);
        }

        if let Some(expected) = expected_sr {
            if expected != sample_rate {
                bail!(
                    "Expected {} Hz but got {} Hz for {}",
                    expected,
                    sample_rate,
                    path.display()
                );
            }
        }

        file.seek(SeekFrom::Start(data_offset))?;
        let mut raw = vec![0u8; data_size];
        file.read_exact(&mut raw)?;

        let mut samples: Vec<f32> = Vec::new();
        match audio_format {
            1 => match bits_per_sample {
                8 => {
                    samples = raw
                        .into_iter()
                        .map(|v| (v as f32 - 128.0) / 128.0)
                        .collect();
                }
                16 => {
                    let mut cursor = Cursor::new(raw);
                    while let Ok(val) = cursor.read_i16::<LittleEndian>() {
                        samples.push(val as f32 / i16::MAX as f32);
                    }
                }
                24 => {
                    let mut idx = 0usize;
                    while idx + 2 < raw.len() {
                        let b0 = raw[idx] as i32;
                        let b1 = (raw[idx + 1] as i32) << 8;
                        let b2 = (raw[idx + 2] as i32) << 16;
                        let mut val = b0 | b1 | b2;
                        let sign_bit = 1 << 23;
                        if val & sign_bit != 0 {
                            val -= 1 << 24;
                        }
                        samples.push(val as f32 / ((1 << 23) - 1) as f32);
                        idx += 3;
                    }
                }
                32 => {
                    let mut cursor = Cursor::new(raw);
                    while let Ok(val) = cursor.read_i32::<LittleEndian>() {
                        samples.push(val as f32 / i32::MAX as f32);
                    }
                }
                _ => bail!("Unsupported PCM depth: {} bits", bits_per_sample),
            },
            3 => match bits_per_sample {
                32 => {
                    let mut cursor = Cursor::new(raw);
                    while let Ok(val) = cursor.read_f32::<LittleEndian>() {
                        samples.push(val);
                    }
                }
                64 => {
                    let mut cursor = Cursor::new(raw);
                    while let Ok(val) = cursor.read_f64::<LittleEndian>() {
                        samples.push(val as f32);
                    }
                }
                _ => bail!("Unsupported float depth: {} bits", bits_per_sample),
            },
            _ => bail!("Unsupported WAV format {} in {}", audio_format, path.display()),
        }

        if num_channels > 1 {
            let frames = samples.len() / num_channels;
            let mut mono = Vec::with_capacity(frames);
            for i in 0..frames {
                let mut sum = 0.0;
                for ch in 0..num_channels {
                    sum += samples[i * num_channels + ch];
                }
                mono.push(sum / num_channels as f32);
            }
            samples = mono;
        }

        Ok((samples, sample_rate))
    }

    pub fn hann_window(size: usize) -> Vec<f32> {
        if size == 0 {
            return Vec::new();
        }
        if size == 1 {
            return vec![1.0];
        }
        let mut window = Vec::with_capacity(size);
        let denom = (size - 1) as f32;
        for n in 0..size {
            let value = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / denom).cos());
            window.push(value);
        }
        window
    }

    pub fn frame_signal(
        signal: &[f32],
        frame_size: usize,
        hop_size: f32,
        origin: i32,
        end: &str,
    ) -> Result<Array2<f32>> {
        if end != "normal" && end != "extend" {
            bail!("Unsupported end mode: {}", end);
        }
        let hop = hop_size as f64;
        let len = signal.len() as f64;
        let num_frames = if end == "extend" {
            (len / hop).floor() + 1.0
        } else {
            (len / hop).ceil()
        } as usize;

        let hop_int = hop_size.round() as usize;
        let use_fast = origin == 0 && (hop_size - hop_int as f32).abs() < 1e-6;
        let mut frames = Array2::<f32>::zeros((num_frames, frame_size));

        if use_fast {
            let pad_left = frame_size / 2;
            let ref_last = (num_frames - 1) * hop_int;
            let pad_right = (ref_last + frame_size).saturating_sub(signal.len() + pad_left);
            let mut padded = vec![0.0f32; signal.len() + pad_left + pad_right];
            padded[pad_left..pad_left + signal.len()].copy_from_slice(signal);

            for i in 0..num_frames {
                let start = i * hop_int;
                let slice = &padded[start..start + frame_size];
                frames.slice_mut(s![i, ..]).assign(&Array1::from(slice.to_vec()));
            }
            return Ok(frames);
        }

        for i in 0..num_frames {
            let frame = signal_frame(signal, i, frame_size, hop_size, origin, 0.0);
            frames.slice_mut(s![i, ..]).assign(&Array1::from(frame));
        }
        Ok(frames)
    }

    fn signal_frame(
        signal: &[f32],
        index: usize,
        frame_size: usize,
        hop_size: f32,
        origin: i32,
        pad: f32,
    ) -> Vec<f32> {
        let num_samples = signal.len() as isize;
        let ref_sample = (index as f32 * hop_size) as isize;
        let mut start = ref_sample - frame_size as isize / 2 - origin as isize;
        let mut stop = start + frame_size as isize;

        if start >= 0 && stop <= num_samples {
            return signal[start as usize..stop as usize].to_vec();
        }

        let mut frame = vec![pad; frame_size];
        let mut left = 0isize;
        let mut right = 0isize;
        if start < 0 {
            left = std::cmp::min(stop, 0) - start;
            start = 0;
        }
        if stop > num_samples {
            right = stop - std::cmp::max(start, num_samples);
            stop = num_samples;
        }

        let left_usize = left.max(0) as usize;
        let right_usize = right.max(0) as usize;
        let start_usize = start.max(0) as usize;
        let stop_usize = stop.max(0) as usize;
        if stop_usize > start_usize {
            frame[left_usize..frame_size - right_usize]
                .copy_from_slice(&signal[start_usize..stop_usize]);
        }
        frame
    }

    pub fn fft_frequencies(num_fft_bins: usize, sample_rate: u32) -> Vec<f32> {
        let n = (num_fft_bins * 2) as f32;
        (0..num_fft_bins)
            .map(|i| i as f32 * sample_rate as f32 / n)
            .collect()
    }

    fn log_frequencies(bands_per_octave: usize, fmin: f32, fmax: f32, fref: f32) -> Vec<f32> {
        let left = (fmin / fref).log2() * bands_per_octave as f32;
        let right = (fmax / fref).log2() * bands_per_octave as f32;
        let left = left.floor() as i32;
        let right = right.ceil() as i32;
        let mut freqs = Vec::new();
        for i in left..right {
            let freq = fref * 2.0f32.powf(i as f32 / bands_per_octave as f32);
            freqs.push(freq);
        }
        freqs.retain(|&f| f >= fmin && f <= fmax);
        freqs
    }

    fn frequencies2bins(
        frequencies: &[f32],
        bin_frequencies: &[f32],
        unique_bins: bool,
    ) -> Vec<usize> {
        let mut indices = Vec::with_capacity(frequencies.len());
        for &freq in frequencies {
            let idx = bin_frequencies.partition_point(|&v| v < freq);
            let mut idx = idx.clamp(1, bin_frequencies.len() - 1);
            let left = bin_frequencies[idx - 1];
            let right = bin_frequencies[idx];
            if freq - left < right - freq {
                idx -= 1;
            }
            indices.push(idx);
        }
        if unique_bins {
            indices.sort_unstable();
            indices.dedup();
        }
        indices
    }

    fn triangular_filterbank(bins: &[usize], num_bins: usize, norm_filters: bool) -> Array2<f32> {
        if bins.len() < 3 {
            panic!("Not enough bins to create triangular filters.");
        }
        let mut filters = Array2::<f32>::zeros((num_bins, bins.len() - 2));
        for i in 0..bins.len() - 2 {
            let start = bins[i] as isize;
            let mut center = bins[i + 1] as isize;
            let mut stop = bins[i + 2] as isize;
            if stop - start < 2 {
                center = start;
                stop = start + 1;
            }
            let start_usize = start.max(0) as usize;
            let stop_usize = stop.max(0) as usize;
            let mut data = vec![0.0f32; stop_usize.saturating_sub(start_usize)];
            let up_len = (center - start).max(0) as usize;
            let down_len = (stop - center).max(0) as usize;
            if up_len > 0 {
                for idx in 0..up_len {
                    data[idx] = idx as f32 / up_len as f32;
                }
            }
            if down_len > 0 {
                for idx in 0..down_len {
                    let pos = up_len + idx;
                    if pos < data.len() {
                        data[pos] = 1.0 - idx as f32 / down_len as f32;
                    }
                }
            }
            if norm_filters {
                let sum: f32 = data.iter().sum();
                if sum > 0.0 {
                    for v in &mut data {
                        *v /= sum;
                    }
                }
            }
            for (offset, &val) in data.iter().enumerate() {
                let bin = start_usize + offset;
                if bin < num_bins {
                    filters[[bin, i]] = val;
                }
            }
        }
        filters
    }
    pub fn logarithmic_filterbank(
        bin_frequencies: &[f32],
        num_bands: usize,
        fmin: f32,
        fmax: f32,
        norm_filters: bool,
        unique_filters: bool,
    ) -> Array2<f32> {
        let freqs = log_frequencies(num_bands, fmin, fmax, 440.0);
        let bins = frequencies2bins(&freqs, bin_frequencies, unique_filters);
        triangular_filterbank(&bins, bin_frequencies.len(), norm_filters)
    }

    pub fn stft_magnitude(
        frames: &Array2<f32>,
        fft_size: usize,
        window: &[f32],
    ) -> Result<Array2<f32>> {
        let (num_frames, frame_size) = frames.dim();
        if window.len() != frame_size {
            bail!("window length does not match frame_size");
        }
        let mut planner = RealFftPlanner::<f32>::new();
        let rfft = planner.plan_fft_forward(fft_size);
        let mut input = vec![0.0f32; fft_size];
        let mut output = rfft.make_output_vec();
        let num_bins = fft_size / 2;
        let mut spec = Array2::<f32>::zeros((num_frames, num_bins));

        for frame_idx in 0..num_frames {
            let frame = frames.row(frame_idx);
            for i in 0..frame_size {
                input[i] = frame[i] * window[i];
            }
            for i in frame_size..fft_size {
                input[i] = 0.0;
            }
            rfft.process(&mut input, &mut output)?;
            for bin in 0..num_bins {
                let c = output[bin];
                spec[[frame_idx, bin]] = (c.re * c.re + c.im * c.im).sqrt();
            }
        }
        Ok(spec)
    }

    pub fn log_spectrogram(spec: &Array2<f32>, mul: f32, add: f32) -> Array2<f32> {
        spec.mapv(|v| (v * mul + add).log10())
    }
}
mod demucs {
    use super::*;
    use num_complex::Complex32;
    use rand::Rng;
    use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
    use std::sync::Arc;

    pub const SUPPORTED_SAMPLE_RATE: usize = 44100;
    const FFT_WINDOW_SIZE: usize = 4096;
    const FFT_HOP_SIZE: usize = 1024;
    const OVERLAP: f32 = 0.25;
    const MAX_SHIFT_SECS: f32 = 0.5;
    const TRANSITION_POWER: f32 = 1.0;

    const SOURCES_4: [&str; 4] = ["drums", "bass", "other", "vocals"];
    const SOURCES_6: [&str; 6] = ["drums", "bass", "other", "vocals", "guitar", "piano"];

    pub struct DemucsOnnx {
        session: Session,
        input_names: Vec<String>,
        segment_samples: usize,
        nb_sources: usize,
        sources: Vec<String>,
        pad: usize,
        pad_end: usize,
        padded_segment_samples: usize,
        stft_frames: usize,
        nb_bins: usize,
        window: Vec<f32>,
        normalized_window: Vec<f32>,
        rfft: Arc<dyn RealToComplex<f32>>,
        irfft: Arc<dyn ComplexToReal<f32>>,
    }

    impl DemucsOnnx {
        pub fn new(model_path: &Path) -> Result<Self> {
            if !model_path.is_file() {
                bail!("Demucs ONNX model not found: {}", model_path.display());
            }
            let session = Session::builder()?.commit_from_file(model_path)?;
            let input_names = session
                .inputs()
                .iter()
                .map(|i| i.name().to_string())
                .collect::<Vec<_>>();
            let output_names = session
                .outputs()
                .iter()
                .map(|o| o.name().to_string())
                .collect::<Vec<_>>();

            if input_names.len() < 2 {
                bail!("Demucs ONNX model must have 2 inputs");
            }
            if output_names.len() < 2 {
                bail!("Demucs ONNX model must have 2 outputs");
            }

            let input_shape = session.inputs()[0]
                .dtype()
                .tensor_shape()
                .context("Demucs input shape missing")?;
            if input_shape.len() < 3 {
                bail!("Unexpected demucs input shape");
            }
            let segment_samples = input_shape[2] as isize;
            if segment_samples <= 0 {
                bail!("Demucs segment length is dynamic or invalid");
            }
            let segment_samples = segment_samples as usize;

            let output_shape = session.outputs()[0]
                .dtype()
                .tensor_shape()
                .context("Demucs output shape missing")?;
            if output_shape.len() < 2 {
                bail!("Unexpected demucs output shape");
            }
            let nb_sources = output_shape[1] as isize;
            if nb_sources <= 0 {
                bail!("Demucs sources dimension is dynamic or invalid");
            }
            let nb_sources = nb_sources as usize;

            let sources = if nb_sources == 6 {
                SOURCES_6.iter().map(|s| s.to_string()).collect()
            } else {
                SOURCES_4.iter().map(|s| s.to_string()).collect()
            };

            let pad = (FFT_HOP_SIZE / 2) * 3;
            let le = (segment_samples as f32 / FFT_HOP_SIZE as f32).ceil() as usize;
            let pad_end = pad + le * FFT_HOP_SIZE - segment_samples;
            let padded_segment_samples = segment_samples + pad + pad_end;
            let stft_frames = padded_segment_samples / FFT_HOP_SIZE + 1;
            let nb_bins = FFT_WINDOW_SIZE / 2 + 1;

            let window = hann_window();
            let normalized_window = normalized_window(&window, stft_frames);

            let mut planner = RealFftPlanner::<f32>::new();
            let rfft = planner.plan_fft_forward(FFT_WINDOW_SIZE);
            let irfft = planner.plan_fft_inverse(FFT_WINDOW_SIZE);

            Ok(Self {
                session,
                input_names,
                segment_samples,
                nb_sources,
                sources,
                pad,
                pad_end,
                padded_segment_samples,
                stft_frames,
                nb_bins,
                window,
                normalized_window,
                rfft,
                irfft,
            })
        }

        pub fn sources(&self) -> &[String] {
            &self.sources
        }

        pub fn separate(
            &mut self,
            audio: &Array2<f32>,
            shift_offset: Option<usize>,
        ) -> Result<Array3<f32>> {
            if audio.nrows() != 2 {
                bail!("audio must have shape (2, samples)");
            }
            let length = audio.len_of(Axis(1));
            let max_shift = (MAX_SHIFT_SECS * SUPPORTED_SAMPLE_RATE as f32) as usize;

            let mut mean_sum = 0.0;
            for i in 0..length {
                mean_sum += (audio[[0, i]] + audio[[1, i]]) * 0.5;
            }
            let ref_mean = mean_sum / length as f32;
            let mut var_sum = 0.0;
            for i in 0..length {
                let m = (audio[[0, i]] + audio[[1, i]]) * 0.5;
                var_sum += (m - ref_mean) * (m - ref_mean);
            }
            let mut ref_std = if length > 1 {
                (var_sum / (length as f32 - 1.0)).sqrt()
            } else {
                1.0
            };
            if ref_std == 0.0 {
                ref_std = 1.0;
            }

            let padded_length = length + 2 * max_shift;
            let mut padded_mix = Array2::<f32>::zeros((2, padded_length));
            for ch in 0..2 {
                for i in 0..length {
                    padded_mix[[ch, max_shift + i]] = (audio[[ch, i]] - ref_mean) / ref_std;
                }
            }

            let shift_offset = if let Some(offset) = shift_offset {
                if offset >= max_shift {
                    bail!(
                        "demucs_shift must be in [0, {}), got {}",
                        max_shift,
                        offset
                    );
                }
                offset
            } else {
                rand::thread_rng().gen_range(0..max_shift)
            };
            let shifted_length = length + max_shift - shift_offset;
            let shifted_audio =
                padded_mix.slice(s![.., shift_offset..shift_offset + shifted_length]).to_owned();

            let stride_samples = ((1.0 - OVERLAP) * self.segment_samples as f32) as usize;
            let mut out = Array3::<f32>::zeros((self.nb_sources, 2, shifted_length));
            let mut sum_weight = vec![0.0f32; shifted_length];

            let weight = weight_window(self.segment_samples);
            let mut offset = 0usize;
            while offset < shifted_length {
                let chunk_length = (shifted_length - offset).min(self.segment_samples);
                let chunk_out = self.chunk_infer(&shifted_audio, offset, chunk_length)?;

                for source in 0..self.nb_sources {
                    for ch in 0..2 {
                        for i in 0..chunk_length {
                            out[[source, ch, offset + i]] += weight[i] * chunk_out[[source, ch, i]];
                        }
                    }
                }
                for i in 0..chunk_length {
                    sum_weight[offset + i] += weight[i];
                }

                offset += stride_samples;
            }

            for source in 0..self.nb_sources {
                for ch in 0..2 {
                    for i in 0..shifted_length {
                        if sum_weight[i] > 0.0 {
                            out[[source, ch, i]] /= sum_weight[i];
                        }
                        out[[source, ch, i]] = out[[source, ch, i]] * ref_std + ref_mean;
                    }
                }
            }

            let trim_start = max_shift - shift_offset;
            let result = out
                .slice(s![.., .., trim_start..trim_start + length])
                .to_owned();
            Ok(result)
        }

        fn chunk_infer(
            &mut self,
            shifted_audio: &Array2<f32>,
            segment_offset: usize,
            chunk_length: usize,
        ) -> Result<Array3<f32>> {
            let mut mix_segment = Array2::<f32>::zeros((2, self.segment_samples));
            let delta = self.segment_samples - chunk_length;
            let start = segment_offset as isize - (delta / 2) as isize;
            let end = start + self.segment_samples as isize;
            let correct_start = start.max(0) as usize;
            let correct_end = end.min(shifted_audio.len_of(Axis(1)) as isize) as usize;
            let pad_left = (correct_start as isize - start) as usize;
            if correct_end > correct_start {
                for ch in 0..2 {
                    let src = shifted_audio.slice(s![ch, correct_start..correct_end]);
                    let mut dst = mix_segment
                        .slice_mut(s![ch, pad_left..pad_left + (correct_end - correct_start)]);
                    dst.assign(&src);
                }
            }

            let mut padded_mix = Array2::<f32>::zeros((2, self.padded_segment_samples));
            padded_mix
                .slice_mut(s![.., self.pad..self.pad + self.segment_samples])
                .assign(&mix_segment);
            reflect_padding(&mut padded_mix, self.pad, self.pad_end, self.segment_samples);

            let (x_input, xt_input) = self.prepare_inputs(&padded_mix, &mix_segment)?;
            let (x_out, xt_out) = self.onnx_infer(&x_input, &xt_input)?;

            let freq_bins = self.nb_bins - 1;
            let frames = self.stft_frames - 4;
            let mut sources = Array3::<f32>::zeros((self.nb_sources, 2, self.segment_samples));

            for source in 0..self.nb_sources {
                let mut z_target_0 = Array2::<Complex32>::zeros((self.nb_bins, self.stft_frames));
                let mut z_target_1 = Array2::<Complex32>::zeros((self.nb_bins, self.stft_frames));
                for b in 0..freq_bins {
                    for t in 0..frames {
                        let real0 = x_out[[0, source, 0, b, t]];
                        let imag0 = x_out[[0, source, 1, b, t]];
                        let real1 = x_out[[0, source, 2, b, t]];
                        let imag1 = x_out[[0, source, 3, b, t]];
                        z_target_0[[b, t + 2]] = Complex32::new(real0, imag0);
                        z_target_1[[b, t + 2]] = Complex32::new(real1, imag1);
                    }
                }

                let padded_wave_0 = self.istft_channel(&z_target_0)?;
                let padded_wave_1 = self.istft_channel(&z_target_1)?;

                for i in 0..self.segment_samples {
                    sources[[source, 0, i]] =
                        padded_wave_0[self.pad + i] + xt_out[[0, source, 0, i]];
                    sources[[source, 1, i]] =
                        padded_wave_1[self.pad + i] + xt_out[[0, source, 1, i]];
                }
            }

            let result = if chunk_length < self.segment_samples {
                let trim_start = (self.segment_samples - chunk_length) / 2;
                let trim_end = trim_start + chunk_length;
                sources.slice(s![.., .., trim_start..trim_end]).to_owned()
            } else {
                sources
            };

            Ok(result)
        }
        fn prepare_inputs(
            &self,
            padded_mix: &Array2<f32>,
            mix_segment: &Array2<f32>,
        ) -> Result<(Array4<f32>, Array3<f32>)> {
            let z0 = self.stft_channel(
                padded_mix
                    .row(0)
                    .as_slice()
                    .context("Invalid padded mix slice")?,
            )?;
            let z1 = self.stft_channel(
                padded_mix
                    .row(1)
                    .as_slice()
                    .context("Invalid padded mix slice")?,
            )?;

            if z0.len_of(Axis(0)) != self.nb_bins || z0.len_of(Axis(1)) != self.stft_frames {
                bail!("Unexpected FFT bins in Demucs STFT");
            }

            let freq_bins = self.nb_bins - 1;
            let frames = self.stft_frames - 4;
            let mut x_input = Array4::<f32>::zeros((1, 4, freq_bins, frames));
            for b in 0..freq_bins {
                for t in 0..frames {
                    let v0 = z0[[b, t + 2]];
                    let v1 = z1[[b, t + 2]];
                    x_input[[0, 0, b, t]] = v0.re;
                    x_input[[0, 1, b, t]] = v0.im;
                    x_input[[0, 2, b, t]] = v1.re;
                    x_input[[0, 3, b, t]] = v1.im;
                }
            }

            let mut xt_input = Array3::<f32>::zeros((1, 2, self.segment_samples));
            xt_input.slice_mut(s![0, .., ..]).assign(mix_segment);

            Ok((x_input, xt_input))
        }

        fn onnx_infer(
            &mut self,
            x_input: &Array4<f32>,
            xt_input: &Array3<f32>,
        ) -> Result<(Array5<f32>, Array4<f32>)> {
            let inputs = ort::inputs! {
                self.input_names[0].as_str() => TensorRef::from_array_view(xt_input)?,
                self.input_names[1].as_str() => TensorRef::from_array_view(x_input)?,
            };
            let outputs = self.session.run(inputs)?;
            let x_out = outputs[0].try_extract_array::<f32>()?.to_owned();
            let xt_out = outputs[1].try_extract_array::<f32>()?.to_owned();
            let x_out = x_out.into_dimensionality::<Ix5>()?;
            let xt_out = xt_out.into_dimensionality::<Ix4>()?;
            Ok((x_out, xt_out))
        }

        fn stft_channel(&self, signal: &[f32]) -> Result<Array2<Complex32>> {
            let pad = FFT_WINDOW_SIZE / 2;
            let mut padded = vec![0.0f32; signal.len() + 2 * pad];
            padded[pad..pad + signal.len()].copy_from_slice(signal);
            for i in 0..pad {
                padded[pad - 1 - i] = signal[i];
                padded[pad + signal.len() + i] = signal[signal.len() - 1 - i];
            }

            let frame_count = (padded.len() - FFT_WINDOW_SIZE) / FFT_HOP_SIZE + 1;
            let mut spec = Array2::<Complex32>::zeros((self.nb_bins, frame_count));
            let mut input = vec![0.0f32; FFT_WINDOW_SIZE];
            let mut output = self.rfft.make_output_vec();
            let scale = 1.0 / (FFT_WINDOW_SIZE as f32).sqrt();

            for frame_idx in 0..frame_count {
                let start = frame_idx * FFT_HOP_SIZE;
                let slice = &padded[start..start + FFT_WINDOW_SIZE];
                for i in 0..FFT_WINDOW_SIZE {
                    input[i] = slice[i] * self.window[i];
                }
                self.rfft.process(&mut input, &mut output)?;
                for bin in 0..self.nb_bins {
                    spec[[bin, frame_idx]] = output[bin] * scale;
                }
            }

            Ok(spec)
        }

        fn istft_channel(&self, spec: &Array2<Complex32>) -> Result<Vec<f32>> {
            let frames = spec.len_of(Axis(1));
            let out_len = FFT_WINDOW_SIZE + FFT_HOP_SIZE * (frames - 1);
            let mut out = vec![0.0f32; out_len];
            let mut input = self.irfft.make_input_vec();
            let mut output = vec![0.0f32; FFT_WINDOW_SIZE];
            let scale = (FFT_WINDOW_SIZE as f32).sqrt();

            for frame_idx in 0..frames {
                for bin in 0..self.nb_bins {
                    input[bin] = spec[[bin, frame_idx]] * scale;
                }
                if self.nb_bins > 0 {
                    input[0].im = 0.0;
                }
                if self.nb_bins > 1 {
                    input[self.nb_bins - 1].im = 0.0;
                }
                self.irfft.process(&mut input, &mut output)?;
                let start = frame_idx * FFT_HOP_SIZE;
                for i in 0..FFT_WINDOW_SIZE {
                    let norm = self.normalized_window[start + i] + 1e-8;
                    out[start + i] += output[i] * self.window[i] / norm;
                }
            }

            let pad = FFT_WINDOW_SIZE / 2;
            Ok(out[pad..out_len - pad].to_vec())
        }
    }
    fn hann_window() -> Vec<f32> {
        let n = FFT_WINDOW_SIZE as f32;
        (0..FFT_WINDOW_SIZE)
            .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n).cos()))
            .collect()
    }

    fn normalized_window(window: &[f32], nb_frames: usize) -> Vec<f32> {
        let length = FFT_WINDOW_SIZE + FFT_HOP_SIZE * (nb_frames - 1);
        let mut norm = vec![0.0f32; length];
        for i in 0..nb_frames {
            let start = i * FFT_HOP_SIZE;
            for j in 0..FFT_WINDOW_SIZE {
                norm[start + j] += window[j] * window[j];
            }
        }
        norm
    }

    fn reflect_padding(padded_mix: &mut Array2<f32>, pad: usize, pad_end: usize, segment_samples: usize) {
        for i in 0..pad {
            for ch in 0..2 {
                padded_mix[[ch, pad - 1 - i]] = padded_mix[[ch, pad + i]];
            }
        }
        let last_elem = segment_samples + pad - 1;
        for i in 0..pad_end {
            for ch in 0..2 {
                padded_mix[[ch, last_elem + i + 1]] = padded_mix[[ch, last_elem - i]];
            }
        }
    }

    fn weight_window(segment_samples: usize) -> Vec<f32> {
        let half = segment_samples / 2;
        let mut weight = linspace(1.0, half as f32, half);
        weight.extend(linspace(
            (segment_samples - half) as f32,
            1.0,
            segment_samples - half,
        ));
        let max_val = weight
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        for v in &mut weight {
            *v = (*v / max_val).powf(TRANSITION_POWER);
        }
        weight
    }

    fn linspace(start: f32, end: f32, count: usize) -> Vec<f32> {
        if count == 0 {
            return Vec::new();
        }
        if count == 1 {
            return vec![start];
        }
        let step = (end - start) / (count - 1) as f32;
        (0..count).map(|i| start + step * i as f32).collect()
    }

    pub fn load_audio_ffmpeg(path: &Path, sample_rate: u32, channels: usize) -> Result<(Array2<f32>, u32)> {
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-v",
            "error",
            "-i",
            path.to_string_lossy().as_ref(),
            "-f",
            "f32le",
            "-ac",
            &channels.to_string(),
            "-ar",
            &sample_rate.to_string(),
            "-",
        ]);
        let output = cmd.output().context("Failed to run ffmpeg")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("ffmpeg failed: {}", stderr.trim());
        }
        let data = output.stdout;
        if data.is_empty() {
            bail!("ffmpeg returned no audio for {}", path.display());
        }
        if data.len() % 4 != 0 {
            bail!("Audio buffer size mismatch for {}", path.display());
        }
        let mut floats = Vec::with_capacity(data.len() / 4);
        for chunk in data.chunks_exact(4) {
            floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        if floats.len() % channels != 0 {
            bail!("Audio buffer size mismatch for {}", path.display());
        }
        let samples = floats.len() / channels;
        let mut audio = Array2::<f32>::zeros((channels, samples));
        for i in 0..samples {
            for ch in 0..channels {
                audio[[ch, i]] = floats[i * channels + ch];
            }
        }
        Ok((audio, sample_rate))
    }

    pub fn write_wav(path: &Path, audio: &Array2<f32>, sample_rate: u32) -> Result<()> {
        if audio.ndim() != 2 {
            bail!("audio must have shape (channels, samples)");
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let channels = audio.len_of(Axis(0)) as u16;
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec)?;
        let samples = audio.len_of(Axis(1));
        for i in 0..samples {
            for ch in 0..channels as usize {
                let mut value = audio[[ch, i]];
                if value > 1.0 {
                    value = 1.0;
                } else if value < -1.0 {
                    value = -1.0;
                }
                let pcm = (value * 32767.0) as i16;
                writer.write_sample(pcm)?;
            }
        }
        writer.finalize()?;
        Ok(())
    }
}
pub(crate) mod dbn {
    use super::*;

    const MIN_BPM: f32 = 55.0;
    const MAX_BPM: f32 = 215.0;
    const NUM_TEMPI: usize = 60;
    const TRANSITION_LAMBDA: f32 = 100.0;
    const OBSERVATION_LAMBDA: usize = 16;
    const TRANSITION_THRESHOLD: f32 = 1e-16;

    pub struct BeatStateSpace {
        pub num_states: usize,
        pub first_states: Vec<usize>,
        pub last_states: Vec<usize>,
        pub state_positions: Vec<f32>,
        pub state_intervals: Vec<usize>,
    }

    impl BeatStateSpace {
        pub fn new(min_interval: f32, max_interval: f32, num_intervals: Option<usize>) -> Self {
            let mut intervals: Vec<usize> =
                (min_interval.round() as usize..=max_interval.round() as usize).collect();
            if let Some(num_intervals) = num_intervals {
                if num_intervals < intervals.len() {
                    let mut num_log_intervals = num_intervals;
                    loop {
                        let min_log = min_interval.log2();
                        let max_log = max_interval.log2();
                        let mut set = std::collections::BTreeSet::new();
                        for i in 0..num_log_intervals {
                            let ratio = if num_log_intervals == 1 {
                                0.0
                            } else {
                                i as f32 / (num_log_intervals - 1) as f32
                            };
                            let val = 2.0f32.powf(min_log + (max_log - min_log) * ratio);
                            set.insert(val.round() as usize);
                        }
                        if set.len() >= num_intervals {
                            intervals = set.into_iter().collect();
                            break;
                        }
                        num_log_intervals += 1;
                    }
                }
            }

            let num_states: usize = intervals.iter().sum();
            let num_intervals = intervals.len();
            let mut first_states = Vec::with_capacity(num_intervals);
            let mut last_states = Vec::with_capacity(num_intervals);
            let mut cumsum = 0usize;
            for &interval in &intervals {
                first_states.push(cumsum);
                cumsum += interval;
                last_states.push(cumsum - 1);
            }

            let mut state_positions = Vec::with_capacity(num_states);
            let mut state_intervals = Vec::with_capacity(num_states);
            for &interval in &intervals {
                for i in 0..interval {
                    state_positions.push(i as f32 / interval as f32);
                    state_intervals.push(interval);
                }
            }

            Self {
                num_states,
                first_states,
                last_states,
                state_positions,
                state_intervals,
            }
        }
    }

    pub struct BarStateSpace {
        pub num_beats: usize,
        pub state_positions: Vec<f32>,
        pub state_intervals: Vec<usize>,
        pub num_states: usize,
        pub first_states: Vec<Vec<usize>>,
        pub last_states: Vec<Vec<usize>>,
    }

    impl BarStateSpace {
        pub fn new(
            num_beats: usize,
            min_interval: f32,
            max_interval: f32,
            num_intervals: Option<usize>,
        ) -> Self {
            let bss = BeatStateSpace::new(min_interval, max_interval, num_intervals);
            let mut state_positions = Vec::new();
            let mut state_intervals = Vec::new();
            let mut first_states = Vec::new();
            let mut last_states = Vec::new();
            let mut num_states = 0usize;

            for beat in 0..num_beats {
                state_positions.extend(bss.state_positions.iter().map(|v| v + beat as f32));
                state_intervals.extend(&bss.state_intervals);
                first_states.push(bss.first_states.iter().map(|v| v + num_states).collect());
                last_states.push(bss.last_states.iter().map(|v| v + num_states).collect());
                num_states += bss.num_states;
            }

            Self {
                num_beats,
                state_positions,
                state_intervals,
                num_states,
                first_states,
                last_states,
            }
        }
    }

    fn exponential_transition(
        from_intervals: &[usize],
        to_intervals: &[usize],
        transition_lambda: Option<f32>,
        threshold: f32,
    ) -> Vec<Vec<f32>> {
        if transition_lambda.is_none() {
            let size = from_intervals.len().min(to_intervals.len());
            let mut matrix = vec![vec![0.0f32; to_intervals.len()]; from_intervals.len()];
            for i in 0..size {
                matrix[i][i] = 1.0;
            }
            return matrix;
        }

        let lambda = transition_lambda.unwrap();
        let mut prob = vec![vec![0.0f32; to_intervals.len()]; from_intervals.len()];
        for (i, &from_int) in from_intervals.iter().enumerate() {
            for (j, &to_int) in to_intervals.iter().enumerate() {
                let ratio = to_int as f32 / from_int as f32;
                let value = (-lambda * (ratio - 1.0).abs()).exp();
                prob[i][j] = if value <= threshold { 0.0 } else { value };
            }
            let sum: f32 = prob[i].iter().sum();
            if sum > 0.0 {
                for v in &mut prob[i] {
                    *v /= sum;
                }
            }
        }
        prob
    }

    pub struct BarTransitionModel {
        pub state_space: BarStateSpace,
        pub pointers: Vec<usize>,
        pub prev_states: Vec<usize>,
        pub probabilities: Vec<f32>,
    }

    impl BarTransitionModel {
        pub fn new(state_space: BarStateSpace, transition_lambda: f32) -> Result<Self> {
            let mut states: Vec<usize> = (0..state_space.num_states).collect();
            let mut first_set = std::collections::HashSet::new();
            for group in &state_space.first_states {
                for &s in group {
                    first_set.insert(s);
                }
            }
            states.retain(|s| !first_set.contains(s));
            let mut prev_states: Vec<usize> = states.iter().map(|s| s - 1).collect();
            let mut probabilities: Vec<f32> = vec![1.0; states.len()];

            for beat in 0..state_space.num_beats {
                let to_states = &state_space.first_states[beat];
                let from_states = &state_space.last_states[(beat + state_space.num_beats - 1) % state_space.num_beats];
                let from_int: Vec<usize> = from_states
                    .iter()
                    .map(|&s| state_space.state_intervals[s])
                    .collect();
                let to_int: Vec<usize> = to_states
                    .iter()
                    .map(|&s| state_space.state_intervals[s])
                    .collect();
                let prob = exponential_transition(&from_int, &to_int, Some(transition_lambda), TRANSITION_THRESHOLD);
                for (from_idx, row) in prob.iter().enumerate() {
                    for (to_idx, &p) in row.iter().enumerate() {
                        if p > 0.0 {
                            states.push(to_states[to_idx]);
                            prev_states.push(from_states[from_idx]);
                            probabilities.push(p);
                        }
                    }
                }
            }

            let (pointers, prev_states, probabilities) = make_sparse(
                state_space.num_states,
                &states,
                &prev_states,
                &probabilities,
            )?;

            Ok(Self {
                state_space,
                pointers,
                prev_states,
                probabilities,
            })
        }
    }

    fn make_sparse(
        num_states: usize,
        states: &[usize],
        prev_states: &[usize],
        probabilities: &[f32],
    ) -> Result<(Vec<usize>, Vec<usize>, Vec<f32>)> {
        let mut map = HashMap::new();
        for ((&s, &p), &prob) in states.iter().zip(prev_states).zip(probabilities) {
            let entry = map.entry((s, p)).or_insert(0.0f32);
            *entry += prob;
        }
        if map.is_empty() {
            bail!("No transitions found.");
        }
        let mut entries: Vec<(usize, usize, f32)> = map
            .into_iter()
            .map(|((s, p), prob)| (s, p, prob))
            .collect();
        entries.sort_by_key(|(s, p, _)| (*s, *p));

        let mut counts = vec![0usize; num_states];
        for (s, _, _) in &entries {
            counts[*s] += 1;
        }
        let mut pointers = Vec::with_capacity(num_states + 1);
        pointers.push(0);
        for count in counts {
            let last = *pointers.last().unwrap();
            pointers.push(last + count);
        }

        let prev_states = entries.iter().map(|(_, p, _)| *p).collect();
        let probabilities = entries.iter().map(|(_, _, prob)| *prob).collect();
        Ok((pointers, prev_states, probabilities))
    }

    pub struct RNNDownBeatTrackingObservationModel {
        pub pointers: Vec<usize>,
        observation_lambda: usize,
    }

    impl RNNDownBeatTrackingObservationModel {
        pub fn new(state_space: &BarStateSpace, observation_lambda: usize) -> Self {
            let border = 1.0 / observation_lambda as f32;
            let mut pointers = vec![0usize; state_space.num_states];
            for (idx, &pos) in state_space.state_positions.iter().enumerate() {
                if (pos % 1.0) < border {
                    pointers[idx] = 1;
                }
                if pos < border {
                    pointers[idx] = 2;
                }
            }
            Self {
                pointers,
                observation_lambda,
            }
        }

        pub fn log_densities(&self, observations: &Array2<f32>) -> Vec<[f32; 3]> {
            let mut log_densities = Vec::with_capacity(observations.nrows());
            let eps = f32::EPSILON;
            for row in observations.outer_iter() {
                let no_beat = 1.0 - (row[0] + row[1]);
                let mut entry = [0.0f32; 3];
                entry[0] = (no_beat / (self.observation_lambda as f32 - 1.0))
                    .max(eps)
                    .ln();
                entry[1] = row[0].max(eps).ln();
                entry[2] = row[1].max(eps).ln();
                log_densities.push(entry);
            }
            log_densities
        }
    }

    pub struct HiddenMarkovModel {
        transition_model: BarTransitionModel,
        observation_model: RNNDownBeatTrackingObservationModel,
        log_initial: Vec<f32>,
        log_trans: Vec<f32>,
    }

    impl HiddenMarkovModel {
        pub fn new(
            transition_model: BarTransitionModel,
            observation_model: RNNDownBeatTrackingObservationModel,
            initial: Option<Vec<f32>>,
        ) -> Self {
            let num_states = transition_model.state_space.num_states;
            let log_initial = if let Some(initial) = initial {
                initial.into_iter().map(|v| v.max(f32::EPSILON).ln()).collect()
            } else {
                vec![-(num_states as f32).ln(); num_states]
            };
            let log_trans = transition_model
                .probabilities
                .iter()
                .map(|&p| p.max(f32::EPSILON).ln())
                .collect();
            Self {
                transition_model,
                observation_model,
                log_initial,
                log_trans,
            }
        }

        pub fn viterbi(&self, observations: &Array2<f32>) -> (Vec<usize>, f32) {
            let log_obs = self.observation_model.log_densities(observations);
            let obs_ptr = &self.observation_model.pointers;
            let num_states = self.transition_model.state_space.num_states;
            let num_frames = observations.nrows();

            let mut delta_prev = vec![f32::NEG_INFINITY; num_states];
            let mut delta_curr = vec![f32::NEG_INFINITY; num_states];
            let mut psi = vec![-1isize; num_frames * num_states];

            for state in 0..num_states {
                delta_prev[state] = self.log_initial[state] + log_obs[0][obs_ptr[state]];
            }

            for t in 1..num_frames {
                for state in 0..num_states {
                    let start = self.transition_model.pointers[state];
                    let end = self.transition_model.pointers[state + 1];
                    if start == end {
                        continue;
                    }
                    let mut best_prev = self.transition_model.prev_states[start];
                    let mut best_score = delta_prev[best_prev] + self.log_trans[start];
                    for idx in start + 1..end {
                        let prev = self.transition_model.prev_states[idx];
                        let score = delta_prev[prev] + self.log_trans[idx];
                        if score > best_score {
                            best_score = score;
                            best_prev = prev;
                        }
                    }
                    delta_curr[state] = best_score + log_obs[t][obs_ptr[state]];
                    psi[t * num_states + state] = best_prev as isize;
                }
                std::mem::swap(&mut delta_prev, &mut delta_curr);
                for v in &mut delta_curr {
                    *v = f32::NEG_INFINITY;
                }
            }

            let mut last_state = 0usize;
            let mut best_last = delta_prev[0];
            for state in 1..num_states {
                if delta_prev[state] > best_last {
                    best_last = delta_prev[state];
                    last_state = state;
                }
            }

            let mut path = vec![0usize; num_frames];
            path[num_frames - 1] = last_state;
            for t in (0..num_frames - 1).rev() {
                let prev = psi[(t + 1) * num_states + path[t + 1]];
                path[t] = if prev < 0 { 0 } else { prev as usize };
            }

            (path, best_last)
        }
    }

    pub struct DBNDownBeatTrackingProcessor {
        hmms: Vec<HiddenMarkovModel>,
        threshold: f32,
        fps: usize,
    }

    impl DBNDownBeatTrackingProcessor {
        pub fn new(beats_per_bar: &[usize], threshold: f32, fps: usize) -> Result<Self> {
            let mut hmms = Vec::new();
            for &beats in beats_per_bar {
                let min_interval = 60.0 * fps as f32 / MAX_BPM;
                let max_interval = 60.0 * fps as f32 / MIN_BPM;
                let st = BarStateSpace::new(beats, min_interval, max_interval, Some(NUM_TEMPI));
                let tm = BarTransitionModel::new(st, TRANSITION_LAMBDA)?;
                let om = RNNDownBeatTrackingObservationModel::new(&tm.state_space, OBSERVATION_LAMBDA);
                hmms.push(HiddenMarkovModel::new(tm, om, None));
            }
            Ok(Self { hmms, threshold, fps })
        }

        pub fn process(&self, activations: &Array2<f32>) -> Vec<(f32, f32)> {
            let (activations, first) = if self.threshold > 0.0 {
                threshold_activations(activations, self.threshold)
            } else {
                (activations.to_owned(), 0usize)
            };
            if !activations.iter().any(|&v| v > 0.0) {
                return Vec::new();
            }

            let mut best_idx = 0usize;
            let mut best_log_prob = f32::NEG_INFINITY;
            let mut best_path = Vec::new();
            for (idx, hmm) in self.hmms.iter().enumerate() {
                let (path, log_prob) = hmm.viterbi(&activations);
                if log_prob > best_log_prob {
                    best_log_prob = log_prob;
                    best_idx = idx;
                    best_path = path;
                }
            }

            let hmm = &self.hmms[best_idx];
            let st = &hmm.transition_model.state_space;
            let om = &hmm.observation_model;

            let mut beat_numbers = Vec::with_capacity(best_path.len());
            let mut beat_range = Vec::with_capacity(best_path.len());
            for &state in &best_path {
                let pos = st.state_positions[state];
                beat_numbers.push(pos.floor() as i32 + 1);
                beat_range.push(om.pointers[state] >= 1);
            }

            let mut beats = Vec::new();
            if beat_range.iter().any(|&v| v) {
                let mut idx = Vec::new();
                for i in 1..beat_range.len() {
                    if beat_range[i] != beat_range[i - 1] {
                        idx.push(i);
                    }
                }
                if beat_range[0] {
                    idx.insert(0, 0);
                }
                if *beat_range.last().unwrap() {
                    idx.push(beat_range.len());
                }
                for pair in idx.chunks(2) {
                    if pair.len() != 2 {
                        continue;
                    }
                    let left = pair[0];
                    let right = pair[1];
                    if left >= right {
                        continue;
                    }
                    let mut best_idx = left;
                    let mut best_val = f32::NEG_INFINITY;
                    for t in left..right {
                        let v0 = activations[[t, 0]];
                        let v1 = activations[[t, 1]];
                        if v0 > best_val {
                            best_val = v0;
                            best_idx = t;
                        }
                        if v1 > best_val {
                            best_val = v1;
                            best_idx = t;
                        }
                    }
                    beats.push(best_idx);
                }
            }

            let mut result = Vec::new();
            for &b in &beats {
                let time = (b + first) as f32 / self.fps as f32;
                let beat_number = beat_numbers[b] as f32;
                result.push((time, beat_number));
            }
            result
        }
    }

    fn threshold_activations(activations: &Array2<f32>, threshold: f32) -> (Array2<f32>, usize) {
        let mut first = 0usize;
        let mut last = 0usize;
        let mut found = false;
        for (row_idx, row) in activations.outer_iter().enumerate() {
            for &val in row.iter() {
                if val >= threshold {
                    if !found {
                        first = row_idx;
                        last = row_idx + 1;
                        found = true;
                    } else {
                        last = last.max(row_idx + 1);
                    }
                }
            }
        }
        if !found {
            return (activations.to_owned(), 0);
        }
        let clipped = activations.slice(s![first..last, ..]).to_owned();
        (clipped, first)
    }
}
