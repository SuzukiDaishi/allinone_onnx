from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from numpy.lib.stride_tricks import sliding_window_view

from constants import HARMONIX_LABELS
from demucs_onnx import DemucsOnnx, load_audio_ffmpeg, write_wav
from native_dbn import DBNDownBeatTrackingProcessor
from native_dsp import (
    fft_frequencies,
    frame_signal,
    logarithmic_filterbank,
    log_spectrogram,
    read_wav_mono,
    stft,
)

try:
    import torch
except Exception:
    torch = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run allin1 ONNX model without PyTorch."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Audio path to analyze. Stems are generated if missing.",
    )
    parser.add_argument(
        "--stems-dir",
        type=Path,
        default=None,
        help="Directory containing bass/drums/other/vocals stems.",
    )
    parser.add_argument(
        "--spec-path",
        type=Path,
        default=None,
        help="Precomputed spectrogram .npy path.",
    )
    parser.add_argument(
        "--spec-dir",
        type=Path,
        default=Path("spec_onnx"),
        help="Directory to save generated spectrograms.",
    )
    parser.add_argument(
        "--onnx-model",
        type=Path,
        action="append",
        required=True,
        help="Path to ONNX model. Repeat for ensembles.",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        action="append",
        required=True,
        help="Path to ONNX config JSON exported by convert_onnx.py. Repeat for ensembles.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory to write analysis output.",
    )
    parser.add_argument(
        "--onnx-provider",
        choices=["auto", "cpu", "cuda", "tensorrt"],
        default="auto",
        help="ONNX Runtime provider selection (default: auto).",
    )
    parser.add_argument(
        "--analysis-json",
        type=Path,
        default=None,
        help="Path for compact analysis json (default: output/analysis.json).",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Directory to dump intermediate arrays (.npy).",
    )
    parser.add_argument(
        "--debug-preproc",
        action="store_true",
        help="Dump detailed preprocessing stages (audio/frames/stft/filterbank).",
    )
    parser.add_argument(
        "--keep-spec",
        action="store_true",
        help="Keep generated spectrogram file.",
    )
    parser.add_argument(
        "--demix-dir",
        type=Path,
        default=None,
        help=(
            "Directory to store demucs stems "
            "(default: demix_onnx for onnx, demix for pytorch)."
        ),
    )
    parser.add_argument(
        "--demix-backend",
        choices=["onnx", "pytorch"],
        default="onnx",
        help="Demucs backend to use when stems are missing.",
    )
    parser.add_argument(
        "--demix-model",
        default="htdemucs",
        help="Demucs model name (e.g. htdemucs, htdemucs_ft).",
    )
    parser.add_argument(
        "--demix-model-name",
        default=None,
        help="Folder name to store stems (default: model name or ONNX filename).",
    )
    parser.add_argument(
        "--demucs-onnx-model",
        type=Path,
        default=Path("demucs.onnx") / "onnx-models" / "htdemucs.onnx",
        help="Path to Demucs ONNX model.",
    )
    parser.add_argument(
        "--demucs-shift",
        type=int,
        default=None,
        help="Override Demucs shift offset for deterministic ONNX demix.",
    )
    parser.add_argument(
        "--demix-device",
        default=None,
        help="Demucs device override (cuda or cpu). Defaults to cuda if available.",
    )
    parser.add_argument(
        "--demucs-shifts",
        type=int,
        default=None,
        help="Override demucs --shifts (0 disables random shift).",
    )
    parser.add_argument(
        "--demucs-seed",
        type=int,
        default=None,
        help="Seed for demucs random shifts.",
    )
    return parser.parse_args()


def load_config(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_config_paths(
    configs: List[Path], model_count: int
) -> List[Path]:
    if not configs:
        raise SystemExit("At least one --config-json is required.")
    if len(configs) == 1 and model_count > 1:
        return [configs[0]] * model_count
    if len(configs) != model_count:
        raise SystemExit(
            f"Expected 1 config or {model_count} configs (one per model), "
            f"got {len(configs)}."
        )
    return list(configs)


def load_configs(paths: List[Path]) -> List[Dict[str, object]]:
    return [load_config(path) for path in paths]


def merge_configs(configs: List[Dict[str, object]]) -> Dict[str, object]:
    if not configs:
        raise SystemExit("No configs provided.")

    def as_int(value):
        if value is None:
            return None
        return int(value)

    def as_float(value):
        if value is None:
            return None
        return float(value)

    int_keys = [
        "sample_rate",
        "hop_size",
        "fps",
        "window_size",
        "num_bands",
        "min_hops_per_beat",
        "export_frames",
    ]
    float_keys = ["fmin", "fmax"]

    base = dict(configs[0])
    for cfg in configs[1:]:
        for key in int_keys:
            if as_int(cfg.get(key)) != as_int(base.get(key)):
                raise SystemExit(f"Config mismatch for {key}.")
        for key in float_keys:
            a = as_float(cfg.get(key))
            b = as_float(base.get(key))
            if a is None and b is None:
                continue
            if a is None or b is None or abs(a - b) > 1e-6:
                raise SystemExit(f"Config mismatch for {key}.")

    thresholds = [
        float(cfg["best_threshold_downbeat"])
        for cfg in configs
        if cfg.get("best_threshold_downbeat") is not None
    ]
    if thresholds:
        base["best_threshold_downbeat"] = sum(thresholds) / len(thresholds)
    return base


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = 0) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(x)
    return exp / exp.sum(axis=axis, keepdims=True)


def local_maxima(arr: np.ndarray, filter_size: int) -> np.ndarray:
    if filter_size % 2 == 0:
        raise ValueError("filter_size must be odd.")
    pad = filter_size // 2
    padded = np.pad(arr, (pad, pad), mode="constant", constant_values=-np.inf)
    window = sliding_window_view(padded, filter_size)
    center = filter_size // 2
    max_vals = window.max(axis=-1)
    mask = window[:, center] == max_vals
    output = np.zeros_like(arr)
    output[mask] = arr[mask]
    return output


def peak_picking(
    boundary_activation: np.ndarray, window_past: int, window_future: int
) -> np.ndarray:
    window_size = window_past + window_future
    if window_size % 2 != 0:
        raise ValueError("window_past + window_future must be even.")
    window_size += 1

    padded = np.pad(
        boundary_activation, (window_past, window_future), mode="constant"
    )
    max_filter = sliding_window_view(padded, window_size)
    local_maxima = (boundary_activation == np.max(max_filter, axis=-1)) & (
        boundary_activation > 0
    )

    past_window_filter = sliding_window_view(
        padded[: -(window_future + 1)], window_past
    )
    future_window_filter = sliding_window_view(
        padded[window_past + 1 :], window_future
    )
    past_mean = np.mean(past_window_filter, axis=-1)
    future_mean = np.mean(future_window_filter, axis=-1)
    strength_values = boundary_activation - ((past_mean + future_mean) / 2)

    boundary_candidates = np.flatnonzero(local_maxima)
    strength_values = strength_values[boundary_candidates]

    strength_activations = np.zeros_like(boundary_activation)
    strength_activations[boundary_candidates] = strength_values

    return strength_activations


def event_frames_to_time(
    frames: np.ndarray, sample_rate: int, hop_size: int
) -> np.ndarray:
    indices = np.where(frames)[0]
    return indices * float(hop_size) / float(sample_rate)


def estimate_tempo_from_beats(beats: List[float]) -> Optional[int]:
    if len(beats) < 2:
        return None
    beat_interval = np.diff(np.array(beats))
    bpm = 60.0 / beat_interval
    bpm = bpm.round().astype(int)
    bincount = np.bincount(bpm)
    bpm_range = np.arange(len(bincount))
    bpm_strength = bincount / bincount.sum()
    bpm_cand = np.stack([bpm_range, bpm_strength], axis=-1)
    bpm_cand = bpm_cand[np.argsort(bpm_strength)[::-1]]
    bpm_cand = bpm_cand[bpm_cand[:, 1] > 0]
    return int(bpm_cand[0, 0])


def find_stem_file(stems_dir: Path, stem: str) -> Optional[Path]:
    candidate = stems_dir / f"{stem}.wav"
    if candidate.is_file():
        return candidate
    matches = list(stems_dir.glob(f"{stem}.*"))
    if matches:
        raise SystemExit(
            f"Stem {stem} found but is not WAV: {matches[0].name}. "
            "Convert stems to PCM WAV first."
        )
    return None


def find_stems_dir(
    input_path: Path, demix_dir: Path, model_name: str
) -> Optional[Path]:
    candidates = [
        demix_dir / model_name / input_path.stem,
        Path("demix_onnx") / model_name / input_path.stem,
        Path("demix_onnx") / "htdemucs" / input_path.stem,
        Path("demix") / "htdemucs" / input_path.stem,
        Path("output") / "htdemucs" / input_path.stem,
        Path("demix") / input_path.stem,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            if all(find_stem_file(candidate, name) for name in _stem_names()):
                return candidate
    return None


def _stem_names() -> Tuple[str, str, str, str]:
    return ("bass", "drums", "other", "vocals")


def extract_spectrogram(
    stems_dir: Path,
    spec_path: Path,
    cfg: Dict[str, object],
    debug_dir: Optional[Path] = None,
    debug_preproc: bool = False,
) -> Path:
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    stem_files = {
        name: find_stem_file(stems_dir, name) for name in _stem_names()
    }
    missing = [name for name, path in stem_files.items() if path is None]
    if missing:
        raise SystemExit(f"Missing stems in {stems_dir}: {', '.join(missing)}")

    sample_rate = int(cfg["sample_rate"])
    frame_size = int(cfg["window_size"])
    hop_size = float(cfg["hop_size"])
    num_bands = int(cfg["num_bands"])
    fmin = float(cfg["fmin"])
    fmax = float(cfg["fmax"])

    num_bins = frame_size // 2
    bin_freqs = fft_frequencies(num_bins, sample_rate)
    filterbank = logarithmic_filterbank(
        bin_freqs,
        num_bands=num_bands,
        fmin=fmin,
        fmax=fmax,
        norm_filters=True,
        unique_filters=True,
    )
    window = np.hanning(frame_size).astype(np.float32)
    if debug_preproc and debug_dir is not None:
        np.save(debug_dir / "preproc_bin_freqs.npy", bin_freqs.astype(np.float32))
        np.save(debug_dir / "preproc_filterbank.npy", filterbank.astype(np.float32))
        np.save(debug_dir / "preproc_window.npy", window)

    specs = []
    for stem in _stem_names():
        audio, sr = read_wav_mono(stem_files[stem], expected_sr=sample_rate)
        frames = frame_signal(audio, frame_size=frame_size, hop_size=hop_size)
        spectrum = stft(frames, fft_size=frame_size, window=window)
        spec = np.abs(spectrum).astype(np.float32)
        filtered = spec.dot(filterbank).astype(np.float32)
        logged = log_spectrogram(filtered, mul=1.0, add=1.0)
        if debug_preproc and debug_dir is not None:
            np.save(debug_dir / f"preproc_{stem}_audio.npy", audio.astype(np.float32))
            np.save(debug_dir / f"preproc_{stem}_frames.npy", frames.astype(np.float32))
            np.save(debug_dir / f"preproc_{stem}_stft.npy", spec)
            np.save(debug_dir / f"preproc_{stem}_filtered.npy", filtered)
            np.save(debug_dir / f"preproc_{stem}_logspec.npy", logged.astype(np.float32))
        specs.append(logged)

    spec = np.stack(specs)
    np.save(str(spec_path), spec)
    return spec_path


def _ort_providers(preferred: str = "auto") -> List[str]:
    available = ort.get_available_providers()
    if preferred == "cpu":
        return ["CPUExecutionProvider"]
    if preferred == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise SystemExit("CUDAExecutionProvider is not available.")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if preferred == "tensorrt":
        if "TensorrtExecutionProvider" not in available:
            raise SystemExit("TensorrtExecutionProvider is not available.")
        providers = ["TensorrtExecutionProvider"]
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def run_onnx(
    model_paths: List[Path], spec: np.ndarray, provider: str
) -> Dict[str, np.ndarray]:
    if not model_paths:
        raise SystemExit("At least one --onnx-model is required.")
    accum: Dict[str, np.ndarray] = {}
    providers = _ort_providers(provider)
    for model_path in model_paths:
        session = ort.InferenceSession(
            model_path.as_posix(), providers=providers
        )
        input_name = session.get_inputs()[0].name
        output_names = [o.name for o in session.get_outputs()]
        outputs = session.run(output_names, {input_name: spec})
        logits = dict(zip(output_names, outputs))
        if not accum:
            accum = {k: v.astype(np.float32, copy=False) for k, v in logits.items()}
            continue
        for name, value in logits.items():
            if name not in accum:
                raise SystemExit(f"Logit {name} missing in ensemble accumulator.")
            if accum[name].shape != value.shape:
                raise SystemExit(
                    f"Logit shape mismatch for {name}: "
                    f"{accum[name].shape} vs {value.shape}."
                )
            accum[name] = accum[name] + value.astype(np.float32, copy=False)

    if len(model_paths) > 1:
        scale = 1.0 / float(len(model_paths))
        for name in list(accum.keys()):
            accum[name] = accum[name] * scale
    return accum


def squeeze_batch(array: np.ndarray) -> np.ndarray:
    if array.ndim > 1 and array.shape[0] == 1:
        return array[0]
    return array


def trim_logits(
    logits: Dict[str, np.ndarray], frames: int
) -> Dict[str, np.ndarray]:
    trimmed = {}
    for name, value in logits.items():
        if value.ndim == 3:
            trimmed[name] = value[..., :frames]
        elif value.ndim == 2:
            trimmed[name] = value[:, :frames]
        elif value.ndim == 1:
            trimmed[name] = value[:frames]
        else:
            trimmed[name] = value
    return trimmed


def postprocess(
    logits: Dict[str, np.ndarray], cfg: Dict[str, object]
) -> Dict[str, object]:
    logits_beat = squeeze_batch(logits["logits_beat"])
    logits_downbeat = squeeze_batch(logits["logits_downbeat"])
    logits_section = squeeze_batch(logits["logits_section"])
    logits_function = squeeze_batch(logits["logits_function"])

    raw_prob_beats = sigmoid(logits_beat)
    raw_prob_downbeats = sigmoid(logits_downbeat)

    activations_beat = raw_prob_beats
    activations_downbeat = raw_prob_downbeats
    activations_no_beat = 1.0 - activations_beat
    activations_no_downbeat = 1.0 - activations_downbeat
    activations_no = (activations_no_beat + activations_no_downbeat) / 2.0
    activations_xbeat = np.maximum(1e-8, activations_beat - activations_downbeat)
    activations_combined = np.stack(
        [activations_xbeat, activations_downbeat, activations_no], axis=-1
    )
    activations_combined = activations_combined / activations_combined.sum(
        axis=-1, keepdims=True
    )

    threshold = cfg.get("best_threshold_downbeat")
    if threshold is None:
        threshold = cfg.get("threshold_downbeat", 0.19)

    postprocessor_downbeat = DBNDownBeatTrackingProcessor(
        beats_per_bar=[3, 4],
        threshold=float(threshold),
        fps=int(cfg["fps"]),
    )
    pred_downbeat_times = postprocessor_downbeat.process(activations_combined[:, :2])
    beats = pred_downbeat_times[:, 0].tolist()
    beat_positions = pred_downbeat_times[:, 1].astype(int).tolist()
    downbeats = pred_downbeat_times[pred_downbeat_times[:, 1] == 1.0, 0].tolist()

    raw_prob_sections = sigmoid(logits_section)
    raw_prob_functions = softmax(logits_function, axis=0)
    filter_size = int(4 * int(cfg["min_hops_per_beat"]) + 1)
    prob_sections = local_maxima(raw_prob_sections, filter_size=filter_size)
    prob_functions = raw_prob_functions

    boundary_candidates = peak_picking(
        boundary_activation=prob_sections,
        window_past=12 * int(cfg["fps"]),
        window_future=12 * int(cfg["fps"]),
    )
    boundary = boundary_candidates > 0.0

    duration = len(prob_sections) * int(cfg["hop_size"]) / int(cfg["sample_rate"])
    pred_boundary_times = event_frames_to_time(
        boundary, int(cfg["sample_rate"]), int(cfg["hop_size"])
    )
    if pred_boundary_times.size == 0 or pred_boundary_times[0] != 0:
        pred_boundary_times = np.insert(pred_boundary_times, 0, 0)
    if pred_boundary_times[-1] != duration:
        pred_boundary_times = np.append(pred_boundary_times, duration)
    pred_boundaries = np.stack(
        [pred_boundary_times[:-1], pred_boundary_times[1:]], axis=1
    )

    pred_boundary_indices = np.flatnonzero(boundary)
    pred_boundary_indices = pred_boundary_indices[pred_boundary_indices > 0]
    prob_segment_function = np.split(prob_functions, pred_boundary_indices, axis=1)
    pred_labels = [p.mean(axis=1).argmax().item() for p in prob_segment_function]

    segments = [
        {
            "start": float(start),
            "end": float(end),
            "label": HARMONIX_LABELS[label],
        }
        for (start, end), label in zip(pred_boundaries, pred_labels)
    ]

    bpm = estimate_tempo_from_beats(beats)

    return {
        "bpm": bpm,
        "beats": beats,
        "downbeats": downbeats,
        "beat_positions": beat_positions,
        "segments": segments,
    }


def to_builtin(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    return value


def ensure_ffmpeg_shared_on_path() -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        ffmpeg_dir = Path(ffmpeg_path).parent
        if any(ffmpeg_dir.glob("avcodec-*.dll")):
            return

    local_appdata = os.environ.get("LOCALAPPDATA")
    if not local_appdata:
        return
    packages_dir = Path(local_appdata) / "Microsoft" / "WinGet" / "Packages"
    if not packages_dir.exists():
        return

    for dll in packages_dir.rglob("avcodec-*.dll"):
        bin_dir = dll.parent
        os.environ["PATH"] = f"{bin_dir};{os.environ.get('PATH', '')}"
        return


def default_demix_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def demix_audio(
    input_path: Path,
    demix_dir: Path,
    model_name: str,
    device: str,
    demucs_shifts: Optional[int] = None,
    demucs_seed: Optional[int] = None,
) -> None:
    ensure_ffmpeg_shared_on_path()
    demix_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "src_python/demucs_cli.py",
        "--out",
        demix_dir.as_posix(),
        "--name",
        model_name,
        "--device",
        device,
        input_path.as_posix(),
    ]
    if demucs_shifts is not None:
        cmd += ["--shifts", str(demucs_shifts)]
    if demucs_seed is not None:
        cmd += ["--seed", str(demucs_seed)]
    print(f"Running demucs ({model_name}) on {input_path}...")
    subprocess.run(cmd, check=True)


def demix_audio_onnx(
    input_path: Path,
    demix_dir: Path,
    model_path: Path,
    model_name: str,
    shift_offset: Optional[int] = None,
) -> None:
    ensure_ffmpeg_shared_on_path()
    audio, sr = load_audio_ffmpeg(input_path)
    if sr != 44100:
        raise SystemExit(f"Demucs ONNX expects 44100 Hz audio, got {sr}")

    model = DemucsOnnx(model_path)
    stems = model.separate(audio, shift_offset=shift_offset)

    out_dir = demix_dir / model_name / input_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem_name, stem_audio in zip(model.sources, stems):
        write_wav(out_dir / f"{stem_name}.wav", stem_audio, sample_rate=sr)


def resolve_demix_model_name(args: argparse.Namespace) -> str:
    if args.demix_model_name:
        return args.demix_model_name
    if args.demix_backend == "onnx":
        return args.demucs_onnx_model.stem
    return args.demix_model


def main() -> None:
    args = parse_args()
    config_paths = normalize_config_paths(args.config_json, len(args.onnx_model))
    cfgs = load_configs(config_paths)
    cfg = merge_configs(cfgs)
    debug_dir = args.debug_dir
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    demix_dir = args.demix_dir
    if demix_dir is None:
        demix_dir = Path("demix_onnx") if args.demix_backend == "onnx" else Path("demix")

    spec_path = args.spec_path
    created_spec = False
    stems_dir = args.stems_dir
    input_path = args.input

    if spec_path is None:
        if stems_dir is None:
            if input_path is None:
                raise SystemExit(
                    "Provide --spec-path, --stems-dir, or --input."
                )
            demix_name = resolve_demix_model_name(args)
            stems_dir = find_stems_dir(
                input_path, demix_dir, demix_name
            )
            if stems_dir is None:
                if args.demix_backend == "onnx":
                    demix_audio_onnx(
                        input_path,
                        demix_dir,
                        args.demucs_onnx_model,
                        demix_name,
                        shift_offset=args.demucs_shift,
                    )
                else:
                    device = args.demix_device or default_demix_device()
                    demix_audio(
                        input_path,
                        demix_dir,
                        args.demix_model,
                        device,
                        demucs_shifts=args.demucs_shifts,
                        demucs_seed=args.demucs_seed,
                    )
                stems_dir = find_stems_dir(
                    input_path, demix_dir, demix_name
                )
                if stems_dir is None:
                    raise SystemExit(
                        f"Could not locate stems for {input_path}. "
                        "Pass --stems-dir explicitly."
                    )
        spec_path = args.spec_dir / f"{stems_dir.name}.npy"
        extract_spectrogram(
            stems_dir,
            spec_path,
            cfg,
            debug_dir=debug_dir,
            debug_preproc=args.debug_preproc,
        )
        created_spec = True

    spec = np.load(spec_path).astype(np.float32)
    if debug_dir is not None:
        np.save(debug_dir / "spec_py.npy", spec)
    original_frames = spec.shape[1]
    export_frames = int(cfg.get("export_frames", original_frames))
    if original_frames < export_frames:
        pad_width = export_frames - original_frames
        spec = np.pad(spec, ((0, 0), (0, pad_width), (0, 0)), mode="constant")
    spec = np.expand_dims(spec, axis=0)
    if debug_dir is not None:
        np.save(debug_dir / "spec_py_onnx.npy", spec)

    logits = run_onnx(args.onnx_model, spec, args.onnx_provider)
    if original_frames < export_frames:
        logits = trim_logits(logits, original_frames)
    if debug_dir is not None:
        for name, value in logits.items():
            np.save(debug_dir / f"{name}.npy", value)
    result = postprocess(logits, cfg)

    if input_path is not None:
        result["path"] = to_builtin(input_path)
    elif stems_dir is not None:
        result["path"] = to_builtin(stems_dir)
    else:
        result["path"] = to_builtin(spec_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = args.analysis_json or (args.output_dir / "analysis.json")
    with analysis_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if created_spec and not args.keep_spec:
        spec_path.unlink(missing_ok=True)

    print(f"Wrote analysis: {analysis_path}")


if __name__ == "__main__":
    main()
