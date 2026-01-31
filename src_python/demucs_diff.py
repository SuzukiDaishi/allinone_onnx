from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from native_dsp import frame_signal, read_wav_mono


STEMS = ("bass", "drums", "other", "vocals")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Demucs stem outputs (RMS + correlation)."
    )
    parser.add_argument("--a", type=Path, required=True, help="Stem dir A.")
    parser.add_argument("--b", type=Path, required=True, help="Stem dir B.")
    parser.add_argument(
        "--sample-rate", type=int, default=44100, help="Expected sample rate."
    )
    parser.add_argument(
        "--frame-size", type=int, default=2048, help="RMS frame size."
    )
    parser.add_argument("--hop-size", type=int, default=441, help="RMS hop size.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("documents") / "demucs_diff.json",
        help="Metrics JSON output path.",
    )
    parser.add_argument(
        "--out-svg",
        type=Path,
        default=None,
        help="Optional SVG output for RMS traces.",
    )
    return parser.parse_args()


def rms_frames(signal: np.ndarray, frame_size: int, hop_size: int) -> np.ndarray:
    frames = frame_signal(signal, frame_size=frame_size, hop_size=float(hop_size))
    return np.sqrt(np.mean(frames * frames, axis=1))


def corrcoef(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    a = a[:n]
    b = b[:n]
    a_std = float(np.std(a))
    b_std = float(np.std(b))
    if a_std == 0.0 or b_std == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def compare_stem(
    path_a: Path,
    path_b: Path,
    sample_rate: int,
    frame_size: int,
    hop_size: int,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    audio_a, sr_a = read_wav_mono(path_a, expected_sr=sample_rate)
    audio_b, sr_b = read_wav_mono(path_b, expected_sr=sample_rate)
    if sr_a != sr_b:
        raise ValueError(f"Sample rate mismatch: {sr_a} vs {sr_b}")

    n = min(len(audio_a), len(audio_b))
    audio_a = audio_a[:n]
    audio_b = audio_b[:n]
    rms_a = rms_frames(audio_a, frame_size, hop_size)
    rms_b = rms_frames(audio_b, frame_size, hop_size)

    diff = audio_a - audio_b
    rms_diff = rms_a - rms_b

    metrics = {
        "samples": int(n),
        "wave_corr": corrcoef(audio_a, audio_b),
        "rms_corr": corrcoef(rms_a, rms_b),
        "wave_rmse": float(np.sqrt(np.mean(diff * diff))),
        "rms_rmse": float(np.sqrt(np.mean(rms_diff * rms_diff))),
        "rms_max_abs": float(np.max(np.abs(rms_diff))) if rms_diff.size else 0.0,
        "rms_mean_abs": float(np.mean(np.abs(rms_diff))) if rms_diff.size else 0.0,
    }
    return metrics, rms_a, rms_b


def polyline(points: List[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def render_svg(
    out_path: Path,
    rms_pairs: Dict[str, Tuple[np.ndarray, np.ndarray]],
    metrics: Dict[str, Dict[str, float]],
) -> None:
    width = 1200.0
    row_h = 180.0
    margin_x = 50.0
    margin_y = 20.0
    gap = 20.0
    height = margin_y * 2 + len(rms_pairs) * row_h + (len(rms_pairs) - 1) * gap

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    ]
    svg.append('<style>text{font-family:Arial;font-size:12px;}</style>')

    colors = {"a": "#1f77b4", "b": "#d62728"}
    idx = 0
    for stem, (rms_a, rms_b) in rms_pairs.items():
        top = margin_y + idx * (row_h + gap)
        bottom = top + row_h
        left = margin_x
        right = width - margin_x
        span = max(len(rms_a), len(rms_b)) - 1
        span = span if span > 0 else 1
        max_val = float(max(rms_a.max(initial=0.0), rms_b.max(initial=0.0), 1e-6))

        def to_points(rms: np.ndarray) -> List[Tuple[float, float]]:
            pts = []
            for i, v in enumerate(rms):
                x = left + (right - left) * (i / span)
                y = bottom - (v / max_val) * (row_h - 30.0)
                pts.append((x, y))
            return pts

        svg.append(
            f'<text x="{left}" y="{top + 12}">{stem} '
            f'wave_corr={metrics[stem]["wave_corr"]:.4f} '
            f'rms_corr={metrics[stem]["rms_corr"]:.4f}</text>'
        )
        svg.append(
            f'<polyline fill="none" stroke="{colors["a"]}" stroke-width="1" '
            f'points="{polyline(to_points(rms_a))}"/>'
        )
        svg.append(
            f'<polyline fill="none" stroke="{colors["b"]}" stroke-width="1" '
            f'points="{polyline(to_points(rms_b))}"/>'
        )
        idx += 1

    svg.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics: Dict[str, Dict[str, float]] = {}
    rms_pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for stem in STEMS:
        path_a = args.a / f"{stem}.wav"
        path_b = args.b / f"{stem}.wav"
        if not path_a.is_file() or not path_b.is_file():
            raise SystemExit(f"Missing stem: {stem}")
        stem_metrics, rms_a, rms_b = compare_stem(
            path_a,
            path_b,
            args.sample_rate,
            args.frame_size,
            args.hop_size,
        )
        metrics[stem] = stem_metrics
        rms_pairs[stem] = (rms_a, rms_b)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.out_svg is not None:
        render_svg(args.out_svg, rms_pairs, metrics)

    print(args.out_json.as_posix())


if __name__ == "__main__":
    main()
