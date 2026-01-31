from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List

import numpy as np

from demucs_onnx import load_audio_ffmpeg, write_wav
from run_allinone_onnx import ensure_ffmpeg_shared_on_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay tempo/section cues on audio using analysis.json."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input audio.")
    parser.add_argument(
        "--analysis-json",
        type=Path,
        required=True,
        help="Analysis JSON (beats/downbeats/segments).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output WAV path.",
    )
    parser.add_argument("--sample-rate", type=int, default=44100)
    return parser.parse_args()


def logspace(start: float, end: float, num: int, base: float) -> List[float]:
    if num <= 0:
        return []
    if num == 1:
        return [base**start]
    step = (end - start) / float(num - 1)
    return [base ** (start + step * i) for i in range(num)]


def geomspace(start: float, end: float, num: int, endpoint: bool) -> List[float]:
    if num <= 0:
        return []
    if num == 1:
        return [start]
    if start == 0.0 or end == 0.0:
        return [start for _ in range(num)]
    log_start = math.log(abs(start))
    log_end = math.log(abs(end))
    denom = float(num - 1) if endpoint else float(num)
    step = (log_end - log_start) / denom
    return [math.exp(log_start + step * i) for i in range(num)]


def synthesize_click(sr: int, click_freq: float, click_duration: float) -> np.ndarray:
    if click_duration <= 0.0 or click_freq <= 0.0 or sr <= 0:
        return np.zeros(0, dtype=np.float32)
    length = int(round(sr * click_duration))
    if length == 0:
        return np.zeros(0, dtype=np.float32)
    angular = 2.0 * math.pi * click_freq / float(sr)
    envelope = np.array(logspace(0.0, -10.0, length, 2.0), dtype=np.float32)
    idx = np.arange(length, dtype=np.float32)
    click = np.sin(angular * idx) * envelope
    return click.astype(np.float32)


def synthesize_drop(
    sr: int, start_freq: float, end_freq: float, duration: float
) -> np.ndarray:
    if duration <= 0.0 or sr <= 0:
        return np.zeros(0, dtype=np.float32)
    length = int(round(sr * duration))
    if length == 0:
        return np.zeros(0, dtype=np.float32)
    freqs = np.array(geomspace(start_freq, end_freq, length, True), dtype=np.float32)
    envelope = np.array(logspace(0.0, -4.0, length, 2.0), dtype=np.float32)
    phase = 0.0
    out = np.zeros(length, dtype=np.float32)
    for i, (freq, env) in enumerate(zip(freqs, envelope)):
        phase += 2.0 * math.pi * float(freq) / float(sr)
        out[i] = math.sin(phase) * float(env)
    return out


def librosa_clicks(
    times: List[float],
    sr: int,
    click_freq: float,
    click_duration: float,
    length: int,
) -> np.ndarray:
    click = synthesize_click(sr, click_freq, click_duration)
    out = np.zeros(length, dtype=np.float32)
    for t in times:
        if not math.isfinite(t):
            continue
        start = int(t * sr)
        if start < 0 or start >= length:
            continue
        end = min(start + len(click), length)
        out[start:end] += click[: end - start]
    return out


def sonify_metronome(analysis: dict, length: int, sr: int) -> np.ndarray:
    beats = list(analysis.get("beats", []))
    downbeats = list(analysis.get("downbeats", []))
    if downbeats:
        filtered = []
        for beat in beats:
            min_dist = min(abs(db - beat) for db in downbeats)
            if min_dist > 0.03:
                filtered.append(beat)
        beats = filtered
    clicks_beat = librosa_clicks(beats, sr, 1500.0, 0.1, length)
    clicks_down = librosa_clicks(downbeats, sr, 3000.0, 0.1, length)
    return clicks_beat + clicks_down


def sonify_boundaries(analysis: dict, length: int, sr: int) -> np.ndarray:
    segments = analysis.get("segments", [])
    riser_freq_start = 40.0
    riser_freq_end = 4000.0
    riser_duration = 4.0
    num_clicks = 25

    click_offsets = geomspace(riser_duration, 0.1, num_clicks, False)
    click_freqs = geomspace(riser_freq_start, riser_freq_end, num_clicks, True)

    boundaries = []
    for seg in segments:
        label = seg.get("label")
        if label not in ("start", "end"):
            boundaries.append(seg.get("start", 0.0))

    out = np.zeros(length, dtype=np.float32)
    for boundary in boundaries:
        for offset, freq in zip(click_offsets, click_freqs):
            time = float(boundary) - float(offset)
            if time <= 0.0:
                continue
            click = synthesize_click(sr, float(freq), 0.1)
            start = int(time * sr)
            if start < 0 or start >= length:
                continue
            end = min(start + len(click), length)
            out[start:end] += click[: end - start]

    for seg in segments:
        label = seg.get("label")
        if label in ("start", "end"):
            continue
        start_time = float(seg.get("start", 0.0))
        drop = synthesize_drop(sr, 4000.0, 40.0, 0.5)
        start = int(start_time * sr)
        if start < 0 or start >= length:
            continue
        end = min(start + len(drop), length)
        out[start:end] += drop[: end - start]

    return out


def main() -> None:
    args = parse_args()
    ensure_ffmpeg_shared_on_path()
    analysis = json.loads(args.analysis_json.read_text(encoding="utf-8"))
    audio, sr = load_audio_ffmpeg(args.input, sample_rate=args.sample_rate)
    if sr != args.sample_rate:
        raise SystemExit(f"Unexpected sample rate: {sr}")

    length = audio.shape[1]
    metronome = sonify_metronome(analysis, length, sr)
    boundaries = sonify_boundaries(analysis, length, sr)

    mixed = audio.copy()
    for ch in range(mixed.shape[0]):
        mixed[ch] = np.clip(mixed[ch] + metronome + boundaries, -1.0, 1.0)

    write_wav(args.output, mixed, sample_rate=sr)
    print(args.output.as_posix())


if __name__ == "__main__":
    main()
