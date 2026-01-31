from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Tuple

import numpy as np


def read_wav_mono(path: Path, expected_sr: int | None = None) -> Tuple[np.ndarray, int]:
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"Unsupported WAV header: {path}")

        fmt_chunk = None
        data_offset = None
        data_size = None

        while True:
            chunk_header = f.read(8)
            if len(chunk_header) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_header)
            if chunk_id == b"fmt ":
                fmt_chunk = f.read(chunk_size)
            elif chunk_id == b"data":
                data_offset = f.tell()
                data_size = chunk_size
                f.seek(chunk_size, 1)
            else:
                f.seek(chunk_size, 1)
            if chunk_size % 2 == 1:
                f.seek(1, 1)

        if fmt_chunk is None or data_offset is None or data_size is None:
            raise ValueError(f"Missing fmt/data chunk in WAV file: {path}")

        if len(fmt_chunk) < 16:
            raise ValueError(f"Incomplete fmt chunk in WAV file: {path}")

        (
            audio_format,
            num_channels,
            sample_rate,
            _byte_rate,
            _block_align,
            bits_per_sample,
        ) = struct.unpack("<HHIIHH", fmt_chunk[:16])

        if audio_format == 0xFFFE and len(fmt_chunk) >= 40:
            subformat = fmt_chunk[24:40]
            audio_format = struct.unpack("<H", subformat[:2])[0]

        f.seek(data_offset)
        raw = f.read(data_size)

    if expected_sr is not None and sample_rate != expected_sr:
        raise ValueError(f"Expected {expected_sr} Hz but got {sample_rate} Hz for {path}")

    if audio_format == 1:
        if bits_per_sample == 8:
            audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            audio = (audio - 128.0) / 128.0
        elif bits_per_sample == 16:
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            audio /= float(np.iinfo(np.int16).max)
        elif bits_per_sample == 24:
            data = np.frombuffer(raw, dtype=np.uint8)
            trim = len(data) % 3
            if trim:
                data = data[:-trim]
            data = data.reshape(-1, 3)
            audio = (
                data[:, 0].astype(np.int32)
                | (data[:, 1].astype(np.int32) << 8)
                | (data[:, 2].astype(np.int32) << 16)
            )
            sign_bit = 1 << 23
            audio = (audio ^ sign_bit) - sign_bit
            audio = audio.astype(np.float32) / float((1 << 23) - 1)
        elif bits_per_sample == 32:
            audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32)
            audio /= float(np.iinfo(np.int32).max)
        else:
            raise ValueError(f"Unsupported PCM depth: {bits_per_sample} bits")
    elif audio_format == 3:
        if bits_per_sample == 32:
            audio = np.frombuffer(raw, dtype=np.float32)
        elif bits_per_sample == 64:
            audio = np.frombuffer(raw, dtype=np.float64).astype(np.float32)
        else:
            raise ValueError(f"Unsupported float depth: {bits_per_sample} bits")
    else:
        raise ValueError(f"Unsupported WAV format {audio_format} in {path}")

    if num_channels > 1:
        audio = audio.reshape(-1, num_channels).mean(axis=1)
    return audio.astype(np.float32, copy=False), sample_rate


def signal_frame(
    signal: np.ndarray,
    index: int,
    frame_size: int,
    hop_size: float,
    origin: int = 0,
    pad: float = 0.0,
) -> np.ndarray:
    frame_size = int(frame_size)
    num_samples = len(signal)
    ref_sample = int(index * hop_size)
    start = ref_sample - frame_size // 2 - int(origin)
    stop = start + frame_size

    if start >= 0 and stop <= num_samples:
        return signal[start:stop]

    frame = np.full(frame_size, pad, dtype=signal.dtype)
    left = 0
    right = 0
    if start < 0:
        left = min(stop, 0) - start
        start = 0
    if stop > num_samples:
        right = stop - max(start, num_samples)
        stop = num_samples
    frame[left : frame_size - right] = signal[min(start, num_samples) : max(stop, 0)]
    return frame


def frame_signal(
    signal: np.ndarray,
    frame_size: int,
    hop_size: float,
    origin: int = 0,
    end: str = "normal",
) -> np.ndarray:
    if end not in {"normal", "extend"}:
        raise ValueError(f"Unsupported end mode: {end}")
    if end == "extend":
        num_frames = math.floor(len(signal) / float(hop_size) + 1)
    else:
        num_frames = math.ceil(len(signal) / float(hop_size))
    num_frames = int(num_frames)

    hop_int = int(round(hop_size))
    use_fast = origin == 0 and abs(hop_size - hop_int) < 1e-6
    if use_fast:
        pad_left = frame_size // 2
        ref_last = int((num_frames - 1) * hop_int)
        pad_right = max(0, ref_last + frame_size - (len(signal) + pad_left))
        padded = np.pad(
            np.ascontiguousarray(signal),
            (pad_left, pad_right),
            mode="constant",
        )
        stride = padded.strides[0]
        return np.lib.stride_tricks.as_strided(
            padded,
            shape=(num_frames, int(frame_size)),
            strides=(hop_int * stride, stride),
        ).copy()

    frames = np.empty((num_frames, int(frame_size)), dtype=signal.dtype)
    for i in range(num_frames):
        frames[i] = signal_frame(signal, i, frame_size, hop_size, origin=origin)
    return frames


def fft_frequencies(num_fft_bins: int, sample_rate: int) -> np.ndarray:
    return np.fft.fftfreq(num_fft_bins * 2, 1.0 / sample_rate)[:num_fft_bins]


def log_frequencies(
    bands_per_octave: int, fmin: float, fmax: float, fref: float = 440.0
) -> np.ndarray:
    left = math.floor(math.log2(float(fmin) / fref) * bands_per_octave)
    right = math.ceil(math.log2(float(fmax) / fref) * bands_per_octave)
    freqs = fref * 2.0 ** (np.arange(left, right) / float(bands_per_octave))
    freqs = freqs[np.searchsorted(freqs, fmin) :]
    freqs = freqs[: np.searchsorted(freqs, fmax, "right")]
    return freqs


def frequencies2bins(
    frequencies: np.ndarray, bin_frequencies: np.ndarray, unique_bins: bool = False
) -> np.ndarray:
    frequencies = np.asarray(frequencies)
    bin_frequencies = np.asarray(bin_frequencies)
    indices = bin_frequencies.searchsorted(frequencies)
    indices = np.clip(indices, 1, len(bin_frequencies) - 1)
    left = bin_frequencies[indices - 1]
    right = bin_frequencies[indices]
    indices -= frequencies - left < right - frequencies
    if unique_bins:
        indices = np.unique(indices)
    return indices


def triangular_filterbank(
    bins: np.ndarray, num_bins: int, norm_filters: bool = True
) -> np.ndarray:
    if len(bins) < 3:
        raise ValueError("Not enough bins to create triangular filters.")
    filters = np.zeros((num_bins, len(bins) - 2), dtype=np.float32)
    for i in range(len(bins) - 2):
        start, center, stop = bins[i : i + 3]
        start = int(start)
        center = int(center)
        stop = int(stop)
        if stop - start < 2:
            center = start
            stop = start + 1
        data = np.zeros(stop - start, dtype=np.float32)
        up_len = max(center - start, 0)
        down_len = max(stop - center, 0)
        if up_len > 0:
            data[:up_len] = np.linspace(0, 1, up_len, endpoint=False)
        if down_len > 0:
            data[up_len:] = np.linspace(1, 0, down_len, endpoint=False)
        if norm_filters and data.sum() > 0:
            data /= data.sum()
        filters[start:stop, i] = data
    return filters


def logarithmic_filterbank(
    bin_frequencies: np.ndarray,
    num_bands: int,
    fmin: float,
    fmax: float,
    fref: float = 440.0,
    norm_filters: bool = True,
    unique_filters: bool = True,
) -> np.ndarray:
    freqs = log_frequencies(num_bands, fmin, fmax, fref)
    bins = frequencies2bins(freqs, bin_frequencies, unique_bins=unique_filters)
    return triangular_filterbank(bins, len(bin_frequencies), norm_filters=norm_filters)


def stft(
    frames: np.ndarray,
    fft_size: int | None = None,
    window: np.ndarray | None = None,
    include_nyquist: bool = False,
) -> np.ndarray:
    if frames.ndim != 2:
        raise ValueError("frames must be a 2D array")
    num_frames, frame_size = frames.shape
    if fft_size is None:
        fft_size = frame_size
    if window is None:
        window = np.hanning(frame_size).astype(np.float32)
    if window.shape[0] != frame_size:
        raise ValueError("window length does not match frame_size")

    windowed = frames * window[None, :]
    spectrum = np.fft.rfft(windowed, n=fft_size, axis=1).astype(np.complex64)
    if not include_nyquist:
        spectrum = spectrum[:, :-1]
    return spectrum


def log_spectrogram(spec: np.ndarray, mul: float = 1.0, add: float = 1.0) -> np.ndarray:
    scaled = spec * mul + add
    return np.log10(scaled, dtype=np.float32)
