from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

SUPPORTED_SAMPLE_RATE = 44100
FFT_WINDOW_SIZE = 4096
FFT_HOP_SIZE = 1024
SEGMENT_LEN_SECS = 7.8
OVERLAP = 0.25
MAX_SHIFT_SECS = 0.5
TRANSITION_POWER = 1.0

SOURCES_4 = ["drums", "bass", "other", "vocals"]
SOURCES_6 = ["drums", "bass", "other", "vocals", "guitar", "piano"]


def load_audio_ffmpeg(
    path: Path,
    sample_rate: int = SUPPORTED_SAMPLE_RATE,
    channels: int = 2,
) -> Tuple[np.ndarray, int]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path.as_posix(),
        "-f",
        "f32le",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    if data.size == 0:
        raise ValueError(f"ffmpeg returned no audio for {path}")
    if data.size % channels != 0:
        raise ValueError(f"Audio buffer size mismatch for {path}")
    audio = data.reshape(-1, channels).T
    return audio, sample_rate


def write_wav(
    path: Path, audio: np.ndarray, sample_rate: int = SUPPORTED_SAMPLE_RATE
) -> None:
    import wave

    if audio.ndim != 2:
        raise ValueError("audio must have shape (channels, samples)")
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio.T * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(path.as_posix(), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _hann_window() -> np.ndarray:
    n = FFT_WINDOW_SIZE
    return (0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(n) / n))).astype(
        np.float32
    )


def _normalized_window(window: np.ndarray, nb_frames: int) -> np.ndarray:
    length = FFT_WINDOW_SIZE + FFT_HOP_SIZE * (nb_frames - 1)
    norm = np.zeros(length, dtype=np.float32)
    for i in range(nb_frames):
        start = i * FFT_HOP_SIZE
        norm[start : start + FFT_WINDOW_SIZE] += window * window
    return norm


def _stft_channel(
    signal: np.ndarray, window: np.ndarray
) -> np.ndarray:
    pad = FFT_WINDOW_SIZE // 2
    padded = np.pad(signal, (pad, pad), mode="symmetric")
    frame_count = (len(padded) - FFT_WINDOW_SIZE) // FFT_HOP_SIZE + 1
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(frame_count, FFT_WINDOW_SIZE),
        strides=(FFT_HOP_SIZE * stride, stride),
    )
    windowed = frames * window
    spec = np.fft.rfft(windowed, n=FFT_WINDOW_SIZE, axis=1).astype(np.complex64)
    spec *= 1.0 / math.sqrt(FFT_WINDOW_SIZE)
    return spec.T


def _istft_channel(
    spec: np.ndarray, window: np.ndarray, normalized_window: np.ndarray
) -> np.ndarray:
    frames = spec.shape[1]
    out_len = FFT_WINDOW_SIZE + FFT_HOP_SIZE * (frames - 1)
    out = np.zeros(out_len, dtype=np.float32)
    scale = math.sqrt(FFT_WINDOW_SIZE)
    for frame_idx in range(frames):
        start = frame_idx * FFT_HOP_SIZE
        frame = spec[:, frame_idx] * scale
        time = np.fft.irfft(frame, n=FFT_WINDOW_SIZE).astype(np.float32)
        # np.fft.irfft includes 1/n scaling, so only window-sum normalization is needed.
        out[start : start + FFT_WINDOW_SIZE] += (
            time
            * window
            / (normalized_window[start : start + FFT_WINDOW_SIZE] + 1e-8)
        )
    pad = FFT_WINDOW_SIZE // 2
    return out[pad:-pad]


class DemucsOnnx:
    def __init__(
        self,
        model_path: Path,
        providers: Optional[List[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Demucs ONNX model not found: {model_path}")
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path.as_posix(), providers=providers)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        input_shape = self.session.get_inputs()[0].shape
        output_shape = self.session.get_outputs()[0].shape
        self.segment_samples = int(input_shape[2])
        self.nb_sources = int(output_shape[1])
        if self.nb_sources == 6:
            self.sources = SOURCES_6
        else:
            self.sources = SOURCES_4

        self.pad = int(math.floor(FFT_HOP_SIZE / 2) * 3)
        self.le = int(math.ceil(self.segment_samples / FFT_HOP_SIZE))
        self.pad_end = self.pad + self.le * FFT_HOP_SIZE - self.segment_samples
        self.padded_segment_samples = (
            self.segment_samples + self.pad + self.pad_end
        )

        self.nb_frames = self.segment_samples // FFT_HOP_SIZE + 1
        self.stft_frames = self.padded_segment_samples // FFT_HOP_SIZE + 1
        self.nb_bins = FFT_WINDOW_SIZE // 2 + 1

        self.window = _hann_window()
        self.normalized_window = _normalized_window(self.window, self.stft_frames)

    def _reflect_padding(self, padded_mix: np.ndarray) -> None:
        left_padding = self.pad
        right_padding = self.pad_end
        n = self.segment_samples
        for i in range(left_padding):
            padded_mix[:, left_padding - 1 - i] = padded_mix[:, left_padding + i]
        last_elem = n + left_padding - 1
        for i in range(right_padding):
            padded_mix[:, last_elem + i + 1] = padded_mix[:, last_elem - i]

    def _prepare_inputs(
        self, padded_mix: np.ndarray, mix_segment: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.stack(
            [
                _stft_channel(padded_mix[0], self.window),
                _stft_channel(padded_mix[1], self.window),
            ],
            axis=0,
        )
        if z.shape[1] != self.nb_bins:
            raise ValueError("Unexpected FFT bins in Demucs STFT.")
        if z.shape[2] != self.stft_frames:
            raise ValueError("Unexpected STFT frames in Demucs STFT.")

        z_view = z[:, :-1, 2:-2]
        real = z_view.real.astype(np.float32)
        imag = z_view.imag.astype(np.float32)
        # ONNX expects complex-as-channels ordered per channel: L_real, L_imag, R_real, R_imag.
        x_input = np.stack(
            [real[0], imag[0], real[1], imag[1]],
            axis=0,
        )[None, ...]

        xt_input = mix_segment.astype(np.float32, copy=False)[None, ...]
        return z, x_input, xt_input

    def _onnx_infer(self, x_input: np.ndarray, xt_input: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        inputs = {
            self.input_names[0]: xt_input,
            self.input_names[1]: x_input,
        }
        outputs = self.session.run(self.output_names, inputs)
        return outputs[0], outputs[1]

    def _chunk_infer(
        self, shifted_audio: np.ndarray, segment_offset: int, chunk_length: int
    ) -> np.ndarray:
        mix_segment = np.zeros((2, self.segment_samples), dtype=np.float32)
        delta = self.segment_samples - chunk_length
        start = segment_offset - delta // 2
        end = start + self.segment_samples
        correct_start = max(0, start)
        correct_end = min(shifted_audio.shape[1], end)
        pad_left = correct_start - start
        if correct_end > correct_start:
            mix_segment[:, pad_left : pad_left + (correct_end - correct_start)] = shifted_audio[
                :, correct_start:correct_end
            ]

        padded_mix = np.zeros((2, self.padded_segment_samples), dtype=np.float32)
        padded_mix[:, self.pad : self.pad + self.segment_samples] = mix_segment
        self._reflect_padding(padded_mix)

        z, x_input, xt_input = self._prepare_inputs(padded_mix, mix_segment)
        x_out, xt_out = self._onnx_infer(x_input, xt_input)

        sources = np.zeros((self.nb_sources, 2, self.segment_samples), dtype=np.float32)
        for source in range(self.nb_sources):
            z_target = np.zeros((2, self.nb_bins, self.stft_frames), dtype=np.complex64)
            for ch in range(2):
                real = x_out[0, source, 2 * ch, :, :]
                imag = x_out[0, source, 2 * ch + 1, :, :]
                z_target[ch, :-1, 2:-2] = real + 1j * imag

            padded_waveform = np.stack(
                [
                    _istft_channel(z_target[0], self.window, self.normalized_window),
                    _istft_channel(z_target[1], self.window, self.normalized_window),
                ],
                axis=0,
            )

            sources[source] = (
                padded_waveform[:, self.pad : self.pad + self.segment_samples]
                + xt_out[0, source]
            )

        if chunk_length < self.segment_samples:
            trim_start = (self.segment_samples - chunk_length) // 2
            trim_end = trim_start + chunk_length
            chunk_out = sources[:, :, trim_start:trim_end]
        else:
            chunk_out = sources
        return chunk_out

    def separate(
        self,
        audio: np.ndarray,
        progress: Optional[Callable[[float, str], None]] = None,
        shift_offset: Optional[int] = None,
    ) -> np.ndarray:
        if audio.ndim != 2 or audio.shape[0] != 2:
            raise ValueError("audio must have shape (2, samples)")

        length = audio.shape[1]
        max_shift = int(MAX_SHIFT_SECS * SUPPORTED_SAMPLE_RATE)
        mean_per_sample = audio.mean(axis=0)
        ref_mean = float(mean_per_sample.mean())
        ref_std = float(mean_per_sample.std(ddof=1)) or 1.0

        padded_length = length + 2 * max_shift
        padded_mix = np.zeros((2, padded_length), dtype=np.float32)
        padded_mix[:, max_shift : max_shift + length] = (audio - ref_mean) / ref_std

        if shift_offset is None:
            shift_offset = int(np.random.randint(0, max_shift))
        else:
            shift_offset = int(shift_offset)
            if shift_offset < 0 or shift_offset >= max_shift:
                raise ValueError(
                    f"shift_offset must be in [0, {max_shift}), got {shift_offset}"
                )
        shifted_length = length + max_shift - shift_offset
        shifted_audio = padded_mix[:, shift_offset : shift_offset + shifted_length]

        stride_samples = int((1.0 - OVERLAP) * self.segment_samples)
        out = np.zeros((self.nb_sources, 2, shifted_length), dtype=np.float32)
        sum_weight = np.zeros(shifted_length, dtype=np.float32)

        half = self.segment_samples // 2
        weight = np.concatenate(
            [
                np.linspace(1, half, half, dtype=np.float32),
                np.linspace(self.segment_samples - half, 1, self.segment_samples - half, dtype=np.float32),
            ]
        )
        weight = weight / weight.max()
        weight = weight**TRANSITION_POWER

        offsets = list(range(0, shifted_length, stride_samples))
        total_chunks = len(offsets) or 1
        for idx, offset in enumerate(offsets):
            chunk_length = min(self.segment_samples, shifted_length - offset)
            chunk_out = self._chunk_infer(shifted_audio, offset, chunk_length)

            out[:, :, offset : offset + chunk_length] += (
                weight[:chunk_length] * chunk_out
            )
            sum_weight[offset : offset + chunk_length] += weight[:chunk_length]
            if progress is not None:
                progress((idx + 1) / total_chunks, "Segment inference complete")

        out /= sum_weight
        out = out * ref_std + ref_mean

        trim_start = max_shift - shift_offset
        result = out[:, :, trim_start : trim_start + length]
        return result
