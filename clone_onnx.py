"""Offline-compatible Burmese voice cloning.

Nara Mini v1 speaks the Burmese text, then OpenVoice V2 changes the timbre to a
reference recording. Both models are ONNX.

This version has no dependency on lite.synth: the caller passes a `synth`
function (text -> float32 mono numpy array at 24 kHz).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

REPO = "Hinotsuba/OpenVoice-ONNX-v2"
SAMPLE_RATE = 22_050
N_FFT = 1024
HOP = 256
WIN = 1024
PAD = 384

_lock = threading.Lock()
_extract: ort.InferenceSession | None = None
_color: ort.InferenceSession | None = None
_source_tones: dict[str, np.ndarray] = {}
_dest_tones: dict[tuple, np.ndarray] = {}


def _model_dir() -> Path:
    base = Path(
        os.environ.get(
            "OPENVOICE_DIR",
            "/data/openvoice" if Path("/data").is_dir() else "/tmp/openvoice",
        )
    )
    base.mkdir(parents=True, exist_ok=True)
    return base


def _model_path(name: str) -> str:
    target = _model_dir() / name
    if target.is_file() and target.stat().st_size > 0:
        return str(target)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, name, local_dir=str(_model_dir()))


def sessions() -> tuple[ort.InferenceSession, ort.InferenceSession]:
    global _extract, _color
    with _lock:
        if _extract is None or _color is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = int(os.environ.get("OPENVOICE_THREADS", "2"))
            options.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            _extract = ort.InferenceSession(
                _model_path("tone_extract.onnx"), options, providers=providers
            )
            _color = ort.InferenceSession(
                _model_path("tone_color.onnx"), options, providers=providers
            )
    return _extract, _color


def _load_mono(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    audio, native = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if native != sr:
        audio = librosa.resample(audio, orig_sr=native, target_sr=sr)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio * (0.9 / peak)
    return audio.astype(np.float32)


def _spectrogram(audio: np.ndarray) -> np.ndarray:
    padded = np.pad(audio, (PAD, PAD), mode="reflect")
    spec = librosa.stft(
        padded,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=WIN,
        window="hann",
        center=False,
    )
    return np.sqrt(spec.real**2 + spec.imag**2 + 1e-6).astype(np.float32)


def embed(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    extract, _ = sessions()
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    mag = _spectrogram(np.asarray(audio, dtype=np.float32))
    emb = extract.run(["tone_embedding"], {"input": mag.T[np.newaxis, :, :]})[0]
    return emb.reshape(1, 256, 1).astype(np.float32)


def enroll(path: str) -> np.ndarray:
    return embed(_load_mono(path), SAMPLE_RATE)


def enroll_cached(path: str) -> np.ndarray:
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    tone = _dest_tones.get(key)
    if tone is None:
        tone = enroll(path)
        _dest_tones[key] = tone
    return tone


def convert(
    source: np.ndarray,
    source_rate: int,
    src_tone: np.ndarray,
    dest_tone: np.ndarray,
    tau: float = 0.7,
) -> np.ndarray:
    _, color = sessions()
    if source_rate != SAMPLE_RATE:
        source = librosa.resample(source, orig_sr=source_rate, target_sr=SAMPLE_RATE)
    mag = _spectrogram(np.asarray(source, dtype=np.float32))
    out = color.run(
        ["converted_audio"],
        {
            "audio": mag[np.newaxis, :, :],
            "audio_length": np.array([mag.shape[1]], dtype=np.int64),
            "src_tone": src_tone,
            "dest_tone": dest_tone,
            "tau": np.array([tau], dtype=np.float32),
        },
    )[0]
    return np.asarray(out).reshape(-1).astype(np.float32)


def _source_tone(synth, voice: str) -> np.ndarray:
    cached = _source_tones.get(voice)
    if cached is not None:
        return cached
    calibration = synth("မင်္ဂလာပါ။ ဒီအသံက နားထောင်ကောင်းပါတယ်။")
    tone = embed(calibration, 24_000)
    _source_tones[voice] = tone
    return tone


def clone(reference_path, text, *, synth, voice="htet-myat", tau=0.7):
    dest_tone = enroll_cached(reference_path)
    src_tone = _source_tone(synth, voice)
    base = synth(text)
    converted = convert(base, 24_000, src_tone, dest_tone, tau=tau)
    out = librosa.resample(converted, orig_sr=SAMPLE_RATE, target_sr=24_000)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return np.clip(out, -1.0, 1.0).astype(np.float32), 24_000
