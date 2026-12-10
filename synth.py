"""Синтез речеподобного эталонного сигнала и зашумление белым шумом под заданный SNR."""

from pathlib import Path
import numpy as np
from scipy.io import wavfile


def to_int16_clipped(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """Переводит сигнал из [-1, 1] в int16 с проверкой и ограничением перегрузки."""
    clipped = bool(np.any((x < -1.0) | (x > 1.0)))
    y = np.clip(x, -1.0, 1.0)
    return np.round(y * 32767.0).astype(np.int16), clipped


def synthesize_voiced_speech(fs: int = 16000) -> np.ndarray:
    """Синтезирует речеподобный сигнал с паузами и гармониками основного тона."""
    plan = [
        (0, 0.35),
        (120, 0.45),
        (0, 0.25),
        (180, 0.50),
        (0, 0.30),
        (150, 0.40),
        (0, 0.35),
    ]
    parts: list[np.ndarray] = []
    for idx, (f0, dur) in enumerate(plan):
        rng = np.random.default_rng(1900 + idx)
        t = np.arange(int(round(dur * fs)), dtype=np.float64) / fs
        s = 0.002 * rng.standard_normal(t.size)
        if f0 > 0 and t.size > 0:
            harmonics = np.zeros_like(t)
            for k in range(1, 20):
                harmonics += np.sin(2.0 * np.pi * f0 * k * t) / k
            env = np.hanning(t.size) if t.size > 1 else np.ones_like(t)
            s = s + 0.3 * harmonics * env
        parts.append(s)
    x = np.concatenate(parts)
    peak = float(np.max(np.abs(x)))
    if peak > 0.0:
        x = x / (peak * 1.25)
    return x


def add_white_noise_at_snr(clean: np.ndarray, target_snr_db: float, seed: int = 19) -> np.ndarray:
    """Добавляет воспроизводимый белый гауссов шум с заданным целевым SNR (дБ)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(clean.size).astype(np.float64)
    p_sig = float(np.mean(clean ** 2)) + 1e-20
    p_noise = float(np.mean(noise ** 2)) + 1e-20
    scale = np.sqrt(p_sig / (p_noise * (10.0 ** (target_snr_db / 10.0))))
    return clean + scale * noise


def generate_dataset(out_dir: str | Path = "sounds", fs: int = 16000) -> dict[str, Path]:
    """Генерирует эталонный сигнал и зашумлённые версии при SNR 0, 5 и 10 дБ."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    clean = synthesize_voiced_speech(fs=fs)
    clean_i16, _ = to_int16_clipped(clean)
    clean_file = out_path / "speech_clean.wav"
    wavfile.write(str(clean_file), fs, clean_i16)

    created: dict[str, Path] = {"clean": clean_file}
    for snr in (0, 5, 10):
        noisy = add_white_noise_at_snr(clean, float(snr), seed=100 + snr)
        noisy_i16, _ = to_int16_clipped(noisy)
        p = out_path / f"speech_noisy_snr{snr}.wav"
        wavfile.write(str(p), fs, noisy_i16)
        created[f"snr{snr}"] = p
    return created
