"""Спектральное вычитание широкополосного шума с оценкой шума по паузе."""

import numpy as np
from scipy import signal


def spectral_subtraction(
    x: np.ndarray,
    fs: int,
    alpha: float = 2.0,
    beta: float = 0.02,
    nperseg: int = 512,
    noverlap: int = 384,
    noise_max_sec: float = 0.30,
) -> np.ndarray:
    """Выполняет спектральное вычитание с коэффициентом alpha и спектральным полом beta."""
    if not (1.0 <= alpha <= 4.0):
        raise ValueError("Параметр alpha должен находиться в диапазоне [1.0, 4.0].")
    if not (0.01 <= beta <= 0.1):
        raise ValueError("Параметр beta должен находиться в диапазоне [0.01, 0.1].")
    if fs <= 0:
        raise ValueError("Частота дискретизации fs должна быть положительной.")
    if nperseg <= 0 or noverlap < 0 or noverlap >= nperseg:
        raise ValueError("Некорректные параметры STFT: требуется nperseg > 0 и 0 <= noverlap < nperseg.")

    sig = x.astype(np.float64)
    if sig.size < nperseg:
        sig = np.pad(sig, (0, nperseg - sig.size))

    _, t, zxx = signal.stft(
        sig,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
    )
    mag = np.abs(zxx)
    phase = np.angle(zxx)

    quiet_mask = t <= noise_max_sec
    if not np.any(quiet_mask):
        quiet_mask = np.ones_like(t, dtype=bool)
    noise_profile = np.mean(mag[:, quiet_mask], axis=1, keepdims=True)

    enhanced_mag = np.maximum(mag - alpha * noise_profile, beta * mag)
    _, y = signal.istft(
        enhanced_mag * np.exp(1j * phase),
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
    )
    return y[: x.size].astype(np.float64)