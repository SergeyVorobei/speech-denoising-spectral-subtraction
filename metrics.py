"""Вычисление показателей качества (SNR, сегментный SNR) и параметров сигнала."""

import numpy as np


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    """Вычисляет глобальный SNR (дБ) сигнала test относительно эталона ref."""
    n = min(ref.size, test.size)
    if n == 0:
        return float("nan")
    r = ref[:n].astype(np.float64)
    t = test[:n].astype(np.float64)
    err = t - r
    p_sig = float(np.sum(r ** 2)) + 1e-20
    p_err = float(np.sum(err ** 2)) + 1e-20
    return float(10.0 * np.log10(p_sig / p_err))


def segmental_snr_db(
    ref: np.ndarray,
    test: np.ndarray,
    fs: int,
    flen: float = 0.025,
    hop: float = 0.010,
    min_db: float = -10.0,
    max_db: float = 35.0,
) -> float:
    """Вычисляет сегментный SNR (дБ) по кадрам с ограничением выбросов."""
    n = min(ref.size, test.size)
    n_len = max(1, int(round(flen * fs)))
    n_hop = max(1, int(round(hop * fs)))
    if n < n_len:
        return snr_db(ref[:n], test[:n])

    r = ref[:n].astype(np.float64)
    t = test[:n].astype(np.float64)
    num_frames = 1 + (n - n_len) // n_hop
    starts = n_hop * np.arange(num_frames)[:, None]
    idx = np.arange(n_len)[None, :] + starts

    r_fr = r[idx]
    t_fr = t[idx]
    e_fr = t_fr - r_fr

    p_sig = np.sum(r_fr ** 2, axis=1) + 1e-20
    p_err = np.sum(e_fr ** 2, axis=1) + 1e-20
    seg_vals = 10.0 * np.log10(p_sig / p_err)
    return float(np.mean(np.clip(seg_vals, min_db, max_db)))


def signal_stats(x: np.ndarray, fs: int, dtype_str: str, channels: int) -> dict[str, float | int | bool | str]:
    """Возвращает основные параметры сигнала и признак перегрузки."""
    arr = x.astype(np.float64)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    crest = float(peak / (rms + 1e-12)) if arr.size else 0.0
    peak_db = float(20.0 * np.log10(peak + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-12))
    clipped = bool(np.any(np.abs(arr) >= 0.9999))
    return {
        "fs": int(fs),
        "dtype": dtype_str,
        "channels": int(channels),
        "samples": int(arr.size),
        "duration_s": float(arr.size / fs) if fs > 0 else 0.0,
        "peak": peak,
        "peak_dbfs": peak_db,
        "rms": rms,
        "rms_dbfs": rms_db,
        "crest_factor": crest,
        "clipped": clipped,
    }
