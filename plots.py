"""Построение графиков сравнения до/после и зависимостей по результатам экспериментов."""

from __future__ import annotations

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def save_comparison_plots(
    stem: str,
    fs: int,
    x_raw: np.ndarray,
    x_proc: np.ndarray,
    out_dir: Path,
    nperseg: int,
    noverlap: int,
) -> tuple[Path, Path]:
    """Сохраняет сравнение осциллограмм + спектров и спектрограмм при одинаковых осях."""
    t = np.arange(x_raw.size, dtype=np.float64) / fs
    y_max = max(float(np.max(np.abs(x_raw))), float(np.max(np.abs(x_proc))), 0.05) * 1.1
    f_max = fs / 2.0

    fig, ax = plt.subplots(2, 1, figsize=(9, 6))
    ax[0].plot(t, x_raw, color="0.65", lw=0.5, label="До обработки")
    ax[0].plot(t[: x_proc.size], x_proc, color="k", lw=0.6, label="После обработки")
    ax[0].set_xlim(0.0, t[-1] if t.size else 1.0)
    ax[0].set_ylim(-y_max, y_max)
    ax[0].set_xlabel("Время, с")
    ax[0].set_ylabel("Амплитуда")
    ax[0].set_title(f"Осциллограмма: {stem}")
    ax[0].legend()

    win_raw = np.hanning(x_raw.size)
    freqs_raw = np.fft.rfftfreq(x_raw.size, d=1.0 / fs)
    mag_raw = 2.0 * np.abs(np.fft.rfft(x_raw * win_raw)) / max(float(np.sum(win_raw)), 1e-12)

    win_proc = np.hanning(x_proc.size)
    freqs_proc = np.fft.rfftfreq(x_proc.size, d=1.0 / fs)
    mag_proc = 2.0 * np.abs(np.fft.rfft(x_proc * win_proc)) / max(float(np.sum(win_proc)), 1e-12)

    ax[1].plot(freqs_raw, 20.0 * np.log10(mag_raw + 1e-12), color="0.65", lw=0.6, label="До обработки")
    ax[1].plot(freqs_proc, 20.0 * np.log10(mag_proc + 1e-12), color="k", lw=0.6, label="После обработки")
    ax[1].set_xlim(0.0, f_max)
    ax[1].set_ylim(-100.0, 5.0)
    ax[1].set_xlabel("Частота, Гц")
    ax[1].set_ylabel("Уровень, дБ")
    ax[1].set_title("Амплитудный спектр (окно Ханна)")
    ax[1].legend()

    fig.tight_layout()
    wave_spec_path = out_dir / f"{stem}_wave_spectrum.png"
    fig.savefig(wave_spec_path, dpi=200)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 2, figsize=(10, 4))
    for panel, sig, title in (
        (ax2[0], x_raw, "До обработки"),
        (ax2[1], x_proc, "После обработки"),
    ):
        panel.specgram(sig, NFFT=nperseg, Fs=fs, noverlap=noverlap, cmap="gray_r")
        panel.set_ylim(0.0, f_max)
        panel.set_title(title)
        panel.set_xlabel("Время, с")
        panel.set_ylabel("Частота, Гц")
    fig2.tight_layout()
    stft_path = out_dir / f"{stem}_spectrograms.png"
    fig2.savefig(stft_path, dpi=200)
    plt.close(fig2)

    return wave_spec_path, stft_path


def plot_experiment_results(csv_path: Path, out_dir: Path) -> Path:
    """Строит графики зависимости глобального и сегментного SNR от alpha и beta."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Файл экспериментов не найден: {csv_path}")

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    numeric_rows = [
        r for r in rows if r.get("snr_after_db") not in ("", None) and r.get("seg_snr_after_db") not in ("", None)
    ]
    if not numeric_rows:
        raise ValueError("В CSV нет числовых значений SNR/SegSNR (передайте --reference с эталоном).")

    files = sorted({r["file"] for r in numeric_rows})
    betas = sorted({float(r["beta"]) for r in numeric_rows})
    alphas = sorted({float(r["alpha"]) for r in numeric_rows})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    linestyles = ["-", "--", "-.", ":"]

    for f_idx, fname in enumerate(files):
        ls = linestyles[f_idx % len(linestyles)]
        for b in betas:
            sub = [r for r in numeric_rows if r["file"] == fname and float(r["beta"]) == b]
            sub.sort(key=lambda item: float(item["alpha"]))
            x_a = [float(item["alpha"]) for item in sub]
            y_snr = [float(item["snr_after_db"]) for item in sub]
            y_seg = [float(item["seg_snr_after_db"]) for item in sub]
            lbl = f"{fname} (beta={b:g})"
            axes[0].plot(x_a, y_snr, marker="o", linestyle=ls, linewidth=1.2, label=lbl)
            axes[1].plot(x_a, y_seg, marker="s", linestyle=ls, linewidth=1.2, label=lbl)

    axes[0].set_title("SNR после обработки от alpha")
    axes[0].set_xlabel("Коэффициент перевычитания alpha")
    axes[0].set_ylabel("SNR, дБ")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Сегментный SNR после обработки от alpha")
    axes[1].set_xlabel("Коэффициент перевычитания alpha")
    axes[1].set_ylabel("Сегментный SNR, дБ")
    axes[1].grid(True, alpha=0.3)

    if alphas:
        axes[0].set_xticks(alphas)
        axes[1].set_xticks(alphas)

    axes[1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    out_path = out_dir / "experiment_snr_vs_params.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path