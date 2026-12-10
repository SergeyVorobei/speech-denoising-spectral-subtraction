from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile


def load(path: str | Path, mono: bool = True) -> tuple[int, np.ndarray]:
    """Читает WAV-файл и приводит отсчёты к вещественному типу float64 в диапазоне [-1, 1]."""
    fs, data = wavfile.read(str(Path(path)))
    x = data.astype(np.float64)
    if np.issubdtype(data.dtype, np.integer):
        x /= float(np.iinfo(data.dtype).max)
    if mono and x.ndim == 2:
        x = x.mean(axis=1)
    return int(fs), x


def save(path: str | Path, fs: int, x: np.ndarray, bits: int = 16) -> Path:
    """Сохраняет сигнал в WAV с защитой от перегрузки через np.clip."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    x_clipped = np.clip(x, -1.0, 1.0)
    if bits == 16:
        data = np.round(x_clipped * 32767.0).astype(np.int16)
    else:
        data = x_clipped.astype(np.float32)
    wavfile.write(str(out), int(fs), data)
    return out


def db(x: np.ndarray | float, ref: float = 1.0) -> np.ndarray:
    """Переводит амплитуду в децибелы относительно опорного значения ref."""
    return 20.0 * np.log10(np.abs(x) / ref + 1e-12)


def rms_db(x: np.ndarray) -> float:
    """Вычисляет уровень RMS сигнала в дБFS."""
    return float(db(np.sqrt(np.mean(np.square(x)))))


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    """Вычисляет глобальное отношение сигнал/шум (дБ) относительно эталона ref."""
    n = min(ref.size, test.size)
    err = test[:n] - ref[:n]
    p_err = float(np.sum(err ** 2)) + 1e-20
    return float(10.0 * np.log10(float(np.sum(ref[:n] ** 2)) / p_err))


def frames(x: np.ndarray, fs: int, flen: float = 0.025, hop: float = 0.010) -> np.ndarray:
    """Разбивает одномерный сигнал на перекрывающиеся кадры с окном Хэмминга."""
    n_len = max(1, int(round(flen * fs)))
    n_hop = max(1, int(round(hop * fs)))
    if x.size < n_len:
        x = np.pad(x, (0, n_len - x.size))
    n = 1 + (x.size - n_len) // n_hop
    starts = n_hop * np.arange(n)[:, None]
    idx = np.arange(n_len)[None, :] + starts
    return x[idx] * np.hamming(n_len)


def spectrum(x: np.ndarray, fs: int, window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
    """Вычисляет частоты (Гц) и нормированный амплитудный спектр сигнала."""
    w = signal.get_window(window, x.size)
    mag = 2.0 * np.abs(np.fft.rfft(x * w)) / max(float(np.sum(w)), 1e-12)
    return np.fft.rfftfreq(x.size, 1.0 / fs), mag


def plot_overview(x: np.ndarray, fs: int, title: str = "", path: str | Path | None = None) -> None:
    """Строит обзорный рисунок: осциллограмма, спектр в дБ и спектрограмма."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(9, 8))
    t = np.arange(x.size) / fs
    ax[0].plot(t, x, "k", lw=0.4)
    f, mag = spectrum(x, fs)
    ax[1].plot(f, db(mag), "k", lw=0.6)
    ax[0].set(xlabel="Время, с", ylabel="Амплитуда", title=title)
    ax[1].set(xlabel="Частота, Гц", ylabel="Уровень, дБ")
    ax[2].specgram(x, NFFT=512, Fs=fs, noverlap=384, cmap="gray_r")
    ax[2].set(xlabel="Время, с", ylabel="Частота, Гц")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
        plt.close(fig)
    else:
        plt.show()
