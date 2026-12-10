from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
from scipy.io import wavfile

from metrics import segmental_snr_db, signal_stats, snr_db
from plots import plot_experiment_results, save_comparison_plots
from processing import spectral_subtraction
from synth import generate_dataset, to_int16_clipped

SUPPORTED_EXTS = {".wav"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="ЛР №19, Вариант 2: спектральное вычитание белого шума в речевом сигнале."
    )
    parser.add_argument("--input", type=Path, help="Входной WAV-файл или каталог с WAV-файлами.")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Каталог сохранения результатов.")
    parser.add_argument(
        "--method",
        type=str,
        default="specsub",
        choices=["specsub", "experiment"],
        help="Режим обработки: specsub (одиночный прогон) или experiment (исследование alpha и beta).",
    )
    parser.add_argument("--alpha", type=float, default=2.0, help="Коэффициент перевычитания (1.0..4.0).")
    parser.add_argument("--beta", type=float, default=0.02, help="Коэффициент спектрального пола (0.01..0.1).")
    parser.add_argument("--nperseg", type=int, default=512, help="Длина кадра STFT в отсчётах.")
    parser.add_argument("--noverlap", type=int, default=384, help="Перекрытие кадров STFT в отсчётах.")
    parser.add_argument("--noise-sec", type=float, default=0.30, help="Длительность начальной паузы для шума, с.")
    parser.add_argument("--reference", type=Path, default=None, help="Эталонный чистый WAV-файл для SNR.")
    parser.add_argument("--generate-synth", action="store_true", help="Сгенерировать синтетические WAV SNR 0/5/10 дБ.")
    parser.add_argument("--max-minutes", type=float, default=10.0, help="Порог предупреждения о длительности, мин.")
    return parser.parse_args(argv)


def load_wav_mono(path: Path, max_minutes: float) -> tuple[int, np.ndarray, str, int]:
    """Читает WAV-файл любой разрядности и числа каналов, нормирует в [-1, 1] и сводит в моно."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"Неподдерживаемый формат '{path.suffix}'. Поддерживается только .wav.")

    fs, data = wavfile.read(str(path))
    if fs <= 0 or data.size == 0:
        raise ValueError(f"Пустой или некорректный WAV-файл: {path}")

    duration_min = (data.shape[0] / fs) / 60.0
    if duration_min > max_minutes:
        print(
            f"ПРЕДУПРЕЖДЕНИЕ: длительность '{path.name}' равна {duration_min:.1f} мин "
            f"(>{max_minutes} мин). Для длинных записей рекомендуется потоковая/блочная обработка."
        )

    channels = 1 if data.ndim == 1 else int(data.shape[1])
    dtype_str = str(data.dtype)
    x = data.astype(np.float64)
    if np.issubdtype(data.dtype, np.integer):
        x /= float(np.iinfo(data.dtype).max)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    return int(fs), x, dtype_str, channels


def collect_wav_files(input_path: Path) -> list[Path]:
    """Проверяет путь --input и возвращает список WAV-файлов."""
    if not input_path.exists():
        raise FileNotFoundError(f"Путь --input не существует: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTS:
            raise ValueError(f"Неподдерживаемый формат файла: {input_path}")
        return [input_path]
    if input_path.is_dir():
        files = sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
        if not files:
            raise ValueError(f"Каталог пуст или не содержит .wav файлов: {input_path}")
        return files
    raise ValueError(f"Некорректный путь --input: {input_path}")


def run_single_file(path: Path, args: argparse.Namespace) -> None:
    """Выполняет анализ сигнала (Часть А) и спектральное вычитание (Часть Б)."""
    fs, x, dtype_str, ch = load_wav_mono(path, max_minutes=args.max_minutes)
    stats = signal_stats(x, fs=fs, dtype_str=dtype_str, channels=ch)

    args.output.mkdir(parents=True, exist_ok=True)
    stem = path.stem

    info_lines = [
        f"Файл: {path.name}",
        f"Частота дискретизации: {stats['fs']} Гц",
        f"Разрядность / тип: {stats['dtype']}",
        f"Число каналов (исходное): {stats['channels']}",
        f"Длительность: {stats['duration_s']:.3f} с ({stats['samples']} отсчётов)",
        f"Пиковый уровень: {stats['peak']:.4f} ({stats['peak_dbfs']:.1f} дБFS)",
        f"Уровень RMS: {stats['rms']:.4f} ({stats['rms_dbfs']:.1f} дБFS)",
        f"Пик-фактор: {stats['crest_factor']:.2f}",
        f"Перегрузка (клиппинг): {'ДА' if stats['clipped'] else 'нет'}",
    ]
    info_text = "\n".join(info_lines)
    print(info_text)
    (args.output / f"{stem}_info.txt").write_text(info_text + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    y = spectral_subtraction(
        x,
        fs=fs,
        alpha=args.alpha,
        beta=args.beta,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        noise_max_sec=args.noise_sec,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_i16, was_clipped = to_int16_clipped(y)
    if was_clipped:
        print(f"ПРЕДУПРЕЖДЕНИЕ: сигнал '{stem}' выходил за [-1, 1] и был ограничен (clip).")
    wav_out = args.output / f"{stem}_specsub.wav"
    wavfile.write(str(wav_out), fs, y_i16)

    save_comparison_plots(stem, fs, x, y, args.output, args.nperseg, args.noverlap)

    if args.reference is not None:
        ref_fs, ref_x, _, _ = load_wav_mono(args.reference, max_minutes=args.max_minutes)
        if ref_fs != fs:
            raise ValueError(f"Частота дискретизации эталона ({ref_fs} Гц) не совпадает с сигналом ({fs} Гц).")
        snr_before = snr_db(ref_x, x)
        snr_after = snr_db(ref_x, y)
        seg_before = segmental_snr_db(ref_x, x, fs=fs)
        seg_after = segmental_snr_db(ref_x, y, fs=fs)
        print(
            f"Метрики ({stem}, alpha={args.alpha}, beta={args.beta}, {elapsed_ms:.1f} мс): "
            f"SNR {snr_before:.2f} -> {snr_after:.2f} дБ | "
            f"SegSNR {seg_before:.2f} -> {seg_after:.2f} дБ"
        )


def run_experiments(files: list[Path], args: argparse.Namespace) -> None:
    """Проводит исследование сетки alpha и beta (Часть В), сохраняет CSV и графики."""
    args.output.mkdir(parents=True, exist_ok=True)
    alphas = [1.0, 2.0, 3.0, 4.0]
    betas = [0.01, 0.05, 0.10]

    ref_x: np.ndarray | None = None
    if args.reference is not None:
        _, ref_x, _, _ = load_wav_mono(args.reference, max_minutes=args.max_minutes)
    else:
        default_clean = Path("sounds/speech_clean.wav")
        if default_clean.exists():
            _, ref_x, _, _ = load_wav_mono(default_clean, max_minutes=args.max_minutes)

    rows: list[dict[str, object]] = []
    for fpath in files:
        fs, x, _, _ = load_wav_mono(fpath, max_minutes=args.max_minutes)
        for a in alphas:
            for b in betas:
                t0 = time.perf_counter()
                y = spectral_subtraction(
                    x,
                    fs=fs,
                    alpha=a,
                    beta=b,
                    nperseg=args.nperseg,
                    noverlap=args.noverlap,
                    noise_max_sec=args.noise_sec,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                s_before = snr_db(ref_x, x) if ref_x is not None else float("nan")
                s_after = snr_db(ref_x, y) if ref_x is not None else float("nan")
                seg_before = segmental_snr_db(ref_x, x, fs=fs) if ref_x is not None else float("nan")
                seg_after = segmental_snr_db(ref_x, y, fs=fs) if ref_x is not None else float("nan")
                rows.append(
                    {
                        "file": fpath.name,
                        "alpha": a,
                        "beta": b,
                        "snr_before_db": round(s_before, 3) if np.isfinite(s_before) else "",
                        "snr_after_db": round(s_after, 3) if np.isfinite(s_after) else "",
                        "seg_snr_before_db": round(seg_before, 3) if np.isfinite(seg_before) else "",
                        "seg_snr_after_db": round(seg_after, 3) if np.isfinite(seg_after) else "",
                        "time_ms": round(dt_ms, 2),
                    }
                )

    csv_path = args.output / "experiments_variant2.csv"
    fieldnames = [
        "file",
        "alpha",
        "beta",
        "snr_before_db",
        "snr_after_db",
        "seg_snr_before_db",
        "seg_snr_after_db",
        "time_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Сохранена таблица экспериментов: {csv_path} ({len(rows)} строк)")

    try:
        chart_path = plot_experiment_results(csv_path, args.output)
        print(f"Сохранён график экспериментов: {chart_path}")
    except ValueError as err:
        print(f"Примечание к графикам: {err}")


def main(argv: list[str] | None = None) -> int:
    """Основной конвейер запуска программы."""
    args = parse_args(argv)
    try:
        if args.generate_synth:
            created = generate_dataset("sounds")
            print("Созданы синтетические сигналы:", {k: str(v) for k, v in created.items()})
            if args.input is None:
                return 0

        if args.input is None:
            raise ValueError("Не указан --input. Передайте путь к WAV-файлу/каталогу или используйте --generate-synth.")

        files = collect_wav_files(args.input)
        if args.method == "specsub":
            for fpath in files:
                run_single_file(fpath, args)
        elif args.method == "experiment":
            run_experiments(files, args)
        return 0
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())