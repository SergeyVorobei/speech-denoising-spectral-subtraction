# Лабораторная работа № 19 — Обработка звука
Подавление широкополосного белого шума в речевом сигнале методом **спектрального вычитания** (STFT / ISTFT) с оценкой спектра шума по начальной паузе и исследованием коэффициентов перевычитания $\alpha \in [1, 4]$ и спектрального пола $\beta \in [0.01, 0.1]$.

## Структура проекта

- `main.py` — интерфейс командной строки (`argparse`) и запуск конвейера обработки
- `processing.py` — алгоритм спектрального вычитания (`spectral_subtraction`)
- `metrics.py` — расчёт глобального SNR, сегментного SNR и характеристик сигнала
- `plots.py` — построение графиков сравнения до/после и зависимостей по экспериментам
- `synth.py` — синтез эталонного речевого сигнала с паузами и зашумление под SNR 0, 5 и 10 дБ
- `audioutils.py` — вспомогательный модуль ввода-вывода и анализа
- `requirements.txt` — зависимости проекта
- `sounds/` — синтетические исходные WAV-файлы (`speech_clean.wav`, `speech_noisy_snr0.wav`, `speech_noisy_snr5.wav`, `speech_noisy_snr10.wav`)
- `results/` — результаты обработки (WAV, TXT, PNG, CSV)

## Установка зависимостей

    ```bash
    python -m venv .venv
    # Windows (PowerShell / cmd):
    .venv\Scripts\activate
    # Linux / macOS:
    source .venv/bin/activate

    pip install --upgrade pip
    pip install -r requirements.txt
Примеры запуска

1. Генерация синтетических сигналов (SNR 0, 5, 10 дБ и эталон speech_clean.wav):
    ```bash
    python main.py --generate-synth
2. Обработка файла с расчётом SNR и сегментного SNR:
    ```bash
   python main.py --input sounds/speech_noisy_snr5.wav --reference sounds/speech_clean.wav --output results --method specsub --alpha 2.0 --beta 0.02
3. Исследование параметров $\alpha$ и $\beta$ на наборе файлов с сохранением experiments_variant2.csv и графика:
    ```bash
    python main.py --input sounds --reference sounds/speech_clean.wav --output results --method experiment
4. Резульаты
![Осциллограмма и спектр](results/speech_noisy_snr5_wave_spectrum.png)
![Спектрограммы](results/speech_noisy_snr5_spectrograms.png)
![Зависимость SNR от параметров](results/experiment_snr_vs_params.png)