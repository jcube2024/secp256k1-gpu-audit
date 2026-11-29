# Руководство пользователя `secp256k1-gpu-audit` (RU)

Пошаговая инструкция по установке, генерации синтетических Zero-Knowledge подписей `(r, s, z)`, аудиту собственных наборов подписей ECDSA и запуску GPU-движков.

---

## 1. Системные требования и установка

### Минимальные требования
* **ОС:** Linux (Ubuntu 22.04 / 24.04 или совместимая)
* **GPU:** NVIDIA с CUDA 12.0+ (проверено на `RTX 3050 Laptop`, `4 ГБ VRAM`, `sm_86`)
* **RAM / SSD:** от `8–16 ГБ RAM` (для стримингового Вагнера — ~`20 ГБ` свободного места на NVMe)
* **Python:** `3.10+`

### Зависимости
```bash
# Системные библиотеки (Ubuntu/Debian)
sudo apt update
sudo apt install -y build-essential libsecp256k1-dev libfplll-dev libgmp-dev libmpfr-dev python3-pip

# Python-пакеты (fpylll + numpy)
pip install numpy fpylll
```

### Сборка всех 10 CUDA-движков
```bash
cd secp256k1-gpu-audit
# Для RTX 30xx используется sm_86; для RTX 40xx укажите ARCH=sm_89, для Hopper/Blackwell — ARCH=sm_90
make -j4 all
```
Скомпилированные бинарники появятся в папке `build/` (включая `toroidal_resnet_v3` и `toroidal_fourier_net` для нейросетевого сканирования `(r, s, z)` CSV). Пропатченная под CUDA 12 / Python 3.12 версия `G6K-GPU-Tensor` уже включена в `third_party/G6K-GPU-Tensor/`.

---

## 2. Формат входного файла подписей `(r, s, z)`

Инструмент принимает подписи одного открытого ключа на кривой `secp256k1` в любом из форматов:

1. **CSV (с заголовком или без):**
   ```csv
   r,s,z
   0x4f3a...1c9e,0x8b12...04aa,0x91fe...77b2
   0x1209...ab41,0x77c1...9f01,0x331d...8e44
   ```
2. **TXT / TSV** (разделители: запятая, точка с запятой, табуляция или пробел; строки с `#` игнорируются).
3. **JSONL** (по одному JSON-объекту на строку):
   ```json
   {"r": "0x4f3a...", "s": "0x8b12...", "z": "0x91fe..."}
   ```

* Числа `r, s, z` могут быть в **hex** (с префиксом `0x` или без него, 60+ символов) или в **десятичной** записи.
* Внутри `python/rsz_io.py` автоматически выполняется:
  1. Проверка диапазонов $0 < r, s < N$ (невалидные/заголовочные строки безопасно пропускаются).
  2. Мгновенная проверка на **повтор нонса (`r_i == r_j`)**.
  3. Перевод в HNP-скаляры: $t_i = r_i s_i^{-1} \bmod N$, $u_i = z_i s_i^{-1} \bmod N$, так что $k_i \equiv u_i + t_i d \pmod N$.

---

## 3. Генерация синтетических Zero-Knowledge подписей `(r, s, z)`

Для безопасного тестирования без использования реальных ключей используйте `audit_cli.py generate` (секретный ключ `d_true` выводится только в консоль для вашей пост-проверки и **не записывается** в CSV):

```bash
# 1. Чистые случайные подписи (контрольный тест, утечки нет)
python3 audit_cli.py generate --type clean --count 160 --out tmp_clean.csv

# 2. Утечка 6 старших бит MSB (k < N / 2^6)
python3 audit_cli.py generate --type msb --bits 6 --count 160 --out tmp_msb.csv

# 3. Невыпуклая бимодальная утечка ([0, B/2) U [N/2, N/2 + B/2))
python3 audit_cli.py generate --type bimodal --bits 6 --count 160 --out tmp_bimodal.csv

# 4. Модульная утечка C-Divisor (0 бит MSB! k делится на 64 или любой другой C)
python3 audit_cli.py generate --type cdiv --divisor 64 --count 160 --out tmp_cdiv64.csv

# 5. Шумная утечка (20 бит MSB + 30% полностью случайных 256-битных выбросов)
python3 audit_cli.py generate --type noisy --bits 20 --outliers 0.30 --count 64 --out tmp_noisy.csv
```

---

## 4. Аудит файла подписей `(r, s, z)`

### Режим 1: Слепой спектральный и мульти-делительный аудит (`--mode probe`, по умолчанию)
Проверяет повтор нонса `r_i == r_j`, гармоники `h=1` (MSB), `h=2` (невыпуклая бимодальная утечка) и банк гладких `C-Divisor` (`C=64`, `C=192`, гладкие делители `N+1` и `5N-21`, плюс любые ваши делители через `--divisors`):

```bash
python3 audit_cli.py audit --input tmp_msb.csv --mode probe
python3 audit_cli.py audit --input tmp_cdiv64.csv --mode probe --divisors 12,24,48
```

**Как читать результат `probe`:**
* Пол шума декоррелированного зонда равен `~3.2–4.2`.
* **`SNR >= 5.8`** означает статистически значимую утечку (`>6σ`):
  * высокий `h1` $\to$ **MSB-утечка** (маршрут: `G6K → cuFFT` / `v4 FP16 cuFFT`);
  * высокий `h2` при низком `h1` $\to$ **невыпуклая бимодальная утечка** (маршрут: `2nd-Harmonic G6K → cuFFT`);
  * высокий `Smooth C-Divisor` при низком `h1` $\to$ **модульная утечка** (маршрут: `C-Divisor + v4 FP16 cuFFT`).

### Режим 2: Планировщик решаемости и VRAM по реальному GSO-профилю (`--mode plan`)
Оценивает по реальным нормам Грама-Шмидта `||b*_i||`, хватит ли вашей видеокарты (по умолчанию `--vram-gb 3.2`) для решётчатого `Beam-Sieve-CVP` при предполагаемой утечке `--bits`:

```bash
python3 audit_cli.py audit --input tmp_msb.csv --mode plan --bits 3.5 --vram-gb 3.2
```

### Режим 3: Робастный аудит `IRLS-Huber` против `20–35%` выбросов (`--mode irls`)
Если генератор даёт утечку с большим процентом случайных ошибок, обычный `L2 BKZ` проваливается — используйте `--mode irls` (итеративные веса $w_i \in [0, 1]$):

```bash
python3 audit_cli.py audit --input tmp_noisy.csv --mode irls --bits 20 --restarts 300 --sub-m 15
```

---

## 5. Встроенные каталоги и GPU-бенчмарки

```bash
# Каталог всех гладких C-Divisor для secp256k1 (N-1, N+1, 5N-21, 5N+7, 6N+1)
python3 audit_cli.py catalog

# Полный 256-битный взлом 3.00 бит MSB за ~5 мин (v4 FP16 cuFFT + libsecp256k1)
python3 audit_cli.py bench full_256bit_3bit_v4

# 3.00 бита MSB из 500 000 подписей (5-Bucket NVMe Streaming Wagner + 16 TB FP16 cuFFT)
python3 audit_cli.py bench streaming_wagner_500k_v4

# Шумный LadderLeak (4 бита + 2.0% случайных выбросов в 1 проход)
python3 audit_cli.py bench ladderleak_2pct_v4

# C-Divisor (C=24 | 192, 0 бит MSB + 1.5% выбросов) + v4 FP16 cuFFT (~2 мин 40 с)
python3 audit_cli.py bench cdivisor_v4_fp16_cufft

# GPU L1/Huber-Sieve (20-40% выбросов) и 30x GPU CUB RadixSort Wagner
python3 audit_cli.py bench huber_sieve_gpu
python3 audit_cli.py bench wagner_gpu_cub_radix

# Нейросетевой детектор аномалий Toroidal ResNet v4.0 (T^560 / 1120-dim, --score-csv)
./build/toroidal_resnet_v4 --self-test 24000
./build/toroidal_resnet_v4 examples/sample_rsz.csv 100000 --real-only --score-csv scored.csv

# GPU Batched Weighted / Sliding-Window RANSAC-LLL (2 600+ LLL/с, C >= 2^20, неизвестный r0)
./build/cdiv_ransac_lll_gpu --self-test 50000
./build/cdiv_ransac_lll_gpu data.csv --C 0x100000 --window 17 --stride 1 --draws 50000

# Полный автоматический каскадный аудитор (один файл или папка --dir + нативный C++ fast_dual_gen + GPU X-Ray + ResNet v4.0)
# Проверяет: Cross-Key & Nonce Reuse, H89 GLV, LCG/Linear Step, Toroidal ResNet v4.0 / Rayleigh,
# H45 разностные пары, H41 Near-C-Divisor (±16b), пакетный 2^23 GPU X-Ray + HARM_SUM + DEEP_MF
# (5b/4.75b/4.5b MSB, Bimodal h=2, малые C=64..2^19, Mid-Bit 32/64/96, Drift, H78 Diff2, GLV, k-z),
# лог «серой зоны» (--suspects), мост на 3.0-битный Wagner (--auto-wagner) и 23 делителя C на GPU:
python3 python/cdiv_auto_audit.py --self-test
python3 python/cdiv_auto_audit.py data.csv --use-resnet-v4 --deep-dual --ultra-xray --draws 15000 --out hits.txt
python3 python/cdiv_auto_audit.py data.csv --dead-zone --suspects suspects.txt --auto-wagner   # 1k-30k подписей (до 4.5b MSB)
python3 python/cdiv_auto_audit.py data.csv --lsb --ultra-xray                                 # 5b LSB (C=32) и Split MSB+LSB (3b+3b, C=2..64)
python3 python/cdiv_auto_audit.py data.csv --full-bits                                        # полная просветка всех 256 бит (15 сдвигов по 16 бит)
python3 python/cdiv_auto_audit.py data.csv --insane-xray                                      # BKZ-36 (max_loops=2) для 150-300 подписей
python3 python/cdiv_auto_audit.py data.csv --all-scans --out hits.txt                         # максимальное покрытие всеми методами сразу
python3 python/cdiv_auto_audit.py --dir /path/to/folder --use-resnet-v4 --deep-dual --ultra-xray --out hits.txt

# Автономный пайплайн «запустил и забыл» (resumable чекпоинты + межфайловый GLV/nonce каскад + авто-промоушен дефектов):
python3 python/auto_pipeline.py /path/to/folder --hits pipeline_hits.txt --report pipeline_report.txt
python3 python/auto_pipeline.py /path/to/folder --thorough --state pipeline_state.json

# Автономный бенчмарк ускорения v4 FP16 cuFFT (71.1x) и 44-битный GPU BSGS (0.83 с)
./build/bench_csr_v4_fp16_multibatch
./build/gpu_bsgs_44bit

# Гибрид G6K Dual-Sieve -> 4 TB CSR cuFFT (132 подписи, 4b / 3.5b + предикат / бимодальная утечка)
python3 python/g6k_nonconvex_bimodal.py && ./build/g6k_batched_cufft_solver g6k_bimodal_dump.bin
python3 python/g6k_hybrid_35bit_predicate_export.py && ./build/g6k_hybrid_predicate_solver g6k_35bit_pred_dump.bin

# Полиномы Семаева S_3, S_4 (X-only Виет, O(W^{1/3}) интервальный солвер) и C-Divisor/GLV Toolkit
python3 s4_solver/bench_s4.py
python3 c_divisor_toolkit/run_all_tests.py
```
