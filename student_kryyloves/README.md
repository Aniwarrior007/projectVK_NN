# Эксперименты Крылова Евгения (kryyloves)

## Выполненные эксперименты

### 1. Dynamic Temperature в SupCon Loss
**Скрипт:** `experiments/dynamic_temperature_for_local.py`  
**Ноутбук:** `notebooks/dynamic_tau_supcon.ipynb`

**Суть:** Замена фиксированной температуры τ на динамическую с cosine annealing (0.5 → 0.07).

**Гипотеза:** Большая τ в начале обучения помогает формировать грубые кластеры, маленькая τ в конце — фокусируется на hard examples и предотвращает коллапс представлений.

**Результаты (CIFAR-10, ResNet-18, 10 эпох, T4 GPU):**

| Метрика | Dynamic τ | Fixed τ=0.1 |
|---------|-----------|-------------|
| Final loss | 4.5831 | 4.4326 |
| Linear accuracy | **91.29%** | 36.19% |
| 5-NN accuracy | **73.67%** | 34.82% |
| Silhouette score | **0.0971** | -0.0395 |
| Gap (pos-neg similarity) | **0.1938** | 0.0001 |

**Вывод:** Fixed τ=0.1 даёт более низкий loss, но приводит к **representation collapse** (gap≈0, accuracy на уровне случайного угадывания). Dynamic τ предотвращает коллапс и даёт качественные представления.

**Визуализации в ноутбуке:**
- Кривые loss и расписания τ
- PCA-проекция эмбеддингов (dynamic vs fixed)
- Heatmap матрицы косинусных сходств
- Распределения similarity для positive/negative пар
- Linear evaluation и kNN accuracy

## Запуск

**Локально (CPU, smoke-режим):**
```bash
cd student_kryyloves
python experiments/dynamic_temperature_for_local.py --mode smoke --epochs 5 --device cpu
```

**В Google Colab (GPU, CIFAR-10):**
1. Открыть `notebooks/dynamic_tau_supcon.ipynb`
2. Выбрать runtime: T4 GPU
3. В первой ячейке загрузить `project_files.zip` (содержит `student_Aniwarrior007/supcon/` и `student_kryyloves/`)
4. Запустить ячейки по порядку — CIFAR-10 скачается автоматически

**Сборка ZIP:**
```bash
# В корне projectVK_NN/
python make_zip.py
```

## Структура
```
student_kryyloves/
├── experiments/
│   ├── dynamic_temperature_for_local.py   # локальная версия
│   └── dynamic_temperature_for_colab.py   # версия для Colab
├── notebooks/
│   └── dynamic_tau_supcon.ipynb           # полный эксперимент с визуализацией
├── results/
│   ├── dynamic_tau_comparison_quick.png
│   ├── pca_comparison.png
│   ├── similarity_heatmap.png
│   └── similarity_histogram.png
└── README.md
```

## Статус
- Dynamic Temperature — реализовано и протестировано на CIFAR-10
- Anti-SupCon — в планах
- Only Repulsion/Attraction — в планах
- k-Nearest Negatives — в планах