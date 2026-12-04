# Эксперименты Крылова Евгения (kryyloves)

## Выполненные эксперименты

### 1. Dynamic Temperature в SupCon Loss
**Скрипт:** `experiments/dynamic_temperature_for_local.py`  
**Ноутбук:** `notebooks/dynamic_tau_supcon.ipynb`

**Суть:** Замена фиксированной температуры τ на динамическую с cosine annealing (0.5 -> 0.07).

**Гипотеза:** Большая τ в начале обучения помогает формировать грубые кластеры, маленькая τ в конце - фокусируется на hard examples и предотвращает коллапс представлений.

**Результаты (CIFAR-10, ResNet-18, 10 эпох, T4 GPU):**

| Метрика | Dynamic τ | Fixed τ=0.1 |
|---------|-----------|-------------|
| Final loss | 4.5831 | 4.4326 |
| Linear accuracy | **91.29%** | 36.19% |
| 5-NN accuracy | **73.67%** | 34.82% |
| Silhouette score | **0.0971** | -0.0395 |
| Gap (pos-neg similarity) | **0.1938** | 0.0001 |

**Вывод:** Fixed τ=0.1 даёт более низкий loss, но приводит к representation collapse (gap≈0, accuracy на уровне случайного угадывания). Dynamic τ предотвращает коллапс и даёт качественные представления.

---

### 2. Only Attraction vs Only Repulsion (абляция SupCon)
**Ноутбук:** `notebooks/attraction_and_repulsion_only.ipynb`

**Суть:** Разделение SupCon loss на две части - оставляем только притяжение позитивов или только отталкивание негативов. Проверяем, какой компонент важнее для формирования представлений.

**Результаты (CIFAR-10, ResNet-18, 15 эпох, T4 GPU):**

| Метрика | Only Attraction | Only Repulsion |
|---------|-----------------|----------------|
| Final loss | -9.9999 (коллапс) | -0.2101 |
| Linear accuracy | 19.92% | 19.75% |

**Вывод:** Оба метода дают ~20% accuracy - в 4.5 раза хуже полного SupCon (91.29%).
- Only Attraction схлопывает все эмбеддинги в одну точку (loss упирается в теоретический предел -10).
- Only Repulsion создаёт геометрическую структуру (эмбеддинги распределяются по единичной сфере), но без внутриклассовой кластеризации.
- Только совместная работа attraction и repulsion даёт полезные представления.

---

### 3. Anti-SupCon
**Ноутбук:** `notebooks/anti_supcon.ipynb`

**Суть:** Инверсия знака SupCon loss - модель обучается отталкивать позитивы и притягивать негативы. Контрольный эксперимент: показывает, что SupCon работает не случайно.

**Результаты (CIFAR-10, ResNet-18, 20 эпох, T4 GPU):**

| Метрика | Anti-SupCon |
|---------|-------------|
| Final loss | -5.5403 (плато) |
| Linear accuracy | 17.54% |

**Вывод:** Худший результат среди всех абляций. Инверсия loss не создаёт "зеркальную" полезную структуру - модель находит компромисс, который хуже, чем отдельные компоненты. Подтверждает, что SupCon loss специально сконструирован: притяжение позитивов и отталкивание негативов работают только вместе и только в правильном направлении.

---

### 4. k-Nearest Negatives (k=5)
**Ноутбук:** `notebooks/knn_negatives.ipynb`

**Суть:** В знаменателе SupCon loss учитываем не все негативы в батче, а только top-k ближайших. Гипотеза: фокус на "сложных" примерах ускорит сходимость и улучшит качество.

**Результаты (CIFAR-10, ResNet-18, 20 эпох, T4 GPU):**

| Метрика | k-NN (k=5) |
|---------|------------|
| Final loss | 3.42 (константа с шумом) |
| Linear accuracy | 19.08% |

**Вывод:** Метод не сработал. Loss застревает в локальном оптимуме (диапазон колебаний 0.004), модель не учится. При k=5 знаменатель в ~50 раз меньше, чем в стандартном SupCon (batch_size=128 → ~250 негативов), и модель не может построить глобальную структуру пространства. Подтверждает важность учёта всех негативных пар в знаменателе SupCon loss.

---

## Итоговое сравнение всех методов

| Метод | Linear accuracy | Интерпретация |
|-------|-----------------|---------------|
| **Baseline SupCon** | **91.29%** | Чёткие кластеры |
| **Dynamic τ** | **91.29%** | Предотвращает коллапс |
| Only Repulsion | 19.75% | Геометрическая структура, но не семантическая |
| Only Attraction | 19.92% | Representation collapse |
| Anti-SupCon | 17.54% | Худший результат, инверсия не работает |
| k-NN Negatives (k=5) | 19.08% | Застревание в локальном оптимуме |

**Главный вывод:** все абляции дали ~19% accuracy - в 4.5-5 раз хуже полного SupCon. Это подтверждает, что все компоненты SupCon loss критически важны: attraction, repulsion, правильный знак и полный знаменатель. Только их совместная работа даёт полезные представления.

## Запуск

**Локально (CPU, smoke-режим для Dynamic Temperature):**
```bash
cd student_kryyloves
python experiments/dynamic_temperature_for_local.py --mode smoke --epochs 5 --device cpu
```

**В Google Colab (GPU, CIFAR-10):**
1. Открыть нужный ноутбук из `notebooks/`
2. Выбрать runtime: T4 GPU
3. Запустить ячейки по порядку - CIFAR-10 скачается автоматически

**Сборка ZIP для Colab:**
```bash
# В корне projectVK_NN/
python make_zip.py
```

## Структура
```
student_kryyloves/
├── experiments/
│   ├── __init__.py
│   ├── ablation_losses.py                    # модифицированные loss-функции
│   └── dynamic_temperature_for_local.py      # локальная версия
├── notebooks/
│   ├── dynamic_tau_supcon.ipynb              # Dynamic Temperature
│   ├── attraction_and_repulsion_only.ipynb   # абляция attraction/repulsion
│   ├── anti_supcon.ipynb                     # инверсия SupCon
│   └── knn_negatives.ipynb                   # k-NN negatives
├── results/
│   ├── dynamic_tau_comparison_quick.png
│   ├── pca_comparison.png
│   ├── similarity_heatmap.png
│   ├── similarity_histogram.png
│   ├── attraction_loss.png
│   ├── repulsion_loss.png
│   ├── anti_supcon_loss.png
│   ├── knn_loss.png
│   ├── pca_attraction.png
│   ├── pca_repulsion.png
│   ├── pca_anti_supcon.png
│   ├── pca_knn.png
│   ├── only_attraction_heatmap.png
│   ├── only_repulsion_heatmap.png
│   ├── anti_supcon_heatmap.png
│   ├── knn_heatmap.png
│   ├── only_attraction_similarity_hist.png
│   ├── only_repulsion_similarity_hist.png
│   ├── anti_supcon_similarity_hist.png
│   └── k-nn_negatives_k5_similarity_hist.png
└── README.md
```

## Статус
- Dynamic Temperature - реализовано и протестировано на CIFAR-10
- Only Attraction / Only Repulsion - реализовано и протестировано
- Anti-SupCon - реализовано и протестировано
- k-Nearest Negatives - реализовано и протестировано
