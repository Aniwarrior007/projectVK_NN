# Эксперименты Крылова Евгения (kryyloves)

## Выполненные эксперименты

### 1. Dynamic Temperature в SupCon Loss
**Файл:** `experiments/dynamic_temperature.py`

**Суть:** Замена фиксированной температуры τ на динамическую с cosine annealing (0.5 → 0.07).

**Гипотеза:** Большая τ в начале обучения помогает формировать грубые кластеры, маленькая τ в конце — фокусируется на hard examples.

**Результаты:**
- CIFAR-10, ResNet-18, 3 эпохи, GPU T4 (Google Colab)
- Dynamic τ показала более стабильное уменьшение loss
- График: `results/dynamic_tau_comparison_quick.png`

## Запуск

**Локально (CPU, smoke-режим для быстрой проверки):**
```bash
cd student_kryyloves
python experiments/dynamic_temperature.py --mode smoke --epochs 5 --device cpu
```

**В Google Colab (GPU, CIFAR-10):**
- Используется отдельная версия файла с путями для Colab (`/content/`)
- Запуск: `!python experiments/dynamic_temperature.py --mode quick --epochs 3 --device cuda`

## Статус
Dynamic Temperature - реализовано и протестировано на CIFAR-10  
Anti-SupCon - в планах  
Only Repulsion/Attraction - в планах  
k-Nearest Negatives - в планах