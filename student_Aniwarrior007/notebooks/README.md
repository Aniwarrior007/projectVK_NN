# Учебный Jupyter Notebook

[supcon_from_scratch.ipynb](supcon_from_scratch.ipynb) разбирает статью в
16 разделах: классификация и CE, геометрия признаков, SimCLR, обе формы SupCon,
векторизация, архитектура и двухэтапное обучение.

## Запуск

Из папки `student_Aniwarrior007/` с установленными зависимостями:

```bash
source ../.venv/bin/activate
python -m notebook notebooks/supcon_from_scratch.ipynb
```

Выберите Python 3.11 и выполните **Restart Kernel and Run All Cells**.
Основной маршрут работает офлайн. При переносе копируйте `.ipynb` вместе с
папкой `assets/`. Длительное обучение выключено через `RUN_LONG_TRAINING=False`.

В ячейках находятся NumPy/PyTorch-примеры, 2D-векторы трёх классов, матрица
сходств и positive mask, градиенты, влияние temperature и 80 шагов оптимизации
векторов. На CIFAR-превью показаны две аугментации, encoder/head/classifier,
заморозка BatchNorm и PCA/t-SNE признаков случайного encoder.

В разделе результатов приведено измеренное сравнение random/balanced-батчей
на оригинальном CIFAR-10: 1 000 train, 200 validation, 200 test, 2+1 эпохи,
seeds 42/43. Средняя validation accuracy совпала — 11.75%; ограничение бюджета
обсуждается рядом с таблицей. Это отдельный эксперимент SupCon outside log,
а не полноценное сравнение четырёх методов.

## Данные

- `assets/cifar10_train_sample.npz`: 60 JPEG train-превью зеркала
  [uoft-cs/cifar10](https://huggingface.co/datasets/uoft-cs/cifar10), по шесть на
  класс. Используются для иллюстраций; это не побитовые оригиналы бенчмарка.
- `assets/cifar10_comparison.json`: копия фактического
  `results/dec03_cpu/batches_cifar/comparison.json`. Обучение выполнено на
  официальном Python-архиве CIFAR-10, отдельно от preview-данных.
- `assets/cifar10_sample.json`: источники, индексы preview-изображений и SHA256
  обоих файлов. Контрольные суммы проверяются при исполнении notebook.

## Проверка после редактирования

```bash
python -m scripts.validate_tutorial_notebook
```

Валидатор запускает чистое ядро, сохраняет outputs в `.ipynb` и создаёт
HTML-preview в `outputs/notebook/`. Локальному Jupyter-ядру нужны TCP-сокеты.
Код и текст редактируются непосредственно в notebook.
