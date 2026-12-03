# Учебный Jupyter Notebook

Основной материал — [supcon_from_scratch.ipynb](supcon_from_scratch.ipynb).
Это самостоятельное объяснение статьи в 16 разделах, с выводом формул,
кодом внутри ячеек, 14 сохранёнными рисунками и небольшими численными проверками.
Он объединяет знакомство с данными, loss, архитектурой и анализом признаков.

## Как открыть и выполнить

Из папки `student_Aniwarrior007/`:

```bash
source ../.venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook notebooks/supcon_from_scratch.ipynb
```

Выберите Python 3.11 и выполните **Restart Kernel and Run All Cells**.
По умолчанию сеть не требуется. Для переноса скопируйте notebook вместе
с `notebooks/assets/`; алгоритм в основных ячейках не импортируется из `supcon`.

Внутри есть:

- CE, расстояния, cosine и L2 с NumPy/PyTorch;
- 12 двумерных views трёх классов, heatmaps сходства и масок;
- SimCLR и обе формы SupCon, цикл и векторизация, градиенты и temperature;
- 80 шагов оптимизации самих векторов с настоящей кривой loss;
- CIFAR-10 train-превью, независимые аугментации, ResNet/MLP/classifier;
- по одному шагу обеих стадий с проверкой frozen encoder и BatchNorm;
- сохранённые smoke-измерения, бюджет сравнения и PCA/t-SNE случайного encoder.

Полноценное обучение находится в ячейке с тегом `long-training` и выключено
`RUN_LONG_TRAINING=False`. Оно требует полного репозитория, данных и отдельного
вычислительного бюджета. Ни один отладочный пример не выдаётся за CIFAR accuracy.

## Данные

`assets/cifar10_train_sample.npz` содержит 60 RGB-превью train CIFAR-10,
по шесть каждого класса, из зеркала `uoft-cs/cifar10` на Hugging Face.
Это JPEG-превью Dataset Viewer, **не побитовые оригиналы для бенчмарка**.
Источник, способ отбора, row indices и SHA256 записаны в `assets/cifar10_sample.json`.
Они используются только в иллюстрациях, одном демонстрационном шаге и PCA/t-SNE.

`assets/smoke_comparison.json` — проверяемая копия фактически измеренных
`results/smoke_cpu/comparison.json`. Для неё также записан SHA256.
Эта копия делает учебный материал переносимым с одной небольшой папкой assets.

## Проверка и воспроизводимое редактирование

```bash
python -m scripts.validate_tutorial_notebook
```

Скрипт проверяет формат nbformat и выключенный long-training, запускает
чистое ядро, сохраняет выполненный `.ipynb` с outputs и создаёт локальный
HTML-preview в `outputs/notebook/` для визуальной проверки.
Ядру нужны разрешённые локальные сокеты; эта проверка выполнена вне ограничения sandbox.
Результат — [в отчёте](../docs/notebook_validation.md).

Материал редактируется непосредственно в Jupyter: `.ipynb` содержит код,
пояснения и результаты. После правок выполните validator; отдельный Python-скрипт,
дублирующий все ячейки, удалён. Предыдущая версия доступна в истории Git.
`scripts/prepare_tutorial_assets.py` повторно получает preview-данные из сети;
по умолчанию notebook использует уже сохранённые локальные assets.
