# Точки запуска

Доступны два скрипта математики, запускаемые из корня проекта:

```bash
python -m scripts.demo_losses
python -m scripts.fetch_author_reference
```

Первый работает офлайн на маленьких тензорах. Второй требует сеть и `curl`,
скачивает авторский loss по commit из `docs/author_reference.json`, проверяет
SHA256 и кладёт его в `outputs/reference` только для сверки в тестах.

Демонстрация архитектуры на одном искусственном батче:

```bash
python -m scripts.demo_architecture
python -m scripts.demo_architecture --backbone resnet50 --dataset cifar100
```

Выводит формы промежуточных тензоров, нормы encoder/head и размер classifier;
сохраняет пары views в `outputs/architecture/views.png`. Можно изменить путь
через `--save-views`. Использование настоящего датасета — явное `--real-data`,
разрешение первого скачивания — дополнительное `--download`.

Обучение доступно через один `train.py`, без дублирования сборки стадий:

```bash
python -m scripts.train --mode smoke --method all --device cpu --output-dir outputs/smoke
python -m scripts.train --config configs/quick.json --download
python -m scripts.train --resume outputs/smoke/supcon_out/last.pt
python -m scripts.train --help
```

Методы: `ce`, `simclr`, `supcon_out`, `supcon_in`, `all`.
Режимы: `smoke`, `quick`, `full`; устройства: `cpu`, `cuda`, `mps`, `auto`.
Реальный датасет выбирается `--dataset cifar10/cifar100`; quick использует CIFAR-10.
Подробности стадий, бюджета, checkpoint и метрик —
[в руководстве](../docs/training.md).

Учебный notebook проверяется командой
`python -m scripts.validate_tutorial_notebook`; исходная сборка ячеек находится
в `build_tutorial_notebook.py`, подготовка offline-иллюстраций —
в `prepare_tutorial_assets.py`. Читателю достаточно готового `.ipynb` и assets;
повторная сборка нужна только при редактировании материала.
