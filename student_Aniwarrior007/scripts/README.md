# Команды

Запускайте из `student_Aniwarrior007/` с активным Python 3.11 окружением.

```bash
python -m scripts.demo_losses
python -m scripts.demo_architecture
python -m scripts.demo_architecture --backbone resnet50 --dataset cifar100
python -m scripts.train --mode smoke --method all --device cpu --output-dir outputs/smoke
python -m scripts.train --config configs/quick.json --download
python -m scripts.train --resume outputs/smoke/supcon_out/last.pt
python -m scripts.train --help
```

`demo_losses` работает на маленьких тензорах; `demo_architecture` — на FakeData.
Настоящие CIFAR-изображения в демонстрации включаются флагом `--real-data`,
первое скачивание разрешается флагом `--download`.

Для обучения доступны методы `ce`, `simclr`, `supcon_out`, `supcon_in`, `all`;
режимы `smoke`, `quick`, `full`; устройства `cpu`, `cuda`, `mps`, `auto`.
Дополнительные условия можно задать флагами:

```bash
python -m scripts.train --mode smoke --method ce --no-normalize-encoder --output-dir outputs/ce_raw
python -m scripts.train --help
python -m scripts.evaluate_neighbors --run-dir outputs/smoke/supcon_out --k 1 3 5 --device cpu --output-dir outputs/smoke/supcon_out/neighbors
python -m experiments.batch_composition --mode smoke --seeds 42 43 --output-dir outputs/batch_composition
python -m scripts.evaluate_neighbors --help
```

`--batch-sampling balanced --samples-per-class K` задаёт состав контрастивного
батча. Размер батча должен соответствовать ограничениям sampler. Для научного
сравнения нужно учитывать число фактически использованных изображений, повторов
и шагов, а не только эпохи. Результаты новых условий проверяются отдельно.

Протоколы kNN, состава батча и fixed/dynamic temperature описаны
[в руководстве дополнений](../docs/extensions.md). Парная оценка temperature:

```bash
python -m experiments.temperature_schedule --mode smoke --seeds 42 --pretrain-epochs 3 --linear-epochs 1 --output-dir outputs/temperature_schedule
```

## Авторский эталон

```bash
python -m scripts.fetch_author_reference
python -m pytest tests/test_author_reference.py -q
```

Загрузка требует сеть и `curl`; во время тестов сеть не используется. Исходник
скачивается по зафиксированному commit, проверяется SHA256 и хранится только
в `outputs/reference`. Подробности — [в таблице источников](../docs/sources.md).

## Notebook

```bash
python -m scripts.validate_tutorial_notebook
```

Валидатор выполняет быстрые ячейки в чистом ядре и сохраняет outputs и локальный
HTML-preview. Длительное обучение остаётся выключенным. Материал редактируется
непосредственно в `.ipynb`; отдельного дубликата всех ячеек в Python-скрипте нет.
`prepare_tutorial_assets.py` получает иллюстрации из сети; для чтения готового
notebook достаточно сохранённой папки assets.

Стадии, бюджеты и resume описаны [в руководстве обучения](../docs/training.md).
