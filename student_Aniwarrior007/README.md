# Supervised Contrastive Learning

Учебная часть Кудряшова Германа (Aniwarrior007): Python 3.11, PyTorch,
CIFAR-10/100. Здесь находятся функции потерь, модели, обучение, проверки
и [ноутбук с последовательным разбором](notebooks/supcon_from_scratch.ipynb).

SupCon сначала обучает представления: изображения одного класса образуют
положительные пары, остальных классов — отрицательные. После этого encoder
замораживается, а на его признаках обучается линейный classifier.

```text
Предобучение: изображение → два views → encoder → MLP → L2 → contrastive loss
Линейная оценка: изображение → frozen encoder → classifier → cross-entropy
```

Поддержаны CE, SimCLR, SupCon outside log и inside log. Для CE encoder и
classifier обучаются совместно. Контрастивные методы используют две стадии.
Основная модель — адаптированный ResNet-18; также доступен ResNet-50.

## Что принадлежит источникам

Алгоритм и формулы — из [статьи Khosla et al.](https://arxiv.org/pdf/2004.11362v5).
Backbone создаётся готовой реализацией torchvision. Связанный код
[HobbitLong/SupContrast](https://github.com/HobbitLong/SupContrast) использован
для разбора методики и численной сверки. Это не реализация ResNet с нуля.
[Таблица источников](docs/sources.md) показывает соответствие исходных файлов
и наших модулей, зафиксированный commit и отличия.

## Запуск

Создайте окружение в корне репозитория, затем перейдите в эту папку:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd student_Aniwarrior007
python -m scripts.demo_losses
python -m scripts.demo_architecture
python -m scripts.train --mode smoke --method all --device cpu --output-dir outputs/smoke
python -m notebook notebooks/supcon_from_scratch.ipynb
```

В Windows активация из корня: `.venv\Scripts\Activate.ps1`.
Команды ниже выполняются из `student_Aniwarrior007/` с активным окружением.

```bash
# Короткий запуск CIFAR-10; требует скачивания данных.
python -m scripts.train --config configs/quick.json --download
# Продолжение с границы эпохи.
python -m scripts.train --resume outputs/smoke/supcon_out/last.pt
# Полный список параметров.
python -m scripts.train --help
```

`smoke` использует синтетический шум с произвольными метками и проверяет
исполнение, а не качество. `quick` использует подвыборку CIFAR-10; `full`
позволяет задать полный набор и свои эпохи. Устройства: CPU, CUDA, MPS или auto.
Все настройки и измерения сохраняются в JSON/CSV; `data/` и `outputs/` вне Git.

## Как читать код

| Файлы | Задача |
| --- | --- |
| `supcon/losses_reference.py`, `scripts/demo_losses.py` | Прямое вычисление формул через циклы |
| `supcon/losses.py` | Маски, нормализация, logsumexp и векторизация |
| `supcon/data.py`, `supcon/models.py` | CIFAR, независимые views, encoder/head/classifier |
| `supcon/training.py`, `supcon/experiment.py` | Циклы эпох, стадии и настройка эксперимента |
| `supcon/checkpoint.py`, `supcon/evaluation.py` | Resume и итоговая оценка |
| `supcon/neighbors.py`, `scripts/evaluate_neighbors.py` | Проверка признаков через kNN и поиск соседей |
| `supcon/samplers.py` | Формирование батчей с заданным числом объектов класса |
| `tests/` | Значения loss, градиенты, модели, данные и pipeline |

Теория: [разбор статьи](docs/paper_notes.md), [loss](docs/losses.md),
[архитектура](docs/architecture.md). Практика: [обучение](docs/training.md),
[протокол сравнения](docs/experiment_protocol.md), [точки запуска](scripts/README.md).

## Дополнительные эксперименты

Условия сравнения и интерпретация результатов — в
[руководстве дополнений](docs/extensions.md).

```bash
python -m scripts.evaluate_neighbors --run-dir outputs/smoke/supcon_out --k 1 3 5 --device cpu --output-dir outputs/smoke/supcon_out/neighbors
python -m experiments.batch_composition --mode smoke --seeds 42 43 --output-dir outputs/batch_composition
python -m experiments.temperature_schedule --mode smoke --seeds 42 --pretrain-epochs 3 --linear-epochs 1 --output-dir outputs/temperature_schedule
```

kNN строит банк по train с eval-преобразованиями и выбирает k по validation.
Эксперимент состава батча сравнивает случайный sampler с группировкой по классам.
Сбалансированный sampler не повторяет индексы внутри эпохи, но может отбросить
остатки групп: фактические объёмы и бюджет нужно читать вместе с метриками.
Синтетический режим служит проверкой этих инструментов.

## Измерения и ограничения

Базовые четыре метода проверены полным CPU smoke-циклом на ResNet-18.
[Сохранённые результаты](results/smoke_cpu/README.md) получены на синтетических
данных. Исторический прогон 29 ноября: 237 тестов без ошибок и пропусков,
см. [отчёт](docs/training_test_results.md). Учебный notebook выполнен сверху вниз;
[описание проверки](docs/notebook_validation.md).

Полноценное сравнение базовых методов на CIFAR ещё не проведено. PCA/t-SNE в
учебном notebook показывают признаки случайного encoder. Они не доказывают
преимущество SupCon. JPEG-превью CIFAR используются для иллюстраций, а не вместо
оригинального датасета в бенчмарке.

Дополнения проверены 3 декабря: **298 тестов прошли**, все 26 кодовых ячеек
ноутбука выполнены. Короткий эксперимент на оригинальном CIFAR-10 сравнил
состав батча при seeds 42/43: средняя validation accuracy у обоих режимов 11.75%.
Этого бюджета недостаточно для общего вывода о методе.
[Отчёт, команды и ограничения](docs/dec03_results.md),
[журналы и изображения](results/dec03_cpu/README.md).
Прежние smoke-измерения сохранены отдельно.
План оставшихся экспериментов — в [ROADMAP](ROADMAP.md).
