# Supervised Contrastive Learning: учебный проект

Самостоятельная образовательная реализация **Supervised Contrastive Learning**
(Khosla et al., NeurIPS 2020) на Python 3.11 и PyTorch. Основной датасет —
**CIFAR-10**, также поддержан CIFAR-100.

Проект рассчитан на читателя, знакомого с Python, тензорами PyTorch, градиентным
спуском и задачей классификации изображений. Цель — последовательно понять
метод и реализовать его, а не получить непрозрачный набор тренировочных скриптов.

## Текущий статус

**Реализован полный pipeline четырёх методов.** Доступны SimCLR,
SupCon out/in и CE, ResNet-18/50 для CIFAR, MLP-head, отдельный classifier,
заморозка encoder, две независимые аугментации, CIFAR-10/100 loaders и
стратифицированное train/validation-разбиение, CE end-to-end и две стадии
контрастивного обучения, SGD, warmup/cosine, checkpoint/resume и итоговые метрики.

Разбор — в [руководстве по loss](docs/losses.md) и
[руководстве по архитектуре](docs/architecture.md).
Обучение и команды — [в руководстве pipeline](docs/training.md).
Полный набор проверок: **237 passed, без ошибок и пропусков**,
см. [отчёт обучения](docs/training_test_results.md).
Каждый метод прошёл полный smoke-цикл на ResNet-18, CPU. Полноценные
CIFAR-эксперименты не выполнялись; научные результаты accuracy на CIFAR не заявляются.
Измеренные отладочные результаты — [results/smoke_cpu](results/smoke_cpu/README.md).

Доступен [самостоятельный Jupyter Notebook](notebooks/supcon_from_scratch.ipynb):
16 последовательных разделов, формулы и код с нуля, 2D-пример трёх классов,
аугментации настоящих CIFAR-10 train-превью, графики, PCA и t-SNE.
Все основные ячейки выполнены; outputs сохранены. [Инструкции](notebooks/README.md).

Этот каталог — текущая учебная часть **Кудряшова Германа (Aniwarrior007)**.
Здесь собраны реализация loss, архитектура, данные, pipeline, тесты и notebook,
подготовленные в рамках этой работы. Имя участника указано в
[таблице ответственности](../CONTRIBUTIONS.md).

Все приведённые ниже команды запуска модулей выполняются **из этой папки**.
Внутренние пути `supcon/`, `scripts/`, `notebooks/` сохранены.

## Задача и основная идея

Обычная классификация обучает энкодер и классификатор с cross-entropy.
SupCon сначала обучает пространство представлений: проекции изображений одного
класса должны быть близки, разных классов — различимы. Для каждого изображения
независимо создаются два случайных представления (views).
Позитивами для выбранного представления служат **все остальные представления
того же класса**, включая вторую аугментацию исходного изображения.
Затем на замороженном энкодере обучается линейный классификатор.
Основание: [статья, §3 и формула (2)](https://arxiv.org/pdf/2004.11362v5).

```text
Этап A: обучение представлений
изображение → две аугментации → общий encoder → projection head → L2 → SupCon
                                           обновляются encoder и head

Этап B: линейная оценка
изображение → замороженный encoder → линейный classifier → cross-entropy
                                    обновляется только classifier
```

`encoder` извлекает признаки изображения; `projection head` переводит их в
пространство контрастивного обучения; `classifier` предсказывает класс.
Проекционная голова не используется при линейной оценке.

## Структура

```text
student_Aniwarrior007/
├── README.md
├── ROADMAP.md
├── requirements.txt
├── docs/
│   ├── paper_notes.md           # формулы, интуиция, обзор экспериментов
│   ├── implementation_plan.md   # контракты и отличия от источников
│   ├── experiment_protocol.md   # план честного сравнения методов
│   ├── losses.md                # интерфейсы и подробный разбор loss
│   ├── test_results.md          # фактические результаты проверок
│   ├── architecture.md          # компоненты, CIFAR и размерности одного батча
│   ├── architecture_test_results.md # полный набор проверок текущего этапа
│   ├── training.md              # запуск, стадии, resume и бюджет сравнения
│   ├── training_test_results.md # фактические проверки полного pipeline
│   └── author_reference.json    # commit и SHA256 авторского loss
├── supcon/
│   ├── __init__.py
│   ├── data.py                  # CIFAR и две независимые аугментации
│   ├── models.py                # encoder, projection head, classifier
│   ├── losses.py                # SupCon и маски пар
│   ├── losses_reference.py      # независимый эталон с циклами
│   ├── training.py              # циклы эпох, устройство, warmup/cosine
│   ├── experiment.py            # настройки, стадии и сравнение методов
│   ├── checkpoint.py            # полное состояние и RNG для resume
│   ├── evaluation.py            # линейная оценка и метрики
│   └── visualization.py         # графики и анализ признаков
├── scripts/                     # train.py, демонстрации, fetch_author_reference.py
├── configs/                     # простые JSON-примеры quick/full
├── results/smoke_cpu/           # реальные небольшие отладочные JSON/CSV
├── notebooks/                   # supcon_from_scratch.ipynb и небольшие offline assets
├── tests/                       # математика, данные, модели и заморозка
└── pytest.ini
```

`data/` предназначен для датасетов, `outputs/` — для весов, журналов,
демонстраций и графиков. Они исключены из Git.
Используем обычные функции, `torch.nn.Module` и стандартный `argparse`;
без Lightning, Hydra, собственного тренерского фреймворка и сложного реестра.

## Порядок изучения

1. Прочитайте [разбор статьи](docs/paper_notes.md): anchor, positive, negative,
   температура, знаменатель и усреднение loss.
2. Изучите [план реализации](docs/implementation_plan.md): формы тензоров,
   порядок views и решения, отличающиеся от источников.
3. Прочитайте [разбор архитектуры](docs/architecture.md), затем
   [data.py](supcon/data.py) и [models.py](supcon/models.py).
   Запустите `python -m scripts.demo_architecture` и проследите размерности.
4. Прочитайте [руководство по loss](docs/losses.md), затем
   [эталон с циклами](supcon/losses_reference.py) и
   [losses.py](supcon/losses.py). Запустите `python -m scripts.demo_losses`.
5. Прочитайте [руководство обучения](docs/training.md), затем
   [training.py](supcon/training.py), [evaluation.py](supcon/evaluation.py)
   и [experiment.py](supcon/experiment.py): проследите переход между стадиями.
6. Разберите [протокол экспериментов](docs/experiment_protocol.md), затем
   переходите к визуализации. План notebooks — [здесь](notebooks/README.md).

Loss, данные, модели, обучение и учебный notebook исполняются.
Научное сравнение и анализ обученных признаков на настоящем CIFAR остаются следующими этапами —
см. [ROADMAP](ROADMAP.md).

## Оригинальный метод и учебные решения

| Компонент | Что сохраняем | Учебный выбор |
| --- | --- | --- |
| Позитивы | Метки классов и исключение самой точки | Поддержаны V≥1; при V>2 SimCLR явно обобщён, произвольной маски нет |
| Loss | Усреднение логарифмов по позитивам, формула (2) | Среднее по anchors; явное описание масштаба loss |
| Архитектура | Encoder, отдельная projection head, L2-нормализация | ResNet-18 и MLP `512 → 512 → 128`; также ResNet-50 с D=2048 |
| Оценка | Замороженный encoder и обучаемый линейный classifier | Отдельные, последовательные этапы обучения |
| Данные | CIFAR-10 и CIFAR-100 входят в эксперименты источников | Начинаем с CIFAR-10 и изображений 32×32 |
| Вычисления | Контрастивные пары внутри текущего батча | Одно устройство, небольшой батч, без memory bank и DDP |
| Исследование | Сравнение методов и влияние гиперпараметров | CE, SupCon, затем SimCLR; короткие запуски только для отладки |

Подробности, включая нормализацию признаков энкодера и множитель температуры,
зафиксированы в [плане](docs/implementation_plan.md).
Малый батч и короткое обучение меняют условия эксперимента: это не точная
репликация опубликованных чисел, и превосходство SupCon заранее не гарантируется.

## Подготовка окружения

Окружение создаётся в корне репозитория на **Python 3.11**,
затем переходим в личную папку для запуска кода:

```bash
cd projectVK_NN
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
cd student_Aniwarrior007
```

Для Windows активация: `.venv\Scripts\Activate.ps1`.
Пара `torch==2.9.1` / `torchvision==0.24.1` выбрана по
[официальной таблице совместимости](https://github.com/pytorch/vision#installation)
и [инструкциям PyTorch](https://pytorch.org/get-started/previous-versions/).
Для CUDA или отдельной CPU-сборки установите **эту же пару версий** командой
для своей платформы с указанной страницы, затем остальные зависимости.
В requirements фиксируется пара PyTorch; остальные пакеты имеют диапазоны.
Это исходное окружение, а не полный lock-файл всех транзитивных зависимостей.

Jupyter после установки запускается командой `python -m notebook`.
Учебный notebook: `python -m notebook notebooks/supcon_from_scratch.ipynb`.
Тренировочный CLI доступен как `scripts.train`.

Математику можно проверить без CIFAR и torchvision:

```bash
python -m scripts.demo_losses
python -m pytest tests/test_losses.py -q
```

Для полной проверки, включая **реально скачанный** авторский loss:

```bash
python -m scripts.fetch_author_reference
python -m pytest -q --junitxml=outputs/tests/pytest.xml
```

Только команда загрузки требует сети и системного `curl`; pytest работает
офлайн. Если источник ещё не скачан, тесты с маркером `author` будут пропущены
с явным сообщением. Скачанный файл проверяется по SHA256.
В этой работе проверки выполнены на Python 3.11.18, PyTorch 2.9.1,
torchvision 0.24.1 и scikit-learn 1.9.1, CPU. Jupyter/Matplotlib также проверены
при выполнении [учебного notebook](docs/notebook_validation.md). Сведения о pipeline —
[в актуальном отчёте обучения](docs/training_test_results.md).

Один батч через все компоненты, без скачивания данных:

```bash
python -m scripts.demo_architecture
python -m scripts.demo_architecture --backbone resnet50 --dataset cifar100
```

По умолчанию используются искусственные изображения FakeData.
Демонстрация печатает формы и нормы, сохраняет пары views в outputs.
Для настоящего CIFAR явно передайте `--real-data`; первое скачивание
дополнительно требует `--download`. Подробности API загрузчиков и
заморозки — [в руководстве](docs/architecture.md).

Полный цикл четырёх методов, включая итоговую оценку, без скачивания CIFAR:

```bash
python -m scripts.train --mode smoke --method all --device cpu --output-dir outputs/smoke
```

Реальный быстрый эксперимент запускается через
`python -m scripts.train --config configs/quick.json --download`.
Полный — через `configs/full.json` или `--mode full` с собственными эпохами.
Возобновление: `python -m scripts.train --resume outputs/<run>/last.pt`.
Stage 1 accuracy не определена; CE/linear логируют loss и accuracy,
финальная оценка сохраняет accuracy, macro F1, confusion matrix и predictions.
Методология бюджета и границы проверки — [в руководстве](docs/training.md).

## Источники

- [Khosla et al., Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362),
  NeurIPS 2020; изучена PDF-версия arXiv **v5**, включая приложение.
- [HobbitLong/SupContrast](https://github.com/HobbitLong/SupContrast) — связанная
  со статьёй PyTorch-реализация; изучены `losses.py`, `networks/resnet_big.py`,
  `main_supcon.py`, `main_linear.py`, `util.py` и README.
  Для численной сверки `losses.py` зафиксирован
  [commit 66a8fe5](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/losses.py).
  Прочие ссылки первого этапа ведут на изменяемую ветку `master`.

Реализация построена самостоятельно из формул и проверена независимым
эталоном. Авторский файл загружается отдельно только для сверки, хранится
в игнорируемом `outputs/reference` и не используется нашим пакетом.
Числа из публикаций явно отделяются от наших экспериментов.
