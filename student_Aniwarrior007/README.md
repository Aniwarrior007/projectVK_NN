# Supervised Contrastive Learning

Учебный проект Кудряшова Германа: классификация изображений CIFAR-10/100
и сравнение способов обучения признаков по статье Khosla et al.
Используются Python 3.11, PyTorch и torchvision.

Реализованы четыре метода: Cross-Entropy, SimCLR, SupCon с усреднением вне
логарифма и SupCon с усреднением внутри логарифма. Для контрастивных методов
сначала обучаются encoder и projection head, затем — линейный classifier
на замороженных признаках. CE обучает encoder и classifier совместно.

```text
Изображение → два случайных views → ResNet → MLP → contrastive loss
Изображение → замороженный ResNet → Linear → cross-entropy
```

Основная архитектура — ResNet-18 со входным блоком для изображений 32×32;
также поддержан ResNet-50. Код использует обычные функции и `torch.nn.Module`.

## Материалы для изучения

- [Учебный notebook](notebooks/supcon_from_scratch.ipynb): формулы, небольшие
  примеры, маски пар, градиенты, архитектура и визуализации.
- [Математика loss](docs/losses.md) и [архитектура](docs/architecture.md).
- [Обучение и checkpoints](docs/training.md), [дополнительные эксперименты](docs/extensions.md).
- [Отчёт экспериментов](docs/dec03_results.md) и [сохранённые измерения](results/dec03_cpu/README.md).

## Запуск

Начните из корня репозитория:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd student_Aniwarrior007
python -m scripts.demo_losses
python -m notebook notebooks/supcon_from_scratch.ipynb
```

В Windows активация окружения: `.venv\Scripts\Activate.ps1`.
Все следующие команды выполняются из `student_Aniwarrior007/`.
Для короткого обучения на CIFAR-10:

```bash
python -m scripts.train --config configs/quick.json --download
python -m scripts.train --help
```

`--download` разрешает первое скачивание. Настройки задаются через JSON или CLI;
результаты сохраняются в `outputs/`. Режим `smoke` проверяет исполнение на
синтетических данных без скачивания. Полноразмерное обучение доступно в `full`.

## Структура кода

| Папка | Содержание |
| --- | --- |
| `supcon/` | Loss, данные, модели, обучение, checkpoints, метрики, kNN и sampler |
| `scripts/` | Команды запуска, демонстрации и проверка notebook |
| `experiments/` | Сравнение состава батча и расписаний temperature |
| `tests/` | Математика, градиенты, модели, split, resume и протоколы оценки |
| `notebooks/` | Учебный материал и небольшие данные для иллюстраций |
| `results/dec03_cpu/` | Измерения на оригинальном CIFAR-10 и сводки проверок |

## Результаты

В коротком эксперименте на CIFAR-10 сравнивались случайные и сбалансированные
батчи: 1 000 train, 200 validation, 200 test, два seed, 2 эпохи предобучения
и 1 эпоха линейной оценки. Средняя validation accuracy составила **11.75%**
в обоих режимах. Увеличение числа позитивов в этих условиях не дало устойчивого улучшения.

Для encoder первого запуска kNN выбрал k=1 по validation и получил test accuracy
**23.5%**. Линейный classifier обучался одну эпоху, поэтому результат не определяет
общий рейтинг классификаторов. Полноценное сравнение четырёх методов требует
большего бюджета. Условия, команды и все измерения приведены в [отчёте](docs/dec03_results.md).

## Проверки и источники

```bash
python -m scripts.fetch_author_reference
python -m pytest -q
python -m scripts.validate_tutorial_notebook
```

Для загрузки авторского эталона нужны сеть и `curl`; без него тесты с маркером
`author` пропускаются. Остальные проверки работают офлайн. Последний полный
набор — **298 успешных тестов**; сводки сохранены вместе с результатами.

Основа проекта — [статья](https://arxiv.org/pdf/2004.11362v5),
[SupContrast](https://github.com/HobbitLong/SupContrast) и torchvision ResNet.
[Источники компонентов](docs/sources.md) описывают используемые файлы и отличия
интерфейсов. Дальнейшие задачи перечислены в [ROADMAP](ROADMAP.md).
