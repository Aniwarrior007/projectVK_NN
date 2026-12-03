# Обучение четырёх методов

Реализованы [циклы эпох](../supcon/training.py), [метрики](../supcon/evaluation.py),
[checkpoint/RNG](../supcon/checkpoint.py), [сборка эксперимента](../supcon/experiment.py)
и единый [CLI](../scripts/train.py). Дополнительных тренировочных фреймворков нет.
Обучение проверено полным smoke-циклом каждого метода на настоящем ResNet-18.

## Методы и стадии

| `--method` | Стадия представлений | Стадия классификации |
| --- | --- | --- |
| `ce` | Нет отдельной стадии | Encoder и LinearClassifier обучаются совместно с CE |
| `simclr` | Encoder + head, формула (1), позитивы по идентичности изображения | Frozen encoder + новый LinearClassifier, CE |
| `supcon_out` | Encoder + head, формула (2), среднее вне log | Frozen encoder + новый LinearClassifier, CE |
| `supcon_in` | Encoder + head, формула (3), среднее внутри log | Frozen encoder + новый LinearClassifier, CE |

В pretrain батч `[B,2,3,32,32]` разворачивается в `[2B,3,32,32]`,
нормированные проекции возвращаются к `[B,2,128]` и передаются в loss.
Контрастивный loss используется без дополнительного `temperature/base_temperature`.
На этой стадии классификационная accuracy не определена: в журнале стоит
`null`/пустое поле и в консоли `n/a`, а не вымышленная метрика.
Encoder после заранее заданного числа эпох сохраняется в `pretrain.pt`.
Val/test для выбора контрастивной эпохи не используются.

Для linear создаётся новая композиция `encoder + classifier`:
**projection head в ней отсутствует**. `encoder.freeze()` отключает градиенты,
очищает старые gradients и фиксирует BatchNorm в eval. Даже вызов `model.train()`
не обновляет статистики замороженного encoder. SGD получает только classifier.
Для CE baseline SGD получает параметры обоих компонентов.

## Три режима

| Режим | Данные по умолчанию | Pretrain / linear | CE при `ce_epochs=null` |
| --- | --- | --- | --- |
| `smoke` | Синтетический RGB-шум, 2C train / C val / C test, C классов | 1 / 1 | 3 |
| `quick` | CIFAR-10: стратифицированные 5 000 train, 1 000 val, полный test | 2 / 1 | 5 |
| `full` | CIFAR-10/100: 90% исходного train для обучения, 10% для val, полный test | 200 / 100 | 500 |

Это стартовые настройки, не подобранный рецепт воспроизведения статьи.
Во всех режимах можно задать эпохи, размеры подвыборок, batch size и LR.
В `quick` разрешён только CIFAR-10; для CIFAR-100 используется `full` или smoke.
Синтетические картинки имеют фиксированные, не связанные с содержимым метки.
Они проверяют исполнение pipeline, а не способность метода учить полезные признаки.

Команды выполняются из корня проекта с активным Python 3.11 окружением.

```bash
# Все четыре метода, без сети и CIFAR; полноценные стадии на малых данных.
python -m scripts.train --mode smoke --method all --device cpu --output-dir outputs/smoke

# Быстрый реальный эксперимент. --download явно разрешает первое скачивание.
python -m scripts.train --mode quick --method all --download --output-dir outputs/quick

# Полноразмерные данные, собственный горизонт обучения.
python -m scripts.train --mode full --method all --backbone resnet18 \
  --pretrain-epochs 100 --linear-epochs 30 --batch-size 128 \
  --device auto --download --output-dir outputs/full_100_30

# Один метод, более глубокий encoder и иной датасет.
python -m scripts.train --mode full --method supcon_out --dataset cifar100 \
  --backbone resnet50 --pretrain-epochs 200 --linear-epochs 100 \
  --download --output-dir outputs/cifar100_r50
```

`--device auto` выбирает CUDA, затем Apple MPS, затем CPU.
Явный недоступный backend вызывает ошибку, а не скрытую смену устройства.
Во всех ветках используется float32, без AMP; метрики sklearn вычисляются на CPU.
В текущей проверке CUDA/MPS недоступны: фактические optimizer steps выполнены
только на CPU. Наличие веток GPU не означает, что они проверены на оборудовании.

`--config configs/quick.json` читает простой JSON. Явные CLI-флаги переопределяют
JSON; без JSON используются presets. Полный список: `python -m scripts.train --help`.
При `--method all` каждый метод получает отдельный подкаталог.
Существующий запуск не перезаписывается: нужен новый output-dir или `--resume`.

## SGD, warmup и cosine

По умолчанию: LR 0.05, linear LR 0.1, momentum 0.9, weight decay 1e-4,
temperature 0.1, конечный LR равен 0.01 начального.
Все значения доступны через CLI и сохраняются в `config.json`.

В начале каждой стадии создаются собственные SGD и LambdaLR:

1. Warmup за `ceil(warmup_epochs * steps_per_epoch)` шагов увеличивает LR
   от `base_lr/warmup_steps` до `base_lr`.
2. Cosine уменьшает LR до `base_lr * min_lr_ratio` к последнему шагу стадии.
3. Вызывается `optimizer.step()`, затем `scheduler.step()` после каждого батча.

Warmup ограничен `total_steps-1`, чтобы короткая стадия не состояла только из него.
При единственном шаге используется начальный LR. Точные первые/последние
использованные LR каждой эпохи записываются как `lr_first` и `lr_last`.
Оптимизатор и scheduler новой линейной стадии не продолжают состояния pretrain.

## Сравнение бюджета

По умолчанию CE получает `2 * pretrain_epochs + linear_epochs` эпох.
Так при одинаковом train и без отбрасывания хвоста совпадает количество
**тренировочных изображений/views, прошедших через encoder**:

```text
CE:          N * (2P + L)
Contrastive: N * 2P + N * L
```

Это прозрачный proxy бюджета, **не равенство FLOPs или времени**.
У CE encoder обучаем на всех эпохах; у contrastive на linear-стадии он frozen,
а pretrain добавляет MLP и матрицу сходств. Число optimizer steps также различно.
У CE больше validation-проходов, поскольку validation выполняется после каждой
классификационной эпохи; их время учитывается отдельно.

В `metrics.json` сохраняются `epochs_by_stage`, `optimizer_steps`,
`encoder_train_views`, `trainable_encoder_views`, время обучения `seconds`
и `validation_seconds`. Test имеет своё время. Это время циклов с подготовкой батчей,
без сериализации весов и загрузки данных из сети; не полное wall-clock время job.
CUDA/MPS синхронизируются на границах измерения.

`--ce-epochs` разрешает иной бюджет. Сводка `comparison.json` явно показывает,
совпали ли `matched_encoder_forward_views`, split и начальные веса encoder.
Не следует называть такой запуск сравнимым по бюджету, если флаг False.
Архитектура, train/validation/test индексы и seed у `--method all` одинаковы.

CE использует обычные classification-аугментации; contrastive — сильные два views.
Поэтому даже при совпадении proxy различие качества нельзя приписать только loss.
Для полноценного исследования нужны дополнительные контролируемые сравнения,
подбор по validation и несколько training seeds при фиксированном split_seed.

## Validation, test и метрики

Split выполняется по исходным train-изображениям до аугментаций.
Quick-подвыборки стратифицируются внутри исходных train/validation частей,
не перемешивая их. Индексы записываются в `split.json` и checkpoint.
Test никогда не участвует в градиентах, BatchNorm updates, scheduler или
выборе checkpoint. Опциональный `--test-samples` заранее фиксирует его
стратифицированную подвыборку; результат всегда содержит фактическое число примеров.

После каждой CE/linear-эпохи считаются validation CE, accuracy и macro F1.
Лучшие веса выбираются **только по validation accuracy**; при равенстве
остаётся самый ранний checkpoint. После завершения всех стадий эти веса
загружаются для одной финальной test-оценки.
Повторный resume завершённого запуска возвращает сохранённый результат без test-прохода.

Accuracy — доля правильных предсказаний, значения от 0 до 1.
Macro F1 — невзвешенное среднее F1 по всем 10/100 классам, `zero_division=0`.
Confusion matrix имеет форму `[C,C]`: строки — истинные, столбцы — предсказанные
классы в порядке 0..C-1. CE усредняется по примерам, включая последний неполный батч.
Истинные классы и предсказания финальной оценки сохраняются отдельно.
Test-числа нельзя использовать для следующего подбора гиперпараметров.

## Checkpoint и resume

Каждая завершённая эпоха атомарно сохраняет `last.pt`. Он содержит:

- конфигурацию, стадию и число завершённых эпох этой стадии;
- веса model, SGD momentum state и scheduler state;
- лучшие validation-веса и их accuracy для классификационной стадии;
- Python, NumPy, PyTorch CPU, доступный используемый CUDA/MPS RNG;
- состояния отдельных генераторов DataLoader, split и историю метрик.

В `pretrain.pt` сохраняется полный checkpoint конца первой стадии.
`best.pt` содержит выбранные веса **без head** и настройки; это артефакт
для классификации, а не для возобновления optimizer/scheduler.
Используется загрузка собственных checkpoint с `weights_only=True`.

```bash
# Горизонт задаётся заранее; выполнение остановится после одной эпохи вызова.
python -m scripts.train --mode smoke --method supcon_out --device cpu \
  --pretrain-epochs 2 --linear-epochs 2 --stop-after-epochs 1 \
  --output-dir outputs/resumable

# Восстанавливаются настройки сохранённого запуска; число эпох менять не нужно.
python -m scripts.train --resume outputs/resumable/last.pt

# Можно продолжить в другой каталог.
python -m scripts.train --resume outputs/resumable/last.pt --output-dir outputs/continued
```

Resume поддерживается **с границы эпохи**, не с произвольного батча.
При аварии посередине эпохи повторяется работа после предыдущего `last.pt`.
Нельзя менять эпохи, batch size, seed, данные или workers: иначе изменились бы
горизонт scheduler и воспроизводимая последовательность обучения.
Разрешены новый output-dir и device. При смене backend, версий библиотек или
исходных файлов данных побитовое равенство не обещается.
Workers не persistent: на новой эпохе их RNG заново выводятся из сохранённого
генератора. Точное равенство непрерывному запуску проверено на CPU, workers=0.
Не включаем глобальные deterministic algorithms, совместимость всех kernels не заявляется.

## Артефакты

```text
outputs/<run>/
  config.json, split.json, environment.json
  history.csv, history.json       # loss, accuracy, val metrics, LR, шаги и время
  last.pt                        # полное состояние для resume
  pretrain.pt                    # только у contrastive, конец стадии 1
  best.pt                        # encoder + classifier без head
  metrics.json                   # итоговая test-оценка и фактический бюджет
  predictions.csv                # target, prediction
```

Для `--method all` добавляются `comparison.json` и `comparison.csv`.
Тяжёлые outputs исключены из Git. Smoke служит технической проверкой.
Измерения на оригинальном CIFAR-10
сохранены в [results/dec03_cpu](../results/dec03_cpu/README.md).
Итог проверок и ограничения реальных экспериментов —
в [отчёте обучения](training_test_results.md).
