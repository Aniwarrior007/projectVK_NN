# Дополнительные проверки представлений

Все команды выполняются из `student_Aniwarrior007/` с активным окружением.
Это исследования учебной реализации, а не новые алгоритмы SupCon.
Ответственный — Кудряшов Герман. Происхождение идей указано в [sources.md](sources.md).

## Нормализация encoder

По умолчанию `normalize_encoder=true`: выход encoder нормируется до head
и classifier. Для отдельного условия используйте `--no-normalize-encoder`:

```bash
python -m scripts.train --mode smoke --method ce --no-normalize-encoder --output-dir outputs/ce_raw
```

Head всегда нормирует свои проекции. Сравнение encoder с нормализацией и без
необходимо проводить на одном split и при одинаковом бюджете; изменение
этого флага внутри resume запрещено. Прежние конфигурации без нового поля
сохраняют старое поведение с нормализацией.

## Состав батча

Вопрос: как количество изображений одного класса в батче влияет на признаки?
Случайный sampler сравнивается с `P×K`: P различных классов по K изображений.
Размер батча B=P×K остаётся фиксированным; при двух views каждый anchor имеет
2K−1 позитивов. Sampler использует метки, поэтому предназначен для SupCon.

```bash
python -m scripts.train --mode smoke --method supcon_out --batch-size 10 --batch-sampling balanced --samples-per-class 2 --output-dir outputs/balanced
python -m experiments.batch_composition --mode smoke --seeds 42 43 --output-dir outputs/batch_composition
```

Для `quick/full` runner по умолчанию использует B=100, K=10; их можно изменить
флагами `--batch-size` и `--samples-per-class`. Нужны минимум два класса
в батче и достаточно изображений каждого выбранного класса.

Индексы не повторяются внутри эпохи. Неполные группы отбрасываются;
при дисбалансе могут остаться и полные группы класса, которому не хватило
партнёров. Число отброшенных объектов доступно как `sampler.dropped_samples`.
В `history.csv/json` записываются `train_examples`, `positive_count_mean/min/max`,
`optimizer_steps`, `encoder_train_views` и время. В итоговом бюджете отдельно
учтены `trainable_encoder_views`.

Смотрите `comparison.json/csv` и PNG вместе с парными проверками split,
инициализации и количества views. Если объёмы различаются, изменение accuracy
нельзя приписывать только составу батча. Одинаковое число views также не означает
одинаковые FLOPs или время. Smoke на шуме проверяет исполнение; для вывода
о качестве нужны CIFAR и повторения с несколькими seed.

## Динамическая temperature

В общем pipeline `--temperature-end` включает cosine-переход от `--temperature`
до конечного значения перед pretrain-эпохами. При одной эпохе используется
только начальное значение; на linear-стадии temperature не применяется.

```bash
python -m experiments.temperature_schedule --mode smoke --seeds 42 --pretrain-epochs 3 --linear-epochs 1 --device cpu --output-dir outputs/temperature_schedule
```

Runner сравнивает fixed τ=0.1 и dynamic τ=0.5→0.07 через один двухэтапный pipeline.
Идею Dynamic Temperature ранее исследовал Евгений; здесь добавлена парная
оценка с linear classifier, одинаковыми seed/split и журналами каждого запуска.
Основная метрика — validation accuracy. Кривые loss при разных τ измеряют
разные функции и сами по себе не доказывают улучшение представлений.
Финальный test описывает заранее заданные условия, а не выбирает победителя.

## kNN и ближайшие изображения

```bash
python -m scripts.evaluate_neighbors --run-dir outputs/balanced --k 1 3 5 --device cpu --compare-initial --output-dir outputs/balanced/neighbors
```

Банк соседей строится только по train с eval-преобразованиями. Значение k
выбирается по validation accuracy; при равенстве берётся меньшее k. После
выбора выполняется test-оценка. В `metrics.json` и PNG сохраняются численные
результаты и примеры соседей. Самопоиск при совпадающем наборе запросов и банка
требует явного исключения собственной точки.

`--compare-initial` добавляет `neighbors_initial.png`: те же три запроса и
тот же train-bank для случайного encoder с исходным seed. Это иллюстрация,
без дополнительной test-метрики для initial encoder. Численные метрики в JSON
относятся к обученному encoder. Для smoke соседство на шуме не имеет предметного смысла.

## Статус результатов

237 успешных тестов в старых отчётах относятся к прогону 29 ноября.
Проверки дополнений и фактические команды текущего этапа записываются отдельно
в `docs/dec03_results.md`; старые smoke-метрики не подменяются новыми.
Полноценное сравнение на CIFAR требует собственного вычислительного бюджета.
