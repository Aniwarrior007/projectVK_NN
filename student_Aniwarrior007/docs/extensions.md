# Дополнительные эксперименты

Команды выполняются из `student_Aniwarrior007/` с активным окружением.
Условия выполненного CIFAR-эксперимента и измерения — в [отчёте](dec03_results.md).

## Состав батча

Sampler задаёт P различных классов по K изображений в батче. Для двух views
каждый anchor имеет `2K−1` позитивов. Размер батча должен быть кратен K,
а P — не меньше двух. Такой режим использует метки и доступен для SupCon.

```bash
python -m scripts.train --mode quick --method supcon_out --batch-size 100 \
  --batch-sampling balanced --samples-per-class 20 --download \
  --output-dir outputs/balanced
```

Индексы не повторяются внутри эпохи. Неполные группы отбрасываются; при
дисбалансе могут остаться и полные группы доминирующего класса. `len(sampler)`
даёт фактическое число батчей, `dropped_samples` — число неиспользованных примеров.
В журнале сохраняются среднее, минимум и максимум числа позитивов.

`experiments.batch_composition` сравнивает random/balanced при одинаковых
seed, split и размере батча. Сравнивать следует фактические views, шаги,
время и validation accuracy. Равное число views не означает равные FLOPs.

## kNN и ближайшие изображения

После обучения:

```bash
python -m scripts.evaluate_neighbors \
  --run-dir outputs/balanced --k 1 3 5 --device cpu \
  --compare-initial --output-dir outputs/balanced/neighbors
```

Банк строится только по train с eval-преобразованиями. Значение k выбирается
по validation accuracy; при равенстве — меньшее k. Затем выполняется итоговая
test-оценка. `--compare-initial` сохраняет одинаковые запросы и train-bank
для случайного encoder и encoder после обучения. Отдельная test-метрика
для случайного encoder при этом не вычисляется.

## Нормализация encoder

По умолчанию признаки encoder L2-нормированы. Для отдельного условия добавьте
`--no-normalize-encoder`. Head сохраняет нормализацию своих проекций. При
сравнении необходимо фиксировать split, бюджет и остальные настройки.
Изменять флаг внутри resume нельзя.

## Расписание temperature

Необязательный сценарий для дальнейшего исследования:

```bash
python -m experiments.temperature_schedule --mode quick --download \
  --seeds 42 43 --pretrain-epochs 20 --linear-epochs 10 \
  --output-dir outputs/temperature
```

Сравниваются fixed τ=0.1 и cosine τ=0.5→0.07 через один двухэтапный pipeline.
При одной pretrain-эпохе используется только начальная τ. На linear-стадии
контрастивная temperature не применяется. Идея этого эксперимента указана
в [sources.md](sources.md).

Кривые loss при разных τ относятся к разным функциям. Вывод о качестве
представлений требует одинаковой линейной оценки по validation; test не
используется для выбора условия. В текущую подборку результатов включены
измерения состава батча и kNN на CIFAR-10.
