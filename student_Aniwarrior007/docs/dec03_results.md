# Проверки и короткие эксперименты — 3 декабря 2026

Дополнения учебной части Кудряшова Германа: управление составом батча,
нормализацией encoder, расписанием температуры и оценка признаков через kNN.
Источники и границы заимствований — в [sources.md](sources.md).

## Что проверено

Python 3.11.18, PyTorch 2.9.1, torchvision 0.24.1, CPU. Совместимость 117
установленных пакетов проверена `uv pip check`. Python восстановлен в постоянной
локальной папке `.python/`; прежняя ссылка из `.venv` в `/tmp` была нерабочей.
Окружение и интерпретатор исключены из Git.

- Полный pytest: **298 passed**, без ошибок и пропусков, 19.92 s.
  После правки подписей графика повторно прошли 5 тестов его протокола.
- Проверены совместимость старых checkpoints, точный CPU resume, в том числе
  с balanced sampler, отключённой нормализацией и меняющейся температурой.
- Четыре метода прошли полный новый smoke-цикл на ResNet-18. Отдельно выполнен
  CE smoke с ненормированными признаками; это проверка опции, а не ablation качества.
- Notebook: 83 ячейки, все 26 кодовых выполнены, 0 ошибок, 14 PNG, 6.26 s.
  Изменены вступление, источники и поиск assets; сохранены идентификаторы ячеек.
  Удалён Python-генератор, дублировавший весь notebook: теперь материал
  редактируется в одном `.ipynb`, а отдельный validator проверяет исполнение.
  Графики просмотрены в PNG, HTML-preview сохранён в локальном outputs.
- kNN проверен на старом checkpoint и на новом запуске. Параметр k выбирается
  по validation; train-bank и validation не пересекаются.

Машинные сводки: [pytest](../results/dec03_cpu/pytest_summary.json),
[notebook](../results/dec03_cpu/notebook_execution.json).
CUDA/MPS на этом оборудовании недоступны.

## Состав батча на оригинальном CIFAR-10

Официальный Python-архив проверен по MD5 torchvision; URL и SHA256 сохранены
в [манифесте данных](../results/dec03_cpu/cifar10_source.json). JPEG-превью из
ноутбука в этом обучении не использовались.

Условия заданы до оценки: ResNet-18, SupCon outside log, τ=0.1, batch size 100,
1 000 train / 200 validation / 200 test, 2 pretrain-эпохи и 1 linear-эпоха.
Split seed 42 фиксирован; training seeds 42 и 43. SGD и warmup/cosine одинаковы.
Balanced-батч содержит 5 классов по 20 изображений: для каждого anchor это
39 позитивов при двух views. Индексы внутри эпохи не повторяются.

```bash
python -m experiments.batch_composition --mode quick --seeds 42 43 \
  --batch-size 100 --samples-per-class 20 --pretrain-epochs 2 --linear-epochs 1 \
  --train-samples 1000 --validation-samples 200 --test-samples 200 \
  --num-threads 2 --device cpu --output-dir outputs/dec03_batches_cifar
```

| Seed | Батч | Среднее число позитивов за pretrain | Validation accuracy | Итоговая test accuracy |
| --- | --- | --- | --- | --- |
| 42 | random | 20.480 | 12.5% | 10.5% |
| 42 | balanced | 39.000 | 13.0% | 11.0% |
| 43 | random | 20.518 | 11.0% | 12.0% |
| 43 | balanced | 39.000 | 10.5% | 11.0% |

В каждой паре совпали split и начальные веса encoder. В этом наборе sampler
использовал все 1 000 train-изображений: оба режима получили 30 optimizer steps,
5 000 тренировочных views через encoder, из них 4 000 с обучаемым encoder.
Тренировочные циклы заняли 81–89 s на запуск; это не полное время задания.

Средняя validation accuracy равна **11.75% у обоих режимов**. Для seed 42
balanced дал на один верный ответ больше, для seed 43 — на один меньше.
Увеличение числа позитивов в этом коротком запуске не дало устойчивого улучшения.
Двух эпох и двух seed недостаточно для общего вывода о sampler. Меняются
одновременно число позитивов и разнообразие классов внутри батча.

[Все конфигурации, индексы, журналы и метрики](../results/dec03_cpu/batches_cifar/comparison.json),
[CSV](../results/dec03_cpu/batches_cifar/comparison.csv),
[график validation и времени](../results/dec03_cpu/batches_cifar/comparison.png).
Условия не выбирались по test; следующий подбор нужно проводить по validation.

## kNN и примеры ошибок

Для заранее выбранного первого запуска `seed_42/random` использован тот же
encoder и те же split. Train-bank содержит 1 000 изображений с eval-преобразованиями.
На 200 validation-изображениях accuracy составила 24% / 19% / 21% для k=1/3/5.
Выбран k=1. После этого один итоговый test-проход на 200 изображениях дал
**accuracy 23.5%, macro F1 0.22195**.

```bash
python -m scripts.evaluate_neighbors \
  --run-dir outputs/dec03_batches_cifar/seed_42/random --k 1 3 5 \
  --compare-initial --device cpu --output-dir outputs/dec03_neighbors_cifar
```

У linear classifier этого запуска test accuracy 10.5%, но он обучался только
одну эпоху. Это не сравнение оптимально обученных классификаторов и не доказательство
общего преимущества kNN. Initial encoder показан только на картинках, без
дополнительной test-метрики.

В примерах соседей классы ещё смешиваются: у test-запроса automobile ближайший
train-сосед после обучения — cat. По трём картинкам нельзя установить улучшение
геометрии. [До обучения](../results/dec03_cpu/neighbors_cifar/neighbors_initial.png),
[после](../results/dec03_cpu/neighbors_cifar/neighbors.png),
[численные результаты](../results/dec03_cpu/neighbors_cifar/metrics.json).

## Temperature и технические smoke-проверки

Fixed τ=0.1 и cosine τ=0.5→0.07 прошли одинаковый двухэтапный pipeline на
synthetic noise, seeds 42/43, 3 pretrain + 1 linear-эпоха. В парах совпали
split, инициализация, эпохи и views; средняя validation accuracy у обоих 10%.
Это проверка исполнения и сохранения журналов. Значения тренировочного loss
при разных τ не определяют качество признаков.

```bash
python -m experiments.temperature_schedule --mode smoke --seeds 42 43 \
  --pretrain-epochs 3 --linear-epochs 1 --device cpu --output-dir outputs/dec03_temperature
```

[Журналы temperature](../results/dec03_cpu/temperature_smoke/comparison.json),
[состав батча на шуме](../results/dec03_cpu/batches_smoke/comparison.json),
[четыре базовых метода](../results/dec03_cpu/methods_smoke/comparison.json).
Первоначальная идея Dynamic Temperature находится в части Евгения; здесь
добавлена контролируемая оценка, его файлы не изменены.

Полноценное сравнение четырёх методов на CIFAR, эксперимент качества с
нормализацией, несколько бюджетов и минимум три seed остаются следующими задачами.
