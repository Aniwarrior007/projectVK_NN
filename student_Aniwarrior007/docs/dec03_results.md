# Эксперименты и результаты

Кудряшов Герман. Запуски выполнены 3 декабря 2026 года на CPU,
Python 3.11.18, PyTorch 2.9.1 и torchvision 0.24.1.

## Цель и условия

Проверялось влияние состава батча на представления SupCon при одинаковом
размере батча. Использован оригинальный CIFAR-10: официальный архив проверен
по MD5, URL и SHA256 сохранены в [манифесте данных](../results/dec03_cpu/cifar10_source.json).

Условия: ResNet-18, SupCon outside log, τ=0.1, batch size 100,
1 000 train / 200 validation / 200 test, 2 pretrain-эпохи и 1 linear-эпоха.
Split seed 42 фиксирован; training seeds 42 и 43. Оптимизатор и scheduler одинаковы.
Balanced-батч содержит 5 классов по 20 изображений: при двух views каждый
anchor имеет 39 позитивов. Повторов индексов внутри эпохи нет.

Команда из `student_Aniwarrior007/` после скачивания CIFAR-10:

```bash
python -m experiments.batch_composition --mode quick --seeds 42 43 \
  --batch-size 100 --samples-per-class 20 --pretrain-epochs 2 --linear-epochs 1 \
  --train-samples 1000 --validation-samples 200 --test-samples 200 \
  --num-threads 2 --device cpu --output-dir outputs/dec03_batches_cifar
```

## Состав батча

| Seed | Батч | Среднее число позитивов | Validation accuracy | Test accuracy |
| --- | --- | --- | --- | --- |
| 42 | random | 20.480 | 12.5% | 10.5% |
| 42 | balanced | 39.000 | 13.0% | 11.0% |
| 43 | random | 20.518 | 11.0% | 12.0% |
| 43 | balanced | 39.000 | 10.5% | 11.0% |

В каждой паре совпали split и начальные веса encoder. Оба режима использовали
все 1 000 train-изображений и получили по 30 optimizer steps и 5 000 тренировочных
views через encoder, из них 4 000 с обучаемым encoder. Тренировочные циклы заняли
81–89 секунд на запуск.

Средняя validation accuracy — **11.75% у обоих режимов**. Для seed 42 balanced
дал на один правильный ответ больше, для seed 43 — на один меньше. При этом
бюджете увеличение числа позитивов не дало устойчивого улучшения. Меняются
также количество представленных классов и негативов; для более широкого вывода
нужны длительное обучение и дополнительные seed. Условия не выбирались по test.

[Конфигурации и метрики](../results/dec03_cpu/batches_cifar/comparison.json),
[CSV](../results/dec03_cpu/batches_cifar/comparison.csv),
[график](../results/dec03_cpu/batches_cifar/comparison.png).

## Оценка признаков через kNN

Для первого запуска `seed_42/random` построен банк из 1 000 train-изображений
с eval-преобразованиями. На 200 validation-изображениях accuracy составила
24% / 19% / 21% для k=1/3/5. Выбран k=1. Итоговый проход по 200 test-изображениям
дал **accuracy 23.5%, macro F1 0.22195**.

```bash
python -m scripts.evaluate_neighbors \
  --run-dir outputs/dec03_batches_cifar/seed_42/random --k 1 3 5 \
  --compare-initial --device cpu --output-dir outputs/dec03_neighbors_cifar
```

У линейного classifier этого запуска test accuracy 10.5%, но он обучался
только одну эпоху. По этим числам нельзя заключить, что kNN в целом лучше.
На примерах соседей классы ещё смешиваются. Картинки случайного encoder
добавлены для иллюстрации; отдельные test-метрики для него не вычислялись.

[До обучения](../results/dec03_cpu/neighbors_cifar/neighbors_initial.png),
[после](../results/dec03_cpu/neighbors_cifar/neighbors.png),
[результаты kNN](../results/dec03_cpu/neighbors_cifar/metrics.json).

## Проверки и ограничения

Полный набор из **298 тестов** прошёл без ошибок и пропусков. Проверяются
значения и градиенты loss, маски, формы тензоров, заморозка BatchNorm, разбиения,
kNN и восстановление обучения. Авторский loss используется для численной сверки.
Notebook выполняется сверху вниз с выключенным длительным обучением.
[Сводка pytest](../results/dec03_cpu/pytest_summary.json),
[исполнение notebook](../results/dec03_cpu/notebook_execution.json).

Результаты характеризуют короткое обучение на подвыборке. Полноценное сравнение
CE, SimCLR и обеих форм SupCon на CIFAR ещё не проведено. CUDA/MPS и полное
обучение на CIFAR-100 требуют отдельной проверки. Источники описаны
в [sources.md](sources.md), следующие задачи — в [ROADMAP](../ROADMAP.md).
