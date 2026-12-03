# Устройство реализации

Основные решения по данным, моделям и функциям потерь. Подробные интерфейсы
описаны в [losses.md](losses.md), [architecture.md](architecture.md)
и [training.md](training.md).

## Компоненты

| Модуль | Назначение |
| --- | --- |
| `supcon/data.py` | Преобразования, split и загрузчики CIFAR-10/100 |
| `supcon/models.py` | Encoder, projection head и linear classifier |
| `supcon/losses.py` | SimCLR, SupCon outside/inside log и Cross-Entropy |
| `supcon/losses_reference.py` | Расчёт контрастивных функций через циклы |
| `supcon/training.py`, `supcon/experiment.py` | Эпохи, стадии и конфигурация обучения |
| `supcon/checkpoint.py`, `supcon/evaluation.py` | Состояние обучения и метрики |
| `supcon/neighbors.py`, `supcon/samplers.py` | kNN и состав батча |
| `supcon/visualization.py` | График сравнения измеренных условий |

Точки запуска используют `argparse`, конфигурации — JSON.

## Данные и порядок views

Контрастивное обучение получает два независимых преобразования изображения:
`RandomResizedCrop`, отражение, `ColorJitter`, `RandomGrayscale`, `ToTensor`
и нормализацию каналов. Для классификации используются crop с padding и
отражение; для оценки — только `ToTensor` и нормализация. Параметры взяты из
[CIFAR-пайплайна SupContrast](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_supcon.py).

```text
views                         [B, 2, 3, 32, 32]
reshape                       [2B, 3, 32, 32]
Encoder                       [2B, 512]       # ResNet-18
ProjectionHead                [2B, 128]
reshape                       [B, 2, 128]
SupConLoss(features, labels)   scalar
```

Порядок sample-major: `[image0_view0, image0_view1, image1_view0, ...]`.
Метки расширяются через `repeat_interleave(2)`. В авторском loss используется
другой порядок views; тест сравнения согласует порядок и масштаб.

## Модели и нормализация

Encoder создаётся через `torchvision.models.resnet18(weights=None)` или
`resnet50`. Первая свёртка заменена на 3×3/stride=1, `maxpool` и `fc` — на
`Identity`. Размер признаков — 512 или 2048. Head имеет вид
`Linear(D,D) → ReLU → Linear(D,128) → L2`.

По умолчанию признаки encoder также L2-нормированы. В связанном авторском
PyTorch-коде нормализация применяется после head. Флаг `--no-normalize-encoder`
позволяет отдельно проверить этот выбор; нормализация head сохраняется.
Один контракт признаков используется в contrastive и CE-ветках.

При линейной оценке encoder заморожен, включая BatchNorm, а classifier
получает его признаки до projection head. В CE baseline encoder и classifier
обучаются совместно на тех же тренировочных индексах.

## Соглашения loss

По умолчанию возвращается среднее по допустимым anchors. Для сверки с
авторским кодом учитывается множитель `temperature/base_temperature`.
Температура внутри softmax сохраняется. Формулы out и in вычисляются через
`logsumexp`; диагональ исключена из масок и знаменателя.

Для anchor без позитивов доступны `error` и `skip`. При `skip` такие строки
исключаются из среднего; если допустимых строк нет, возвращается ноль,
сохраняющий связь с autograd. Без меток позитивы определяются по исходному
изображению: при двух views получается SimCLR.

Используются SGD с momentum, weight decay, warmup и cosine decay. Resume
поддерживается с границы эпохи с восстановлением optimizer, scheduler и RNG.
Источники компонентов — в [sources.md](sources.md), протокол дополнительных
экспериментов — в [extensions.md](extensions.md).
