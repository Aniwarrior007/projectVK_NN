# План самостоятельной реализации

Этот файл фиксирует решения проекта. Loss, данные, модели, циклы обучения,
checkpoint/resume и финальные метрики реализованы.
Актуальные интерфейсы — в руководствах [по loss](losses.md)
и [архитектуре](architecture.md), pipeline — [здесь](training.md).

## Обязанности компонентов

| Файл | Интерфейсы | Вход → выход |
| --- | --- | --- |
| `supcon/data.py` | `TwoViewTransform`, `build_transforms`, `build_loaders` | Изображения и метки → train/validation/test loaders |
| `supcon/models.py` | `Encoder`, `ProjectionHead`, `SupConModel`, `LinearClassifier` | Изображения → признаки / проекции / logits |
| `supcon/losses.py` | `SimCLRLoss`, `SupConLoss`, `SupConInLoss`, `CrossEntropyLoss` | Контрастивные `[B,V,D]` → loss; CE `[B,C]` → loss |
| `supcon/training.py` | `train_supcon_epoch`, `train_ce_epoch`, `train_linear_epoch` | Модели, loader, optimizer → метрики эпохи |
| `supcon/evaluation.py` | `evaluate_classifier` | Модель и loader → loss, accuracy, macro F1, confusion matrix |
| `supcon/visualization.py` | `plot_training_history`, `plot_confusion_matrix`, `plot_embeddings` | Реальные журналы / признаки → графики |

Точки запуска используют стандартный `argparse`. Общие утилиты выделяем
только при появлении реального повторения; отдельные фабрики, реестры,
абстрактные тренеры и YAML-конфигурации сейчас не нужны.

## Данные и формы тензоров

Основной набор — CIFAR-10. Выбор `dataset` в одном месте определяет класс
`torchvision.datasets`, число классов и статистики нормализации; для CIFAR-100
используем fine-labels. Остальные модули получают `num_classes` аргументом.

Реализованное контрастивное преобразование: `RandomResizedCrop(32, scale=(0.2, 1.0))`,
горизонтальное отражение, `ColorJitter` с вероятностью 0.8, перевод в оттенки
серого с вероятностью 0.2, `ToTensor`, нормализация.
Это ориентир из
[CIFAR-пайплайна автора](https://github.com/HobbitLong/SupContrast/blob/master/main_supcon.py),
а не полная политика ImageNet из статьи.
Статистики нормализации зафиксированы в модуле данных с указанием источника;
для test они не пересчитываются. Для классификации реализованы crop с padding
и отражение; для оценки — только перевод в тензор и нормализация.
Политику предстоит сохранять вместе с настройками тренировочного запуска.

Поток контрастивного батча:

```text
views                         [B, 2, 3, 32, 32]
reshape                       [2B, 3, 32, 32]
Encoder                       [2B, 512]       # ResNet-18
ProjectionHead                [2B, 128]       # нормированные проекции
reshape                       [B, 2, 128]
SupConLoss(features, labels)   scalar
```

Порядок — sample-major: `[image0_view0, image0_view1, image1_view0, ...]`.
Поэтому метки для матрицы пар расширяются `repeat_interleave(2)`.
В [авторском loss](https://github.com/HobbitLong/SupContrast/blob/master/losses.py)
используется view-major и повторение маски блоками. Оба порядка корректны,
если маска соответствует векторам; смешивание порядков даёт тихую ошибку.

## Модели и нормализация

Учебный выбор: `torchvision.models.resnet18(weights=None)`; заменить первый
слой на `Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)`,
`maxpool` и `fc` заменить на `Identity`. После pooling получаем 512 признаков.
Это адаптация к маленьким изображениям, а не ImageNet-архитектура экспериментов.
Голову строим как `Linear(512,512) → ReLU → Linear(512,128)` с L2 на выходе.

В §3.1 статьи нормируются и признаки encoder, и проекции.
В [SupConResNet.forward](https://github.com/HobbitLong/SupContrast/blob/master/networks/resnet_big.py)
L2 применяется после head; отдельной нормализации выхода encoder нет.
Проект выбирает **нормировать выход encoder**, следуя тексту статьи.
Этот же нормированный вектор подаётся в classifier, чтобы контракт признаков
оставался одинаковым. Это осознанное отличие от связанного PyTorch-кода;
его опубликованные результаты напрямую не обещаем воспроизвести.

`backbone='resnet50'` уже поддержан: размер признаков — 2048, размеры
head/classifier выводятся из `feature_dim`, без переписывания loss.

## Масштаб loss

| Соглашение | Выражение |
| --- | --- |
| Формула (2) статьи | Сумма `ell_i` по anchors |
| Замечание §4.5 статьи об обучении | Дополнительное масштабирование на `tau` |
| Связанный `losses.py` | Среднее по anchors, умноженное на `tau / base_temperature` |
| Реализованный `SupConLoss` | Только `mean(ell_i)`, без дополнительного множителя |

Последняя строка — явное учебное упрощение соглашения об оптимизации.
Значения loss и градиенты будут отличаться постоянным множителем от
авторского кода при несовпадающих соглашениях; learning rate нужно подбирать
для выбранной реализации. Температура внутри softmax сохраняется.
При анализе нескольких температур следует учитывать, что меняются и
распределение, и масштаб градиентов.

Не включаем `base_temperature`, `contrast_mode='one'` и произвольную маску.
Реализованный интерфейс использует все допустимые anchors и V>=1 views;
метки необязательны. Без меток маска строится по индексу изображения.
При V=2 это SimCLR из формулы (1), при V>2 — обобщение с несколькими позитивами.

## Проверки входа loss

Реализованы ошибки для неверной размерности, пустых осей, несовпадения
числа меток, неположительной или не finite температуры, NaN/Inf во входе.
Метки — одномерный целочисленный тензор. Маски создаём на `features.device`.
Отсутствие позитивов по умолчанию вызывает ошибку; явный `no_positive='skip'`
исключает такие anchors из среднего. Все пропущены — дифференцируемый ноль.
По умолчанию loss нормирует проекции; `normalize=False` оставляет этот
контракт модели. Полная семантика редукций описана [здесь](losses.md).

## Два этапа обучения и baseline

**SupCon:** `encoder.train()` и `head.train()`, optimizer получает их параметры.
Оба views участвуют в градиентах, дополнительные изображения из test не нужны.

**Линейная оценка:** encoder заморожен через `requires_grad_(False)` и
переведён в `eval()`. Признаки извлекаются под `no_grad()`, optimizer содержит
только classifier. Одного `no_grad()` недостаточно: в train-режиме BatchNorm
продолжил бы обновлять running statistics. Head не используется.

**CE baseline:** новый encoder той же архитектуры и линейный classifier
обучаются совместно с cross-entropy на тех же тренировочных индексах.
Это отдельный эксперимент, а не продолжение обучения SupCon.

Реализованы SGD с momentum, weight decay, warmup и cosine decay. Небольшой батч,
короткие отладочные запуски и одно устройство — учебные ограничения.
Memory bank, DDP, AMP, SyncBN и LARS не входят в начальный объём.
CPU используется для проверок; CUDA/MPS выбираются только при доступности,
без обещания одинаковой скорости или побитовой воспроизводимости.

## Что взято из авторского репозитория как ориентир

Изучены [README](https://github.com/HobbitLong/SupContrast),
[losses.py](https://github.com/HobbitLong/SupContrast/blob/master/losses.py),
[resnet_big.py](https://github.com/HobbitLong/SupContrast/blob/master/networks/resnet_big.py),
[main_supcon.py](https://github.com/HobbitLong/SupContrast/blob/master/main_supcon.py),
[main_linear.py](https://github.com/HobbitLong/SupContrast/blob/master/main_linear.py)
и [util.py](https://github.com/HobbitLong/SupContrast/blob/master/util.py).
Ориентиры: разделение этапов, интерфейс `[B, n_views, D]`, маски пар,
независимые аугментации, отключение градиентов encoder при линейной оценке.

Формулы самостоятельно реализованы через `logsumexp` и независимый эталон;
готовый loss не используется внутри нашей реализации. Кастомную ResNet
и инфраструктуру запуска источника не переносим.
Для численной сверки зафиксированы commit и SHA256 `losses.py`;
значения и градиенты сравнены после приведения масштаба.
Подробности — в [отчёте](test_results.md).
