# Архитектура и данные: от изображения до loss и классификатора

Реализованы [модели](../supcon/models.py) и [CIFAR-пайплайн](../supcon/data.py).
Схема следует [§3.1 статьи](https://arxiv.org/pdf/2004.11362v5): две аугментации,
общий энкодер, отдельная проекционная сеть и линейная оценка по признакам.
Ниже объясняется именно наш код; учебные отличия перечислены в конце.

## Зачем два views

Дважды применяем случайное преобразование к одному **исходному изображению**.
Модель должна сохранять полезную информацию о классе при изменении кадрирования,
цвета и отражения. Второй view также гарантирует позитив для каждого anchor,
даже если в батче больше нет изображений его класса.

`TwoViewTransform` дважды вызывает один и тот же объект преобразования,
после чего делает `torch.stack`: `[3,32,32] + [3,32,32] → [2,3,32,32]`.
Это два случайных вызова, а не две ссылки на уже преобразованный тензор.
Между ними не сбрасывается seed. Случайное совпадение views допустимо;
требовать, чтобы они всегда различались, было бы неверно.

Политики задаются функцией `build_transforms(stage, dataset)`:

| stage | Преобразования одного исходного изображения | Выход |
| --- | --- | --- |
| `contrastive` | Два независимых RandomResizedCrop(32, scale=(0.2,1.0)), HorizontalFlip p=0.5, ColorJitter(0.4,0.4,0.4,0.1) p=0.8, Grayscale p=0.2, ToTensor, Normalize | `[2,3,32,32]` |
| `classification` | RandomCrop(32,padding=4), HorizontalFlip, ToTensor, Normalize | `[3,32,32]` |
| `eval` | Только ToTensor и Normalize | `[3,32,32]` |

Строка `contrastive` означает два полных независимых применения всей цепочки.
При оценке нет случайного кадрирования или изменения цветов.
`ToTensor` переводит RGB PIL-изображение из 0..255 в float32 0..1.
`Normalize` выполняет `(pixel-mean[channel])/std[channel]`; это **стандартизация
каналов**, отдельная от L2-нормализации признаков модели.

Фиксированные значения взяты из
[CIFAR-кода авторов по commit](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_supcon.py):

| Набор | mean RGB | std RGB |
| --- | --- | --- |
| CIFAR-10 | 0.4914, 0.4822, 0.4465 | 0.2023, 0.1994, 0.2010 |
| CIFAR-100 | 0.5071, 0.4867, 0.4408 | 0.2675, 0.2565, 0.2761 |

Это выбранная конвенция preprocessing, не новые оценки статистик по нашим
validation/test. Во всех трёх режимах одного датасета используются одни значения.

## Encoder: содержательные признаки изображения

`Encoder(backbone='resnet18')` создаёт torchvision ResNet без предобученных
весов (`weights=None`), поэтому при создании модели сеть не требуется.
Для CIFAR меняются три элемента:

1. `conv1`: ядро 3×3, stride=1, padding=1 вместо ImageNet-входа 7×7/stride=2.
2. `maxpool`: `Identity`, чтобы не сжимать изображение 32×32 ещё в начале сети.
3. `fc`: `Identity`, чтобы вернуть вектор после global average pooling,
   а не logits ImageNet-классов.

Размер признаков `feature_dim` получается из исходного `fc.in_features`:
512 для ResNet-18, 2048 для ResNet-50. После pooling и flatten выход
по умолчанию нормируется через `F.normalize(..., dim=-1, eps=1e-12)`.
В отдельном эксперименте нормализация отключается через `--no-normalize-encoder`;
projection head при этом по-прежнему нормирует свои выходы.
Интерфейс — `[N,3,32,32] → [N,D]`, где `N` может быть `B` или `2B`.

Ненулевые обычные признаки имеют L2-норму около 1 с погрешностью float32.
Как и в loss, нулевой вектор остаётся нулевым; норма меньше eps не становится
единичной. Соглашение не заменяет проверку качества обученных представлений.

## Projection head: пространство контрастивной задачи

`ProjectionHead(feature_dim=D, projection_dim=128)` реализует:

```text
r [N,D] → Linear(D,D) → ReLU → Linear(D,128) → L2 → z [N,128]
```

Это MLP с **одним скрытым слоем**, без дополнительного BatchNorm,
классификатора или softmax. Для ResNet-50 скрытый слой имеет размер 2048.
При необходимости размер скрытого слоя можно явно задать `hidden_dim`.

Encoder извлекает признаки `r`, а head преобразует их в векторы `z`, на которых
оптимизируется контрастивная цель. Эти представления имеют разные роли,
даже если оба L2-нормированы. `SupConModel` соединяет только encoder и head;
он принимает обычный четырёхмерный батч, без скрытой обработки оси views.

Проекционная голова нужна как вспомогательная часть обучения представлений.
После него классификатор строится на выходе **encoder до head**: проекцию
можно не включать в модель классификации. Это сохраняет предусмотренное
методом разделение представления и контрастивной проекции. Мы не предполагаем,
что 128-мерный вектор сам по себе является logits или готовым классификатором.

## Один батч: фактические размерности

Демонстрация `python -m scripts.demo_architecture` по умолчанию использует
4 искусственных RGB-изображения FakeData. Это тест прохождения данных,
а не запуск обучения и не выборка настоящих изображений CIFAR.
Размерности ниже подтверждены forward hooks настоящих ResNet:

| Компонент | ResNet-18 | ResNet-50 |
| --- | --- | --- |
| Два views, `B=4` | `[4,2,3,32,32]` | `[4,2,3,32,32]` |
| Разворачивание views | `[8,3,32,32]` | `[8,3,32,32]` |
| conv1 / maxpool Identity | `[8,64,32,32]` | `[8,64,32,32]` |
| layer1 | `[8,64,32,32]` | `[8,256,32,32]` |
| layer2 | `[8,128,16,16]` | `[8,512,16,16]` |
| layer3 | `[8,256,8,8]` | `[8,1024,8,8]` |
| layer4 | `[8,512,4,4]` | `[8,2048,4,4]` |
| Global average pooling | `[8,512,1,1]` | `[8,2048,1,1]` |
| Flatten и L2, признаки r | `[8,512]` | `[8,2048]` |
| MLP скрытый слой / ReLU | `[8,512]` | `[8,2048]` |
| MLP выход и L2, проекции z | `[8,128]` | `[8,128]` |
| Возврат оси views для loss | `[4,2,128]` | `[4,2,128]` |
| Признаки первого view, только для демонстрации classifier | `[4,512]` | `[4,2048]` |
| Classifier, C классов | `[4,C]` | `[4,C]` |

Порядок flatten — sample-major: `[x0_view0,x0_view1,x1_view0,...]`.
Он согласован с масками реализованных loss. Для обычной линейной оценки
загружаются single-view изображения, поэтому classifier получает сразу `[B,D]`.

```python
from supcon.models import SupConModel
from supcon.losses import SupConLoss

model = SupConModel('resnet18')
views, labels = next(iter(loaders.train))         # [B,2,3,32,32], [B]
batch_size, n_views = views.shape[:2]
images = views.reshape(-1, 3, 32, 32)             # [2B,3,32,32]
projections = model(images)                      # [2B,128]
embeddings = projections.reshape(batch_size, n_views, 128)
loss = SupConLoss(normalize=False)(embeddings, labels)
```

`normalize=False` допустим здесь, потому что `ProjectionHead` уже нормирует `z`.
Демонстрация также печатает нормы и сохраняет сетку пар аугментаций в outputs.

## Отдельный Linear Classifier и заморозка

Classifier — единственный `Linear(D,C)`, без L2 и без softmax на выходе.
Для CIFAR-10 `C=10`, для CIFAR-100 — 100 fine-классов.

```python
import torch
from supcon.models import LinearClassifier

encoder = model.encoder.freeze()
classifier = LinearClassifier(encoder.feature_dim, loaders.num_classes)
linear_model = torch.nn.Sequential(encoder, classifier)  # head сюда не входит
linear_model.train()                                   # encoder остаётся eval()
optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1)
```

Это пример сборки, а не подобранный рецепт learning rate.
`freeze()` выключает `requires_grad`, очищает старые gradients и включает
`eval()` у encoder. Переопределённый `Encoder.train()` сохраняет frozen encoder
в eval даже после `linear_model.train()`: BatchNorm running statistics
и `num_batches_tracked` не изменяются. Один `no_grad()` этого не обеспечивает.
Оптимизатор линейной оценки содержит только параметры classifier.

Для CE baseline encoder оставляют обучаемым и оптимизируют вместе с classifier.
Вернуть обучение encoder можно через `encoder.unfreeze().train()`.
Состояние заморозки — режим выполнения, оно не сохраняется в `state_dict`;
после загрузки весов `freeze()` нужно вызвать заново, если нужна линейная оценка.

## CIFAR и воспроизводимое разбиение

```python
from supcon.data import build_loaders, seed_everything

seed_everything(42)
loaders = build_loaders(
    dataset='cifar10', data_dir='data', batch_size=128,
    seed=42, num_workers=0, stage='contrastive',
    validation_fraction=0.1, download=True,
)
```

`download=True` явно разрешает скачивание. По умолчанию оно выключено.
Используются штатные `torchvision.datasets.CIFAR10/CIFAR100`; тестовая часть
загружается отдельно и никогда не участвует в split.

`stratified_split` использует метки исходного train и локальный random_state.
По умолчанию 50 000 исходных train-изображений разбиваются на 45 000/5 000.
Стратификация сохраняет классовые доли; маленькая подвыборка, не позволяющая
представить классы в обеих частях, вызывает ошибку.
`TransformedSubset` хранит индексы и transform, разделяя один исходный массив
изображений между train/validation. Изменение train-transform не меняет eval.

Возвращается простой `CIFARLoaders` с полями `train`, `validation`, `test`,
`num_classes`, `train_indices`, `validation_indices`. Последние два поля
можно сохранить в JSON вместе с настройками эксперимента.
Для CE/linear training используйте `stage='classification'` и тот же seed:
разбиение сохранится, изменятся только train-преобразования.

Train перемешивается отдельным генератором; validation/test имеют постоянный
порядок и свои генераторы. `drop_last` настраивается только для train,
оценка всегда сохраняет последний неполный батч. Поддержаны `num_workers`
и `pin_memory`; значения по умолчанию подходят для простых CPU-демонстраций.

При workers>0 PyTorch задаёт RNG каждого worker, `seed_worker` согласует
Python/NumPy. При workers=0 аугментации используют RNG основного процесса:
для воспроизведения перед итерацией нужно вызвать `seed_everything`, а не
только установить seed в loader. Воспроизводимость подразумевает одинаковые
версии библиотек, устройство и настройки workers, а не побитовое равенство
между всеми платформами. Не сбрасывайте seed между двумя views.

## Что соответствует статье и что адаптировано

| Решение | Статус |
| --- | --- |
| Два независимых views, общий encoder, disposable MLP-head, L2-проекции | Структура метода §3.1 |
| Нормализация признаков encoder перед MLP и classifier | Следуем тексту §3.1; отличие от связанного PyTorch-кода авторов отмечено в плане |
| ResNet-18, D=512 и MLP 512→512→128 | Учебный основной вариант |
| ResNet-50, D=2048 и MLP 2048→2048→128 | Дополнительный вариант, torchvision-реализация |
| Stem 3×3/stride=1 без maxpool | Адаптация к CIFAR 32×32 |
| torchvision ResNet-50 | Использует вариант bottleneck v1.5 со stride в 3×3, см. исходник torchvision; не обещаем точную архитектурную репликацию всех настроек статьи |
| Простая CIFAR-политика, 90/10 train/validation | Учебный протокол; не вся экспериментальная программа статьи |

Источники API: [torchvision ResNet](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/resnet.py),
[CIFAR10](https://docs.pytorch.org/vision/0.24/generated/torchvision.datasets.CIFAR10.html),
[преобразования torchvision](https://docs.pytorch.org/vision/0.24/transforms.html).
Реальные результаты проверок и границы проверенного —
в [отчёте архитектуры](architecture_test_results.md).
