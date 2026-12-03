# Источники и границы нашей реализации

Ответственный за учебную часть — Кудряшов Герман (Aniwarrior007).
Метод SupCon предложен авторами статьи; ResNet и базовые операции предоставляет
PyTorch/torchvision. В этой части мы реализуем функции потерь, сборку моделей,
обучение и проверки, а не заявляем авторство исходного метода или ResNet.

## Зафиксированные источники

- Khosla et al., [Supervised Contrastive Learning, arXiv v5](https://arxiv.org/pdf/2004.11362v5):
  §3.1–3.2, формулы (1)–(3), двухэтапная оценка представлений.
- [HobbitLong/SupContrast](https://github.com/HobbitLong/SupContrast/tree/66a8fe53880d6a1084b2e4e0db0a019024d6d41a),
  commit `66a8fe53880d6a1084b2e4e0db0a019024d6d41a`: связанная со статьёй
  PyTorch-реализация Yonglong Tian. Это отдельный источник кода, не наш пакет.
- [torchvision ResNet](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/resnet.py):
  готовый backbone из установленной зависимости `torchvision==0.24.1`.

## Что именно использовано

| Исходный компонент | Где в нашей части | Как используется и что изменено |
| --- | --- | --- |
| Формулы (1)–(3) статьи | `supcon/losses.py`, `supcon/losses_reference.py` | Переведены в PyTorch: отдельно цикл и матричные вычисления. Реализованы SimCLR, SupCon out/in; это воспроизведение известных функций потерь. |
| [losses.py: SupConLoss](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/losses.py) | `tests/test_author_reference.py` | Авторский класс вызывается только как внешний эталон значений и градиентов. Наш runtime его не импортирует. |
| [networks/resnet_big.py: SupConResNet, LinearClassifier](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/networks/resnet_big.py) | `supcon/models.py` | Взята схема encoder → MLP → нормализация и отдельный classifier. Авторские BasicBlock/Bottleneck не переносились: backbone создаётся torchvision. |
| `torchvision.models.resnet18/resnet50` | `Encoder` в `supcon/models.py` | Готовая реализация ResNet без предобученных весов. Мы меняем stem на 3×3/stride=1, убираем maxpool и fc, добавляем управление нормализацией и freeze. |
| [util.py: TwoCropTransform](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/util.py) | `TwoViewTransform` в `supcon/data.py` | Та же идея двух независимых вызовов преобразования; у нас результат — тензор `[2,3,32,32]`, а не список. |
| [main_supcon.py: set_loader](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_supcon.py) | `build_transforms`, `CIFAR_STATS` в `supcon/data.py` | Использованы состав аугментаций, их параметры и статистики нормализации CIFAR. Добавлены отдельные eval-преобразования и train/validation split. |
| [main_supcon.py: train](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_supcon.py), [main_linear.py: train/validate](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_linear.py) | `supcon/training.py`, `supcon/experiment.py` | Сохранена методика двух стадий. Циклы написаны для нашего интерфейса и объединены с CE, выбором по validation и resume. |
| `util.py`: SGD, cosine, warmup | `build_optimizer_scheduler` в `supcon/training.py` | Использованы стандартные методы оптимизации. Наш scheduler меняет LR по шагам и реализован через PyTorch LambdaLR. |

## Отличия, влияющие на сравнение

- Наш порядок проекций — sample-major: все views объекта идут рядом.
  Авторский loss объединяет views в другом порядке. Это учитывает тест сравнения.
- Наш loss использует `logsumexp` и по умолчанию возвращает среднее по anchors
  без множителя `temperature/base_temperature`. При сверке множитель учитывается.
- Для anchors без позитивов выбраны явные режимы `error` и `skip`.
  Среднее при `skip` считается только по допустимым anchors — это отличается
  от авторского усреднения нулей вместе с остальными строками.
- По умолчанию мы нормируем выход encoder. Связанный авторский код нормирует
  выход head. Переключатель `normalize_encoder` позволяет проверить этот выбор.
- Основной backbone — ResNet-18, обучение — на одном устройстве. Стартовые
  бюджеты, разбиение validation и режим smoke являются учебными решениями.

Структура моделей близка к источнику, но опубликованные accuracy не являются
результатами этого репозитория. Точные условия каждого запуска сохраняются отдельно.

## Как посмотреть исходный loss рядом с нашим

Из папки `student_Aniwarrior007/`:

```bash
python -m scripts.fetch_author_reference
python -m pytest tests/test_author_reference.py -q
```

Скрипт загружает неизменённый авторский `losses.py` в
`outputs/reference/author_losses.py` и его лицензию в `outputs/reference/author_LICENSE`.
Commit и SHA256 обоих файлов находятся в
[author_reference.json](author_reference.json). Тесты сверяют loss и градиенты;
во время pytest сеть не используется. Файл остаётся в outputs, отдельно от
нашего пакета и вне Git.

У SupContrast [лицензия BSD-2-Clause](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/LICENSE),
copyright © 2020 Yonglong Tian. Если авторские исходники будут включены в
распространяемый архив, к ним нужно приложить исходные уведомления и LICENSE.
В текущем репозитории они не включены в runtime; на странице источника сохранена
их исходная атрибуция.

## Дополнения учебной части

Проверка kNN и поиск соседей, эксперимент с составом батча и управление
нормализацией добавлены для исследования нашей реализации. Они не выдаются
за новые алгоритмы SupCon. Их код и измерения относятся к папке
`student_Aniwarrior007/`; результаты других участников остаются в их папках.

Идея Dynamic Temperature уже представлена Крыловым Евгением в
[его эксперименте](https://github.com/Aniwarrior007/projectVK_NN/blob/26fc83e1ae32472e3bf1a50234abf8838140ecb1/student_kryyloves/experiments/dynamic_temperature_for_local.py).
В `experiments/temperature_schedule.py` Герман добавляет контролируемую оценку
этой идеи через существующий двухэтапный pipeline: одинаковые seed/split,
fixed τ=0.1 и cosine τ=0.5→0.07, linear evaluation и сохранённые журналы.
Сравнение основано на validation accuracy; кривые loss при разных τ
не объявляются доказательством улучшения. Циклы обучения этого сценария
находятся в нашем общем `supcon/experiment.py`.
