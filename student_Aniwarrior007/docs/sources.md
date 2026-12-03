# Источники компонентов

Метод и формулы: Khosla et al. Backbone и базовые операции: PyTorch/torchvision.
Ниже приведено соответствие источников файлам учебного проекта.

## Зафиксированные источники

- Khosla et al., [Supervised Contrastive Learning, arXiv v5](https://arxiv.org/pdf/2004.11362v5):
  §3.1–3.2, формулы (1)–(3), двухэтапная оценка представлений.
- [HobbitLong/SupContrast](https://github.com/HobbitLong/SupContrast/tree/66a8fe53880d6a1084b2e4e0db0a019024d6d41a),
  commit `66a8fe53880d6a1084b2e4e0db0a019024d6d41a`: связанная со статьёй
  PyTorch-реализация Yonglong Tian.
- [torchvision ResNet](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/resnet.py):
  готовый backbone из установленной зависимости `torchvision==0.24.1`.

## Что именно использовано

| Исходный компонент | Файлы проекта | Использование |
| --- | --- | --- |
| Формулы (1)–(3) статьи | `supcon/losses.py`, `supcon/losses_reference.py` | SimCLR, SupCon out/in: расчёт через цикл и матричные операции PyTorch. |
| [losses.py: SupConLoss](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/losses.py) | `tests/test_author_reference.py` | Авторский класс используется для сверки значений и градиентов в тестах. |
| [networks/resnet_big.py: SupConResNet, LinearClassifier](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/networks/resnet_big.py) | `supcon/models.py` | Схема encoder → MLP → нормализация и отдельный classifier; backbone создаётся torchvision. |
| `torchvision.models.resnet18/resnet50` | `Encoder` в `supcon/models.py` | ResNet без предобученных весов; stem 3×3/stride=1, удалены maxpool и fc, добавлены настройка нормализации и freeze. |
| [util.py: TwoCropTransform](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/util.py) | `TwoViewTransform` в `supcon/data.py` | Два независимых преобразования; результат — тензор `[2,3,32,32]`. |
| [main_supcon.py: set_loader](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_supcon.py) | `build_transforms`, `CIFAR_STATS` в `supcon/data.py` | Использованы состав аугментаций, их параметры и статистики нормализации CIFAR. Добавлены отдельные eval-преобразования и train/validation split. |
| [main_supcon.py: train](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_supcon.py), [main_linear.py: train/validate](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/main_linear.py) | `supcon/training.py`, `supcon/experiment.py` | Две стадии обучения, CE baseline, выбор по validation и resume. |
| `util.py`: SGD, cosine, warmup | `build_optimizer_scheduler` в `supcon/training.py` | SGD и PyTorch LambdaLR с warmup и изменением LR по шагам. |

## Отличия, влияющие на сравнение

- Порядок проекций в проекте — sample-major: все views объекта идут рядом.
  Авторский loss объединяет views в другом порядке. Это учитывает тест сравнения.
- Loss использует `logsumexp` и по умолчанию возвращает среднее по anchors
  без множителя `temperature/base_temperature`. При сверке множитель учитывается.
- Для anchors без позитивов выбраны явные режимы `error` и `skip`.
  Среднее при `skip` считается только по допустимым anchors — это отличается
  от авторского усреднения нулей вместе с остальными строками.
- По умолчанию нормируется выход encoder. Связанный авторский код нормирует
  выход head. Переключатель `normalize_encoder` позволяет проверить этот выбор.
- Основной backbone — ResNet-18, обучение — на одном устройстве. Стартовые
  бюджеты, разбиение validation и режим smoke являются учебными решениями.

Результаты проекта приведены в [отчёте экспериментов](dec03_results.md);
условия каждого запуска сохраняются вместе с метриками.

## Авторский loss для сверки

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
пакета и вне Git.

У SupContrast [лицензия BSD-2-Clause](https://github.com/HobbitLong/SupContrast/blob/66a8fe53880d6a1084b2e4e0db0a019024d6d41a/LICENSE),
copyright © 2020 Yonglong Tian. Если авторские исходники будут включены в
распространяемый архив, к ним нужно приложить исходные уведомления и LICENSE.
Тестовый эталон сохраняется вместе с исходной лицензией.

## Дополнения учебной части

В `student_Aniwarrior007/` дополнительно доступны kNN, поиск соседей,
эксперимент с составом батча и настройка нормализации encoder.

Идея Dynamic Temperature уже представлена Крыловым Евгением в
[его эксперименте](https://github.com/Aniwarrior007/projectVK_NN/blob/26fc83e1ae32472e3bf1a50234abf8838140ecb1/student_kryyloves/experiments/dynamic_temperature_for_local.py).
В `experiments/temperature_schedule.py` Герман добавляет контролируемую оценку
этой идеи через существующий двухэтапный pipeline: одинаковые seed/split,
fixed τ=0.1 и cosine τ=0.5→0.07, linear evaluation и сохранённые журналы.
Для сравнения используется validation accuracy после linear evaluation.
Общий цикл обучения находится в `supcon/experiment.py`.
