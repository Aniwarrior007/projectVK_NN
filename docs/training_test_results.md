# Результаты проверки pipeline обучения

Дата: 29 ноября 2026 года. **Полный набор: 237 passed, 0 failed, 0 skipped**,
pytest — **17.87 s**. Новый модуль [test_pipeline.py](../tests/test_pipeline.py)
добавляет 25 случаев к ранее существовавшим 212.

Проверено на Python 3.11.18, PyTorch 2.9.1, torchvision 0.24.1, CPU, macOS arm64.
CUDA и Apple MPS недоступны текущему процессу; реальные GPU-шаги не проверялись.
Ветви выбора backend и отказа при недоступном устройстве проверены тестами.

## Реальные smoke-запуски всех четырёх методов

Выполнена команда:

```bash
python -m scripts.train --method all --mode smoke --device cpu --output-dir outputs/pipeline_smoke
```

Это настоящий ResNet-18, без замены на маленькую тестовую сеть.
Данные — синтетический RGB-шум с не связанными с содержимым метками,
20 train / 10 validation / 10 test, batch size 10, seed и split_seed 42.
Все методы завершили требуемые стадии, выбрали веса по validation
и сохранили test-оценку с predictions и confusion matrix.

Ниже **фактически измеренные** числа на 10 синтетических test-примерах:

| Метод | Эпохи | Optimizer steps | Encoder train views | Test accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| CE | 3 | 6 | 60 | 0.000000 | 0.000000 |
| SimCLR | 1 pretrain + 1 linear | 4 | 60 | 0.100000 | 0.018182 |
| SupCon out | 1 pretrain + 1 linear | 4 | 60 | 0.100000 | 0.018182 |
| SupCon in | 1 pretrain + 1 linear | 4 | 60 | 0.100000 | 0.018182 |

Эти цифры **не сравнивают качество методов на CIFAR**. На столь маленьком
шуме с произвольными метками различия не несут исследовательского смысла.
Сводка подтвердила одинаковые split SHA256, начальные веса encoder и
совпадение proxy тренировочного бюджета. Encoder backward views различны:
60 у CE и 40 у каждого contrastive-метода; на linear-стадии encoder frozen.

Небольшие исходные артефакты опубликованы в
[results/smoke_cpu](../results/smoke_cpu/README.md): JSON/CSV метрики,
истории, настройки, splits, environment и предсказания.
Полные checkpoint остаются в игнорируемом `outputs/pipeline_smoke`.

## Проверка resume

Для каждого метода автоматические тесты сравнили непрерывное обучение
с остановкой после 1 и после 3 эпох текущего вызова; это охватывает
pretrain, linear и CE. После resume **точно совпали**:

- все веса последней модели и лучшие validation-веса;
- momentum optimizer state и scheduler state;
- RNG и состояния генераторов loader;
- LR, loss и accuracy в истории без полей времени;
- итоговые loss, accuracy, macro F1 и confusion matrix.

Для этих многочисленных сценариев использовался маленький encoder с BatchNorm,
чтобы тесты оставались быстрыми. Отдельно проверены перенос одного checkpoint
в новый каталог, экспорт завершённого запуска без повторного test,
запрет изменения горизонта и отказ от resume по inference-only `best.pt`.

Дополнительно выполнен **настоящий ResNet-18 resume** из конца pretrain:

```bash
python -m scripts.train --resume outputs/pipeline_smoke/supcon_out/pretrain.pt \
  --output-dir outputs/pipeline_resume --device cpu
```

Линейная стадия завершилась, последняя модель и лучшие веса побитово
совпали с исходным непрерывным запуском SupCon out.

## Другие проверки и ограничения

- Вычисление accuracy, macro F1 и confusion matrix сопоставлено с ручным примером;
  проверен вес неполного последнего батча в среднем CE.
- Проверены последовательность step-based warmup/cosine, отсутствие test-access
  на незавершённом запуске и отсутствие повторного test при completed resume.
- Quick/full ветви загрузки и стратифицированных подвыборок прошли полный цикл
  с локальной подстановкой вместо CIFAR; сеть и настоящие файлы не использовались.
- Сохранены предыдущие проверки неизменности frozen encoder и BatchNorm buffers,
  обеих ResNet, loss и авторской формулы; 16 авторских тестов не пропущены.

**Quick и полноценное обучение на настоящем CIFAR не запускались.**
В этой сессии вычислительный бюджет отведён на проверку корректности:
CPU-проверки и smoke не заменяют сотни эпох на полном датасете.
Accuracy на CIFAR, превосходство какого-либо метода и воспроизведение
результатов статьи не заявляются. CUDA/MPS остаются неподтверждёнными оборудованием.

Команда общего pytest:

```bash
python -m pytest -q --junitxml=outputs/tests/training_pytest.xml
```

Локальные отчёты: `outputs/tests/training_pytest.txt` и `training_pytest.xml`.
Как на предыдущем этапе, полный набор запускался с разрешённой общей памятью
для DataLoader worker. Исполняемые проверки обучения не требуют скачивания CIFAR.
