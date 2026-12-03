# Команды запуска

Команды выполняются из `student_Aniwarrior007/` с активным Python 3.11 окружением.

## Демонстрации и обучение

```bash
python -m scripts.demo_losses
python -m scripts.demo_architecture
python -m scripts.train --config configs/quick.json --download
python -m scripts.train --help
```

Методы: `ce`, `simclr`, `supcon_out`, `supcon_in`, `all`. Режимы: `smoke`
(синтетическая проверка), `quick` (подвыборка CIFAR-10), `full` (настраиваемое
обучение). Устройства: `cpu`, `cuda`, `mps`, `auto`.

`demo_architecture` использует FakeData; флаги `--real-data --download`
включают CIFAR. Флаг `--backbone resnet50 --dataset cifar100` меняет архитектуру
и набор данных. Продолжение обучения: `python -m scripts.train --resume <run>/last.pt`.

## Эксперименты

Команда сравнения random/balanced с условиями сохранённого эксперимента
приведена в [отчёте](../docs/dec03_results.md). После обучения можно оценить encoder:

```bash
python -m scripts.evaluate_neighbors \
  --run-dir outputs/dec03_batches_cifar/seed_42/random --k 1 3 5 \
  --compare-initial --device cpu --output-dir outputs/neighbors
```

`--compare-initial` сохраняет одинаковые запросы для encoder до/после обучения.
Настройки нормализации, sampler и дополнительного temperature-сценария описаны
в [extensions.md](../docs/extensions.md).

## Проверки

```bash
python -m scripts.fetch_author_reference
python -m pytest -q
python -m scripts.validate_tutorial_notebook
```

Загрузка авторского loss и LICENSE требует сети и `curl`; commit и SHA256
зафиксированы в `docs/author_reference.json`. Тесты затем выполняются офлайн.
Валидатор notebook запускает чистое ядро и сохраняет outputs и HTML-preview.
Длительное обучение по умолчанию выключено.

Материал редактируется в `.ipynb`. `prepare_tutorial_assets.py` повторно получает
иллюстрации; для чтения notebook достаточно сохранённых assets. Стадии обучения,
checkpoint и ограничения resume — в [training.md](../docs/training.md).
