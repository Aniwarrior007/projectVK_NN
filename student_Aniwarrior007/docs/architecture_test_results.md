# Проверки моделей и данных

Формы тензоров, нормализация, независимые views и заморозка BatchNorm проверяются в `tests/test_models.py` и `tests/test_data.py`.

Общий результат проверок и измерения на CIFAR-10 находятся в
[итоговом отчёте](dec03_results.md). Команды запуска — в [руководстве](../README.md).

Из папки `student_Aniwarrior007/`:

```bash
python -m scripts.fetch_author_reference
python -m pytest -q
```

Первая команда загружает авторский эталон и LICENSE для сверки.
Во время pytest сеть не используется.
