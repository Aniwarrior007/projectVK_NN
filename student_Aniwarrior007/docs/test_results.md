# Проверки функций потерь

Значения, градиенты, маски и численная устойчивость проверяются в `tests/test_losses.py`. Сверка с авторским loss находится в `tests/test_author_reference.py`.

Общий результат проверок и измерения на CIFAR-10 находятся в
[итоговом отчёте](dec03_results.md). Команды запуска — в [руководстве](../README.md).

Из папки `student_Aniwarrior007/`:

```bash
python -m scripts.fetch_author_reference
python -m pytest -q
```

Первая команда загружает авторский эталон и LICENSE для сверки.
Во время pytest сеть не используется.
