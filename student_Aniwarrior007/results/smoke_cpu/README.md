# Измеренные CPU smoke-результаты

Эти артефакты получены реальным запуском `scripts.train --method all --mode smoke`
на ResNet-18, CPU. Они проверяют исполнение четырёх pipeline, не качество на CIFAR.
Источник данных — синтетический RGB-шум с не связанными с содержимым метками.

В каждом каталоге метода: `config.json`, `split.json`, `environment.json`,
`history.csv/json`, `metrics.json`, `predictions.csv`.
[comparison.json](comparison.json) содержит все confusion matrices и проверку
совпадения split, инициализации и числа encoder train views;
[comparison.csv](comparison.csv) — компактную сводку.

Исходная команда:

```bash
python -m scripts.train --method all --mode smoke --device cpu --output-dir outputs/pipeline_smoke
```

Тяжёлые `.pt` намеренно остаются в outputs; здесь только небольшие измеренные
данные для проверки документации. Время зависит от оборудования; эти результаты
не устанавливают качество, рейтинг методов или ожидаемую accuracy на настоящих данных.
