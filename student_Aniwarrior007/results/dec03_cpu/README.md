# Измерения 3 декабря

Отчёт с командами и интерпретацией — [docs/dec03_results.md](../../docs/dec03_results.md).

| Папка | Данные и назначение |
| --- | --- |
| `batches_cifar` | Оригинальный CIFAR-10: random/balanced, seeds 42/43, 2+1 эпохи |
| `neighbors_cifar` | kNN и одинаковые запросы до/после для первого CIFAR-запуска |
| `methods_smoke` | Полный цикл CE, SimCLR, SupCon out/in на синтетическом шуме |
| `batches_smoke` | Техническая проверка двух sampler на шуме |
| `temperature_smoke` | Техническая проверка fixed/dynamic τ на шуме |
| `neighbors_smoke` | Проверка kNN и изображений соседей на шуме |

Каждый train-запуск сохраняет config, split, environment, history, metrics
и predictions. Здесь только небольшие фактические JSON/CSV/PNG. Checkpoints
и полный архив CIFAR остаются в игнорируемых `outputs/` и `data/`.
CSV нормализованы к LF без изменения значений. Контрольные суммы файлов —
в `manifest.json`; происхождение CIFAR — в `cifar10_source.json`.

Эти результаты получены при малом бюджете. По ним не заявляется воспроизведение
чисел статьи или общий рейтинг методов. Исторический `results/smoke_cpu`
сохранён отдельно без замены его метрик.
