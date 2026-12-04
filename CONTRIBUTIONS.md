# Распределение работы

Текущая базовая реализация находится в `student_Aniwarrior007/`.
Ответственный — Кудряшов Герман (Aniwarrior007). Таблица показывает учебные
задачи и файлы; авторство статьи и готовых библиотек отражено отдельно
[в источниках](student_Aniwarrior007/docs/sources.md).

| Ответственный | Файлы | Задача |
| --- | --- | --- |
| Кудряшов Герман | `student_Aniwarrior007/supcon/losses.py`, `losses_reference.py`, `scripts/demo_losses.py` | Формулы 1–3, маски, нормализация, численная устойчивость и сверка |
| Кудряшов Герман | `student_Aniwarrior007/supcon/models.py`, `data.py`, `scripts/demo_architecture.py` | Адаптация torchvision ResNet, MLP, classifier, CIFAR и аугментации |
| Кудряшов Герман | `student_Aniwarrior007/supcon/training.py`, `experiment.py`, `checkpoint.py`, `evaluation.py`, `scripts/train.py`, `configs/` | Четыре метода, стадии, freeze/BatchNorm, resume, CLI и метрики |
| Кудряшов Герман | `student_Aniwarrior007/notebooks/`, скрипт проверки | Учебное объяснение, 2D-пример и визуализации |
| Кудряшов Герман | `student_Aniwarrior007/tests/`, `docs/`, `results/smoke_cpu/` | Проверки, протокол и фактические базовые smoke-результаты |
| Крылов Евгений (kryyloves) | `student_kryyloves/experiments/ablation_losses.py`, `dynamic_temperature_for_local.py`, `notebooks/dynamic_tau_supcon.ipynb`, `notebooks/attraction_and_repulsion_only.ipynb`, `notebooks/anti_supcon.ipynb`, `notebooks/knn_negatives.ipynb`, `README.md` | Dynamic Temperature; абляции SupCon (Only Attraction/Repulsion, Anti-SupCon, k-NN Negatives) |
| Анастасия (a-tolkalina) | `student_a.tolkalina/cifar_coarse.py`, `supcon_coarse_prototypes.ipynb`, `figures/` | Внутриклассовые прототипы, жёсткие и мягкие веса пар, штраф JS |
| Команда | `utils/requirements.txt` | Единый список зависимостей |

Результаты эксперимента с прототипами приведены в исследовательском ноутбуке Анастасии.
Результаты абляционных экспериментов Евгения — в его ноутбуках и [README](student_kryyloves/README.md).

## Дополнения Кудряшова Германа

| Файлы в `student_Aniwarrior007/` | Изменение |
| --- | --- |
| `supcon/models.py`, `supcon/experiment.py`, `scripts/train.py` | Переключатель нормализации encoder и сокращение дублирующих пояснений |
| `supcon/neighbors.py`, `scripts/evaluate_neighbors.py`, `tests/test_neighbors.py` | kNN-оценка и поиск ближайших train-изображений |
| `supcon/samplers.py`, `experiments/batch_composition.py` | Управление составом батча и сравнение условий |
| `experiments/temperature_schedule.py`, `tests/test_temperature_experiment.py` | Контролируемое сравнение fixed/dynamic τ через общий pipeline и linear evaluation; развитие идеи Евгения |
| `docs/sources.md`, README и ROADMAP | Соответствие исходным работам и описание собственных дополнений |

Новые инструменты проверены отдельно от исторических smoke-результатов:
[отчёт 3 декабря](student_Aniwarrior007/docs/dec03_results.md),
[сохранённые измерения](student_Aniwarrior007/results/dec03_cpu/README.md). Рефакторинг
базовой части и новые эксперименты не меняют авторство исходного метода
или ранее добавленных материалов других участников.

## Добавление участника

Создайте `student_<GitHub-login>/` с кодом, notebook и README. Укажите задачу,
команды, результаты и ограничения; добавьте строку с фактическими файлами в
таблицу. Общие функции выносите в `utils/`, когда они действительно используются
несколькими частями. Изменения чужой части оформляйте отдельным коммитом или PR.