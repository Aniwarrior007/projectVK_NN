# projectVK_NN — Supervised Contrastive Learning

Учебный проект по статье Khosla et al., NeurIPS 2020: Python 3.11, PyTorch,
CIFAR-10/100. Части участников находятся в отдельных папках.

| Папка | Ответственный | Содержание |
| --- | --- | --- |
| [student_Aniwarrior007](student_Aniwarrior007/README.md) | Кудряшов Герман (Aniwarrior007) | Базовая реализация CE, SimCLR, SupCon out/in; обучение, тесты, notebook; исследование признаков и состава батча |
| [student_kryyloves](student_kryyloves/README.md) | Крылов Евгений (kryyloves) | Dynamic Temperature и абляции SupCon (Only Attraction/Repulsion, Anti-SupCon, k-NN Negatives) |
| [student_a.tolkalina](student_a.tolkalina/README.md) | Анастасия (a-tolkalina) | [Исследование жёстких и мягких прототипов в SupCon на CIFAR-100](student_a.tolkalina/supcon_coarse_prototypes.ipynb) |
| [utils](utils/README.md) | Команда | Общие зависимости Python |

Распределение файлов — в [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
Авторство метода, сторонние реализации и наши изменения разобраны в
[таблице источников](student_Aniwarrior007/docs/sources.md).

## Материалы

- [Учебный notebook: 16 разделов](student_Aniwarrior007/notebooks/supcon_from_scratch.ipynb).
- [Код, команды и ограничения базовой части](student_Aniwarrior007/README.md).
- [План экспериментов](student_Aniwarrior007/ROADMAP.md).
- [Новые эксперименты и проверки 3 декабря](student_Aniwarrior007/docs/dec03_results.md):
  состав батча на CIFAR-10, kNN и контролируемый temperature smoke.
- [Измеренные smoke-результаты базовых методов](student_Aniwarrior007/results/smoke_cpu/README.md).
- Dynamic Temperature: [локальный скрипт](student_kryyloves/experiments/dynamic_temperature_for_local.py),
  [ноутбук](student_kryyloves/notebooks/dynamic_tau_supcon.ipynb).
- Абляции SupCon: [Only Attraction/Repulsion](student_kryyloves/notebooks/attraction_and_repulsion_only.ipynb),
  [Anti-SupCon](student_kryyloves/notebooks/anti_supcon.ipynb),
  [k-NN Negatives](student_kryyloves/notebooks/knn_negatives.ipynb).

В части Анастасии завершено сравнение четырёх вариантов SupCon на CIFAR-100.
Smoke-метрики базовой части получены на синтетических данных. Эксперименты
Евгения проведены на CIFAR-10 с ResNet-18 и T4 GPU; результаты и выводы —
в [README его папки](student_kryyloves/README.md).

## Запуск базовой части

Из корня репозитория:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd student_Aniwarrior007
python -m scripts.demo_losses
python -m scripts.train --mode smoke --method all --device cpu --output-dir outputs/smoke
python -m notebook notebooks/supcon_from_scratch.ipynb
```

В Windows активация окружения: `.venv\Scripts\Activate.ps1`.
Внутренние команды выполняются из папки соответствующего участника.

Тесты базовой части можно запустить из корня:

```bash
source .venv/bin/activate
python -m pytest -q
```

Для сверки с авторским loss сначала выполните из `student_Aniwarrior007/`
`python -m scripts.fetch_author_reference`. Загрузка требует сети; без неё
соответствующие тесты явно пропускаются. Скачанный файл проверяется по SHA256
и остаётся отдельно от нашего runtime. [Подробнее](student_Aniwarrior007/docs/sources.md).

Источники: [статья](https://arxiv.org/abs/2004.11362),
[HobbitLong/SupContrast](https://github.com/HobbitLong/SupContrast).