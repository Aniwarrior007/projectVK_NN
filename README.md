# projectVK_NN — Supervised Contrastive Learning

Учебный проект по статье Khosla et al., NeurIPS 2020: Python 3.11, PyTorch,
CIFAR-10/100. Код и учебные материалы организованы по ответственным участникам.

| Папка | Ответственный | Содержание |
| --- | --- | --- |
| [student_Aniwarrior007](student_Aniwarrior007/README.md) | Кудряшов Герман (Aniwarrior007) | Текущая реализация CE, SimCLR, SupCon out/in; архитектура, данные, обучение, тесты и учебный notebook |
| [utils](utils/README.md) | Общие материалы команды | Единый список зависимостей; сюда добавляются действительно общие компоненты |
| [student_a.tolkalina](student_a.tolkalina/README.md) | Анастасия | [Исследование жёстких и мягких прототипов в SupCon на CIFAR-100](student_a.tolkalina/supcon_coarse_prototypes.ipynb) |

Подробное распределение и правила добавления следующих частей —
[CONTRIBUTIONS.md](CONTRIBUTIONS.md). Для нового участника создаётся собственная
папка `student_<GitHub-login>` с его кодом, ноутбуками и описанием выполненной работы.

## С чего начать

- [Учебный notebook: 16 разделов, формулы, код и графики](student_Aniwarrior007/notebooks/supcon_from_scratch.ipynb).
- [Описание алгоритма, структуры и команд запуска](student_Aniwarrior007/README.md).
- [Этапы реализации](student_Aniwarrior007/ROADMAP.md).
- [Измеренные smoke-результаты](student_Aniwarrior007/results/smoke_cpu/README.md).

В части Анастасии завершено сравнение четырёх вариантов SupCon на CIFAR-100.
Сохранённые smoke-метрики базовой реализации получены отдельно на синтетических данных.

## Запуск

После клонирования, из корня репозитория:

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
После перехода в личную папку команды и относительные пути совпадают
с подробными инструкциями этой части.

Все тесты можно запустить из корня репозитория:

```bash
source .venv/bin/activate
python -m pytest -q
```

Для сверки с авторской реализацией сначала выполните из личной папки
`python -m scripts.fetch_author_reference` — это единственная подготовительная
команда тестов, требующая сети. Без загруженного эталона соответствующие тесты
явно пропускаются. Отчёт проверки структуры —
[docs/repository_structure.md](docs/repository_structure.md).

Источники: [статья](https://arxiv.org/abs/2004.11362),
[авторская реализация](https://github.com/HobbitLong/SupContrast).
