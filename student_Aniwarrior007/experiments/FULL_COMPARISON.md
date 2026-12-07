# Полный CIFAR-10: четыре метода

Из `student_Aniwarrior007/`:

```bash
python -m experiments.full_comparison --device auto
```

Существующий pipeline: ResNet-18, seed/split_seed 42, train45000/val5000/test10000,
B=256, tau=0.1, contrastive30+linear10, CE70. Совпадают начальные encoder и split.
CE70 уравнивает число forward views, но не FLOPs: в linear encoder заморожен.
Остальные параметры зафиксированы в config.json каждого метода. CPU-training запрещено.
При повторном запуске восстанавливается last.pt с границы эпохи; завершённые
запуски и готовая аналитика повторно не оцениваются.

Итог: comparison.csv/json/png, training_loss.png (стадии отдельно), confusion_matrix.png,
pca.png, tsne.png, knn.json и projections.npz по каждому методу.
k=1/3/5/10/20 выбирается только по5000 validation, банк —45000 train с eval-преобразованиями.
PCA/t-SNE используют одинаковые2000 стратифицированных test-позиций, seed42.
Оси проекций разных моделей нельзя сравнивать напрямую. Тест не подбирает настройки.
Время обучения включает тренировочные циклы; validation и анализ записаны отдельно.
Архив результатов: outputs/full_cifar10_seed42/results.zip; небольшие отчёты
также копируются в results/full_cifar10_seed42, веса остаются в outputs.

## Google Colab GPU

Включить Runtime → Change runtime type → GPU. Выполнить последовательно:

```python
!git clone https://github.com/Aniwarrior007/projectVK_NN.git
%cd /content/projectVK_NN
!pip -q install uv
!uv venv --python 3.11 .venv
!uv pip install --python .venv/bin/python -r requirements.txt
from google.colab import drive
drive.mount('/content/drive')
```

Затем:

```python
%cd /content/projectVK_NN/student_Aniwarrior007
!../.venv/bin/python -u -m experiments.full_comparison --device cuda --output-dir /content/drive/MyDrive/projectVK_NN/full_cifar10_seed42
```

Повторить последнюю команду после обрыва сессии для resume. Данные могут потребовать
повторного скачивания в новой Colab-сессии; checkpoints остаются в Drive.
Для скачивания архива после завершения:

```python
from google.colab import files
files.download('/content/drive/MyDrive/projectVK_NN/full_cifar10_seed42/results.zip')
```

Архив можно передать в этот чат. Для GitHub копируются результаты из архива
в student_Aniwarrior007/results/full_cifar10_seed42, без .pt и датасета.

Для локальной автоматической публикации после запуска GPU-процесса:
`python -m scripts.publish_full_results --wait-pid PID`.
Нужны авторизованный gh и git. Публикатор проверяет полноту результатов и
загружает только results/full_cifar10_seed42 через отдельный worktree поверх
origin/main, без force push. При ошибке локальный ZIP сохраняется.
Состояние: outputs/full_publish_status.json.

## Ускоренный протокол (ограниченный бюджет)

```bash
python -m experiments.full_comparison --preset compact --device auto
```

10 000 стратифицированных train из того же split, все 5 000 validation и
10 000 test. B256, ResNet18, tau0.1, seed42; contrastive10+linear5, CE25.
Результаты отделены в outputs/compact_cifar10_seed42 и results/compact_cifar10_seed42.
Ожидаемое время на текущем MPS: около60–100мин, без гарантии жёсткого дедлайна.
Это сравнение при ограниченном бюджете, не полноразмерная репликация статьи.
Автопубликация: python -m scripts.publish_full_results --preset compact --wait-pid PID.
