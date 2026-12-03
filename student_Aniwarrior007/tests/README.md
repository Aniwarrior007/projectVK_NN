# Автоматические проверки

Запускаются из `student_Aniwarrior007/`. CIFAR и сеть во время pytest не нужны:

```bash
python -m scripts.fetch_author_reference
python -m pytest -q --junitxml=outputs/tests/pytest.xml
```

Предварительная загрузка получает авторский loss по фиксированному commit и
проверяет SHA256. Без файла тесты с маркером `author` пропускаются. Для остальных:

```bash
python -m pytest -m "not author" -q
```

Последний полный набор — **298 passed**, без ошибок и пропусков.
[Сводка проверки](../results/dec03_cpu/pytest_summary.json),
[отчёт проекта](../docs/dec03_results.md).

| Группа | Проверяемые свойства |
| --- | --- |
| `test_losses.py` | Цикл/матрицы, значения и градиенты, маски, temperature, редукции, перестановки и граничные случаи |
| `test_author_reference.py` | Значения и градиенты относительно авторского loss с учётом масштаба |
| `test_data.py` | Два вызова аугментации, split, eval-преобразования и RNG загрузчиков |
| `test_models.py` | ResNet-18/50, формы, нормализация, шаг обучения и заморозка BatchNorm |
| `test_pipeline.py` | Четыре метода, стадии, метрики, scheduler и точный CPU resume |
| `test_samplers.py` | Состав P×K, отсутствие повторов, длина эпохи и состояние RNG |
| `test_neighbors.py` | Поиск соседей, ничьи, исключение собственной точки и выбор k по validation |
| `test_batch_experiment.py`, `test_temperature_experiment.py` | Парные условия экспериментов и сохранение сводок |

Часть тестов DataLoader использует дочерние процессы и shared memory;
ограниченная среда должна разрешать эти операции. Реальные короткие запуски
CIFAR проверяются отдельно от unit-тестов. Полноценное обучение на GPU
и качество при большом бюджете этим набором не устанавливаются.
