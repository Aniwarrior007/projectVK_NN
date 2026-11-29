"""Собрать учебный notebook через nbformat. Готовый .ipynb исполняется отдельно."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


def main():
    root = Path(__file__).resolve().parents[1]
    cells = []

    def markdown(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source, *, optional=False):
        cell = nbf.v4.new_code_cell(dedent(source).strip())
        if optional:
            cell.metadata["tags"] = ["optional", "long-training"]
        cells.append(cell)

    def takeaway(text):
        markdown("> **Вывод.** " + text)

    markdown(r"""
    # Supervised Contrastive Learning — от интуиции до PyTorch

    **Для кого:** вы знаете Python, основы PyTorch и задачу классификации.
    Здесь мы самостоятельно строим формулы, считаем loss на маленьких тензорах,
    меняем двумерные векторы градиентным спуском и прослеживаем путь CIFAR-изображения.

    **Что уже проверено в материале:** расчёт через циклы совпадает с векторизацией;
    единственный позитив связывает SimCLR и SupCon; несколько шагов оптимизации
    изменяют геометрию трёх классов. Числа получаются из исполняемых ячеек.
    Отдельно показаны настоящие изображения CIFAR-10, аугментации и PCA/t-SNE.

    Источник метода — [Khosla et al., NeurIPS 2020, arXiv v5](https://arxiv.org/pdf/2004.11362v5),
    §3.1–3.2, формулы (1)–(3). [Авторский PyTorch-код](https://github.com/HobbitLong/SupContrast)
    служит ориентиром, но вычисления ниже выведены самостоятельно.

    **Три разных вида примеров:**
    - 12 двумерных views трёх классов — искусственная геометрическая иллюстрация;
    - 60 настоящих **train**-изображений CIFAR-10 — только иллюстрации и извлечение признаков;
    - сохранённый CPU smoke четырёх методов — реальные отладочные измерения на RGB-шуме,
      **не результаты классификации CIFAR**.

    Запускайте **Kernel → Restart Kernel and Run All Cells**. Основные ячейки работают
    офлайн с папкой `assets` рядом с notebook. Полноценное обучение выключено флагом.
    Для переноса материала скопируйте этот `.ipynb` вместе с `assets/`.
    """)
    headings = [
        "Постановка задачи классификации", "Cross-Entropy и её ограничения",
        "Пространство признаков и embeddings", "Евклидово расстояние и cosine similarity",
        "L2-нормализация", "Основная идея Contrastive Learning", "Anchor, Positive и Negative",
        "Принцип работы SimCLR", "От SimCLR к SupCon", "Формулы (1), (2) и (3)",
        "Пошаговая реализация SupCon Loss", "Векторизация вычислений",
        "Архитектура нейросети", "Двухэтапное обучение", "Сравнение результатов",
        "Ограничения метода и выводы",
    ]
    markdown("## Маршрут\n\n" + "\n".join(f"{i}. [{title}](#section-{i})" for i, title in enumerate(headings, 1)))
    markdown(r"""
    ## Подготовка

    Нужны Python 3.11, NumPy, PyTorch, torchvision, Matplotlib, scikit-learn и Jupyter.
    В репозитории: `python -m pip install -r requirements.txt`, затем `python -m notebook`.
    Код алгоритма ниже находится **в ячейках**; готовый пакет проекта нужен только
    для необязательного запуска длительных экспериментов.
    """)
    code(r"""
    from pathlib import Path
    import hashlib
    import html
    import json
    import math
    import random
    import sys
    import time

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from IPython.display import HTML, Markdown, display
    from PIL import Image
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision import transforms
    from torchvision.models import resnet18

    SEED = 42
    RUN_LONG_TRAINING = False  # Основной маршрут не запускает многоэпоховое обучение.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "figure.figsize": (8, 4.5), "figure.dpi": 110,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "savefig.bbox": "tight",
    })
    candidates = [Path.cwd() / "assets", Path.cwd() / "notebooks/assets",
                  Path.cwd() / "supcon_educational/notebooks/assets"]
    ASSET_DIR = next((path for path in candidates if (path / "cifar10_train_sample.npz").exists()), None)
    if ASSET_DIR is None:
        raise FileNotFoundError("Сохраните папку assets рядом с notebook и запустите из его каталога.")
    PROJECT_ROOT = ASSET_DIR.parent.parent
    print("Python:", sys.version.split()[0], "PyTorch:", torch.__version__)
    print("Seed:", SEED, "Устройство основных примеров: CPU")

    def show_table(columns, rows):
        header = "".join(f"<th>{html.escape(str(item))}</th>" for item in columns)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(item))}</td>" for item in row) + "</tr>"
                       for row in rows)
        display(HTML(f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"))
    """)
    for_section = lambda number: markdown(f'<a id="section-{number}"></a>\n## {number}. {headings[number - 1]}')

    for_section(1)
    markdown(r"""
    Классификатор получает изображение и возвращает оценки классов: «корабль», «кошка»,
    «самолёт» и т.д. Метка — правильный ответ для обучения. При оценке мы сравниваем
    предсказанный класс с ранее скрытой меткой.

    Полезно разделять **обучаемое правило** и **данные для проверки**. Train изменяет
    веса, validation помогает выбрать настройки и checkpoint, test используется
    после выбора решения. Показ изображений train в учебной работе не является test-оценкой.

    CIFAR-10 содержит маленькие RGB-изображения 32×32 десяти классов.
    Прочитаем небольшую фиксированную подвыборку train. Её происхождение и SHA256
    лежат рядом с данными; скачивания в этой ячейке нет.
    Это JPEG-превью зеркала, а не побитовые оригиналы для CIFAR-бенчмарка.
    Для рисунков они подходят; полноценный pipeline использует исходный датасет torchvision.
    """)
    code(r"""
    provenance = json.loads((ASSET_DIR / "cifar10_sample.json").read_text())
    sample_path = ASSET_DIR / "cifar10_train_sample.npz"
    assert hashlib.sha256(sample_path.read_bytes()).hexdigest() == provenance["sample_sha256"]
    with np.load(sample_path, allow_pickle=False) as sample:
        cifar_images = sample["images"]                  # [60,32,32,3], uint8 RGB
        cifar_labels = sample["labels"]                  # [60], классы 0..9
        cifar_row_indices = sample["row_indices"]        # индексы train в указанном зеркале
        class_names = sample["class_names"].tolist()
    assert cifar_images.shape == (60, 32, 32, 3)
    assert np.bincount(cifar_labels).tolist() == [6] * 10
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.3))
    for label, axis in enumerate(axes.flat):
        index = np.flatnonzero(cifar_labels == label)[0]
        axis.imshow(cifar_images[index], interpolation="nearest")
        axis.set_title(class_names[label], fontsize=11)
        axis.axis("off")
    fig.suptitle("Настоящие CIFAR-10 train-изображения, по одному на класс")
    plt.tight_layout()
    plt.show()
    print("Источник:", provenance["dataset_url"], "split:", provenance["split"])
    """)
    takeaway("Мы определили вход, метку и отдельные роли train/validation/test. Статья меняет способ обучения признаков, но задача итоговой классификации остаётся той же.")

    for_section(2)
    markdown(r"""
    Сеть выдаёт **logits** — произвольные вещественные оценки классов. Softmax переводит
    их в вероятности. Cross-Entropy (CE) штрафует за малую вероятность правильного класса:

    $$p_c=\frac{e^{w_c}}{\sum_k e^{w_k}},\qquad \ell^{CE}=-\log p_y.$$

    Сначала интуиция: правильный класс должен получать больше вероятности. CE хорошо
    работает и тоже учит содержательные признаки. Однако в ней нет прямого требования
    сделать *все примеры класса близкими по попарному cosine*. Геометрия зависит также
    от классификатора и параметризации. Это мотивирует другую цель, а не доказывает,
    что CE плоха или всегда уступает SupCon.
    """)
    code(r"""
    logits_np = np.array([0.4, 1.6, -0.2])              # [C=3]
    target_class = 1
    stable_exp = np.exp(logits_np - logits_np.max())     # сдвиг не меняет softmax
    probabilities_np = stable_exp / stable_exp.sum()
    ce_numpy = -np.log(probabilities_np[target_class])
    ce_torch = F.cross_entropy(torch.tensor(logits_np)[None, :], torch.tensor([target_class]))
    assert np.isclose(ce_numpy, ce_torch.item())
    fig, axis = plt.subplots(figsize=(6.5, 3.3))
    axis.bar(["класс 0", "класс 1: верный", "класс 2"], probabilities_np,
             color=["#8093a6", "#0072B2", "#8093a6"])
    axis.set(ylim=(0, 1), ylabel="Вероятность softmax", title="CE смотрит на вероятность верной метки")
    plt.tight_layout(); plt.show()
    print(f"CE NumPy = {ce_numpy:.6f}; PyTorch = {ce_torch.item():.6f}")

    # Изменим масштаб признаков и компенсируем его весами classifier.
    features_demo = np.array([[1., 2.], [2., 1.]])       # [B=2,D=2]
    classifier_weights = np.array([[1., -1.], [0.5, 0.2], [-1., 1.]])  # [C=3,D=2]
    assert np.allclose(features_demo @ classifier_weights.T,
                       (5 * features_demo) @ (classifier_weights / 5).T)
    print("Logits не изменились, хотя евклидовы расстояния между features выросли в 5 раз.")
    """)
    takeaway("Мы сами посчитали CE и увидели, что одинаковые logits не задают единственную геометрию features. SupCon добавит явное обучение попарных отношений.")

    for_section(3)
    markdown(r"""
    **Признаки** — числовое описание изображения после encoder. Embedding — вектор,
    в котором мы хотим сравнивать объекты. В SupCon различаем признаки encoder $r$
    и проекции $z$ после небольшой MLP-головы. Они нужны для разных частей метода.

    Вместо сложных изображений сначала возьмём **6 искусственных объектов трёх классов**,
    по два views каждого. Каждый view уже представлен двумерным вектором.
    Мы специально выбрали несовершенную геометрию: разные классы могут смотреть
    в близких направлениях, а один класс — иметь далёкие views.
    """)
    code(r"""
    labels = torch.tensor([0, 0, 1, 1, 2, 2])           # [B=6], два объекта каждого класса
    center_angles = np.array([10., 100., 105., 195., 225., 310.])
    view_angles = np.deg2rad(center_angles[:, None] + np.array([-6., 6.]))  # [6,2]
    radii = np.array([[1.0, 1.2], [1.4, 1.1], [0.9, 1.3],
                     [1.2, 1.0], [1.3, 0.9], [1.1, 1.4]])
    initial_features = torch.tensor(
        np.stack([np.cos(view_angles), np.sin(view_angles)], axis=-1) * radii[..., None],
        dtype=torch.float64)                            # [B=6,V=2,D=2]
    flat_features = initial_features.reshape(-1, 2)      # [M=12,D=2], sample-major
    flat_labels = labels.repeat_interleave(2)            # [M=12]
    view_ids = [f"{image}{view}" for image in range(6) for view in ("a", "b")]
    class_colors = ["#0072B2", "#D55E00", "#009E73"]
    class_markers = ["o", "s", "^"]

    def plot_vectors(axis, vectors, title, *, annotate=False, circle=False):
        points = np.asarray(vectors)
        for class_id in range(3):
            selected = flat_labels.numpy() == class_id
            axis.scatter(points[selected, 0], points[selected, 1], s=65,
                         c=class_colors[class_id], marker=class_markers[class_id],
                         label=f"класс {class_id}", edgecolors="white", linewidths=0.5)
        if annotate:
            for index, point in enumerate(points):
                axis.annotate(view_ids[index], point, xytext=(4, 4), textcoords="offset points", fontsize=9)
        if circle:
            axis.add_patch(Circle((0, 0), 1, fill=False, color="#999999", linestyle=":"))
        axis.axhline(0, color="#cccccc", linewidth=0.7)
        axis.axvline(0, color="#cccccc", linewidth=0.7)
        axis.set(xlabel="Координата 1", ylabel="Координата 2", title=title, aspect="equal")
        axis.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    show_table(["view", "класс", "x", "y"],
               [[name, int(label), f"{point[0]:.3f}", f"{point[1]:.3f}"]
                for name, label, point in zip(view_ids, flat_labels, flat_features)])
    fig, axis = plt.subplots(figsize=(7, 5.2))
    plot_vectors(axis, flat_features.numpy(), "Исходные 12 векторов трёх классов", annotate=True)
    plt.tight_layout(); plt.show()
    """)
    takeaway("Мы получили наглядное пространство признаков с известными метками. Пока это сами векторы, а не выход обученной сети: такой пример позволит увидеть действие loss без скрытой архитектуры.")

    for_section(4)
    markdown(r"""
    Евклидово расстояние учитывает **длину и направление**. Cosine similarity сравнивает
    направления: 1 означает совпадение, 0 — ортогональность, −1 — противоположность.

    $$d(u,v)=\sqrt{\sum_j(u_j-v_j)^2},\qquad
    \cos(u,v)=\frac{u^\top v}{\|u\|_2\|v\|_2}.$$

    Если удвоить один вектор, направление не изменится, но расстояние до другого
    обычно изменится. Для нулевого вектора cosine математически не определён;
    практическое соглашение с eps обсудим далее.
    """)
    code(r"""
    vector_a = np.array([1., 0.])
    vector_b = np.array([1., 1.])
    for name, candidate in [("b", vector_b), ("5b", 5 * vector_b)]:
        distance = np.linalg.norm(vector_a - candidate)
        cosine = np.dot(vector_a, candidate) / (np.linalg.norm(vector_a) * np.linalg.norm(candidate))
        print(f"a и {name}: distance={distance:.4f}, cosine={cosine:.4f}")
    """)
    takeaway("Мы отделили направление от масштаба. В статье сходство нормированных проекций вычисляется скалярным произведением — это позволит использовать cosine эффективно.")

    for_section(5)
    markdown(r"""
    L2-нормализация переводит ненулевой вектор на единичную окружность или сферу:

    $$z=\frac{v}{\max(\|v\|_2,\varepsilon)}.$$

    Теперь скалярное произведение равно cosine, а модель не может менять сходство
    только ростом длины. Для единичных векторов $\|u-v\|_2^2=2-2u^\top v$:
    обе меры тогда согласованы. Нормализация **признаков** не равна стандартизации
    RGB-каналов изображения.
    """)
    code(r"""
    numpy_vectors = flat_features.numpy()                # [12,2]
    numpy_norms = np.sqrt((numpy_vectors ** 2).sum(axis=1, keepdims=True))  # [12,1]
    normalized_numpy = numpy_vectors / np.maximum(numpy_norms, 1e-12)
    normalized = F.normalize(initial_features, dim=-1, eps=1e-12).reshape(-1, 2)
    assert np.allclose(normalized_numpy, normalized.numpy())
    assert torch.allclose(normalized.norm(dim=1), torch.ones(12, dtype=torch.float64))
    assert np.isclose(np.linalg.norm(normalized_numpy[0] - normalized_numpy[3]) ** 2,
                      2 - 2 * normalized_numpy[0] @ normalized_numpy[3])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_vectors(axes[0], numpy_vectors, "Разные длины")
    plot_vectors(axes[1], normalized_numpy, "После L2: направления на окружности", circle=True)
    plt.tight_layout(); plt.show()
    print("Нулевой вектор с eps:", F.normalize(torch.zeros(1, 2), dim=-1).tolist())
    """)
    takeaway("Мы нормировали каждый view и проверили формулу связи расстояния с cosine. Нулевой вектор остаётся нулевым; единичная норма гарантируется только вне порога eps.")

    for_section(6)
    markdown(r"""
    Контрастивное обучение превращает вопрос «какой класс?» в промежуточную задачу:
    «какие другие примеры должны быть похожи на этот?». Для выбранного anchor
    похожесть позитивов должна быть выше похожести негативов.

    Вероятность выбора кандидата строится softmax по сходствам. Важно: она распределена
    **по другим views текущего батча**, а не по названиям классов, как обычный classifier.
    Сам anchor не участвует в сравнении с собой.
    """)
    code(r"""
    similarities = normalized @ normalized.T            # [12,12], все попарные cosine
    assert torch.allclose(similarities, similarities.T)
    fig, axis = plt.subplots(figsize=(7.2, 5.7))
    image = axis.imshow(similarities.numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    axis.set(xticks=range(12), yticks=range(12), xticklabels=view_ids, yticklabels=view_ids,
             xlabel="Кандидат", ylabel="Anchor", title="Матрица сходств S [12,12]")
    fig.colorbar(image, ax=axis, label="Cosine similarity")
    plt.tight_layout(); plt.show()
    """)
    takeaway("Мы заменили множество отдельных сравнений одной матрицей. Диагональ пока видна для понимания, но дальше она будет исключена из loss.")

    for_section(7)
    markdown(r"""
    **Anchor** — текущий view. **Positive** — другой view, который нужно считать
    связанным с anchor. **Negative** — допустимый кандидат вне позитивного набора.
    В SupCon позитивны все views того же класса; другая аугментация своего изображения
    тоже входит. Исключается только точное сравнение индекса с собой.

    Для изображения 0 класса 0 есть ещё изображение 1 того же класса. Поэтому у `0a`
    позитивы `0b`, `1a`, `1b`. Остальные восемь views — негативы.
    """)
    code(r"""
    self_mask = torch.eye(len(normalized), dtype=torch.bool)      # [12,12]
    positive_mask = (flat_labels[:, None] == flat_labels[None, :]) & ~self_mask
    negative_mask = (flat_labels[:, None] != flat_labels[None, :]) & ~self_mask
    anchor_index = 0
    positive_indices = positive_mask[anchor_index].nonzero().flatten().tolist()
    negative_indices = negative_mask[anchor_index].nonzero().flatten().tolist()
    print("Anchor:", view_ids[anchor_index])
    print("Positive:", [view_ids[index] for index in positive_indices])
    print("Negative:", [view_ids[index] for index in negative_indices])
    assert positive_indices == [1, 2, 3]
    assert not positive_mask.diagonal().any()
    assert torch.equal(positive_mask | negative_mask, ~self_mask)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, mask, title in zip(axes, [positive_mask, negative_mask], ["Positive mask", "Negative mask"]):
        axis.imshow(mask.numpy(), vmin=0, vmax=1, cmap="Blues")
        axis.set(xticks=range(12), yticks=range(12), xticklabels=view_ids, yticklabels=view_ids,
                 xlabel="Кандидат", ylabel="Anchor", title=title + ": 1 = выбран")
        axis.tick_params(labelsize=8)
    plt.tight_layout(); plt.show()
    """)
    takeaway("Мы явно определили пары и исключили диагональ. Знаменатель loss должен содержать объединение позитивов и негативов — удалять из него позитивы нельзя.")

    for_section(8)
    markdown(r"""
    В SimCLR метки классов не нужны. У anchor есть один известный позитив:
    другая аугментация **того же исходного изображения**. При двух views остальные
    изображения считаются негативами, даже если человек знает, что они одного класса.
    В нашем примере `1a` и `1b` будут ложными негативами для `0a`.

    Сначала строим пары по идентичности изображения; формулу увидим в разделе 10.
    """)
    code(r"""
    image_ids = torch.arange(6).repeat_interleave(2)      # [12]
    simclr_mask = (image_ids[:, None] == image_ids[None, :]) & ~self_mask
    simclr_positive = simclr_mask[0].nonzero().flatten().tolist()
    assert simclr_positive == [1]
    print("SimCLR positive для 0a:", [view_ids[index] for index in simclr_positive])
    print("Views одного класса, которые SimCLR считает негативами:",
          [view_ids[index] for index in positive_indices if index not in simclr_positive])
    """)
    takeaway("Мы получили SimCLR только из двух аугментаций, не обращаясь к классам. Введение меток позволит исправить часть ложных негативов.")

    for_section(9)
    markdown(r"""
    Переход к SupCon прост по идее: используем метки, чтобы расширить набор позитивов.
    Но теперь нужно решить, **как усреднять несколько позитивных пар**. Среднее
    отрицательных log-вероятностей и отрицательный log средней вероятности — разные цели.
    Статья рассматривает обе; основной SupCon использует усреднение вне log.
    """)
    code(r"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, mask, title in zip(axes, [simclr_mask, positive_mask], ["SimCLR: 1 позитив", "SupCon: 3 позитива"]):
        axis.imshow(mask.numpy(), vmin=0, vmax=1, cmap="Blues")
        axis.set(xticks=range(12), yticks=range(12), xticklabels=view_ids, yticklabels=view_ids,
                 xlabel="Кандидат", ylabel="Anchor", title=title)
        axis.tick_params(labelsize=8)
    plt.tight_layout(); plt.show()
    """)
    takeaway("Мы сохранили матрицу сходств и изменили смысл позитивной маски. Следующий важный выбор — положение усреднения относительно log.")

    for_section(10)
    markdown(r"""
    Обозначим $M=2B$ — число views, $A(i)$ — все индексы кроме $i$,
    $P(i)$ — позитивы anchor $i$, $k_i=|P(i)|$. Проекции $z$ L2-нормированы.
    Температура $\tau>0$ управляет резкостью распределения:

    $$q_{ia}=\frac{\exp(z_i^\top z_a/\tau)}
    {\sum_{b\in A(i)}\exp(z_i^\top z_b/\tau)}.$$

    **Формула (1), SimCLR:** единственный позитив $j(i)$ — другой view изображения:
    $$\ell_i^{self}=-\log q_{i,j(i)}.$$

    **Формула (2), SupCon outside log:** каждый позитив получает равный целевой вес:
    $$\ell_i^{out}=-\frac{1}{k_i}\sum_{p\in P(i)}\log q_{ip}.$$

    **Формула (3), SupCon inside log:** сначала усредняем вероятности:
    $$\ell_i^{in}=-\log\left(\frac{1}{k_i}\sum_{p\in P(i)}q_{ip}\right).$$

    В статье итоговые $L$ записаны **суммой по anchors**. В ноутбуке по умолчанию
    берём $L=\frac{1}{M}\sum_i\ell_i$, как принято в обучении батчами.
    Это различие масштаба, а не другая позитивная маска. Дополнительный множитель
    `temperature/base_temperature` авторского PyTorch loss здесь не применяется.

    При одном позитиве все подходящие формулы совпадают. При нескольких `in` может
    сосредоточиться на самом лёгком позитиве; `out` задаёт цель каждому. По Йенсену
    $\ell^{in}\leq\ell^{out}$, но меньшая величина *другого loss* не доказывает лучшее качество.
    """)
    code(r"""
    example_positive_probabilities = np.array([0.4, 0.1])
    example_out = -np.log(example_positive_probabilities).mean()
    example_in = -np.log(example_positive_probabilities.mean())
    print(f"Позитивные вероятности: {example_positive_probabilities}")
    print(f"out = {example_out:.6f}; in = {example_in:.6f}")
    assert example_in < example_out
    """)
    markdown(r"""
    ### Temperature: сначала распределение, затем градиент

    Маленькая температура усиливает преимущество кандидатов с большим сходством.
    Слишком уверенный близкий негатив тогда получает большой вес. Но влияние
    на градиент не сводится к лозунгу «меньше tau — всегда больше градиент»:
    само распределение тоже меняется и может насыщаться.

    Для `out`, если $s_{ia}=z_i^\top z_a$ и $t_{ia}=1/k_i$ у позитива, иначе 0:
    $$\frac{\partial\ell_i}{\partial s_{ia}}=\frac{q_{ia}-t_{ia}}{\tau}.$$

    Это производная по **сходствам одного anchor**, ещё не полный градиент всех векторов.
    В полном loss каждый вектор участвует и как anchor, и как кандидат других anchors;
    L2-нормализация добавляет свою производную.
    Если вероятность лёгкого позитива уже выше $1/k_i$, его $d\ell/ds$ положительна:
    цель стремится выровнять массу между позитивами, а не безусловно увеличить каждое
    позитивное сходство на каждом шаге. На нижнем ряду графиков используется общая шкала.
    """)
    code(r"""
    candidate_indices = torch.arange(12)[~self_mask[0]]   # [11], исключили self
    anchor_scores = similarities[0, candidate_indices].detach()
    anchor_positives = positive_mask[0, candidate_indices]
    target_distribution = anchor_positives.double() / anchor_positives.sum()
    tau_values = [0.05, 0.2, 1.0]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), sharey="row")
    candidate_names = [view_ids[index] + (" +" if positive else " −")
                       for index, positive in zip(candidate_indices.tolist(), anchor_positives.tolist())]
    for column, temperature in enumerate(tau_values):
        score_variables = anchor_scores.clone().requires_grad_(True)  # [11]
        log_probabilities = F.log_softmax(score_variables / temperature, dim=0)
        anchor_loss = -log_probabilities[anchor_positives].mean()
        gradient, = torch.autograd.grad(anchor_loss, score_variables)
        probabilities = log_probabilities.detach().exp()
        assert torch.allclose(gradient, (probabilities - target_distribution) / temperature)
        colors = ["#009E73" if positive else "#8093a6" for positive in anchor_positives]
        axes[0, column].bar(range(11), probabilities.numpy(), color=colors)
        axes[1, column].bar(range(11), gradient.numpy(), color=colors)
        axes[0, column].set(title=f"tau = {temperature}", ylim=(0, 1), ylabel="q: вероятность")
        axes[1, column].set(ylabel="d loss / d similarity", xlabel="+ позитив, − негатив")
        axes[1, column].axhline(0, color="black", linewidth=0.8)
        for row in range(2):
            axes[row, column].set_xticks(range(11), candidate_names, rotation=65, fontsize=8)
    fig.suptitle("Anchor 0a: температура меняет вероятности и сигналы обучения")
    plt.tight_layout(); plt.show()
    """)
    code(r"""
    temperatures = np.geomspace(0.03, 2.0, 35)
    gradient_norms = []
    for temperature in temperatures:
        probabilities = torch.softmax(anchor_scores / temperature, dim=0)
        gradient_norms.append(float(((probabilities - target_distribution) / temperature).norm()))
    fig, axis = plt.subplots(figsize=(7.5, 3.5))
    axis.plot(temperatures, gradient_norms, color="#0072B2", marker=".")
    axis.set(xscale="log", xlabel="Temperature, логарифмическая шкала", ylabel="L2-норма d loss / d s",
             title="Градиент конкретного anchor, raw out-loss без tau-множителя")
    plt.tight_layout(); plt.show()
    # Контрпример универсальному росту: один легко узнаваемый позитив уже имеет q≈1.
    easy_scores = torch.tensor([1., 0.], dtype=torch.float64)
    easy_target = torch.tensor([1., 0.], dtype=torch.float64)
    for temperature in [0.5, 0.01]:
        gradient = (torch.softmax(easy_scores / temperature, dim=0) - easy_target) / temperature
        print(f"Лёгкий единственный позитив: tau={temperature}, норма градиента={gradient.norm():.3e}")
    """)
    takeaway("Мы связали три формулы и проверили производную по сходствам через autograd. Температура управляет и резкостью, и масштабом градиента; сравнивать её нужно при явно выбранном масштабе loss.")

    for_section(11)
    markdown(r"""
    Для одного anchor пройдём путь вручную: нормируем views, исключаем self,
    находим позитивы, считаем логарифм знаменателя и усредняем позитивные log-вероятности.

    Наивное `exp(score/tau)` может переполниться, а очень маленькая вероятность —
    округлиться к нулю. Используем устойчивую операцию
    $$\operatorname{logsumexp}(x)=m+\log\sum_j\exp(x_j-m),\quad m=\max_j x_j.$$
    Она позволяет вычислить log-вероятности, не вычисляя сначала крошечные вероятности.
    """)
    code(r"""
    temperature = 0.2
    anchor_logits = similarities[0, candidate_indices] / temperature    # [11]
    log_denominator = torch.logsumexp(anchor_logits, dim=0)             # scalar
    positive_log_probabilities = anchor_logits[anchor_positives] - log_denominator  # [3]
    anchor_out = -positive_log_probabilities.mean()
    anchor_in = -(torch.logsumexp(positive_log_probabilities, dim=0) - math.log(3))
    show_table(["кандидат", "cosine", "positive?", "q"],
               [[view_ids[index], f"{score:.4f}", bool(positive), f"{probability:.6f}"]
                for index, score, positive, probability in zip(candidate_indices.tolist(),
                    similarities[0, candidate_indices].tolist(), anchor_positives.tolist(),
                    (anchor_logits - log_denominator).exp().tolist())])
    print(f"Anchor 0a: out={anchor_out.item():.6f}, in={anchor_in.item():.6f}")
    large_logits = torch.tensor([1000., 999.], dtype=torch.float64)
    print("Наивный log(sum(exp([1000,999]))):", torch.log(large_logits.exp().sum()).item())
    print("Устойчивый logsumexp:", torch.logsumexp(large_logits, dim=0).item())
    assert torch.isfinite(torch.logsumexp(large_logits, dim=0))
    """)
    markdown(r"""
    ### Эталон через циклы

    Это намеренно медленный вариант: список векторов, цикл anchors, список кандидатов
    и прямое применение формулы. Мы не используем общую функцию масок с быстрой версией,
    чтобы ошибки индексации не оказались общими у обеих реализаций.
    """)
    code(r"""
    def contrastive_loss_loop(features, labels=None, temperature=0.2, average="out"):
        batch_size, n_views, _ = features.shape          # [B,V,D]
        vectors, identities = [], []
        for sample in range(batch_size):
            for view in range(n_views):
                vectors.append(F.normalize(features[sample, view], dim=0, eps=1e-12))
                identities.append(sample if labels is None else int(labels[sample]))
        losses = []
        for anchor in range(len(vectors)):
            positives = [other for other in range(len(vectors))
                         if other != anchor and identities[other] == identities[anchor]]
            if not positives:
                raise ValueError("У anchor нет позитивов")
            scores = {other: torch.dot(vectors[anchor], vectors[other]) / temperature
                      for other in range(len(vectors)) if other != anchor}
            log_denominator = torch.logsumexp(torch.stack(list(scores.values())), dim=0)
            positive_log_probabilities = torch.stack([scores[p] - log_denominator for p in positives])
            if average == "out":
                losses.append(-positive_log_probabilities.mean())
            elif average == "in":
                losses.append(-torch.logsumexp(positive_log_probabilities, dim=0) + math.log(len(positives)))
            else:
                raise ValueError("average: out или in")
        return torch.stack(losses).mean()                # scalar: среднее по M anchors

    loop_out = contrastive_loss_loop(initial_features, labels, average="out")
    loop_in = contrastive_loss_loop(initial_features, labels, average="in")
    loop_simclr = contrastive_loss_loop(initial_features, labels=None)
    print(f"Все anchors: SimCLR={loop_simclr:.6f}, out={loop_out:.6f}, in={loop_in:.6f}")
    assert loop_in <= loop_out + 1e-12
    """)
    takeaway("Мы посчитали loss сначала для одного anchor, затем для всех. Теперь у нас есть читаемый эталон, с которым можно проверять векторизацию.")

    for_section(12)
    markdown(r"""
    Циклы становятся дорогими при больших батчах. Перепишем тот же расчёт через
    матрицу `[M,M]`, сохранив порядок views. При sample-major метки расширяются
    `repeat_interleave(V)`, а не `repeat(V)`.

    Если у anchor нет позитивов, обычная формула не определена. По умолчанию
    выдаём ошибку; явный `no_positive='skip'` исключает его из среднего.
    Невалидные строки исключаются **до** положительного logsumexp: строка из одних
    `-inf` опасна для backward. Пропущенный anchor всё ещё может быть негативом других.
    """)
    code(r"""
    def contrastive_loss_vectorized(features, labels=None, temperature=0.2, average="out", no_positive="error"):
        if features.ndim != 3 or any(size == 0 for size in features.shape):
            raise ValueError("Нужен непустой тензор [B,V,D]")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature должна быть положительной и конечной")
        if average not in ("out", "in") or no_positive not in ("error", "skip"):
            raise ValueError("Неизвестный режим")
        batch_size, n_views, dimension = features.shape
        if labels is not None and labels.shape != (batch_size,):
            raise ValueError("Метки должны иметь форму [B]")
        vectors = F.normalize(features, dim=-1, eps=1e-12).reshape(-1, dimension)  # [M,D]
        identities = torch.arange(batch_size, device=features.device) if labels is None else labels.to(features.device)
        expanded = identities.repeat_interleave(n_views)  # [M]
        not_self = ~torch.eye(len(vectors), dtype=torch.bool, device=features.device)  # [M,M]
        positives = (expanded[:, None] == expanded[None, :]) & not_self               # [M,M]
        counts = positives.sum(1)                         # [M]
        valid = counts > 0                               # [M]
        if no_positive == "error" and not valid.all():
            raise ValueError("У части anchors нет позитивов")
        if not valid.any():
            return features.reshape(-1)[0] * 0.0          # дифференцируемый ноль
        logits = (vectors @ vectors.T) / temperature     # [M,M]
        active_logits = logits[valid]                    # [K,M]
        active_positives = positives[valid]               # [K,M]
        log_denominator = torch.logsumexp(active_logits.masked_fill(~not_self[valid], -torch.inf), dim=1)  # [K]
        if average == "out":
            log_probabilities = active_logits - log_denominator[:, None]  # [K,M]
            # where исключает ненужные элементы; не вычисляем 0 * (-inf).
            losses = -torch.where(active_positives, log_probabilities, 0.0).sum(1) / counts[valid]
        else:
            log_numerator = torch.logsumexp(active_logits.masked_fill(~active_positives, -torch.inf), dim=1)
            losses = log_denominator - log_numerator + counts[valid].to(features.dtype).log()
        return losses.mean()                             # scalar: среднее по K допустимым anchors

    vector_out = contrastive_loss_vectorized(initial_features, labels)
    vector_in = contrastive_loss_vectorized(initial_features, labels, average="in")
    assert torch.allclose(vector_out, loop_out, atol=1e-12)
    assert torch.allclose(vector_in, loop_in, atol=1e-12)
    assert torch.allclose(contrastive_loss_vectorized(initial_features), loop_simclr, atol=1e-12)
    print(f"Векторизация совпала: out={vector_out:.6f}, in={vector_in:.6f}")
    """)
    code(r"""
    # Проверяем градиенты обеих независимых реализаций и несколько инвариантов.
    gradient_features = initial_features.clone().requires_grad_(True)
    loss_loop = contrastive_loss_loop(gradient_features, labels)
    loss_matrix = contrastive_loss_vectorized(gradient_features, labels)
    gradient_loop, = torch.autograd.grad(loss_loop, gradient_features)
    gradient_matrix, = torch.autograd.grad(loss_matrix, gradient_features)
    assert torch.allclose(gradient_loop, gradient_matrix, atol=1e-10)
    permutation = torch.tensor([4, 1, 5, 0, 3, 2])
    assert torch.allclose(vector_out, contrastive_loss_vectorized(initial_features[permutation], labels[permutation]))
    unique_labels = torch.arange(6)                     # при V=2: ровно один позитив
    assert torch.allclose(contrastive_loss_vectorized(initial_features, unique_labels),
                          contrastive_loss_vectorized(initial_features, unique_labels, average="in"))
    assert torch.allclose(contrastive_loss_vectorized(initial_features, unique_labels), loop_simclr)
    empty_positive_features = torch.randn(3, 1, 2, dtype=torch.float64, requires_grad=True)
    try:
        contrastive_loss_vectorized(empty_positive_features)
    except ValueError as error:
        print("Ожидаемая ошибка:", error)
    skipped_loss = contrastive_loss_vectorized(empty_positive_features, no_positive="skip")
    skipped_loss.backward()
    assert torch.equal(empty_positive_features.grad, torch.zeros_like(empty_positive_features))
    print("Проверены градиенты, перестановка, один позитив и отсутствие позитивов.")
    """)
    markdown(r"""
    ### Как loss меняет векторы

    Теперь временно считаем сами 12 двумерных векторов обучаемыми параметрами.
    Это позволит увидеть обновление геометрии за несколько десятков шагов.
    Настоящая сеть оптимизирует общие веса encoder/head, а не отдельный параметр
    для каждого изображения — наша демонстрация не оценивает обобщение.
    """)
    code(r"""
    learned_features = initial_features.clone().requires_grad_(True)  # [6,2,2]
    vector_optimizer = torch.optim.SGD([learned_features], lr=0.15)
    toy_history = []
    for step in range(80):
        vector_optimizer.zero_grad()
        toy_loss = contrastive_loss_vectorized(learned_features, labels, temperature=0.2)
        toy_history.append(float(toy_loss.item()))
        toy_loss.backward()
        assert torch.isfinite(learned_features.grad).all()
        vector_optimizer.step()
    final_toy_loss = contrastive_loss_vectorized(learned_features, labels, temperature=0.2)
    toy_history.append(float(final_toy_loss.item()))
    final_normalized = F.normalize(learned_features.detach(), dim=-1).reshape(-1, 2)
    before_positive_cosine = similarities[positive_mask].mean().item()
    after_positive_cosine = (final_normalized @ final_normalized.T)[positive_mask].mean().item()
    assert toy_history[-1] < toy_history[0]
    assert after_positive_cosine > before_positive_cosine
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    plot_vectors(axes[0], normalized.numpy(), "До: нормированные векторы", circle=True)
    plot_vectors(axes[1], final_normalized.numpy(), "После 80 шагов: нормированные векторы", circle=True)
    for axis in axes:
        axis.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))
    plt.tight_layout(); plt.show()
    fig, axis = plt.subplots(figsize=(7.5, 3.5))
    axis.plot(range(81), toy_history, color="#0072B2", label="Вычисленный SupCon out")
    axis.axhline(math.log(3), color="#666666", linestyle="--", label="Нижняя граница log(3) позитивов")
    axis.set(xlabel="Градиентный шаг", ylabel="Средний loss", title="Оптимизация только 12 искусственных векторов")
    axis.legend(); plt.tight_layout(); plt.show()
    display(Markdown(f"Loss: **{toy_history[0]:.4f} → {toy_history[-1]:.4f}**. "
                     f"Среднее cosine позитивов: **{before_positive_cosine:.3f} → {after_positive_cosine:.3f}**."))
    show_table(["view", "до x", "до y", "после x", "после y"],
               [[name, *[f"{value:.3f}" for value in before.tolist() + after.tolist()]]
                for name, before, after in zip(view_ids, flat_features, learned_features.detach().reshape(-1, 2))])
    """)
    takeaway("Мы ускорили формулу без изменения значений и градиентов, а затем увидели действие SupCon. Loss не обязан стремиться к нулю: здесь у anchor три позитива и нижняя граница равна log(3). Совпадение точек одного класса на графике означает наложение views, а не удаление наблюдений.")

    for_section(13)
    markdown(r"""
    Вернёмся к изображениям. **Encoder** извлекает признаки, **projection head**
    создаёт пространство контрастивного loss, **classifier** предсказывает класс по
    признакам encoder. Две аугментации проходят через одни и те же веса.

    Сначала покажем настоящие аугментации: crop, отражение, ColorJitter,
    grayscale и стандартизация каналов. Для рисунка стандартизацию отменим,
    иначе цвета на экране были бы искажены.
    """)
    code(r"""
    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std = (0.2023, 0.1994, 0.2010)
    one_view_transform = transforms.Compose([
        transforms.RandomResizedCrop(32, scale=(0.2, 1.0), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2), transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(cifar_mean, cifar_std)])

    def make_two_views(image):
        return torch.stack([one_view_transform(image), one_view_transform(image)])  # [2,3,32,32]

    training_indices = np.array([0, 1, 6, 7, 12, 13])    # два train-изображения трёх первых классов
    views_batch = torch.stack([make_two_views(Image.fromarray(cifar_images[index]))
                               for index in training_indices])  # [B=6,V=2,3,32,32]
    batch_labels = torch.tensor(cifar_labels[training_indices], dtype=torch.long)  # [6]
    mean_tensor = torch.tensor(cifar_mean)[:, None, None]
    std_tensor = torch.tensor(cifar_std)[:, None, None]
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 7.1))
    for row, batch_index in enumerate([0, 2, 4]):
        image_index = training_indices[batch_index]
        axes[row, 0].imshow(cifar_images[image_index], interpolation="nearest")
        for view in range(2):
            pixels = (views_batch[batch_index, view] * std_tensor + mean_tensor).clamp(0, 1)
            axes[row, view + 1].imshow(pixels.permute(1, 2, 0).numpy(), interpolation="nearest")
        for column in range(3):
            axes[row, column].axis("off")
            axes[row, column].set_title(("исходное", "view a", "view b")[column]
                + " / " + class_names[int(batch_labels[batch_index])], fontsize=10)
    fig.suptitle("CIFAR-10 train: исходное изображение и два независимых views")
    plt.tight_layout(); plt.show()
    print("Батч views:", tuple(views_batch.shape), "метки:", tuple(batch_labels.shape))
    """)
    markdown(r"""
    ### ResNet-18 для CIFAR и MLP

    У CIFAR маленькое разрешение: заменяем входной слой ResNet на 3×3/stride=1,
    убираем maxpool и финальный ImageNet classifier. Получаем 512 признаков.
    MLP: `512 → 512 → ReLU → 128`, с L2 после последнего слоя.
    Код ниже раскрывает каждый компонент, а не вызывает готовую модель проекта.
    """)
    code(r"""
    torch.manual_seed(SEED)
    backbone = resnet18(weights=None)                   # без сети и предобученных весов
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
    backbone.maxpool = nn.Identity()
    feature_dim = backbone.fc.in_features               # 512
    backbone.fc = nn.Identity()

    class TeachingEncoder(nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, images):
            features = self.network(images)              # [N,512]
            return F.normalize(features, dim=1, eps=1e-12)

    encoder = TeachingEncoder(backbone)
    projection_head = nn.Sequential(nn.Linear(feature_dim, feature_dim), nn.ReLU(), nn.Linear(feature_dim, 128))
    encoder.eval(); projection_head.eval()
    batch_size, n_views = views_batch.shape[:2]
    with torch.no_grad():
        image_batch = views_batch.reshape(-1, 3, 32, 32)  # [12,3,32,32]
        encoder_features = encoder(image_batch)          # [12,512], r
        raw_projections = projection_head(encoder_features)  # [12,128]
        projections = F.normalize(raw_projections, dim=1)    # [12,128], z
        loss_features = projections.reshape(batch_size, n_views, 128)  # [6,2,128]
    show_table(["компонент", "форма"], [
        ["два views", list(views_batch.shape)], ["flatten views", list(image_batch.shape)],
        ["encoder r", list(encoder_features.shape)], ["head + L2 z", list(projections.shape)],
        ["для loss", list(loss_features.shape)],
    ])
    assert torch.allclose(encoder_features.norm(dim=1), torch.ones(12), atol=1e-5)
    assert torch.allclose(projections.norm(dim=1), torch.ones(12), atol=1e-5)
    print("Loss на одном настоящем CIFAR train-батче, случайная сеть:",
          float(contrastive_loss_vectorized(loss_features, batch_labels, temperature=0.1)))

    # Сохраняем признаки СЛУЧАЙНОЙ сети до демонстрационного optimizer step для PCA/t-SNE.
    all_eval_images = torch.stack([eval_transform(Image.fromarray(image)) for image in cifar_images])
    with torch.no_grad():
        sample_features = torch.cat([encoder(chunk) for chunk in all_eval_images.split(15)]).numpy()  # [60,512]
    """)
    takeaway("Мы собрали путь настоящего CIFAR-батча до loss и проверили нормы. ResNet-18 — учебное упрощение: в статье используются более глубокие encoder; ResNet-50 даёт 2048 признаков. Нормализацию r сохраняем по тексту §3.1, отмечая отличие от связанного PyTorch-кода авторов.")

    for_section(14)
    markdown(r"""
    **Stage 1:** encoder и projection head обновляются контрастивной целью.
    **Stage 2:** head больше не нужен; новый линейный classifier обучается на признаках
    замороженного encoder. Мы не подаём в classifier 128-мерную проекцию.

    Зачем убрать head? Он помогает решать контрастивную задачу в отдельном пространстве.
    Для линейной оценки метод использует представление **до** этого преобразования.
    Это не утверждение, что любой 128-мерный вектор бесполезен для классификации.
    Сделаем всего один шаг каждой стадии — это быстрая проверка, а не обучение модели.
    """)
    code(r"""
    encoder.train(); projection_head.train()
    pretrain_optimizer = torch.optim.SGD(
        list(encoder.parameters()) + list(projection_head.parameters()), lr=0.02, momentum=0.9)
    first_weight_before = encoder.network.conv1.weight.detach().clone()
    pretrain_optimizer.zero_grad(set_to_none=True)
    features_for_loss = F.normalize(projection_head(encoder(image_batch)), dim=1).reshape(batch_size, n_views, 128)
    pretrain_loss = contrastive_loss_vectorized(features_for_loss, batch_labels, temperature=0.1)
    pretrain_loss.backward()
    pretrain_optimizer.step()
    assert not torch.equal(first_weight_before, encoder.network.conv1.weight)
    print(f"Stage 1: один шаг, loss={pretrain_loss.item():.6f}; encoder изменился.")
    """)
    code(r"""
    encoder.requires_grad_(False)
    for parameter in encoder.parameters():
        parameter.grad = None                           # очищаем градиенты предыдущей стадии
    encoder.eval()                                      # фиксирует running mean/var BatchNorm
    frozen_state = {name: value.clone() for name, value in encoder.state_dict().items()}
    classifier = nn.Linear(feature_dim, 10)              # [B,512] -> [B,10], без head/softmax
    linear_optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1)
    classifier_before = classifier.weight.detach().clone()
    linear_optimizer.zero_grad(set_to_none=True)
    single_view_images = all_eval_images[training_indices]  # [6,3,32,32], только для демонстрации
    with torch.no_grad():
        frozen_features = encoder(single_view_images)    # [6,512]
    class_logits = classifier(frozen_features)           # [6,10]
    linear_loss = F.cross_entropy(class_logits, batch_labels)
    linear_loss.backward(); linear_optimizer.step()
    assert not torch.equal(classifier.weight, classifier_before)
    assert all(torch.equal(value, frozen_state[name]) for name, value in encoder.state_dict().items())
    assert all(parameter.grad is None for parameter in encoder.parameters())
    print(f"Stage 2: один шаг, CE={linear_loss.item():.6f}; classifier изменился, encoder и BN — нет.")
    """)
    markdown(r"""
    Одного `requires_grad_(False)` **недостаточно**: BatchNorm в train-режиме продолжает
    обновлять buffers. Поэтому мы явно вызвали `eval()` и проверили весь state_dict.
    Также не вызываем общий `model.train()`, который вернул бы encoder в train;
    в библиотечном Encoder проекта `freeze()` защищает и от этого случая.

    В настоящей linear-стадии используйте отдельные classification-аугментации
    тренировочных изображений. Здесь deterministic single view нужен только
    для короткого проверяемого шага; test не используется.
    """)
    takeaway("Мы обновили encoder/head, затем только classifier и подтвердили заморозку весов и BatchNorm. Ни один из двух показанных loss не является оценкой качества модели на CIFAR.")
    markdown(r"""
    ### Необязательная длительная ячейка

    Следующий код ничего не обучает, пока `RUN_LONG_TRAINING=False` в начале.
    При включении он скачает полный CIFAR и запустит существующий pipeline четырёх
    методов. Это может занять много времени; quick/full и бюджеты описаны в README проекта.
    """)
    code(r"""
    if RUN_LONG_TRAINING:
        import subprocess
        if not (PROJECT_ROOT / "supcon/experiment.py").exists():
            raise FileNotFoundError("Для полного pipeline нужен репозиторий, одного notebook недостаточно.")
        subprocess.run([
            sys.executable, "-m", "scripts.train", "--mode", "full", "--method", "all",
            "--pretrain-epochs", "100", "--linear-epochs", "30", "--download",
            "--output-dir", "outputs/notebook_full",
        ], cwd=PROJECT_ROOT, check=True)
    else:
        print("Длительное обучение выключено. Основной учебный маршрут продолжается.")
    """, optional=True)

    for_section(15)
    markdown(r"""
    Сначала отделим **иллюстрацию** от **эксперимента**. У нас нет результатов
    полноценного обучения CIFAR, поэтому мы их не заполняем ожидаемыми числами.
    Есть ранее выполненный CPU smoke четырёх методов на синтетическом RGB-шуме.
    Загрузим сохранённые измерения, а не будем создавать таблицу «типичных accuracy».
    Эти 10 test-примеров не позволяют делать выводы о превосходстве метода.
    """)
    code(r"""
    smoke_path = ASSET_DIR / "smoke_comparison.json"
    assert hashlib.sha256(smoke_path.read_bytes()).hexdigest() == provenance["smoke_comparison_sha256"]
    smoke_comparison = json.loads(smoke_path.read_text())
    measured_results = smoke_comparison["results"]
    assert all(result["data_source"] == "synthetic_noise" for result in measured_results)
    show_table(["метод", "test n", "accuracy (доля)", "macro F1", "optimizer steps", "encoder train views"], [
        [result["method"], result["test"]["n_samples"], f"{result['test']['accuracy']:.3f}",
         f"{result['test']['macro_f1']:.4f}", result["budget"]["optimizer_steps"],
         result["budget"]["encoder_train_views"]] for result in measured_results])
    print("Это синтетический smoke, НЕ CIFAR accuracy.")
    print("Одинаковые splits:", smoke_comparison["same_split"],
          "одинаковый начальный encoder:", smoke_comparison["same_initial_encoder"])
    """)
    code(r"""
    method_names = [result["method"] for result in measured_results]
    trainable_views = np.array([result["budget"]["trainable_encoder_views"] for result in measured_results])
    total_views = np.array([result["budget"]["encoder_train_views"] for result in measured_results])
    fig, axis = plt.subplots(figsize=(8, 3.8))
    axis.bar(method_names, trainable_views, label="Encoder обучаем", color="#0072B2")
    axis.bar(method_names, total_views - trainable_views, bottom=trainable_views,
             label="Encoder frozen, linear stage", color="#b7dce8", hatch="//")
    for index, value in enumerate(total_views):
        axis.text(index, value + 1, str(value), ha="center", fontsize=10)
    axis.set(ylim=(0, 76), ylabel="Тренировочные views через encoder", title="Измеренный smoke-бюджет: одинаковое число views ≠ одинаковые FLOPs")
    axis.legend(fontsize=9, loc="upper right")
    plt.tight_layout(); plt.show()
    """)
    markdown(r"""
    При $P$ pretrain-эпохах и $L$ linear-эпохах в pipeline по умолчанию у CE
    $2P+L$ эпох: так совпадает число тренировочных views через encoder.
    Но encoder backward, MLP, матрица пар и число validation-проходов различны.
    Для научного сравнения нужны одинаковая архитектура и split, прозрачный бюджет,
    подбор по validation, несколько seeds и отдельная финальная test-оценка.

    ### PCA и t-SNE: как посмотреть на признаки

    512 координат трудно нарисовать. **PCA** ищет линейные направления большой дисперсии.
    **t-SNE** старается сохранять локальные соседства и зависит от seed/perplexity.
    Ни один метод не превращает картинку в доказательство качества классификации.
    Для обеих проекций используем **одни и те же 60 train-изображений** и признаки
    **случайного encoder до показанного optimizer step**, сохранённые в разделе 13.
    """)
    code(r"""
    pca = PCA(n_components=2)
    pca_coordinates = pca.fit_transform(sample_features)  # [60,512] -> [60,2]
    tsne = TSNE(n_components=2, perplexity=10, init="pca", learning_rate="auto",
                max_iter=500, method="exact", random_state=SEED)
    tsne_coordinates = tsne.fit_transform(sample_features)  # те же 60 объектов -> [60,2]
    assert np.isfinite(pca_coordinates).all() and np.isfinite(tsne_coordinates).all()
    cifar_colors = plt.get_cmap("tab10").colors
    cifar_markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    for axis, coordinates, title, prefix in zip(axes, [pca_coordinates, tsne_coordinates],
            ["PCA: случайный encoder", "t-SNE: случайный encoder"], ["PC", "t-SNE"]):
        for label in range(10):
            selected = cifar_labels == label
            axis.scatter(coordinates[selected, 0], coordinates[selected, 1], s=45,
                         color=cifar_colors[label], marker=cifar_markers[label], label=class_names[label])
        axis.set(title=title, xlabel=f"{prefix} 1", ylabel=f"{prefix} 2")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.suptitle("60 настоящих CIFAR-10 train-изображений — сеть не обучена")
    plt.tight_layout(); plt.show()
    print("PCA: доля объяснённой дисперсии двух компонент =", round(float(pca.explained_variance_ratio_.sum()), 3))
    print("t-SNE: perplexity=10 < n=60; seed=42; 500 итераций; оси не имеют единиц класса.")
    """)
    takeaway("Мы прочитали настоящие smoke-измерения и показали, как сравнивать бюджеты. PCA/t-SNE иллюстрируют инструменты анализа признаков; на необученной сети и малой выборке они не подтверждают преимущества SupCon.")

    for_section(16)
    markdown(r"""
    SupCon полезен как явная цель обучения отношений между размеченными примерами,
    но его успех зависит от условий:

    - метки определяют позитивы: ошибочная метка может задать неверные пары;
    - размер и классовый состав батча меняют число позитивов/негативов;
    - сильная аугментация должна сохранять смысл класса, что не гарантируется для любого изображения;
    - матрица пар требует $O((BV)^2)$ памяти; gradient accumulation сам по себе
      не создаёт пары между разными батчами;
    - temperature, длительность обучения и LR нужно согласовывать;
    - два этапа и два views добавляют вычисления; accuracy одного короткого запуска
      не заменяет сравнение при понятном бюджете;
    - красивые PCA/t-SNE и уменьшение loss не доказывают перенос или качество классификации.

    **Какие детали мы упростили:** ResNet-18 вместо более глубоких encoder статьи,
    маленький toy-батч, свободные 2D-векторы для геометрии, один шаг каждой стадии
    для проверки и отсутствие большого CIFAR-эксперимента.

    **Что сделали самостоятельно:** softmax/CE, норму и cosine, матрицу сходств,
    positive/negative masks, три формулы, циклы и векторизацию, градиенты,
    аугментации, компоненты сети и заморозку BatchNorm.

    > **Вывод.** Главная идея — использовать метки не только как ответ classifier,
    > но и как правило построения позитивных отношений. Разделение encoder и head,
    > корректная маска, устойчивая формула и честная оценка важнее красивой картинки.

    ### Проверки, которые прошёл основной маршрут

    Перезапустите всё ядро, чтобы повторить asserts: совпадение NumPy/PyTorch CE;
    единичные нормы; исключение диагонали; положительные индексы; равенство loop/vectorized
    и их градиентов; перестановка; единственный позитив; skip без позитивов;
    уменьшение toy-loss; формы сети; неизменность frozen encoder/BN; конечность PCA/t-SNE.
    Длительная ячейка остаётся выключенной и не считается выполненным обучением.

    ### Что попробовать дальше

    1. Изменить один угол или метку и заново проследить пары.
    2. Сравнить градиенты `out`/`in` на тех же исходных векторах.
    3. Запустить quick-проверку pipeline и затем спланировать несколько seeds на CIFAR.
    4. Только после обучения построить PCA/t-SNE признаков обученного encoder,
       сохранив одинаковые изображения и параметры проекции для сравнения.

    ### Источники и происхождение данных

    - [Supervised Contrastive Learning, Khosla et al.](https://arxiv.org/pdf/2004.11362v5), §3 и приложение.
    - [Авторская PyTorch-реализация](https://github.com/HobbitLong/SupContrast).
    - [Оригинальная страница CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html):
      Alex Krizhevsky, Vinod Nair, Geoffrey Hinton; Krizhevsky, *Learning Multiple Layers
      of Features from Tiny Images*, 2009.
    - [Зеркало uoft-cs/cifar10](https://huggingface.co/datasets/uoft-cs/cifar10), split train.
      Точные row indices, способ отбора и SHA256 — `assets/cifar10_sample.json`.
    - Smoke-измерения — `results/smoke_cpu` проекта; локальная копия для переносимости
      лежит в `assets/smoke_comparison.json`. Это исторические фактические измерения,
      они не пересоздаются и не подменяются результатами случайной сети notebook.
    """)
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3 (SupCon tutorial)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "supcon_tutorial": {"sections": 16, "long_training_default": False,
                            "asset_directory": "assets", "seed": 42},
    })
    nbf.validate(notebook)
    path = root / "notebooks/supcon_from_scratch.ipynb"
    nbf.write(notebook, path)
    print(f"Собрано {len(cells)} ячеек: {path}")


if __name__ == "__main__":
    main()
