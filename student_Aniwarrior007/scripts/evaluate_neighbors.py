"""kNN и примеры соседей для сохранённого encoder: --run-dir outputs/<run>."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from supcon.checkpoint import load_checkpoint, write_json
from supcon.data import CIFAR_STATS, TransformedSubset, build_transforms
from supcon.experiment import SyntheticImages
from supcon.models import Encoder
from supcon.neighbors import (classification_metrics, collect_features, nearest_neighbors,
                              predict_knn, select_k_on_validation)
from supcon.training import select_device


def validate_evaluation_split(split, train_size, test_size):
    """Bank и validation состоят из разных исходных train-изображений."""
    for name, size in [("train_indices", train_size), ("validation_indices", train_size),
                       ("test_indices", test_size)]:
        indices = split[name]
        if (not indices or len(set(indices)) != len(indices)
                or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= size for i in indices)):
            raise ValueError(f"Invalid or duplicate indices in {name}")
    if set(split["train_indices"]) & set(split["validation_indices"]):
        raise ValueError("Training bank overlaps validation")


def build_evaluation_loaders(config, split, *, batch_size=128, download=False):
    dataset = config["dataset"]
    classes = CIFAR_STATS[dataset]["num_classes"]
    if config["mode"] == "smoke":
        train_size = (config.get("train_samples") or 2 * classes) + (config.get("validation_samples") or classes)
        train = SyntheticImages(train_size, classes)
        test = SyntheticImages(config.get("test_samples") or classes, classes, offset=1_000_000)
    else:
        dataset_class = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
        train = dataset_class(config["data_dir"], train=True, transform=None, download=download)
        test = dataset_class(config["data_dir"], train=False, transform=None, download=download)
    validate_evaluation_split(split, len(train), len(test))
    transform = build_transforms("eval", dataset)
    subsets = {"bank": TransformedSubset(train, split["train_indices"], transform),
               "validation": TransformedSubset(train, split["validation_indices"], transform),
               "test": TransformedSubset(test, split["test_indices"], transform)}
    loaders = {name: DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
               for name, subset in subsets.items()}
    return loaders, train, test


def plot_retrieval(path, queries, bank, raw_train, raw_test, split, *, synthetic=False,
                   encoder_label="encoder после обучения"):
    import matplotlib.pyplot as plt

    count = min(3, len(queries))
    k = min(5, len(bank))
    similarities, indices = nearest_neighbors(queries[:count], bank, k)
    names = getattr(raw_train, "classes", [str(i) for i in range(100)])
    fig, axes = plt.subplots(count, k + 1, figsize=(2.0 * (k + 1), 2.2 * count), squeeze=False)
    for row in range(count):
        image, label = raw_test[split["test_indices"][row]]
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Запрос: {names[label]}", fontsize=9)
        for column, bank_index in enumerate(indices[row].tolist(), start=1):
            image, label = raw_train[split["train_indices"][bank_index]]
            axes[row, column].imshow(image)
            axes[row, column].set_title(f"{names[label]}\ncos={similarities[row, column-1]:.3f}", fontsize=9)
        for axis in axes[row]:
            axis.axis("off")
    source = "синтетический smoke" if synthetic else "CIFAR"
    fig.suptitle(f"Соседи test → train: {encoder_label}\n{source}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def initial_retrieval_features(config, loaders, device):
    """Тот же train-bank и первые три test-запроса, случайный encoder.

    Это иллюстрация соседей, без подбора k или вычисления test-метрик.
    Создание модели и итерации loaders не меняют внешний CPU RNG.
    """
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["seed"])
        encoder = Encoder(config["backbone"], normalize_features=config.get("normalize_encoder", True))
        encoder.to(device).freeze()
        bank, _ = collect_features(encoder, loaders["bank"], device)
        queries = Subset(loaders["test"].dataset, range(min(3, len(loaders["test"].dataset))))
        query_loader = DataLoader(queries, batch_size=3, shuffle=False, num_workers=0)
        query_features, _ = collect_features(encoder, query_loader, device)
    return bank, query_features


def run_evaluation(run_dir, *, output_dir=None, candidates=(1, 3, 5), device="cpu",
                   batch_size=128, download=False, data_dir=None, compare_initial=False):
    run_dir = Path(run_dir)
    output = Path(output_dir) if output_dir else run_dir / "neighbors"
    if (output / "metrics.json").exists():
        raise FileExistsError("Choose a new output directory to avoid repeating the final test")
    payload = load_checkpoint(run_dir / "best.pt")
    config = dict(payload["config"])
    torch.set_num_threads(config.get("num_threads", 1))
    if data_dir is not None:
        config["data_dir"] = str(data_dir)
    split = json.loads((run_dir / "split.json").read_text())
    device = select_device(device)
    encoder = Encoder(config["backbone"], normalize_features=config.get("normalize_encoder", True))
    encoder.load_state_dict({name.removeprefix("encoder."): tensor for name, tensor in payload["model"].items()
                             if name.startswith("encoder.")})
    encoder.to(device).freeze()
    loaders, raw_train, raw_test = build_evaluation_loaders(config, split, batch_size=batch_size, download=download)
    bank, bank_labels = collect_features(encoder, loaders["bank"], device)
    validation, validation_labels = collect_features(encoder, loaders["validation"], device)
    classes = CIFAR_STATS[config["dataset"]]["num_classes"]
    selected_k, validation_results = select_k_on_validation(
        bank, bank_labels, validation, validation_labels, candidates, classes)
    # Test впервые извлекается после выбора k. Его метрики не участвуют в выборе.
    test, test_labels = collect_features(encoder, loaders["test"], device)
    predictions = predict_knn(test, bank, bank_labels, selected_k)
    result = {"method": "cosine_knn", "selected_k": selected_k,
              "data_source": split["source"], "bank_samples": len(bank),
              "validation": validation_results, "test": classification_metrics(test_labels, predictions, classes)}
    if compare_initial:
        result["initial_comparison"] = {"query_samples": min(3, len(test)),
            "same_train_bank": True, "seed": config["seed"],
            "purpose": "Illustration only; initial encoder has no test metrics or hyperparameter selection"}
    linear_metrics = run_dir / "metrics.json"
    if linear_metrics.exists():
        result["saved_linear_test"] = json.loads(linear_metrics.read_text())["test"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {"checkpoint": str(run_dir / "best.pt"), "dataset_config": config,
                                       "candidates": list(candidates), "device": str(device),
                                       "compare_initial": compare_initial,
                                       "bank_transform": "eval", "selection": "validation_accuracy_then_smallest_k"})
    write_json(output / "metrics.json", result)
    plot_retrieval(output / "neighbors.png", test, bank, raw_train, raw_test, split,
                   synthetic=config["mode"] == "smoke")
    if compare_initial:
        initial_bank, initial_queries = initial_retrieval_features(config, loaders, device)
        plot_retrieval(output / "neighbors_initial.png", initial_queries, initial_bank,
                       raw_train, raw_test, split, synthetic=config["mode"] == "smoke",
                       encoder_label="случайный encoder до обучения")
    return result


def main():
    parser = argparse.ArgumentParser(description="Оценка encoder через cosine kNN")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--data-dir")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--compare-initial", action="store_true",
                        help="Показать соседей тех же запросов до обучения, без дополнительных test-метрик")
    options = vars(parser.parse_args())
    options["candidates"] = options.pop("k")
    result = run_evaluation(**options)
    print(f"Источник: {result['data_source']}; train-bank: {result['bank_samples']}")
    print(f"Выбрано k={result['selected_k']} по validation accuracy")
    print(f"Test accuracy={result['test']['accuracy']:.6f}, macro F1={result['test']['macro_f1']:.6f}")
    print("Полные метрики и neighbors.png:", options["output_dir"] or str(Path(options["run_dir"]) / "neighbors"))


if __name__ == "__main__":
    main()
