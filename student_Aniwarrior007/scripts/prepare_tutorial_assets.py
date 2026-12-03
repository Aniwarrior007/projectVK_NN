"""Необязательная сетевая подготовка маленьких иллюстраций; notebook работает офлайн.

Используются JPEG-превью train CIFAR-10 из Dataset Viewer uoft-cs/cifar10.
Это иллюстрации, не исходные пиксели для воспроизведения CIFAR-бенчмарка.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image


def download(url):
    return subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                           "--max-time", "30", url], check=True, stdout=subprocess.PIPE).stdout


def main():
    root = Path(__file__).resolve().parents[1]
    assets = root / "notebooks/assets"
    assets.mkdir(parents=True, exist_ok=True)
    api_url = ("https://datasets-server.huggingface.co/rows?dataset=uoft-cs%2Fcifar10"
               "&config=plain_text&split=train&offset=0&length=100")
    response = json.loads(download(api_url))
    class_names = next(feature["type"]["names"] for feature in response["features"] if feature["name"] == "label")
    selected = []
    for label in range(10):
        matches = [row for row in response["rows"] if row["row"]["label"] == label][:6]
        if len(matches) != 6:
            raise ValueError("Not enough examples per class in the requested source window")
        selected.extend(matches)

    def load_image(row):
        source = row["row"]["img"]["src"]
        if urlparse(source).hostname != "datasets-server.huggingface.co":
            raise ValueError("Unexpected image host")
        content = download(source)
        image = Image.open(BytesIO(content)).convert("RGB")
        if image.size != (32, 32):
            raise ValueError("Expected a 32x32 CIFAR preview")
        return np.asarray(image), {"row_index": row["row_idx"], "label": row["row"]["label"],
                                  "viewer_asset_path": urlparse(source).path,
                                  "download_sha256": hashlib.sha256(content).hexdigest()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        downloaded = list(pool.map(load_image, selected))
    sample = assets / "cifar10_train_sample.npz"
    np.savez_compressed(sample, images=np.stack([item[0] for item in downloaded]),
                        labels=np.asarray([row["row"]["label"] for row in selected], dtype=np.int64),
                        row_indices=np.asarray([row["row_idx"] for row in selected], dtype=np.int64),
                        class_names=np.asarray(class_names))
    comparison = assets / "cifar10_comparison.json"
    comparison_source = "results/dec03_cpu/batches_cifar/comparison.json"
    shutil.copyfile(root / comparison_source, comparison)
    metadata = {"dataset_url": "https://huggingface.co/datasets/uoft-cs/cifar10",
                "original_dataset_url": "https://www.cs.toronto.edu/~kriz/cifar.html",
                "api_url": api_url, "split": "train", "config": "plain_text",
                "retrieved_on": str(datetime.now(ZoneInfo("Europe/Moscow")).date()),
                "selection": "First 6 examples per class among mirror train rows 0..99; grouped by class",
                "image_encoding": "Decoded Dataset Viewer JPEG previews; not pixel-identical benchmark originals",
                "usage": "Teaching figures and untrained-feature projection only; not CIFAR evaluation",
                "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
                "comparison_source": comparison_source,
                "cifar10_comparison_sha256": hashlib.sha256(comparison.read_bytes()).hexdigest(),
                "samples": [item[1] for item in downloaded]}
    (assets / "cifar10_sample.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print("Сохранено 60 настоящих CIFAR-10 train-превью:", sample)
    print("SHA256:", metadata["sample_sha256"])


if __name__ == "__main__":
    main()
