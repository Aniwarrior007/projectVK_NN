"""Скачать оригинал ТОЛЬКО для сверки: python -m scripts.fetch_author_reference.

Требуется сеть и системный curl. Исходник не входит в код пакета и Git;
фиксированный commit и SHA256 берём из docs/author_reference.json.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "docs/author_reference.json").read_text())
    destination = root / "outputs/reference"
    destination.mkdir(parents=True, exist_ok=True)
    artifacts = [("author_losses.py", metadata["url"], metadata["sha256"]),
                 ("author_LICENSE", metadata["license_url"], metadata["license_sha256"])]
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        for name, url, expected in artifacts:
            downloaded = Path(temporary) / name
            subprocess.run([
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--max-time", "60", url, "--output", str(downloaded),
            ], check=True)
            if hashlib.sha256(downloaded.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"SHA256 mismatch: {name}")
        for name, _, _ in artifacts:
            (Path(temporary) / name).replace(destination / name)
    print(f"Авторский loss и исходная LICENSE: {destination}")
    print(f"Commit: {metadata['commit']}")


if __name__ == "__main__":
    main()
