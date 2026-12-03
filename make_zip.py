"""Собирает project_files.zip с корректной структурой"""
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGING = ROOT / "_staging"
ZIP_PATH = ROOT / "project_files.zip"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "data", "outputs")

if STAGING.exists():
    shutil.rmtree(STAGING)
STAGING.mkdir()

shutil.copytree(ROOT / "student_Aniwarrior007" / "supcon",
                STAGING / "student_Aniwarrior007" / "supcon",
                ignore=IGNORE)

shutil.copytree(ROOT / "student_kryyloves",
                STAGING / "student_kryyloves",
                ignore=IGNORE)

if ZIP_PATH.exists():
    ZIP_PATH.unlink()

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(STAGING.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(STAGING).as_posix())

shutil.rmtree(STAGING)

with zipfile.ZipFile(ZIP_PATH) as zf:
    for name in zf.namelist():
        print(name)
