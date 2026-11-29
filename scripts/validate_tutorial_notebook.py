"""Исполнить notebook с чистого ядра, сохранить outputs и HTML для визуальной QA."""

import ast
import base64
import json
import os
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/supcon_from_scratch.ipynb"
    output = root / "outputs/notebook"
    output.mkdir(parents=True, exist_ok=True)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ["MPLCONFIGDIR"] = str(output / "matplotlib_cache")
    for name, directory in [("IPYTHONDIR", "ipython"), ("JUPYTER_RUNTIME_DIR", "runtime")]:
        (output / directory).mkdir(exist_ok=True)
        os.environ[name] = str(output / directory)
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    flags = [node.value.value for cell in notebook.cells if cell.cell_type == "code"
             for node in ast.parse(cell.source).body
             if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
             and any(isinstance(target, ast.Name) and target.id == "RUN_LONG_TRAINING" for target in node.targets)]
    if flags != [False]:
        raise ValueError("Validation runs only the fast path: set RUN_LONG_TRAINING=False")
    started = time.perf_counter()
    client = NotebookClient(notebook, timeout=180, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    nbformat.write(notebook, path)
    image_count, code_count = 0, 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        code_count += 1
        if cell.execution_count is None:
            raise AssertionError(f"Cell {index} was not executed")
        for result in cell.outputs:
            if result.output_type == "error":
                raise AssertionError(f"Error in cell {index}")
            data = result.get("data", {})
            if "image/png" in data:
                (output / f"figure_{image_count:02d}_cell_{index:03d}.png").write_bytes(base64.b64decode(data["image/png"]))
                image_count += 1
    # basic включает сохранённые outputs; HTML остаётся только локальным preview для QA.
    exporter = HTMLExporter(template_name="lab")
    body, _ = exporter.from_notebook_node(notebook)
    (output / "supcon_from_scratch.html").write_text(body)
    report = {"notebook": str(path.relative_to(root)), "cells": len(notebook.cells),
              "code_cells_executed": code_count, "png_figures": image_count,
              "errors": 0, "seconds": time.perf_counter() - started,
              "long_training_enabled": False, "python_executor": sys.version.split()[0]}
    (output / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
