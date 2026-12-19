"""Run every model on a tiny random-image dataset to check the pipeline end to end.

    python -m src.smoke_test
"""
import os
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

from src.data import MOLES_CLASSES
from src.train import main

PER_CLASS = 4


def make_fake_data(root):
    rng = np.random.default_rng(0)

    def img(path, h, w):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path)

    for split in ["train", "test"]:
        rows = []
        for cls in MOLES_CLASSES:
            for i in range(PER_CLASS):
                name = f"{cls}_{i}.jpg"
                img(os.path.join(root, "moles", split, name), 100, 130)
                rows.append({"imagine": name, "diagnostic": cls})
        pd.DataFrame(rows).to_csv(os.path.join(root, "moles", f"{split}.csv"), index=False)

    for split in ["train", "val"]:
        rows = []
        for label in range(1, 8):
            for i in range(PER_CLASS):
                rel = f"images/{split}/{label}_{i}.jpg"
                img(os.path.join(root, "faces", rel), 100, 100)
                rows.append({"path": rel, "label": label})
        pd.DataFrame(rows).to_csv(os.path.join(root, "faces", f"{split}.csv"), index=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        make_fake_data(root)
        for model in ["mlp", "cnn", "resnet18"]:
            for dataset in ["moles", "faces"]:
                acc, f1 = main(["--model", model, "--dataset", dataset, "--data-root", root,
                                "--out-dir", os.path.join(root, "results"), "--epochs", "2",
                                "--batch-size", "8", "--no-pretrained"])
                assert 0.0 <= acc <= 1.0 and 0.0 <= f1 <= 1.0
                assert os.path.exists(os.path.join(root, "results", f"{dataset}_{model}.pt"))
    print("Smoke test passed: all 6 model/dataset combinations trained, evaluated and saved.")
