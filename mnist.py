"""MNIST veri setini IDX formatindan yukleyen ve hazirlayan yardimcilar.

IDX dosya bicimi (big-endian):
  images: [magic=2051][count][rows][cols][pixels...]
  labels: [magic=2049][count][labels...]
"""

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]

FILES = {
    "train-images-idx3-ubyte.gz": "train_images",
    "train-labels-idx1-ubyte.gz": "train_labels",
    "t10k-images-idx3-ubyte.gz": "test_images",
    "t10k-labels-idx1-ubyte.gz": "test_labels",
}


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = data_dir / name
        if path.exists() and path.stat().st_size > 0:
            continue
        last_error = None
        for mirror in MIRRORS:
            try:
                print(f"Indiriliyor: {mirror}{name}")
                urllib.request.urlretrieve(mirror + name, path)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
        if last_error is not None:
            raise RuntimeError(f"{name} indirilemedi: {last_error}")


def _read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, count, rows, cols = struct.unpack(">IIII", fh.read(16))
        assert magic == 2051, f"Beklenmeyen magic: {magic}"
        pixels = np.frombuffer(fh.read(), dtype=np.uint8)
    return pixels.reshape(count, rows * cols)


def _read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, count = struct.unpack(">II", fh.read(8))
        assert magic == 2049, f"Beklenmeyen magic: {magic}"
        labels = np.frombuffer(fh.read(), dtype=np.uint8)
    assert len(labels) == count
    return labels


def load(data_dir: Path):
    """(X_train, y_train, X_test, y_test) dondurur.

    Goruntuler [0, 1] araligina olceklenir, etiketler one-hot vektorlere
    cevrilir. Egitim verisinin son 5000 ornegi dogrulama icin ayrilir.
    """
    download(data_dir)
    x_train_full = _read_images(data_dir / "train-images-idx3-ubyte.gz").astype(np.float64) / 255.0
    y_train_full = _read_labels(data_dir / "train-labels-idx1-ubyte.gz")
    x_test = _read_images(data_dir / "t10k-images-idx3-ubyte.gz").astype(np.float64) / 255.0
    y_test = _read_labels(data_dir / "t10k-labels-idx1-ubyte.gz")

    one_hot = np.zeros((len(y_train_full), 10))
    one_hot[np.arange(len(y_train_full)), y_train_full] = 1.0

    return x_train_full[:-5000], one_hot[:-5000], x_train_full[-5000:], one_hot[-5000:], x_test, y_test
