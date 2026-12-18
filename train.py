"""Sinir agini MNIST uzerinde egitir ve test dogrulugunu raporlar.

Kullanim:
    python train.py                     # varsayilan ayarlarla
    python train.py --epochs 20 --lr 0.1
"""

import argparse
import time
from pathlib import Path

import numpy as np

from mnist import load
from network import Network

DATA_DIR = Path(__file__).resolve().parent / "data"


def batch_iterator(n: int, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sifirdan sinir agi ile MNIST egitimi")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    args = parser.parse_args()

    print("Veri yukleniyor...")
    x_train, y_train, x_val, y_val, x_test, y_test = load(DATA_DIR)
    print(f"Egitim: {len(x_train)}  Dogrulama: {len(x_val)}  Test: {len(x_test)}")

    rng = np.random.default_rng(42)
    net = Network([784, *args.hidden, 10], rng)

    best_val = 0.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        losses = []
        for batch in batch_iterator(len(x_train), args.batch_size, rng):
            xb, yb = x_train[batch], y_train[batch]
            loss, probs = net.loss_and_probs(xb, yb)
            losses.append(loss)
            net.backward(probs, yb)
            net.step(args.lr, args.momentum)

        val_acc = net.accuracy(x_val, y_val)
        marker = ""
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            marker = "  <- en iyi"
        print(
            f"Epok {epoch:2d}/{args.epochs}  "
            f"kayip {np.mean(losses):.4f}  "
            f"dogrulama dogrulugu {val_acc:.4f}{marker}  "
            f"({time.time() - start:.1f}s)"
        )

    test_acc = net.accuracy(x_test, y_test)
    print(f"\nEn iyi dogrulama: {best_val:.4f} (epok {best_epoch})")
    print(f"Test dogrulugu: {test_acc:.4f} ({test_acc * 100:.2f}%)")


if __name__ == "__main__":
    main()
