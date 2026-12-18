"""Sifirdan cok katmanli sinir agi: NumPy disinda hicbir ML kutuphanesi yok.

Yapi: 784 -> 128 -> 64 -> 10 (tanh gizli katmanlar, softmax cikis)
Kayip: cross-entropy. Optimizasyon: mini-batch SGD + momentum.
Tum turevler elle yazilmistir (bkz. backward).
"""

import numpy as np


class Dense:
    """Tam bagli katman: y = W x + b."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        # He baslangici: tanh icin makul, gradyanlar kaybolmadan buyuk baslar.
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad: np.ndarray) -> np.ndarray:
        # grad: dL/dy. Zincir kurali ile parametre ve giris turevleri.
        self.dW = self.x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.W.T

    def step(self, lr: float, velocity: dict, momentum: float) -> None:
        for name, param, grad in (("W", self.W, self.dW), ("b", self.b, self.db)):
            v = velocity.setdefault(name, np.zeros_like(param))
            v *= momentum
            v -= lr * grad
            param += v


class Tanh:
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad * (1.0 - self.out ** 2)

    def step(self, lr: float, velocity: dict, momentum: float) -> None:
        pass


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Network:
    def __init__(self, sizes, rng: np.random.Generator):
        self.layers = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.layers.append(Dense(n_in, n_out, rng))
            # Cikis katmanindan sonra aktivasyon yok: softmax dogrudan
            # logitler uzerinde calisir, kayip doymaz.
            if i < len(sizes) - 2:
                self.layers.append(Tanh())

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def loss_and_probs(self, x: np.ndarray, y_onehot: np.ndarray):
        logits = self.forward(x)
        probs = softmax(logits)
        n = len(x)
        loss = -np.log(probs[np.arange(n), y_onehot.argmax(axis=1)] + 1e-12).mean()
        return loss, probs

    def backward(self, probs: np.ndarray, y_onehot: np.ndarray) -> None:
        # dL/dz (softmax + cross-entropy birlesimi): probs - y
        grad = (probs - y_onehot) / len(probs)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def step(self, lr: float, momentum: float) -> None:
        velocity = self.__dict__.setdefault("_velocity", {})
        for layer in self.layers:
            layer.step(lr, velocity.setdefault(id(layer), {}), momentum)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return softmax(self.forward(x)).argmax(axis=1)

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        labels = y.argmax(axis=1) if y.ndim == 2 else y
        return float((self.predict(x) == labels).mean())
