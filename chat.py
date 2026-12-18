"""lbx2 sohbet botu: kendi sinir agimizla niyet tanima ve kurallı cevaplar.

Calisma mantigi:
  1. Kurallar once calisir: matematik ifadeleri ve saat/tarih sorulari.
  2. Kalan cumle, bu projedeki `Network` ile egitilmis niyet siniflandiriciya
     gider (bag-of-words vektoru -> softmax olasiliklari).
  3. Guven yuksekse o niyetin cevaplari icinden rastgele biri secilir,
     dusukse bot bilmedigini soyleyerek durust davranir.

Ag her calistirmada kucuk veri setiyle sifirdan egitilir (bir-iki saniye).
Kullanim:
    python chat.py          # etkilesimli sohbet
    python chat.py --demo   # ornek sorularla otomatik test
"""

import argparse
import datetime as dt
import operator
import random
import re
import unicodedata

import numpy as np

from network import Network, softmax

TURKISH_MAP = str.maketrans({
    "ı": "i", "İ": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g",
    "ü": "u", "Ü": "u", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c",
})

INTENTS = {
    "selamlama": {
        "patterns": [
            "merhaba", "selam", "gunaydin", "iyi aksamlar", "iyi geceler",
            "hello", "hey", "naber", "selamun aleykum",
        ],
        "responses": [
            "Merhaba! Sana nasil yardimci olabilirim?",
            "Selam! Bir seyler sormaya hazirim.",
            "Merhaba! Bugun nasilsin?",
        ],
    },
    "nasil_gidiyor": {
        "patterns": [
            "nasilsin", "naber", "ne haber", "iyi misin", "keyifler nasil",
            "nasilsin sen", "iyi gunler nasil gidiyor",
        ],
        "responses": [
            "Iyiyim, tesekkur ederim! Sen nasilsin?",
            "Hesaplarim sicak sicak calisiyor, iyiyim. Sen?",
            "Cok iyiyim! Senin keyifler nasil?",
        ],
    },
    "isim": {
        "patterns": [
            "adin ne", "ismin ne", "sen kimsin", "sen nesin", "kimsin sen",
            "adiniz ne", "kendini tanit", "ne yapıyorsun sen",
        ],
        "responses": [
            "Ben lbx2! Sifirdan yazilmis bir sinir agiyla calisan kucuk bir sohbet botuyum.",
            "Adim lbx2. Icimde NumPy ile yazilmis, niyet siniflandiran bir ag var.",
            "Ben lbx2: kural ve sinir agi karisimi, tamamen sifirdan yazilmis bir bot.",
        ],
    },
    "yetenekler": {
        "patterns": [
            "neler yapabilirsin", "ne yapabilirsin", "yeteneklerin ne",
            "neleri bilirsin", "ne sormaliyim", "yardim", "komutlar",
            "hangi sorulara cevap verirsin", "yapabildiklerin",
        ],
        "responses": [
            "Sunlari yapabilirim: selamlasma, nasilsin sorusu, adimi soyleme, "
            "saat ve tarih, dort islem matematigi, basit espriler ve "
            "bilmedigimde durust olmayi. Mesela: '3 arti 5 kac eder' diyebilirsin.",
            "Saat kac, bugun ayin kaci, 12 carpi 7 kac eder gibi sorulara "
            "cevap veririm; selamlasabilirim ve kendimi tanitabilirim. "
            "Bilmedigim seyleri de bilmedigimi soylerim.",
        ],
    },
    "tesekkur": {
        "patterns": [
            "tesekkur", "tesekkurler", "sagol", "cok sagol", "eyvallah",
            "teşekkürler", "sağ ol", "mersi",
        ],
        "responses": [
            "Rica ederim!",
            "Ne demek, her zaman!",
            "Bisey degil! Baska bir soru var mi?",
        ],
    },
    "vedalasma": {
        "patterns": [
            "gorusuruz", "hoscakal", "bay bay", "iyi geceler olsun",
            "kapatiyorum", "cikyorum", "kapat", "güle güle",
        ],
        "responses": [
            "Gorusuruz! Iyi gunler.",
            "Hoscakal! Yine beklerim.",
            "Bay bay! Kendine iyi bak.",
        ],
    },
    "espri": {
        "patterns": [
            "saka yap", "espri yap", "komik bisey soyle", "guldur beni",
            "fikra anlat", "bi saka", "bir şaka yap",
        ],
        "responses": [
            "Sinir agim bir saka ogrendi ama hicbirini hatirlamiyor... "
            "Belli ki hafizasi da ogrenmis!",
            "Ben eksi isaretli bir agim; ama ruh halim hep pozitif!",
            "Iki sinir agi karsilasmis. Biri demis: 'Sen overfit olmussun "
            "cunku hic yeni kimseyle konusmuyorsun.'",
            "Matematik kitabi neden uzgunmus? Cunku cok fazla problemi varmis!",
        ],
    },
    "kaynak": {
        "patterns": [
            "nasil calisiyorsun", "icerde ne var", "hangi algoritma",
            "yapay zeka misin", "gercek yapay zeka misin", "hangi model",
            "chatgpt mi sensin", "hangisi seni yapti", "nasil ogrendin",
        ],
        "responses": [
            "Icerimde bag-of-words vektorlerini siniflandiran, NumPy ile "
            "sifirdan yazilmis kucuk bir ileri beslemeli ag var. "
            "Backpropagation'u bile elle yazdik!",
            "ChatGPT falan degilim: 784 piksellik kuzenimin akrabasiyim. "
            "Niyet siniflandirmasi yapan kucuk bir ag + bir kac kural.",
        ],
    },
}

FALLBACKS = [
    "Bunu bilmiyorum, durust olayim. 'neler yapabilirsin' diye sorabilirsin.",
    "Bu soruya su an cevap veremiyorum; icimdeki ag bu niyeti ogrenmemis.",
    "Anlamadim. Saat, tarih, matematik veya selamlasma deneyebilirsin.",
]

MATH_WORDS = {
    "arti": "+", "ekle": "+", "topla": "+", "plus": "+",
    "eksi": "-", "cikar": "-", "minus": "-",
    "carpi": "*", "kere": "*", "ile carp": "*", "carpim": "*", "times": "*",
    "bolu": "/", "bole": "/", " divided by ": "/",
    "us": "**", "kuvvet": "**",
}

MATH_OPS = {
    operator.add: "+", operator.sub: "-", operator.mul: "*",
    operator.truediv: "/", operator.pow: "**",
}

MATH_RE = re.compile(r"^\s*[\d\s+\-*/().,%^]+\s*$")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(TURKISH_MAP)
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", normalize(text))


def build_vocabulary(patterns: list) -> list:
    vocab = sorted({token for pattern in patterns for token in tokenize(pattern)})
    return vocab


def bag_of_words(text: str, vocab: list) -> np.ndarray:
    tokens = set(tokenize(text))
    return np.array([1.0 if word in tokens else 0.0 for word in vocab])


def try_math(text: str):
    """'3 arti 5 kac eder' gibi ifadeleri cozer, degilse None doner."""
    lowered = normalize(text)
    if not any(word in lowered for word in ("kac", "kacar", "hesapla", "=")):
        return None
    for word, symbol in MATH_WORDS.items():
        lowered = lowered.replace(word, f" {symbol} ")
    lowered = lowered.replace("^", "**").replace(",", ".").replace("%", "")
    expression = lowered.replace("kac eder", "").replace("kac", "").replace("eder", "")
    expression = expression.replace("hesapla", "").replace("?", "").strip()
    if not expression or not MATH_RE.match(expression):
        return None
    try:
        result = eval(expression, {"__builtins__": {}}, {})  # kullanicidan geldi ama girdi MATH_RE ile filtreli
    except Exception:
        return None
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


WEEKDAYS = ["Pazartesi", "Sali", "Carsamba", "Persembe", "Cuma", "Cumartesi", "Pazar"]


def try_time_date(text: str):
    lowered = normalize(text)
    now = dt.datetime.now()
    if "saat" in lowered and "kac" in lowered:
        return f"Su an saat {now.strftime('%H:%M')}."
    if any(word in lowered for word in ("tarih", "ayin kaci", "gunlerden", "bugun gunlerden")):
        return (f"Bugun {now.day} {now.month} {now.year}, "
                f"{WEEKDAYS[now.weekday()]}.")
    if "yil" in lowered and "kac" in lowered:
        return f"Su an {now.year} yilindayiz."
    return None


class ChatBot:
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.intent_names = sorted(INTENTS)
        patterns = [p for name in self.intent_names for p in INTENTS[name]["patterns"]]
        self.vocab = build_vocabulary(patterns)
        self._train(seed)

    def _train(self, seed: int) -> None:
        x, y = [], []
        for label, name in enumerate(self.intent_names):
            for pattern in INTENTS[name]["patterns"]:
                x.append(bag_of_words(pattern, self.vocab))
                one_hot = np.zeros(len(self.intent_names))
                one_hot[label] = 1.0
                y.append(one_hot)
        x, y = np.array(x), np.array(y)

        np_rng = np.random.default_rng(seed)
        self.net = Network([len(self.vocab), 16, len(self.intent_names)], np_rng)
        for _ in range(400):
            order = np_rng.permutation(len(x))
            for start in range(0, len(x), 16):
                batch = order[start:start + 16]
                loss, probs = self.net.loss_and_probs(x[batch], y[batch])
                self.net.backward(probs, y[batch])
                self.net.step(0.1, 0.9)

    def classify(self, text: str):
        logits = self.net.forward(bag_of_words(text, self.vocab).reshape(1, -1))[0]
        probs = softmax(logits.reshape(1, -1))[0]
        best = int(probs.argmax())
        return self.intent_names[best], float(probs[best])

    def answer(self, text: str) -> str:
        math_result = try_math(text)
        if math_result:
            return f"Sonuc: {math_result}"

        time_result = try_time_date(text)
        if time_result:
            return time_result

        intent, confidence = self.classify(text)
        if confidence < 0.5:
            return self.rng.choice(FALLBACKS)
        return self.rng.choice(INTENTS[intent]["responses"])

    def demo(self) -> None:
        questions = [
            "merhaba", "adin ne", "nasilsin", "saat kac", "bugun gunlerden ne",
            "12 carpi 7 kac eder", "144 bolu 12 kac eder",
            "neler yapabilirsin", "bana bir saka yap", "nasil calisiyorsun",
            "tesekkur ederim", "istanbulda nerede yemek yiyorum",
        ]
        print("--- demo ---")
        for question in questions:
            print(f"Sen : {question}")
            print(f"lbx2: {self.answer(question)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="lbx2 sohbet botu")
    parser.add_argument("--demo", action="store_true", help="ornek sorularla calistir")
    args = parser.parse_args()

    print("lbx2 egitiliyor...")
    bot = ChatBot()
    print("Hazir! (cikmak icin 'kapat' yazin)\n")

    if args.demo:
        bot.demo()
        return

    while True:
        try:
            user_input = input("Sen : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nlbx2: Gorusuruz!")
            break
        if not user_input:
            continue
        reply = bot.answer(user_input)
        print(f"lbx2: {reply}")
        if normalize(user_input) in ("kapat", "cik", "cikis", "görüşürüz", "hoscakal"):
            break


if __name__ == "__main__":
    main()
