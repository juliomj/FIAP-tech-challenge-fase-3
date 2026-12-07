"""Corpus sintético determinístico para testes (sem dados clínicos)."""

from dataclasses import dataclass

import numpy as np

LABEL_NAMES = {
    1: "neoplasms",
    2: "digestive system diseases",
    3: "nervous system diseases",
    4: "cardiovascular diseases",
    5: "general pathological conditions",
}
GOLDEN_TEXTS = (
    "c0term1 c0term2 common1 common2 c0term3 http://x.org <b>c0term4</b> 12.5",
    "Café c1term1 c1term2 common3 il-6 p53 c1term5",
    "c2term1 c2term2 c2term3 common9",
    "c3term1 c3term2 common4 c3term7",
    "c4term1 common5 common6 c4term3",
)
CLEANING_CASES = (
    "Café-induced ULCER &amp; bleeding (p &lt; 0.05) in 45 adults; IL-6 and p53 rose 12,5%.",
    "See https://example.org/a?b=1 or www.site.com, mail me@x.com <i>now</i>.",
    "Ligature ﬁbrosis, µg/mL, ±5 mmHg — naïve résumé -- - dashes-",
    "   \n\t spaced   out\u00a0text  ",
    "COVID-19, 5-FU and 2019-nCoV; values 1.5, 2,000 and 3.",
    "",
)


@dataclass(frozen=True)
class Corpus:
    train_texts: list[str]
    train_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]


def _generate(sizes: list[int], seed: int) -> tuple[list[str], list[int]]:
    rng = np.random.default_rng(seed)
    common = [f"common{i}" for i in range(80)]
    class_terms = [[f"c{k}term{i}" for i in range(40)] for k in range(5)]
    texts, labels = [], []
    for k, n in enumerate(sizes):
        for _ in range(n):
            words = []
            for _ in range(70):
                r = rng.random()
                if r < 0.12:
                    words.append(str(rng.choice(class_terms[k])))
                elif r < 0.22:
                    words.append(str(rng.choice(class_terms[int(rng.integers(5))])))
                else:
                    words.append(str(rng.choice(common)))
            texts.append(" ".join(words) + f" id{int(rng.integers(1_000_000_000))}.")
            labels.append(k + 1)
    order = rng.permutation(len(texts))
    return [texts[i] for i in order], [labels[i] for i in order]


def make_corpus() -> Corpus:
    train = _generate([300, 150, 190, 300, 480], seed=1)
    test = _generate([75, 37, 47, 75, 120], seed=2)
    return Corpus(train[0], train[1], test[0], test[1])
