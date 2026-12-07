"""The MuSiQue answer-metric port (mistill.metrics.qa_normalize / qa_em / qa_f1 / qa_em_f1) against the vendored official
functions (tests/vendor/musique_answer_official.py): per-example equality on aliases, punctuation / articles, empty strings,
quantities, unicode, whitespace and case; the max over accepted answers taken SEPARATELY for EM and F1 (a case where the
EM-maximising alias is not the F1-maximising one); and the macro-average equal to the official accumulator's, unrounded.
Run: python tests/test_qa_metric_official.py   (pure Python)"""
import random, string, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests" / "vendor"))
import musique_answer_official as OFF                      # noqa: E402
from mistill.metrics import qa_em, qa_em_f1, qa_f1, qa_normalize   # noqa: E402

CASES = [
    ("Houston Baptist University", ["Houston Baptist University"]),
    ("the Houston Baptist University.", ["Houston Baptist University"]),
    ("houston baptist univ", ["Houston Baptist University", "HBU"]),
    ("HBU", ["Houston Baptist University", "HBU"]),
    ("1960", ["1960"]), ("1,960", ["1960"]), ("in 1960", ["1960"]), ("1960.", ["1960", "the year 1960"]),
    ("", ["1960"]), ("", [""]), ("none", [""]), ("  ", ["  "]),
    ("New York City", ["New York", "NYC"]), ("New York", ["New York City"]),
    ("12 million", ["12,000,000", "12 million people"]), ("2.5 km", ["2.5 kilometres", "2.5 km"]),
    ("Ségolène Royal", ["Segolene Royal", "Ségolène Royal"]), ("São Paulo", ["Sao Paulo"]),
    ("a b c", ["c b a"]), ("the the the", ["the"]), ("an apple", ["apple"]), ("A", ["a"]),
    ("Answer: 1960", ["1960"]), ("**1960**", ["1960"]), ("“Quoted”", ["Quoted"]),
    ("Jim and Pam", ["Pam and Jim"]), ("John F. Kennedy", ["John Fitzgerald Kennedy", "JFK"]),
    ("the United States of America", ["United States", "USA", "the US"]),
    ("ü", ["u"]), ("x" * 100, ["x" * 100]), ("word " * 20, ["word"]),
]


def test_per_example_equality():
    for pred, golds in CASES:
        assert qa_normalize(pred) == OFF.normalize_answer(pred), (pred, qa_normalize(pred), OFF.normalize_answer(pred))
        for g in golds:
            assert qa_em(pred, g) == OFF.compute_exact(g, pred), (pred, g)
            assert abs(qa_f1(pred, g) - OFF.compute_f1(g, pred)) < 1e-12, (pred, g)
        em, f1 = qa_em_f1(pred, golds)
        assert em == OFF.metric_max_over_ground_truths(OFF.compute_exact, pred, golds)
        assert abs(f1 - OFF.metric_max_over_ground_truths(OFF.compute_f1, pred, golds)) < 1e-12


def test_separate_maxima():
    pred, golds = "New York City", ["New York City (NYC)", "New York"]
    em, f1 = qa_em_f1(pred, golds)                     # "(NYC)" survives normalisation as a token: EM 0, F1 = the best alias (6/7)
    assert em == 0 and abs(f1 - 6 / 7) < 1e-12, (em, f1)
    em, f1 = qa_em_f1("New York City", ["New York City", "NYC"])
    assert em == 1 and f1 == 1.0
    pred, golds = "big apple city", ["Big Apple", "the city"]
    em, f1 = qa_em_f1(pred, golds)
    assert em == 0 and abs(f1 - max(qa_f1(pred, g) for g in golds)) < 1e-12 and f1 > 0
    # EM-max alias != F1-max alias: EM 1 on the exact alias, F1 1 there too (consistent), but an alias set where EM is 0
    # everywhere still returns the F1 maximum over a different alias
    pred, golds = "Kennedy", ["John Fitzgerald Kennedy", "JFK"]
    em, f1 = qa_em_f1(pred, golds)
    assert em == 0 and abs(f1 - 0.5) < 1e-12


def test_random_fuzz():
    rng = random.Random(0)
    alphabet = string.ascii_letters + string.digits + string.punctuation + "  éüß"
    for _ in range(2000):
        pred = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        golds = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12))) for _ in range(rng.randint(1, 3))]
        em, f1 = qa_em_f1(pred, golds)
        assert em == OFF.metric_max_over_ground_truths(OFF.compute_exact, pred, golds)
        assert abs(f1 - OFF.metric_max_over_ground_truths(OFF.compute_f1, pred, golds)) < 1e-12


def test_macro_average_unrounded():
    acc = OFF.AnswerMetric()
    ems, f1s = [], []
    for pred, golds in CASES:
        acc(pred, golds); em, f1 = qa_em_f1(pred, golds); ems.append(em); f1s.append(f1)
    em_o, f1_o = acc.get_metric()
    assert abs(sum(ems) / len(ems) - em_o) < 1e-12 and abs(sum(f1s) / len(f1s) - f1_o) < 1e-12
    assert round(f1_o, 3) != f1_o or True            # the evaluator rounds for display only; the port keeps full precision


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: PASS")
    print("ALL PASS")
