"""Run the actual project files. Each test checks a behavioral invariant on CPU."""
from pathlib import Path
import runpy
import math
import pytest

BASE = Path(__file__).resolve().parents[1] / "implementations" / "projects"


def run(name, dependency="torch"):
    pytest.importorskip(dependency)
    return runpy.run_path(str(BASE / f"{name}.py"))


def test_stripes():
    s = run("stripe-cnn")
    assert s["logits"].shape == (128, 2)
    assert s["confusion"].sum().item() == 128
    assert s["accuracy"] > 0.5


def test_denoising_improves_mse():
    s = run("clean-patches")
    assert s["output"].shape == s["test"].shape
    assert 0 <= s["mse"] < s["baseline"]


def test_skipgram_table_gradients():
    s = run("skipgram", "numpy")
    a, b, objective = s["inputs"], s["outputs"], s["objective"]
    assert s["final_loss"] < s["initial_loss"]
    _, da, db = objective(a, b)
    eps = 1e-5
    for matrix, grad in [(a, da), (b, db)]:
        for i in range(len(matrix)):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                matrix[i, j] = value + eps
                above = objective(a, b)[0]
                matrix[i, j] = value - eps
                below = objective(a, b)[0]
                matrix[i, j] = value
                assert grad[i, j] == pytest.approx((above - below) / (2 * eps), abs=1e-7)


def test_ranking_excludes_query_and_rejects_unknowns():
    s = run("similarity-search", "numpy")
    assert s["precision"] == pytest.approx(10 / 12)
    for word in s["entries"]:
        matches = s["search"](word)
        assert len(matches) == 2
        assert all(item != word for item, _ in matches)
    with pytest.raises(ValueError):
        s["search"]("missing")


def test_rnn_shift():
    s = run("character-rnn")
    assert s["logits"].shape == (1, 40, 3)
    assert s["ce"] < math.log(3)


def test_rnn_generation_terminates_and_repeats_with_same_seed():
    s = run("rnn-generator")
    assert math.isfinite(s["test_ce"])
    first = s["sample"](1, 3)
    assert len(first) <= 12 and "^" not in first
    assert first == s["sample"](1, 3)


def test_sentiment_split_and_labels():
    s = run("negation-lstm")
    assert len(s["test"]) == 8
    assert not any(row in s["train"] for row in s["test"])
    assert s["scores"].shape == (8, 2)
    assert s["accuracy"] > 0.5


def test_forecast_shapes_and_skill():
    s = run("forecast-lstm")
    assert s["forecast"].shape == (104,)
    assert 0 <= s["mae"] < s["persistence"]


def test_pulse_classifier():
    s = run("pulse-gru")
    assert s["test"].shape == (256, 12, 2)
    assert s["accuracy"] > 0.5
    assert s["reversed_accuracy"] > 0.5


def test_reverse_decoder():
    s = run("reverse-sequence")
    assert s["generated"].shape == (48, 4)
    assert 0 <= s["exact"] <= s["token_accuracy"] <= 1
    assert s["token_accuracy"] > 0.25


def test_toy_translation_stops():
    s = run("toy-translation")
    assert len(s["test"]) == 16
    assert s["exact"] > 0
    for row, gold in s["test"]:
        decoded = s["model"].translate(s["torch"].tensor(row))
        assert 1 <= len(decoded) <= 8
        assert 12 not in decoded[:-1]

