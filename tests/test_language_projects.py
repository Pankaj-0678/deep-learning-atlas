"""Numerical invariants and smoke tests for the five advanced language projects."""
from pathlib import Path
import runpy

import numpy as np
import pytest


def script(name):
    path = Path(__file__).resolve().parents[1] / "implementations" / "projects"
    if name != "align":
        pytest.importorskip("torch")
    return runpy.run_path(str(path / (name + ".py")))


def test_align_reduces_error():
    model = script("align")
    uniform = model["objective"](np.zeros((3, 3)), model["test"], np.arange(3))[0]
    assert model["main"]() < uniform


def test_encoder_summary_budget():
    model = script("encoder")
    torch = model["torch"]
    inputs = torch.tensor([[0, 1, 0, 1, 0], [1, 0, 1, 0, 0]])
    logits, attention = model["Encoder"]()(inputs)
    assert logits.shape == (2, 2)
    torch.testing.assert_close(attention.sum(-1), torch.ones(2))
    loss, accuracy = model["main"]()
    assert np.isfinite(loss) and 0. <= accuracy <= 1.


def test_decoder_prefix_invariance_and_fit():
    model = script("decoder")
    loss, generated, expected = model["main"]()
    assert loss < .1
    assert generated.shape == expected.shape


def test_gpt_records_disjoint_and_causal():
    model = script("mini-gpt")
    torch = model["torch"]
    train, held = model["samples"]()
    assert not set(map(tuple, train.tolist())) & set(map(tuple, held.tolist()))
    reader = model["LanguageModel"]().eval()
    altered = held[:, :-1].clone()
    altered[:, 4:] = 0
    with torch.no_grad():
        torch.testing.assert_close(reader(altered)[:, :4], reader(held[:, :-1])[:, :4])
    loss, exact = model["main"]()
    assert np.isfinite(loss) and 0 <= exact <= 1


def test_masked_context_ablation():
    model = script("masked-lm")
    train, _, test, _ = model["examples"]()
    assert (train[:, 2] == 4).all() and (test[:, 2] == 4).all()
    accuracy, restricted = model["main"]()
    assert restricted == pytest.approx(.25)
    assert accuracy > restricted
