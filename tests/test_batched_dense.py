"""Deterministic checks for the two-output batched backpropagation lesson."""
from pathlib import Path
import runpy

import numpy as np
import pytest


def lesson(variant):
    path = Path(__file__).resolve().parents[1] / "implementations" / variant
    return runpy.run_path(str(path / "batched-dense.py"), run_name="__main__")


@pytest.fixture(scope="module")
def manual():
    return lesson("numpy")


def close(actual, expected, tol=1e-10):
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)


@pytest.mark.parametrize("variant", ["pure-python", "numpy"])
def test_worked_example(variant):
    script = lesson(variant)
    evaluate, initial = script["evaluate"], script["initial"]
    loss, grads, dx, y = evaluate(initial)
    close(loss, .75)
    close(y, [[2., 3.5, 4.], [0., 3., 4.]])
    close(np.array(dx) * 6, [[3., 2., 0.], [3., -1., -6.]])
    expected = ([[6, 3], [0, -1], [-3, -2]], [[3], [-1], [1]],
                [[3, -1.5, 2.5], [-1.5, 1.5, -4]], [[1], [0]])
    for g, want in zip(grads, expected, strict=True):
        close(np.array(g) * 6, want)
    updated = [(np.asarray(p) - .06 * np.asarray(g)).tolist()
               for p, g in zip(initial, grads, strict=True)]
    if variant == "numpy":
        updated = [np.array(p) for p in updated]
    close(evaluate(updated)[0], .5940079364583332)
    close(evaluate(script["params"])[0], .08056882965438045)


@pytest.mark.parametrize("batch", [1, 3, 5])
def test_all_parameters_and_inputs(manual, batch):
    rng = np.random.default_rng(971)
    params = [rng.normal(size=s) for s in [(4, 2), (4, 1), (3, 4), (3, 1)]]
    x = rng.normal(size=(2, batch))
    target = rng.normal(size=(3, batch))
    evaluate = manual["evaluate"]
    # Stay well clear of a ReLU kink during each perturbation.
    assert np.abs(manual["forward"](params, x)[0]).min() > 1e-3
    _, grads, dx, _ = evaluate(params, x, target)
    eps = 1e-5
    for value, grad in zip([*params, x], [*grads, dx], strict=True):
        estimate = np.empty_like(value)
        for index in np.ndindex(value.shape):
            original = value[index]
            value[index] = original + eps
            high = evaluate(params, x, target)[0]
            value[index] = original - eps
            low = evaluate(params, x, target)[0]
            value[index] = original
            estimate[index] = (high - low) / (2 * eps)
        close(grad, estimate, tol=2e-8)


@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_accumulation(manual, size):
    x, t, p = manual["x"], manual["target"], manual["initial"]
    grads = manual["evaluate"](p, x, t)[1]
    accumulated = manual["accumulate"](p, x, t, size)
    for part, full in zip(accumulated, grads, strict=True):
        close(part, full)
    # Taking an unweighted mean of unequal chunk means gives 1.5 instead of 1.
    left, right = [manual["evaluate"](p, x[:, s], t[:, s])[1][0][0, 0]
                   for s in (slice(None, 2), slice(2, None))]
    close([left, right], [0., 3.])


def test_reject_accidental_broadcast(manual):
    x, t, p = manual["x"], manual["target"], manual["initial"]
    with pytest.raises(ValueError, match="target"):
        manual["evaluate"](p, x, t[:1])
    with pytest.raises(ValueError, match="bias"):
        manual["evaluate"]((p[0], p[1].ravel(), *p[2:]), x, t)
    with pytest.raises(ValueError, match="batch"):
        manual["evaluate"](p, x[:, :0], t[:, :0])


@pytest.mark.parametrize("variant", ["pytorch", "keras"])
def test_layer_layout_and_training(manual, variant):
    api = pytest.importorskip("torch" if variant == "pytorch" else "tensorflow")
    script = lesson(variant)  # Also trains and checks the checkpoint round trip.
    x, target, objective = script["x"], script["target"], script["objective"]
    loss, grads, dx, pred = manual["evaluate"](manual["initial"])
    if variant == "pytorch":
        rows = x.clone().requires_grad_()
        model = script["Model"]()
        output = model(rows)
        value = objective(output, target)
        value.backward()
        dw, db, du, dc = [p.grad.numpy() for p in model.parameters()]
        actual_dx = rows.grad.numpy().T
        actual_pred = output.detach().numpy().T
        observed = value.item()
        restored = script["restored"](x).detach().numpy().T
    else:
        model = script["make_model"]()
        with api.GradientTape() as tape:
            tape.watch(x)
            output = model(x)
            value = objective(output, target)
        derivatives = tape.gradient(value, [*model.trainable_variables, x])
        wt, db, ut, dc, rows_grad = [g.numpy() for g in derivatives]
        dw, du, actual_dx = wt.T, ut.T, rows_grad.T
        actual_pred = output.numpy().T
        observed = value.numpy()
        restored = script["restored"](x).numpy().T
    close(observed, loss)
    close(actual_pred, pred)
    close(actual_dx, dx)
    for actual, want in zip([dw, db[:, None], du, dc[:, None]], grads, strict=True):
        close(actual, want)
    close(restored, manual["evaluate"](manual["params"])[3], tol=1e-7)
