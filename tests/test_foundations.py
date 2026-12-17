"""Numerical and behavioral checks for the first-principles lessons."""
import math
from pathlib import Path
from random import Random
import runpy

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1] / "implementations"


def lesson(name, variant="pure-python"):
    # Execute top-level examples as well as importing the functions under test.
    return runpy.run_path(str(ROOT / variant / f"{name}.py"), run_name="__main__")


def numerical(f, value, step=1e-5):
    estimate = np.zeros_like(value, dtype=float)
    for idx in np.ndindex(value.shape):
        a, b = value.copy(), value.copy()
        a[idx] += step
        b[idx] -= step
        estimate[idx] = (f(a) - f(b)) / (2 * step)
    return estimate


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)


def test_from_python_to_matrices():
    py = lesson("python")
    assert (py["winner"], py["best"]) == (2, 2)
    arr = lesson("arrays", "numpy")
    close(arr["errors"], [[0], [-1], [1]])
    assert (arr["minutes"] - arr["targets"]).shape == (3, 3)
    vec = lesson("vectors")
    close(vec["dot"]([2, 1], [3, 2]), 8)
    close(vec["outer"]([2, 1], [3, 2]), [[6, 4], [3, 2]])
    with pytest.raises(ValueError):
        vec["dot"]([1], [2, 3])
    mat = lesson("matrices", "numpy")
    close(mat["Y"], [[8, 2, 9], [13, 3, 14]])
    assert np.linalg.matrix_rank(mat["W"]) == 1
    geom = lesson("geometry")
    close(geom["project"]([3, 4], [1, 1]), [3.5, 3.5])
    close(geom["cosine"]([3, 4], [4, 3]), 0.96)
    with pytest.raises(ValueError):
        geom["cosine"]([1, 2], [0, 0])


def test_calculus():
    d = lesson("derivatives")
    close(d["slope"](d["garden"], 1., 1e-5), 12)
    g = lesson("gradients")
    for point in [[2., 3.], [-3., 0.25], [0., 0.]]:
        close(g["gradient"](*point), g["check"](g["loss"], point))


def test_probability():
    estimate = lesson("probability")["estimate"]
    assert estimate(0, 10) == 0 and estimate(1, 10) == 1
    assert abs(estimate(0.2, 10000) - 0.2) < 0.02
    ce = lesson("information")["cross_entropy"]
    close(ce([.75, .25], [.5, .5]), math.log(2))
    assert math.isinf(ce([.75, .25], [1., 0.]))
    close(ce([0., 1.], [0., 1.]), 0.)


def test_regression():
    py = lesson("regression")
    arr = lesson("regression", "numpy")
    close([py["w"], py["b"]], arr["theta"].ravel())
    assert abs(3 * py["w"] + py["b"] - 7) < 0.01
    initial = np.array([[1.], [0.]])
    f = arr["loss_grad"]
    X, y = arr["X"], arr["y"]
    loss, grad = f(X, y, initial)
    close([loss, *grad.ravel()], [6.5, -8., -5.])
    close(numerical(lambda w: f(X, y, w)[0], initial), grad)


@pytest.mark.parametrize("w,b,y", [(0., 0., 1), (-1.2, .7, 0), (500., 0., 0), (-500., 0., 1)])
def test_binary_loss(w, b, y):
    loss_grad = lesson("logistic")["loss_grad"]
    v = np.array([w, b])
    loss, dw, db = loss_grad(2., y, w, b)
    assert math.isfinite(loss)
    close(numerical(lambda u: loss_grad(2., y, *u)[0], v), [dw, db])


@pytest.mark.parametrize("batch", [1, 3, 7])
def test_softmax_and_cross_entropy(batch):
    py = lesson("softmax")
    f = lesson("softmax", "numpy")["batch_loss"]
    rng = np.random.default_rng(27)
    z = rng.normal(size=(4, batch)) + 1000.
    targets = np.arange(batch) % 4
    loss, p, grad = f(z, targets)
    close(loss, np.mean([py["softmax_loss"](col, t)[0] for col, t in zip(z.T, targets)]))
    close(p.sum(axis=0), np.ones(batch))
    close(grad.sum(axis=0), np.zeros(batch))
    close(grad, numerical(lambda q: f(q, targets)[0], z))
    upstream = rng.normal(size=(4,))
    close(py["backward"](p[:, 0], upstream),
          numerical(lambda q: upstream @ py["softmax_loss"](q, 0)[1], z[:, 0]))
    close(py["softmax_loss"]([0., -1000.], 1)[0], 1000.)


def test_network_and_activations():
    model = lesson("neural-networks")["forward"]
    arr = lesson("neural-networks", "numpy")
    close((arr["W2"] @ arr["hidden"])[0], [model(*x)[1] for x in arr["X"].T])
    for a, b in arr["X"].T:
        assert model(a, b)[1] == (a ^ b)
    curves = lesson("activations")["curves"]
    for z in [-3., -0.01, .01, 2.]:
        for name, (value, grad) in curves(z).items():
            central = (curves(z + 1e-5)[name][0] - curves(z - 1e-5)[name][0]) / 2e-5
            close(grad, central)


def test_optimization_and_dropout():
    trace = lesson("optimization")["trace"]
    close(trace("gd", 2., 2), [5., 1., 5.])
    close(trace("adam", .1, 1)[1], 4.9)
    close(trace("adamw", .1, 1)[1], 4.895)
    drop = lesson("regularization")
    x = np.array([2., -4., 6.])
    g = np.array([3., 1., -2.])
    y, scale = drop["dropout"](x, .5, Random(3))
    close(y, [4., 0., 12.])
    close(drop["backward"](g, scale), numerical(lambda a: g @ (a * scale), x))
    close(drop["dropout"](x, .5, Random(3), False)[0], x)


@pytest.mark.parametrize("axis,center", [(0, True), (1, True), (1, False)])
@pytest.mark.parametrize("batch", [1, 4])
def test_normalization_gradients(axis, center, batch):
    norm = lesson("normalization", "numpy")["normalize"]
    rng = np.random.default_rng(3)
    args = [rng.normal(size=(batch, 3)), rng.normal(size=3), rng.normal(size=3)]
    g = rng.normal(size=(batch, 3))

    def forward(values):
        return norm(*values, g, center=center, axis=axis)

    _, *grads = forward(args)
    for i, value in enumerate(args):
        def objective(v):
            changed = list(args)
            changed[i] = v
            return (forward(changed)[0] * g).sum()
        close(grads[i], numerical(objective, value))


def test_encoding_and_embedding_lookup():
    tok = lesson("tokens")
    assert tok["learn"](["bike", "bike", "biking"], 3)[1][-1] == ["bik", "i", "n", "g"]
    assert tok["encode"]("dogs jog", tok["vocab"], 3) == ([2, 1, 0], [1, 1, 0])
    f = lesson("embeddings")["backward"]
    arr = lesson("embeddings", "numpy")
    ids, g = arr["ids"], arr["G"]
    close(arr["dE"], f(ids, g, 3, 2))
    close(arr["dE"], numerical(lambda E: (E[ids] * g).sum(), arr["E"]))


def test_word2vec():
    model = lesson("word2vec", "numpy")
    examples, objective = model["examples"], model["objective"]
    assert len(list(examples(False))) == 16
    assert len(list(examples(True))) == 12
    E, U = np.random.default_rng(9).normal(size=(2, 5, 3))
    for ids in [[3], [1, 3, 1]]:
        for neg in [None, [2, 0, 2]]:
            loss, de, du = objective(E, U, ids, 1, neg)
            close(de, numerical(lambda e: objective(e, U, ids, 1, neg)[0], E))
            close(du, numerical(lambda u: objective(E, u, ids, 1, neg)[0], U))
    for cbow in [False, True]:
        pairs = list(examples(cbow))
        def training_loss(params):
            return sum(objective(*params, ids, t)[0] for ids, t in pairs)
        assert training_loss(model["train"](cbow)) < training_loss(model["train"](cbow, epochs=0))


def test_fit_line_project():
    project = lesson("fit-line", "projects")
    f = project["mse_and_gradient"]
    data = project["train"]
    p = np.array([1.25, -0.5])
    close(f(data, *p)[1:], numerical(lambda w: f(data, *w)[0], p))
    _, _, fitted, baseline = project["run"]()
    assert fitted < baseline


def test_weather_project():
    project = lesson("classify-weather", "projects")
    f = project["objective"]
    rows = project["examples"]()[:140]
    p = np.array([2.3, -1.4, 0.6])
    close(f(rows, p)[1], numerical(lambda w: f(rows, w)[0], p))
    weights, threshold, (cost, accuracy, fp, fn) = project["run"]()
    assert f(rows, weights)[0] < f(rows, np.zeros(3))[0]
    assert cost == fp + 2 * fn
    close(accuracy, 1 - (fp + fn) / 30)
    assert threshold in [.25, .35, .5, .65]


def test_xor_project():
    project = lesson("learn-xor", "projects")
    params = project["initialize"]()
    f = project["forward_backward"]
    for index, grad in enumerate(f(params)[2]):
        def objective(v):
            trial = params.copy()
            trial[index] = v
            return f(trial)[0]
        close(grad, numerical(objective, params[index]))
    _, loss, p = project["run"]()
    assert loss < f(params)[0]
    assert np.array_equal(p >= 0.5, project["Y"])


def test_digits_project():
    pytest.importorskip("sklearn")
    project = lesson("read-digits", "projects")
    generator = np.random.default_rng(8)
    x, y = generator.normal(size=(4, 5)), np.array([1, 0, 2, 1, 2])
    w, b = generator.normal(size=(3, 4)), generator.normal(size=(3, 1))
    f = project["objective"]
    _, dw, db = f(w, b, x, y)
    close(dw, numerical(lambda v: f(v, b, x, y)[0], w))
    close(db, numerical(lambda v: f(w, v, x, y)[0], b))
    accuracy, counts = project["run"]()
    assert counts.shape == (10, 10) and counts.sum() == 297
    close(accuracy, np.trace(counts) / counts.sum())


def test_scalar_engine_project():
    project = lesson("scalar-engine", "projects")
    loss_at = project["loss_at"]
    for w in [-0.4, 0., 0.1, 2.]:
        close(loss_at(w)[1], (loss_at(w+1e-5)[0] - loss_at(w-1e-5)[0]) / 2e-5)
    x = project["Value"](3.)
    a = x * x
    out = a * a + a
    for _ in range(2):
        out.backward()
        close(x.grad, 4 * 3**3 + 2 * 3)
    close(math.tanh(3 * project["run"]()), 0.5)


def test_descent_project():
    project = lesson("descent-race", "projects")
    simulate = project["simulate"]
    for rate in [0.2, 1., 1.6, 2., 2.2]:
        for t, w, loss in simulate(rate):
            gap = 2 * (1 - rate)**t
            close(w, 3 + gap)
            close(loss, gap**2 / 2)


def test_state_and_iteration():
    objects = lesson("python-objects")
    close(objects["train"].mean(), 2.)
    with pytest.raises(ValueError):
        objects["validation"].mean()
    assert list(objects["stream"]) == []
    assert list(objects["batches"]([1, 2, 3], 2)) == [[1, 2], [3]]
    assert objects["tree_sum"]([[1, 0], [2, [1, 6]]]) == 10


def test_scalar_autograd():
    module = lesson("autograd")
    Scalar, graph = module["Scalar"], module["graph"]
    for value in [-1.2, 0., 0.33, 2.]:
        x = Scalar(value)
        loss = graph(x)
        for _ in range(2):
            loss.backward()
            close(x.grad, 4 * value**3 + 3 * value**2)
        x.tanh().backward()
        close(x.grad, 1 - math.tanh(value) ** 2)


@pytest.mark.parametrize("bias", [(), (1,), (3,), (1, 3), (2, 1), (2, 3)])
def test_tensor_autograd(bias):
    module = lesson("tensor-autograd", "numpy")
    Tensor = module["Tensor"]
    close(module["w"].grad, [[4., 8.]])
    close(module["x"].grad, [[0., 4.], [0., -2.]])
    close(module["b"].grad, [[2.]])
    close(module["objective"](module["new_w"], module["x"], module["new_b"]).data, 0.4264)
    rng = np.random.default_rng(893)
    params = [rng.normal(size=shape) for shape in [(2, 4), (4, 3), bias]]
    w, x, b = [Tensor(p) for p in params]
    z = (w @ x + b).tanh()
    loss = (z * z + z * b).sum()
    loss.backward()
    for i, node in enumerate([w, x, b]):
        def objective(v):
            trial = params.copy()
            trial[i] = v
            W, X, B = trial
            h = np.tanh(W @ X + B)
            return np.sum(h * h + h * B)
        close(node.grad, numerical(objective, params[i]))
    with pytest.raises(ValueError):
        z.backward()
