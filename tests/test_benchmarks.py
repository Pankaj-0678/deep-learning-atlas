"""Independent numerical checks for the Atlas worked examples."""
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / 'implementations'
SLUGS = ['backprop', 'rnn', 'bptt', 'attention']


def source(kind, slug):
    return runpy.run_path(str(ROOT / kind / (slug + '.py')))


def check(values, derivatives, objective):
    eps = 1e-5
    for x, g in zip(values, derivatives, strict=True):
        assert x.shape == g.shape
        for coord in np.ndindex(x.shape):
            saved = x[coord]
            x[coord] = saved + eps
            high = objective()
            x[coord] = saved - eps
            low = objective()
            x[coord] = saved
            assert g[coord] == pytest.approx((high - low)/(2*eps), abs=2e-8)


@pytest.mark.parametrize('slug', ['backprop', 'bptt', 'attention'])
def test_benchmark_gradient(slug):
    script = source('numpy', slug)
    params, fn = script['initial'], script['evaluate']
    loss, grads, _ = fn(params)
    check(params, grads, lambda: fn(params)[0])
    plain = source('pure-python', slug)
    result = plain['backward' if slug == 'bptt' else 'evaluate']()
    assert loss == pytest.approx(result[0])
    for a, b in zip(grads, result[1], strict=True):
        np.testing.assert_allclose(a.ravel(), np.ravel(b), atol=1e-12)


@pytest.mark.parametrize('n', [1, 2, 5])
def test_batch_reduction(n):
    script = source('numpy', 'backprop')
    params, fn = script['initial'], script['evaluate']
    x = np.linspace(-2.2, 1.5, n).reshape(1, n)
    target = x ** 2
    check(params, fn(params, x, target)[1], lambda: fn(params, x, target)[0])


def test_recurrent_cache():
    rnn = source('numpy', 'rnn')
    total, trace = rnn['forward'](rnn['initial'])
    pure_total, values = source('pure-python', 'rnn')['trace']()
    assert total == pytest.approx(3.2288718825040874)
    assert total == pytest.approx(pure_total)
    for step, plain in zip(trace, values, strict=True):
        np.testing.assert_allclose(step[5].ravel(), plain[6])
    params = rnn['initial']
    params[3] *= 10000
    assert np.isfinite(rnn['forward'](params)[0])


@pytest.mark.parametrize('causal', [True, False])
def test_input_attn(causal):
    script = source('numpy', 'attention')
    params, fn = script['initial'], script['evaluate']
    x = script['tokens']
    def probe():
        return fn(params, x, causal)[0]
    result = fn(params, x, causal)
    check(params, result[1], probe)
    dx = fn(params, x, causal, True)
    check([x], [dx], probe)
    if causal:
        assert result[0] == 1.
        assert np.all(dx[1:] == 0.)


@pytest.mark.parametrize('slug', SLUGS)
@pytest.mark.parametrize('library', ['pytorch', 'keras'])
def test_framework(slug, library):
    api = pytest.importorskip('torch' if library == 'pytorch' else 'tensorflow')
    script = source('numpy', 'bptt' if slug == 'rnn' else slug)
    loss, grad, _ = script['evaluate'](script['initial'])
    target = source(library, slug)
    model = target['Model']()
    if library == 'pytorch':
        result, _ = model(target['x'])
        result.backward()
        derivatives = [p.grad.numpy() for p in model.params]
        result = result.detach()
    else:
        with api.GradientTape() as tape:
            result, _ = model(target['x'])
        derivatives = tape.gradient(result, model.trainable_variables)
    assert float(result) == pytest.approx(loss, abs=1e-10)
    for calculated, expected in zip(derivatives, grad, strict=True):
        np.testing.assert_allclose(calculated, expected, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize('slug', ['lstm', 'gru', 'seq2seq', 'transformer-gradients'])
def test_sequence_gradient(slug):
    script = source('numpy', slug)
    params, fn = script['initial'], script['evaluate']
    loss, grads, result = fn(params)
    check(params, grads, lambda: fn(params)[0])
    if slug in ('gru', 'lstm'):
        pure = source('pure-python', slug)
        assert loss == pytest.approx(pure['evaluate']()[0])
        assert grads[0][2, 0, 1] == pytest.approx(pure['difference'](), abs=2e-8)
        xs = script['inputs']
        check([xs], [fn(params, xs, return_dx=True)], lambda: fn(params, xs)[0])
        rng = np.random.default_rng(1)
        gates = params[0].shape[0]
        params = [rng.normal(size=shape) for shape in [(gates, 2, 3), (gates, 2, 1)]]
        check(params, fn(params)[1], lambda: fn(params)[0])
    if slug == 'transformer-gradients':
        pure_loss, pure_result = source('pure-python', 'transformer')['forward']()
        assert loss == pytest.approx(pure_loss)
        np.testing.assert_allclose(result, pure_result)
        perturbed = fn(params, np.array([0, 1, 2]))[2]
        np.testing.assert_allclose(result[:2], perturbed[:2])


@pytest.mark.parametrize('lib', ['pytorch', 'keras'])
@pytest.mark.parametrize('name', ['lstm', 'gru', 'transformer-gradients'])
def test_manual_sequence_against_framework(lib, name):
    ref = source('numpy', name)
    expected, gradients, probabilities = ref['evaluate'](ref['initial'])
    api = pytest.importorskip('torch' if lib == 'pytorch' else 'tensorflow')
    script = source(lib, name)
    if lib == 'pytorch':
        params = [x.clone().requires_grad_() for x in script['initial']]
        loss, result = script['evaluate'](params)
        loss.backward()
        grads = [x.grad for x in params]
        loss, result = loss.detach(), result.detach()
    else:
        params = [api.Variable(x) for x in script['initial']]
        with api.GradientTape() as tape:
            loss, result = script['evaluate'](params)
        grads = tape.gradient(loss, params)
    assert float(loss) == pytest.approx(expected, abs=1e-10)
    np.testing.assert_allclose(result, probabilities, atol=1e-10)
    for g, ref_g in zip(grads, gradients, strict=True):
        np.testing.assert_allclose(g, ref_g, atol=1e-9, rtol=1e-8)
