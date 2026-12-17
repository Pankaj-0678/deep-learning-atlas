"""Check the worked Taylor predictions and independent derivative estimates."""
from pathlib import Path
import runpy

import numpy as np
import pytest


source = Path(__file__).resolve().parents[1] / "implementations/numpy/curvature.py"
lesson = runpy.run_path(str(source))


def test_printed_example(capsys):
    runpy.run_path(str(source), run_name="__main__")
    assert "2.73968704" in capsys.readouterr().out
    p = np.array([2., 3.])
    v = lesson["unit"]([3, 4])
    np.testing.assert_allclose(lesson["gradient"](p), [-12, -8])
    np.testing.assert_allclose(lesson["hessian"](p), [[18, 8], [8, 8]])
    np.testing.assert_allclose(lesson["hvp"](p, v), [17.2, 11.2])
    for distance, expected in [
        (0.01, (3.864, 3.864964, 3.864967266304)),
        (0.1, (2.64, 2.7364, 2.73968704)),
        (0.5, (-2.8, -0.39, 0.0324)),
        (1., (-9.6, 0.04, 3.5344)),
        (2., (-23.2, 15.36, 45.1584)),
    ]:
        np.testing.assert_allclose(lesson["predictions"](p, v, distance), expected)
    assert lesson["differences"](p, v, 0.1)[1] == pytest.approx(19.284608)


@pytest.mark.parametrize("point", [(2, 3), (-2, -4), (0, 0), (2, 4), (-1, 3.5)])
def test_hessian_products_and_gradient_against_differences(point):
    p = np.array(point, dtype=float)
    matrix = lesson["hessian"](p)
    np.testing.assert_array_equal(matrix, matrix.T)
    loss = lesson["loss"]
    for direction in ([1, 0], [0, 1], [2, -1], [-3, -4]):
        v = lesson["unit"](direction)
        h = 1e-4
        slope = (loss(p + h * v) - loss(p - h * v)) / (2 * h)
        assert lesson["gradient"](p) @ v == pytest.approx(slope, abs=8e-8)
        product, curvature = lesson["differences"](p, v, 1e-3)
        hv = lesson["hvp"](p, v)
        np.testing.assert_allclose(hv, matrix @ v, atol=1e-12)
        np.testing.assert_allclose(hv, product, rtol=0, atol=1e-6)
        assert v @ hv == pytest.approx(curvature, abs=1e-6)
        np.testing.assert_allclose(lesson["hvp"](p, 2 * v), 2 * hv)


@pytest.mark.parametrize("point,direction,expected", [
    ([0, 0], [1, 1], [64, 56, 56.25]),
    ([0, 0], [1, -1], [64, 72, 72.25]),
    ([0, 0], [1, 0], [64, 64, 64]),
    ([2, 4], [1, -2], [0, 0, 0.16]),
])
def test_stationary_slices(point, direction, expected):
    p = np.array(point, dtype=float)
    v = lesson["unit"](direction)
    np.testing.assert_array_equal(lesson["gradient"](p), [0, 0])
    np.testing.assert_allclose(lesson["predictions"](p, v, 1), expected, atol=1e-14)


def test_disallow_undefined_directions_and_differences():
    with pytest.raises(ValueError):
        lesson["unit"]([0, 0])
    with pytest.raises(ValueError):
        lesson["differences"](np.ones(2), np.ones(2), 0)
