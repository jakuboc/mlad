import sys
import unittest
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mladutil as mu  # noqa: E402


class UtilityTests(unittest.TestCase):
    def test_covariance_product(self):
        diagonal = np.arange(1.0, 33.0)
        factor = np.diag(diagonal)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            np.testing.assert_array_equal(
                mu._covariance_product(factor, factor), np.diag(diagonal**2)
            )
            huge = np.array([[1e200]])
            with self.assertRaisesRegex(
                FloatingPointError, "sandwich covariance"
            ):
                mu._covariance_product(huge, huge)

    def test_inverse_logit_derivatives(self):
        for x in (-1000.0, -400.0, -5.0, 0.0, 5.0, 1000.0):
            self.assertEqual(
                jax.grad(mu.invlogit)(x), jax.grad(jax.nn.sigmoid)(x)
            )

    def test_bspline_derivatives(self):
        inner = np.array([0.18, 0.5, 0.5, 0.75])
        bounds = [0.0, 1.0]
        x = jnp.array([0.0, 0.1, 0.55, 0.75, 1.0])
        for degree in (0, 1, 3):
            knots = np.r_[
                np.repeat(0.0, degree + 1), inner, np.repeat(1.0, degree + 1)
            ]
            basis = BSpline(knots, np.eye(len(knots) - degree - 1), degree)
            values, deriv = mu.bs(x, degree, inner, bounds, True, True)
            np.testing.assert_allclose(values, basis(x), atol=1e-12)
            np.testing.assert_allclose(deriv, basis(x, nu=1), atol=1e-12)

            def at(point):
                return mu.bs(
                    jnp.array([point]), degree, inner, bounds, True, False
                )[0]

            np.testing.assert_allclose(
                jax.jacrev(at)(0.55), basis(0.55, nu=1), atol=1e-12
            )

    def test_natural_spline_tails(self):
        x = jnp.array([-0.2, 0.0, 1.0, 1.2])
        values, deriv = mu.ns(x, [0.25, 0.6], [0.0, 1.0], True, True)
        np.testing.assert_allclose(
            values[0], values[1] - 0.2 * deriv[1], atol=1e-12
        )
        np.testing.assert_allclose(
            values[3], values[2] + 0.2 * deriv[2], atol=1e-12
        )
        np.testing.assert_allclose(
            deriv[[0, 3], :], deriv[[1, 2], :], atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
