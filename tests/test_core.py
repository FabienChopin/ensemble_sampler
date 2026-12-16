"""ES-MDA core: esmda_update computes exactly the Emerick & Reynolds update.

    m^a = m^f + C_MD (C_DD + α C_D)⁻¹ (d_uc - d^f),
    d_uc = d_obs + √(α C_D) z,

in both its forms (Nd × Nd system if Nd < Ne, Ne × Ne otherwise).
"""

import numpy as np
import pytest

from esmda import esmda_update


@pytest.mark.parametrize(
    "ne, nd",
    [(50, 300), (300, 50), (60, 60)],
    ids=["Ne<Nd", "Ne>Nd", "Ne=Nd"],
)
def test_update_equals_the_covariance_formula(ne, nd):
    """Same result as the formula of the article written with covariances.

    Tolerance 1e-8: the two computations do not perform the same
    operations, they differ by rounding.
    """
    rng = np.random.default_rng(3)
    nm, alpha = 7, 2.5
    m = rng.standard_normal((ne, nm))
    d = m @ rng.standard_normal((nm, nd)) + 0.1 * rng.standard_normal((ne, nd))
    d_obs, C_D = rng.standard_normal(nd), rng.uniform(0.5, 2.0, nd)

    new = esmda_update(m, d, d_obs, C_D, alpha, np.random.default_rng(9))

    z = np.random.default_rng(9).standard_normal((ne, nd))
    d_uc = d_obs + np.sqrt(alpha * C_D) * z
    dM, dD = m - m.mean(0), d - d.mean(0)
    C_MD, C_DD = dM.T @ dD / (ne - 1), dD.T @ dD / (ne - 1)
    expected = m + (d_uc - d) @ np.linalg.solve(
        C_DD + alpha * np.diag(C_D), C_MD.T
    )
    np.testing.assert_allclose(new, expected, rtol=1e-8, atol=1e-8)
