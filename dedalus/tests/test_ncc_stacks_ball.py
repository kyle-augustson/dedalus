"""
Test the cached-polynomial NCC assembly of the ball basis against the sparse Clenshaw evaluation it replaces
(kept here as the reference).
"""

import pytest
import numpy as np
from scipy import sparse
import dedalus.public as d3
from dedalus.core import basis
from dedalus.tools import clenshaw
from dedalus.libraries import dedalus_sphere


class FakeSubproblem:
    def __init__(self, m):
        self.group = (m, None, None)


def assert_close(A, B):
    A = sparse.csr_matrix(A)
    B = sparse.csr_matrix(B)
    assert A.shape == B.shape
    scale = max(abs(B).max(), 1e-300)
    diff = abs(A - B).max() if (A - B).nnz else 0
    assert diff <= 1e-13 * scale



def reference_ball(subproblem, ncc_basis, arg_radial_basis, coeffs, ncc_comp, arg_comp, out_comp, cutoff):
    ell = subproblem.group[1]
    regtotal_ncc = basis.BallRadialBasis.regtotal(ncc_comp)
    regtotal_arg = basis.BallRadialBasis.regtotal(arg_comp)
    regtotal_out = basis.BallRadialBasis.regtotal(out_comp)
    diff_regtotal = regtotal_out - regtotal_arg
    a_ncc = ncc_basis.alpha + ncc_basis.k
    b_ncc = regtotal_ncc + 1/2
    N = ncc_basis.n_size(ell)
    N0 = ncc_basis.n_size(0)
    d = regtotal_ncc - abs(diff_regtotal)
    dk = max(ncc_basis.k, arg_radial_basis.k) - arg_radial_basis.k
    Nmat = 3*((N0+1)//2) + (dk+1)//2
    J = arg_radial_basis.operator_matrix('Z', ell, regtotal_arg, size=Nmat)
    A, B = clenshaw.jacobi_recursion(N0, a_ncc, b_ncc, J)
    f0 = dedalus_sphere.zernike.polynomials(3, 1, a_ncc, regtotal_ncc, 1)[0] * sparse.identity(Nmat)
    radial_factor = arg_radial_basis.radius_multiplication_matrix(ell, regtotal_arg, diff_regtotal, d, size=Nmat)
    conversion = arg_radial_basis.conversion_matrix(ell, regtotal_out, dk, size=Nmat)
    prefactor = conversion @ radial_factor
    if ncc_basis.dtype == np.float64:
        mc = (prefactor @ clenshaw.matrix_clenshaw(coeffs[0].ravel()[:N0], A, B, f0, cutoff=cutoff))[:N, :N]
        ms = (prefactor @ clenshaw.matrix_clenshaw(coeffs[1].ravel()[:N0], A, B, f0, cutoff=cutoff))[:N, :N]
        return sparse.bmat([[mc, -ms], [ms, mc]], format='csr')
    return (prefactor @ clenshaw.matrix_clenshaw(coeffs.ravel()[:N0], A, B, f0, cutoff=cutoff))[:N, :N]


@pytest.mark.parametrize('k', [0, 1])
@pytest.mark.parametrize('ell', [0, 1, 4])
@pytest.mark.parametrize('comp', [(), (0,), (1,), (2,)])
@pytest.mark.parametrize('dtype', [np.complex128, np.float64])
def test_ball_ncc_matrix(k, ell, comp, dtype):
    c = d3.SphericalCoordinates('phi', 'theta', 'r')
    d3.Distributor(c, dtype=dtype)
    ball = d3.BallBasis(c, (8, 6, 12), radius=1.5, k=k, dtype=dtype)
    rb = ball.radial_basis
    sp = FakeSubproblem(0)
    sp.group = (0, ell, None)
    rng = np.random.default_rng(9 + ell)
    n = rb.n_size(0)
    def rnd():
        v = rng.standard_normal(n) + (1j*rng.standard_normal(n) if dtype == np.complex128 else 0)
        v[3::4] *= 1e-12
        return v
    coeffs = (rnd(), rnd()) if dtype == np.float64 else rnd()
    cutoff = 1e-6
    new = basis.BallRadialBasis._last_axis_component_ncc_matrix(sp, rb, ball, ball, coeffs, (), comp, comp, (), (), (), cutoff=cutoff)
    ref = reference_ball(sp, rb, rb, coeffs, (), comp, comp, cutoff)
    assert_close(new, ref)
