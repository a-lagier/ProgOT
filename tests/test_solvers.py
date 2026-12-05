"""Fast CPU checks for the log-domain Sinkhorn and ProgOT solvers."""
import torch

from progot.costs import get_cost
from progot.solvers import get_solver, interpolate
from progot.utils import get_uniform_distrib

COST = get_cost("quadratic")


def point_clouds(n=30, m=40, d=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    Y = torch.randn(m, d, generator=g, dtype=torch.float64) + 2.0
    return get_uniform_distrib(X).double(), X, get_uniform_distrib(Y).double(), Y


def test_sinkhorn_plan_has_the_right_marginals():
    a, X, b, Y = point_clouds()
    _, _, P, _ = get_solver("log-sinkhorn").solve(a, X, b, Y, COST, eps=0.5, tau=1e-8)
    assert (P >= 0).all()
    assert torch.allclose(P.sum(1), a, atol=1e-6)
    assert torch.allclose(P.sum(0), b, atol=1e-6)


def test_entropic_map_recovers_a_translation():
    # for the quadratic cost, translating a point cloud is optimal
    a, X, _, _ = point_clouds()
    shift = torch.tensor([3.0, -1.0], dtype=torch.float64)
    Y = X + shift
    _, _, _, T = get_solver("log-sinkhorn").solve(a, X, a, Y, COST, eps=1e-2, tau=1e-6)
    assert torch.isfinite(T(X)).all()
    assert torch.allclose(T(X), Y, atol=5e-2)


def test_constant_speed_schedule_matches_the_paper():
    # Kassraie et al. (2024), Table 6: alpha_k = 1 / (K - k + 2)
    K = 5
    alphas = interpolate(K, mode="constant-speed")
    expected = torch.tensor([1.0 / (K - k + 2) for k in range(K)])
    assert torch.allclose(alphas.double(), expected.double())


def test_progot_coupling_has_the_right_marginals():
    a, X, b, Y = point_clouds()
    solver = get_solver(
        "progot", K=4, beta_0=5.0, sink_solver_name="log-sinkhorn",
        alphas_cfg={"mode": "constant-speed"},
        taus_cfg={"mode": "linear", "start": 1e-6, "end": 1e-8},
        epsilon_scalers=[1.0],
    )
    solver.set_epsilons(0.5)
    _, _, P, _ = solver.solve(a, X, b, Y, COST)
    assert torch.allclose(P.sum(1), a, atol=1e-5)
    assert torch.allclose(P.sum(0), b, atol=1e-5)
