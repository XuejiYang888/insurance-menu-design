from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import cvxpy as cp
from dataclasses import dataclass
from scipy.optimize import linprog
from typing import List

@dataclass
class QPSolutionK:
    status: int
    success: bool
    message: str
    objectiveValueMinimized: float   # min(-totalProfit + lambda * variance)
    pis: List[float]
    dIs: List[np.ndarray]
    Is: List[np.ndarray]
    profits: List[float]
    totalProfit: float
    profitVariance: float
    riskAversion: float
    K: int

def solve_multi_type_insurance_variance(
    t: np.ndarray,
    Ss: List[np.ndarray],
    gSs: List[np.ndarray],
    vs: List[float],
    covariance_matrix: np.ndarray,
    risk_aversion: float,
    x0: np.ndarray = None
) -> QPSolutionK:
    # 1. Input
    K = len(Ss)
    if K < 2 or len(gSs) != K or len(vs) != K:
        raise ValueError("Ss, gSs, and vs must have the same length, with K >= 2")
    if risk_aversion < 0:
        raise ValueError("risk_aversion must be nonnegative")

    t = np.asarray(t, dtype=float).reshape(-1)
    Ss = [np.asarray(s, dtype=float).reshape(-1) for s in Ss]
    gSs = [np.asarray(g, dtype=float).reshape(-1) for g in gSs]
    vs = np.asarray(vs, dtype=float).reshape(-1)

    if t.size < 2 or abs(t[0]) > 1e-12 or np.any(np.diff(t) <= 0):
        raise ValueError("t must start from 0 and be strictly increasing")
    if np.any(vs < 0) or not np.isclose(vs.sum(), 1.0, atol=1e-12):
        raise ValueError("vs must be nonnegative and sum to 1")

    N = t.size - 1
    dt = np.diff(t)

    if not all(a.size == N for a in Ss + gSs):
        raise ValueError("All S and gS arrays must have length len(t) - 1")

    # 2. Covariance matrix
    covariance_matrix = np.asarray(covariance_matrix, dtype=float)
    if covariance_matrix.shape != (K * N, K * N):
        raise ValueError("covariance_matrix must have shape (K*N, K*N)")

    covariance_matrix = 0.5 * (covariance_matrix + covariance_matrix.T)

    # 3. Decision variables: [dI1,...,dIK,pi1,...,piK]
    n_dI = K * N
    nvar = n_dI + K
    dI_idx = [slice(k * N, (k + 1) * N) for k in range(K)]
    pi_idx = [n_dI + k for k in range(K)]

    # 4. Expected profit coefficients
    profit_coeff = np.zeros(nvar)
    for k in range(K):
        profit_coeff[dI_idx[k]] = -vs[k] * Ss[k]
        profit_coeff[pi_idx[k]] = vs[k]

    # 5. IR and SC constraints
    A, b = [], []

    #IR
    for k in range(K):
        row = np.zeros(nvar)
        row[dI_idx[k]] = -gSs[k]
        row[pi_idx[k]] = 1.0
        A.append(row)
        b.append(0.0)

    # SC
    for k in range(K):
        for j in range(K):
            if k == j:
                continue
            row = np.zeros(nvar)
            row[dI_idx[k]] = -gSs[k]
            row[dI_idx[j]] = gSs[k]
            row[pi_idx[k]] = 1.0
            row[pi_idx[j]] = -1.0
            A.append(row)
            b.append(0.0)

    A_ub = np.asarray(A)
    b_ub = np.asarray(b)

    # 6. Weighted covariance matrix
    weights = np.repeat(vs, N)
    Q_profit = covariance_matrix * np.outer(weights, weights)
    Q_profit = 0.5 * (Q_profit + Q_profit.T)                 

    eigenvalues, eigenvectors = np.linalg.eigh(Q_profit)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)

    if float(np.min(eigenvalues)) < -1e-8 * scale:
        raise ValueError("covariance_matrix is not positive semidefinite")

    eigenvalues = np.clip(eigenvalues, 0.0, None)
    Q_profit = (eigenvectors * eigenvalues) @ eigenvectors.T
    Q_profit = 0.5 * (Q_profit + Q_profit.T)                      #Used to calculate the profit variance resulting from different combinations of incremental payouts

    # 7. Variance of profit
    def variance_value(x):
        d = x[:n_dI]
        return max(float(d @ Q_profit @ d), 0.0)

    # 8. Bounds
    lb = np.zeros(nvar)
    ub = np.full(nvar, np.inf)

    for k in range(K):
        ub[dI_idx[k]] = dt

    def failed(status, message, fun=np.nan):
        nan = float("nan")
        return QPSolutionK(
            status=int(status),
            success=False,
            message=str(message),
            objectiveValueMinimized=float(fun),
            pis=[nan] * K,
            dIs=[np.full(N, nan) for _ in range(K)],
            Is=[np.full(N + 1, nan) for _ in range(K)],
            profits=[nan] * K,
            totalProfit=nan,
            profitVariance=nan,
            riskAversion=float(risk_aversion),
            K=K
        )

    # 9. lambda = 0: linear programming
    if risk_aversion == 0:
        result_lp = linprog(
            c=-profit_coeff,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=list(zip(lb, ub)),
            method="highs"
        )

        if not result_lp.success:
            return failed(result_lp.status, result_lp.message)

        x = result_lp.x
        status = result_lp.status
        message = result_lp.message
        objective_value = result_lp.fun

    # 10. lambda > 0: quadratic programming
    else:
        x_cvx = cp.Variable(nvar)

        constraints_cvx = [
            A_ub @ x_cvx <= b_ub,          #Ax<=b
            x_cvx >= 0.0
        ]

        for k in range(K):
            constraints_cvx.append(x_cvx[dI_idx[k]] <= dt)

        d_cvx = x_cvx[:n_dI]

        # Corresponds to the Hessian matrix in quadratic programming.
        variance_cvx = cp.quad_form(d_cvx, cp.psd_wrap(Q_profit))

        objective_cvx = (
            -profit_coeff @ x_cvx
            + risk_aversion * variance_cvx
        )

        problem = cp.Problem(
            cp.Minimize(objective_cvx),
            constraints_cvx
        )

        if x0 is not None and len(x0) == nvar:
            x_cvx.value = np.asarray(x0, dtype=float).copy()

        try:
            problem.solve(
                solver=cp.OSQP,     
                warm_start=True,
                verbose=False,
                eps_abs=1e-7,
                eps_rel=1e-7,
                max_iter=100000,
                polish=True
            )
        except cp.error.SolverError as exc:
            return failed(2, f"OSQP solver error: {exc}")

        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return failed(
                2,
                f"OSQP status: {problem.status}",
                problem.value
            )

        x = np.asarray(x_cvx.value, dtype=float).reshape(-1)
        status = 0 if problem.status == cp.OPTIMAL else 1
        message = str(problem.status)
        objective_value = float(problem.value)

    # 11. Results
    dIs = [x[idx].copy() for idx in dI_idx]
    pis = [float(x[idx]) for idx in pi_idx]
    Is = [np.r_[0.0, np.cumsum(dI)] for dI in dIs]

    profits = [
        float(pis[k] - Ss[k] @ dIs[k])
        for k in range(K)
    ]

    totalProfit = float(vs @ profits)
    profitVariance = variance_value(x)

    # Recalculate the objective consistently
    objective_value_check = (
        -totalProfit
        + risk_aversion * profitVariance
    )

    return QPSolutionK(
        status=int(status),
        success=True,
        message=str(message),
        objectiveValueMinimized=float(objective_value_check),
        pis=pis,
        dIs=dIs,
        Is=Is,
        profits=profits,
        totalProfit=totalProfit,
        profitVariance=profitVariance,
        riskAversion=float(risk_aversion),
        K=K
    )

# Numerical example
def survival_lomax(t, kappa, xi):
    return (kappa / (kappa + t)) ** xi

def g_tvar(S, alpha):
    return np.minimum(S / (1.0 - alpha), 1.0)

def indicator_covariance(S):
    idx = np.arange(len(S))
    return S[np.maximum.outer(idx, idx)] - np.outer(S, S)

if __name__ == "__main__":
    # Initial conditions
    alpha1, alpha2 = 0.99, 0.95
    kappa1, xi1 = 20.0, 5.0
    kappa2, xi2 = 6.0, 2.05
    vs = [0.3, 0.7]

    # Discretization
    Tmax = 1000.0
    N = 200
    t = np.linspace(0.0, Tmax, N + 1)
    tk = t[1:]

    # Survival functions
    S1 = survival_lomax(tk, kappa1, xi1)
    S2 = survival_lomax(tk, kappa2, xi2)

    # TVaR functions
    gS1 = g_tvar(S1, alpha1)
    gS2 = g_tvar(S2, alpha2)

    Ss = [S1, S2]
    gSs = [gS1, gS2]

    # Covariance matrices
    cov1 = indicator_covariance(S1)
    cov2 = indicator_covariance(S2)

    covariance_matrix = np.block([
        [cov1, np.zeros((N, N))],
        [np.zeros((N, N)), cov2]
    ])

    # Different lambda values
    lambda_values = [0, 0.05, 0.075, 0.1, 0.15, 0.2, 0.5]

    print(
        "\nlambda | status |    pi1       pi2    | "
        "totalProfit |   variance   | objective"
    )
    print("-" * 85)

    solutions = {}
    x0 = None

    for lam in lambda_values:
        sol = solve_multi_type_insurance_variance(
            t=t,
            Ss=Ss,
            gSs=gSs,
            vs=vs,
            covariance_matrix=covariance_matrix,
            risk_aversion=lam,
            x0=x0
        )

        solutions[lam] = sol

        if not sol.success:
            print(f"{lam:7.3f} | FAILED | {sol.message}")
            x0 = None
            continue

        x0 = np.concatenate([
            *sol.dIs,
            np.asarray(sol.pis)
        ])

        print(
            f"{lam:7.3f} |   {sol.status:2d}   | "
            f"{sol.pis[0]:9.4f} {sol.pis[1]:9.4f} | "
            f"{sol.totalProfit:11.6f} | "
            f"{sol.profitVariance:12.6f} | "
            f"{sol.objectiveValueMinimized:10.6f}"
        )

    def format_gap(gap):
        if abs(gap) <= 1e-5:
            status = "Binding"
        else:
            status = "Slack" if gap < 0 else "Violated"
        return f"{gap: .6e} ({status})"

    gaps = []
    for lam, sol in solutions.items():
        if sol.success:
            p1, p2 = sol.pis
            d1, d2 = sol.dIs
            ir1 = p1 - gS1 @ d1
            ir2 = p2 - gS2 @ d2
            sc1 = ir1 - (p2 - gS1 @ d2)
            sc2 = ir2 - (p1 - gS2 @ d1)
            gaps.append((lam, ir1, ir2, sc1, sc2))

    for col, name1, name2 in ((1, "IR1", "IR2"), (3, "SC1", "SC2")):
        print(f"\n{'lambda':>7} | {name1:<25} | {name2:<25}")
        for row in gaps:
            print(f"{row[0]:7.3f} | {format_gap(row[col]):<25} | {format_gap(row[col + 1])}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for lam, style in zip((0, 0.05, 0.2, 0.5), ("-", "--", "-.", ":")):
        sol = solutions[lam]
        if sol.success:
            for i, ax in enumerate(axes):
                ax.plot(t, sol.Is[i], linestyle=style, label=rf"$\lambda={lam:g}$")

    for i, ax in enumerate(axes):
        ax.set(title=f"Type {i + 1}", xlabel="Loss amount", xlim=(t[0], t[-1]))
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Indemnity payment")
    axes[0].legend()
    fig.tight_layout()
    output_path = Path(__file__).resolve().with_name("variance_indemnity_functions.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)