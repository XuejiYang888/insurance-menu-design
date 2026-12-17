import numpy as np
from dataclasses import dataclass
from scipy.optimize import linprog
import matplotlib.pyplot as plt

@dataclass
class LPSolution3:
    status: int
    message: str
    objectiveValueMinimized: float   
    pi1: float
    pi2: float
    pi3: float
    dI1: np.ndarray
    dI2: np.ndarray
    dI3: np.ndarray
    I1: np.ndarray
    I2: np.ndarray
    I3: np.ndarray
    profit1: float
    profit2: float
    profit3: float
    totalProfit: float


def solve_three_type_insurance_linprog(
    t: np.ndarray,      
    S1: np.ndarray,     
    S2: np.ndarray,     
    S3: np.ndarray,     
    g1S1: np.ndarray,   
    g2S2: np.ndarray,   
    g3S3: np.ndarray,   
    v1: float,          
    v2: float,          
    v3: float,          
    method: str="highs"
) -> LPSolution3:

    t=np.asarray(t, dtype=float).reshape(-1)
    S1=np.asarray(S1, dtype=float).reshape(-1)
    S2=np.asarray(S2, dtype=float).reshape(-1)
    S3=np.asarray(S3, dtype=float).reshape(-1)
    g1S1=np.asarray(g1S1, dtype=float).reshape(-1)
    g2S2=np.asarray(g2S2, dtype=float).reshape(-1)
    g3S3=np.asarray(g3S3, dtype=float).reshape(-1)
    if not (t.size>=2):
        raise ValueError("t must have length N>=1.")
    if abs(t[0])>1e-12:
        raise ValueError("Grid must start at t0=0.")
    if np.any(np.diff(t)<=0):
        raise ValueError("Grid t must be increasing.")

    if not (np.isscalar(v1) and np.isscalar(v2) and np.isscalar(v3)):
        raise ValueError("v1, v2 and v3 must be scalars.")
    if not (0<=v1<= 1 and 0<=v2<=1 and 0<=v3<=1):
        raise ValueError("v1, v2 and v3 must be in [0,1].")
    if abs((v1 + v2 + v3) - 1.0)>1e-12:
        raise ValueError("v1+v2+v3 must equal 1.")

    N=t.size - 1     
    dt=np.diff(t)    
    tk=t[1:]        \

    if not (S1.size==S2.size==S3.size==g1S1.size==g2S2.size==g3S3.size==N):         
        raise ValueError("S1, S2, S3, g1S1, g2S2, g3S3 must all have length N=len(t)-1 and correspond to t1...tN.")

    # x = [dI1(1...N), dI2(1...N), dI3(1...N), pi1, pi2, pi3]
    nvar = 3*N+3
    idx_dI1=slice(0, N)
    idx_dI2=slice(N, 2*N)
    idx_dI3=slice(2*N, 3*N)
    idx_pi1=3*N
    idx_pi2=3*N+1
    idx_pi3=3*N+2

    # totalProfit=v1*(pi1-S1·dI1)+v2*(pi2-S2·dI2)+v3*(pi3-S3·dI3)
    f = np.zeros(nvar)
    f[idx_dI1]=v1 * S1
    f[idx_dI2]=v2 * S2
    f[idx_dI3]=v3 * S3
    f[idx_pi1]=-v1
    f[idx_pi2]=-v2
    f[idx_pi3]=-v3

    # Initialize lists of constraint rows for A and B
    A_rows = []
    B_rows = []

    #Construct inequalities with coefficients in A and right-hand sides in B
    def add_row(coeff: np.ndarray, rhs: float):
        A_rows.append(coeff)
        B_rows.append(rhs)

    #IR constraints
    # IR1
    row=np.zeros(nvar)
    row[idx_dI1]=-g1S1  
    row[idx_pi1]=1    
    add_row(row, 0)    
    # IR2
    row=np.zeros(nvar)
    row[idx_dI2]=-g2S2    
    row[idx_pi2]=1    
    add_row(row, 0)    
    # IR3
    row=np.zeros(nvar)
    row[idx_dI3]=-g3S3    
    row[idx_pi3]=1    
    add_row(row, 0)    

    #SC constraints
    #SC1,2
    row = np.zeros(nvar)
    row[idx_dI1]=-g1S1
    row[idx_dI2]=g1S1
    row[idx_pi1]=1
    row[idx_pi2]=-1
    add_row(row, 0)
    #SC1,3
    row = np.zeros(nvar)
    row[idx_dI1]=-g1S1
    row[idx_dI3]=g1S1
    row[idx_pi1]=1
    row[idx_pi3]=-1
    add_row(row, 0)
    #SC2,1
    row=np.zeros(nvar)
    row[idx_dI2]=-g2S2
    row[idx_dI1]=g2S2
    row[idx_pi2]=1
    row[idx_pi1]=-1
    add_row(row,0)
    #SC2,3
    row=np.zeros(nvar)
    row[idx_dI2]=-g2S2
    row[idx_dI3]=g2S2
    row[idx_pi2]=1
    row[idx_pi3]=-1
    add_row(row,0)
    #SC3,1
    row=np.zeros(nvar)
    row[idx_dI3]=-g3S3
    row[idx_dI1]=g3S3
    row[idx_pi3]=1
    row[idx_pi1]=-1
    add_row(row,0)
    #SC3,2
    row=np.zeros(nvar)
    row[idx_dI3]=-g3S3
    row[idx_dI2]=g3S3
    row[idx_pi3]=1
    row[idx_pi2]=-1
    add_row(row,0)

    # Construct A_cum to express I(tk) <= tk
    A_cum = np.tril(np.ones((N, N)))

    #For type 1: A_cum * dI1 <= tk
    for k in range(N):
        row = np.zeros(nvar)
        row[idx_dI1] = A_cum[k, :]
        add_row(row, tk[k])
    #For type 2: A_cum * dI2 <= tk
    for k in range(N):
        row = np.zeros(nvar)
        row[idx_dI2] = A_cum[k, :]
        add_row(row, tk[k])
    # For type 3: A_cum * dI3 <= tk
    for k in range(N):
        row = np.zeros(nvar)
        row[idx_dI3] = A_cum[k, :]
        add_row(row, tk[k])
    
    # Slope1: dI1 <= dt (type 1 indemnity cannot increase faster than the loss)
    for k in range(N):
        row=np.zeros(nvar)
        row[k]=1
        add_row(row, dt[k])

    # Slope2: dI2 <= dt (type 2 indemnity cannot increase faster than the loss)
    for k in range(N):
        row=np.zeros(nvar)
        row[N + k]=1
        add_row(row, dt[k])

    # Slope3: dI3 <= dt (type 3 indemnity cannot increase faster than the loss)
    for k in range(N):
        row=np.zeros(nvar)
        row[2*N+k]=1
        add_row(row, dt[k])

    A_ub=np.vstack(A_rows)
    B_ub=np.array(B_rows)
    bounds = [(0.0, None)] * nvar

    # Call linprog
    res = linprog(
        c=f,
        A_ub=A_ub,
        b_ub=B_ub,
        bounds=bounds,
        method=method,
    )

    # A nonzero status indicates an unsuccessful optimization 
    if res.status != 0:
        return LPSolution3(
            status=res.status,
            message=res.message,
            objectiveValueMinimized=float(res.fun) if res.fun is not None else float("nan"),

            pi1=float("nan"),
            pi2=float("nan"),
            pi3=float("nan"),

            dI1=np.full(N, np.nan),
            dI2=np.full(N, np.nan),
            dI3=np.full(N, np.nan),

            I1=np.full(N + 1, np.nan),
            I2=np.full(N + 1, np.nan),
            I3=np.full(N + 1, np.nan),

            profit1=float("nan"),
            profit2=float("nan"),
            profit3=float("nan"),
            totalProfit=float("nan"),
        )

    # Successful optimization
    x = res.x

    dI1 = x[idx_dI1]
    dI2 = x[idx_dI2]
    dI3 = x[idx_dI3]
    pi1 = x[idx_pi1]
    pi2 = x[idx_pi2]
    pi3 = x[idx_pi3]

    I1 = np.concatenate(([0.0], np.cumsum(dI1)))
    I2 = np.concatenate(([0.0], np.cumsum(dI2)))
    I3 = np.concatenate(([0.0], np.cumsum(dI3)))

    profit1 = pi1 - np.dot(S1, dI1)
    profit2 = pi2 - np.dot(S2, dI2)
    profit3 = pi3 - np.dot(S3, dI3)
    totalProfit = v1 * profit1 + v2 * profit2 + v3 * profit3

    # Return the final results
    return LPSolution3(
        status=res.status,
        message=res.message,
        objectiveValueMinimized=float(res.fun),

        pi1=float(pi1),
        pi2=float(pi2),
        pi3=float(pi3),

        dI1=dI1,
        dI2=dI2,
        dI3=dI3,

        I1=I1,
        I2=I2,
        I3=I3,

        profit1=float(profit1),
        profit2=float(profit2),
        profit3=float(profit3),
        totalProfit=float(totalProfit),
    )




def survival_lomax(tk: np.ndarray, kappa: float, xi: float) -> np.ndarray:
    return (kappa / (kappa + tk)) ** xi


def g_tvar(u: np.ndarray, alpha: float) -> np.ndarray:
    return np.minimum(u / (1.0 - alpha), 1.0)


def g_var(u: np.ndarray, alpha: float) -> np.ndarray:
    return (u > 1.0 - alpha).astype(float)


def one_line_metrics3(sol, t, S1, S2, S3):

    tk = t[1:]

    L1 = np.nanmax(sol.I1)
    L2 = np.nanmax(sol.I2)
    L3 = np.nanmax(sol.I3)

    full_gap1 = np.nanmax(np.abs(sol.I1[1:] - tk))
    full_gap2 = np.nanmax(np.abs(sol.I2[1:] - tk))
    full_gap3 = np.nanmax(np.abs(sol.I3[1:] - tk))

    obj_check = sol.totalProfit + sol.objectiveValueMinimized

    return L1, L2, L3, full_gap1, full_gap2, full_gap3, obj_check


def constraint_gaps3(sol, g1S1, g2S2, g3S3, tol=1e-8):

    pis = [sol.pi1, sol.pi2, sol.pi3]
    dIs = [sol.dI1, sol.dI2, sol.dI3]
    gSs = [g1S1, g2S2, g3S3]

    result = {}

    # IR gaps
    for i in range(3):
        Vi_Ii = np.dot(gSs[i], dIs[i])
        gap = pis[i] - Vi_Ii

        result[f"IR{i+1}_gap"] = float(gap)
        result[f"IR{i+1}_binding"] = abs(gap) < tol

    # SC gaps
    for i in range(3):
        for j in range(3):
            if i == j:
                continue

            Vi_Ii = np.dot(gSs[i], dIs[i])
            Vi_Ij = np.dot(gSs[i], dIs[j])

            gap = (pis[i] - Vi_Ii) - (pis[j] - Vi_Ij)

            result[f"SC{i+1}{j+1}_gap"] = float(gap)
            result[f"SC{i+1}{j+1}_binding"] = abs(gap) < tol

    return result

def original_risk_values3(t, S1, S2, S3):
    dt = np.diff(t)
    # Original risk value for Type 1 loss X1: E[X1]
    risk1_original = np.dot(S1, dt)
    # Original risk value for Type 2 loss X2: E[X2]
    risk2_original = np.dot(S2, dt)
    # Original risk value for Type 3 loss X3: E[X3]
    risk3_original = np.dot(S3, dt)

    return float(risk1_original), float(risk2_original), float(risk3_original)

if __name__ == "__main__":
    # Risk measure levels
    alpha1 = 0.99 
    alpha2 = 0.99    
    alpha3 = 0.95     

    kappa1, xi1 = 20.0, 5.0
    kappa2, xi2 = 20.0, 5.0
    kappa3, xi3 = 6.0, 2.05

    v1 = 0.3
    v2 = 0.2
    v3 = 0.5

    Tmax = 1000.0
    N = 2000
    t = np.linspace(0.0, Tmax, N + 1)
    tk = t[1:]

    S1 = survival_lomax(tk, kappa1, xi1)
    S2 = survival_lomax(tk, kappa2, xi2)
    S3 = survival_lomax(tk, kappa3, xi3)

    g1S1 = g_tvar(S1, alpha1)  
    g2S2 = g_var(S2, alpha2)  
    g3S3 = g_tvar(S3, alpha3)   


    sol = solve_three_type_insurance_linprog(
        t=t,
        S1=S1,
        S2=S2,
        S3=S3,
        g1S1=g1S1,
        g2S2=g2S2,
        g3S3=g3S3,
        v1=v1,
        v2=v2,
        v3=v3,
        method="highs",
    )


    print("\n Three-Type Insurance LP Result ")
    print(f"status  = {sol.status}")
    print(f"message = {sol.message}")

    if sol.status != 0:
        raise RuntimeError("LP did not solve successfully.")

    L1, L2, L3, full_gap1, full_gap2, full_gap3, obj_check = one_line_metrics3(
        sol, t, S1, S2, S3
    )
    checks = constraint_gaps3(sol, g1S1, g2S2, g3S3)
    
    risk1_original, risk2_original, risk3_original = original_risk_values3(
    t, S1, S2, S3
    )

    # First table: Check premiums, profits, maximum indemnities, etc., for the three insured types.
    print("\n1. Main result table:")
    print(
        f"{'Type':<8} "
        f"{'original risk':>14} "
        f"{'premium pi':>14} "
        f"{'profit':>14} "
        f"{'L=max(I)':>14} "
        f"{'full gap':>14}"
    )
    
    main_rows = [
    ("Type 1", risk1_original, sol.pi1, sol.profit1, L1, full_gap1),
    ("Type 2", risk2_original, sol.pi2, sol.profit2, L2, full_gap2),
    ("Type 3", risk3_original, sol.pi3, sol.profit3, L3, full_gap3),
    ] 
    
    for row in main_rows:
        type_name, original_risk, premium, profit, L, full_gap = row
        print(
            f"{type_name:<8} "
            f"{original_risk:14.6f} "
            f"{premium:14.6f} "
            f"{profit:14.6f} "
            f"{L:14.6f} "
            f"{full_gap:14.6e}"
        )


    # Second table: Check whether the maximum profit has been achieved.
    print("\n2. Objective check table:")
    print(f"{'Quantity':<45} {'Value':>25}")
    print(f"{'objectiveValueMinimized':<45} {sol.objectiveValueMinimized:25.6e}")
    print(f"{'totalProfit':<45} {sol.totalProfit:25.6e}")
    print(f"{'totalProfit + objectiveValueMinimized':<45} {obj_check:25.6e}")
  
    # Third table: Check the IR constraints.
    print("\n3. IR constraint binding table:")
    print(
        f"{'Constraint':<12} "
        f"{'Meaning':<38} "
        f"{'Gap':>25} "
        f"{'Binding':>10}"
    )
    IR_rows = [
        ("IR1", "Type 1 IR", checks["IR1_gap"], checks["IR1_binding"]),
        ("IR2", "Type 2 IR", checks["IR2_gap"], checks["IR2_binding"]),
        ("IR3", "Type 3 IR", checks["IR3_gap"], checks["IR3_binding"]),
    ]
    for constraint, meaning, gap, binding in IR_rows:
        print(
            f"{constraint:<12} "
            f"{meaning:<38} "
            f"{gap:25.3e} "
            f"{str(binding):>10}"
        )

    # Fourth table: Check the SC constraints.
    print("\n4. SC constraint binding table:")
    print(
        f"{'Constraint':<12} "
        f"{'Meaning':<38} "
        f"{'Gap':>25} "
        f"{'Binding':>10}"
    )

    SC_rows = [
        ("SC12", "Type 1 does not mimic Type 2", checks["SC12_gap"], checks["SC12_binding"]),
        ("SC13", "Type 1 does not mimic Type 3", checks["SC13_gap"], checks["SC13_binding"]),
        ("SC21", "Type 2 does not mimic Type 1", checks["SC21_gap"], checks["SC21_binding"]),
        ("SC23", "Type 2 does not mimic Type 3", checks["SC23_gap"], checks["SC23_binding"]),
        ("SC31", "Type 3 does not mimic Type 1", checks["SC31_gap"], checks["SC31_binding"]),
        ("SC32", "Type 3 does not mimic Type 2", checks["SC32_gap"], checks["SC32_binding"]),
    ]

    for constraint, meaning, gap, binding in SC_rows:
        print(
            f"{constraint:<12} "
            f"{meaning:<38} "
            f"{gap:25.3e} "
            f"{str(binding):>10}"
        )

    #figure
    plt.figure()
    plt.plot(t, sol.I1, label=r"$I_1^*$: Type 1, TVaR$_{0.99}$")
    plt.plot(t, sol.I2, label=r"$I_2^*$: Type 2, VaR$_{0.99}$")
    plt.plot(t, sol.I3, label=r"$I_3^*$: Type 3, TVaR$_{0.95}$")

    plt.xlabel("Loss amount x")
    plt.ylabel("Indemnity I(x)")
    plt.title("Optimal indemnity functions for three types")
    plt.xlim(0, 1000)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()