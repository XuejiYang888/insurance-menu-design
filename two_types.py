import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional
from scipy.optimize import linprog
import matplotlib.pyplot as plt

@dataclass
class LPSolution:
    status: int          
    message: str   
    objectiveValueMinimized: float      # Minimized negative profit
    pi1: float     #Optimal premium for type 1
    pi2: float     #Optimal premium for type 2    
    dI1: np.ndarray    #Indemnity increments for type 1
    dI2: np.ndarray    #Indemnity increments for type 2
    I1: np.ndarray    #Cumulative indemnity for type 1
    I2: np.ndarray    #Cumulative indemnity for type 2
    profit1: float    #Profit for type 1
    profit2: float    #Profit for type 2
    totalProfit: float     #Weighted profit

def solve_two_type_insurance_linprog(
    t: np.ndarray,    #Grid points from t0 to tN
    S1: np.ndarray,   # Survival function for type 1
    S2: np.ndarray,   #Survival function for type 2
    g1S1: np.ndarray,   #Distorted survival function for type 1
    g2S2: np.ndarray,   #Distorted survival function for type 2
    v: float,    #Market weight
    method: str="highs"  
) -> LPSolution:  #Return an LPSolution object

    # Convert t, S1, S2, g1S1, and g2S2 to one-dimensional float arrays
    t=np.asarray(t, dtype=float).reshape(-1)
    S1=np.asarray(S1, dtype=float).reshape(-1)
    S2=np.asarray(S2, dtype=float).reshape(-1)
    g1S1=np.asarray(g1S1, dtype=float).reshape(-1)
    g2S2=np.asarray(g2S2, dtype=float).reshape(-1)
    if not (t.size>=2):     #Ensure that t contains at least two points
        raise ValueError("t must have length N>=1.")
    if abs(t[0])>1e-12:     #Allow a small numerical tolerance for t0
        raise ValueError("Grid must start at t0=0.")
    if np.any(np.diff(t)<=0):     #Ensure that dt > 0
        raise ValueError("Grid t must be increasing.")
    if not (np.isscalar(v) and 0<=v<=1):    #Ensure that the market weight lies between 0 and 1
        raise ValueError("v must be a scalar in [0,1].")

    N = t.size-1    #The length of t is N + 1
    dt = np.diff(t)    #Define the grid widths dt   
    tk = t[1:]     #Define the grid points tk   

    if not (S1.size==S2.size==g1S1.size==g2S2.size==N):           #Ensure that all these arrays have length N
        raise ValueError("S1,S2,g1S1,g2S2 must all have length N=len(t)-1 and correspond to t1...tN.")

    # Use [dI1(1...N), dI2(1...N), pi1, pi2], a vector in R^(2N+2)
    nvar=2*N + 2
    idx_dI1=slice(0, N)
    idx_dI2=slice(N, 2*N)
    idx_pi1=2*N
    idx_pi2=2*N + 1
    
    f = np.zeros(nvar)    #Initialize all coefficients to zero
    #Set the coefficients of negative total profit using the derived profit formula
    f[idx_dI1]=v * S1    #Coefficients for dI1
    f[idx_dI2]=(1 - v) * S2    #Coefficients for dI2
    f[idx_pi1]=-v    #Coefficient for pi1
    f[idx_pi2]=-(1 - v)    #Coefficient for pi2

    # Initialize lists of constraint rows for A and B
    A_rows=[]
    B_rows=[]
    
    #Construct inequalities with coefficients in A and right-hand sides in B
    def add_row(coeff: np.ndarray, rhs: float):
        A_rows.append(coeff)
        B_rows.append(rhs)

    # IR1 constraint
    row=np.zeros(nvar)
    row[idx_dI1]=-g1S1    #Coefficient of dI1 on the left-hand side
    row[idx_pi1]=1    #Coefficient of pi1 on the left-hand side
    add_row(row, 0)    #The right-hand side is zero

    # IR2 constraint
    row=np.zeros(nvar)
    row[idx_dI2]=-g2S2
    row[idx_pi2]=1
    add_row(row, 0)

    # SC1 constraint
    row = np.zeros(nvar)
    row[idx_dI1]=-g1S1
    row[idx_dI2]=g1S1
    row[idx_pi1]=1
    row[idx_pi2]=-1
    add_row(row, 0)

    # SC2 constraint
    row = np.zeros(nvar)
    row[idx_dI1]=g2S2
    row[idx_dI2]=-g2S2
    row[idx_pi2]=1
    row[idx_pi1]=-1
    add_row(row, 0)

     # Construct A_cum to express I(tk) <= tk
    A_cum=np.tril(np.ones((N, N)))  

    for k in range(N):
        row=np.zeros(nvar)
        row[idx_dI1]=A_cum[k, :]
        add_row(row, tk[k])      #For type 1: A_cum * dI1 <= tk
    for k in range(N):
        row=np.zeros(nvar)
        row[idx_dI2]=A_cum[k, :]
        add_row(row, tk[k])    #For type 2: A_cum * dI2 <= tk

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
    
    #Stack the left-hand-side coefficients A and the right-hand-side values B
    A_ub=np.vstack(A_rows)
    B_ub=np.array(B_rows)

    # Ensure that all variables in x are nonnegative
    bounds=[(0.0, None)] * nvar

    # Call linprog
    res=linprog(
        c=f,
        A_ub=A_ub,
        b_ub=B_ub,
        bounds=bounds,
        method=method,
    )

    # A nonzero status indicates an unsuccessful optimization
    if res.status!=0:
        return LPSolution(
            status=res.status,
            message=res.message,
            objectiveValueMinimized=float(res.fun) if res.fun is not None else float("nan"),
            pi1=float("nan"),
            pi2=float("nan"),
            dI1=np.full(N, np.nan),
            dI2=np.full(N, np.nan),
            I1=np.full(N+1, np.nan),
            I2=np.full(N+1, np.nan),
            profit1=float("nan"),
            profit2=float("nan"),
            totalProfit=float("nan"),
        )

    # Successful optimization
    x = res.x   #Retrieve the solution vector of length 2N + 2
    dI1=x[idx_dI1]    #Extract the first N entries for dI1
    dI2=x[idx_dI2]    #Extract the next N entries for dI2
    pi1=x[idx_pi1]    #Extract pi1
    pi2=x[idx_pi2]    #Extract pi2

    # Obtain I1 and I2 by cumulatively summing dI1 and dI2
    I1=np.concatenate(([0.0], np.cumsum(dI1)))
    I2=np.concatenate(([0.0], np.cumsum(dI2)))

    # Calculate the profits for types 1 and 2 and their weighted total
    profit1=pi1-np.dot(S1, dI1)
    profit2=pi2-np.dot(S2, dI2)
    totalProfit=v * profit1 + (1 - v) * profit2

    # Return the final results
    return LPSolution(
        status=res.status,
        message=res.message,
        objectiveValueMinimized=float(res.fun),
        pi1=float(pi1),
        pi2=float(pi2),
        dI1=dI1,
        dI2=dI2,
        I1=I1,
        I2=I2,
        profit1=float(profit1),
        profit2=float(profit2),
        totalProfit=float(totalProfit),
    )




#Part 1
def survival_lomax(tk: np.ndarray, kappa: float, xi: float)->np.ndarray:
    return (kappa/(kappa + tk))**xi

def g_tvar(u: np.ndarray, alpha: float)->np.ndarray:
    return np.minimum(u/(1.0-alpha), 1.0)

def one_line_metrics(sol, t, S1, S2):
    tk=t[1:]
    L1=np.nanmax(sol.I1)        
    full_gap2=np.nanmax(np.abs(sol.I2[1:]-tk))  # Check whether I2 is close to full insurance
    obj_check=sol.totalProfit+sol.objectiveValueMinimized  # This should be close to zero
    return L1, full_gap2, obj_check

def premium_identity_gap(sol, g1S1, g2S2):
    pi1_implied=np.dot(g1S1, sol.dI1)
    pi2_implied=(
        np.dot(g1S1, sol.dI1)
        -np.dot(g2S2, sol.dI1)
        +np.dot(g2S2, sol.dI2)
    )
    pi1_gap=sol.pi1-pi1_implied
    pi2_gap=sol.pi2-pi2_implied
    return float(pi1_implied), float(pi1_gap), float(pi2_implied), float(pi2_gap)

def initial_risk_values(t, S1, S2):
    dt = np.diff(t)
    # Initial risk value E[X1] for type 1
    risk1_initial = np.dot(S1, dt)
    # Initial risk value E[X2] for type 2
    risk2_initial = np.dot(S2, dt)
    return float(risk1_initial), float(risk2_initial)

if __name__ == "__main__":
    #Example used in the thesis
    alpha1, alpha2=0.99, 0.95
    kappa1, xi1=20.0, 5.0
    kappa2=6.0
    v=0.3

    # Truncation and grid
    Tmax=1000.0
    N=2000
    t=np.linspace(0.0, Tmax, N + 1)
    tk=t[1:]

    xi2_list=[2.05, 2.00, 1.95, 1.90, 1.85, 1.80]

    # print the results
    print("xi2 | status |    pi1    pi2 | risk1_X risk2_X | pi1_gap   pi2_gap |   L1=max(I1) | I2_full_gap | totalProfit | obj_check")
    print("-"*145)

    for xi2 in xi2_list:
        S1=survival_lomax(tk, kappa1, xi1)
        S2=survival_lomax(tk, kappa2, xi2)
        g1S1=g_tvar(S1, alpha1)
        g2S2=g_tvar(S2, alpha2)

        sol=solve_two_type_insurance_linprog(t, S1, S2, g1S1, g2S2, v, method="highs")

        # If optimization fails, print a brief message and skip this case
        if sol.status!=0:
            print(f"{xi2:>3.2f} |  {sol.status:>3d}   |  FAILED: {sol.message}")
            continue

        L1, full_gap2, obj_check=one_line_metrics(sol, t, S1, S2)
        pi1_imp, pi1_gap, pi2_imp, pi2_gap=premium_identity_gap(sol, g1S1, g2S2)
        risk1_initial, risk2_initial = initial_risk_values(t, S1, S2)

        print(f"{xi2:>3.2f} |  {sol.status:>3d}   | "
              f"{sol.pi1:7.4f} {sol.pi2:7.4f} | "
              f"{risk1_initial:7.4f} {risk2_initial:7.4f} | "
              f"{pi1_gap:9.2e} {pi2_gap:9.2e} | "
              f"{L1:11.4f} | "
              f"{full_gap2:10.3e} | "
              f"{sol.totalProfit:10.4f} | "
              f"{obj_check:9.2e}")


    cases = [
        ("Fig.2(a)", 2.05, [0.01, 0.5, 0.9, 0.99, 0.995]),
        ("Fig.2(b)", 1.80, [0.01, 0.3, 0.5, 0.7, 0.9]),
    ]

    for tag, xi2_fixed, v_list in cases:

        S1=survival_lomax(tk, kappa1, xi1)
        S2=survival_lomax(tk, kappa2, xi2_fixed)
        g1S1=g_tvar(S1, alpha1)
        g2S2=g_tvar(S2, alpha2)

        print(f"\n--- {tag}: xi2 = {xi2_fixed:.2f} ---")
        print("v     | status |    pi1    pi2 | risk1_X risk2_X | pi1_gap   pi2_gap |   L1=max(I1) | I2_full_gap | totalProfit | obj_check")
        print("-"*147)

        for v_test in v_list:
            sol_v=solve_two_type_insurance_linprog(t, S1, S2, g1S1, g2S2, v_test, method="highs")

            if sol_v.status!=0:
                print(f"{v_test:>5.3f} |  {sol_v.status:>3d}   |  FAILED: {sol_v.message}")
                continue

            L1, full_gap2, obj_check=one_line_metrics(sol_v, t, S1, S2)
            pi1_imp, pi1_gap, pi2_imp, pi2_gap=premium_identity_gap(sol_v, g1S1, g2S2)
            risk1_initial, risk2_initial = initial_risk_values(t, S1, S2)
            print(f"{v_test:>5.3f} |  {sol_v.status:>3d}   | "
                  f"{sol_v.pi1:7.4f} {sol_v.pi2:7.4f} | "
                  f"{risk1_initial:7.4f} {risk2_initial:7.4f} | "
                  f"{pi1_gap:9.2e} {pi2_gap:9.2e} | "
                  f"{L1:11.4f} | "
                  f"{full_gap2:10.3e} | "
                  f"{sol_v.totalProfit:10.4f} | "
                  f"{obj_check:9.2e}")

    # Plot the results
    def solve_I1_curve(xi2_val, v_val):
        S1_=survival_lomax(tk, kappa1, xi1)
        S2_=survival_lomax(tk, kappa2, xi2_val)
        g1S1_=g_tvar(S1_, alpha1)
        g2S2_=g_tvar(S2_, alpha2)
        sol_=solve_two_type_insurance_linprog(t, S1_, S2_, g1S1_, g2S2_, v_val, method="highs")
        return sol_

    # Figure 1: Fix v = 0.3 and vary xi2
    v_fixed=0.3
    xi2_list_fig1=[2.05, 2.00, 1.95, 1.90, 1.85, 1.80]

    plt.figure()
    for xi2_val in xi2_list_fig1:
        sol_=solve_I1_curve(xi2_val, v_fixed)
        if sol_.status!=0:
            print(f"[Fig.1] xi2={xi2_val:.2f} FAILED: {sol_.message}")
            continue
        plt.plot(t, sol_.I1, label=rf"$\xi_2={xi2_val:.2f}$")

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure1: $I_1^*$ under different $\xi_2$ (fixed $v=0.3$)")
    plt.xlim(0, 1000)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Figure 2: Fix xi2 = 2.05 and vary v
    xi2_fixed_a=2.05
    v_list_a=[0.01, 0.5, 0.9, 0.99, 0.995]

    plt.figure()
    linestyles=["-", "--", "-.", ":", (0, (1, 5))]
    markers=["", "", "", "", "o"]

    for i, v_val in enumerate(v_list_a):
        sol_=solve_I1_curve(xi2_fixed_a, v_val)
        if sol_.status!=0:
            continue

        plt.plot(
            t,
            sol_.I1,
            linestyle=linestyles[i],
            marker=markers[i],
            markevery=80,
            label=rf"$v={v_val:g}$"
        )

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure 2: $I_1^*$ for different $v$ ($\xi_2=2.05$)")
    plt.xlim(0, 1000)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Figure 3: Fix xi2 = 1.8 and vary v
    xi2_fixed_b=1.80
    v_list_b=[0.01, 0.3, 0.5, 0.7, 0.9]

    plt.figure()
    linestyles=["-", "--", "-.", ":", (0, (1, 5))]
    markers=["", "", "", "", "o"]

    for i, v_val in enumerate(v_list_b):
        sol_=solve_I1_curve(xi2_fixed_b, v_val)
        if sol_.status!=0:
            continue
        plt.plot(
            t,
            sol_.I1,
            linestyle=linestyles[i],
            marker=markers[i],
            markevery=40,
            label=rf"$v={v_val:g}$"
        )

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure 3: $I_1^*$ for different $v$ ($\xi_2=1.8$)")
    plt.xlim(0, 400)  
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.show()




#Part 2
def survival_lomax(tk: np.ndarray, kappa: float, xi: float)->np.ndarray:
    return (kappa/(kappa + tk))**xi

def g_tvar(u: np.ndarray, alpha: float)->np.ndarray:
    return np.minimum(u/(1.0-alpha), 1.0)

def g_var(u: np.ndarray, alpha: float)->np.ndarray:         #Add definition of VaR
    return (u > 1.0-alpha).astype(float)

def one_line_metrics(sol, t, S1, S2):
    tk=t[1:]
    L1=np.nanmax(sol.I1)        
    full_gap2=np.nanmax(np.abs(sol.I2[1:]-tk))  # Check whether I2 is close to full insurance
    obj_check=sol.totalProfit+sol.objectiveValueMinimized  # This should be close to zero
    return L1, full_gap2, obj_check

def IR_constraint_gap(sol, g1S1, g2S2):
    pi1_implied=np.dot(g1S1, sol.dI1)
    pi2_implied=np.dot(g2S2, sol.dI2)

    IR1_gap=sol.pi1-pi1_implied
    IR2_gap=sol.pi2-pi2_implied
    return float(pi1_implied), float(IR1_gap), float(pi2_implied), float(IR2_gap)

def sc_constraint_gap(sol, g1S1, g2S2):
    U11=np.dot(g1S1, sol.dI1)-sol.pi1
    U12=np.dot(g1S1, sol.dI2)-sol.pi2

    U22=np.dot(g2S2, sol.dI2)-sol.pi2
    U21=np.dot(g2S2, sol.dI1)-sol.pi1

    SC1_gap=U12-U11
    SC2_gap=U21-U22

    return float(U11), float(U12), float(SC1_gap), float(U22), float(U21), float(SC2_gap)

def initial_risk_values(t, S1, S2):
    dt = np.diff(t)
    # Initial risk value E[X1] for type 1
    risk1_initial = np.dot(S1, dt)
    # Initial risk value E[X2] for type 2
    risk2_initial = np.dot(S2, dt)
    return float(risk1_initial), float(risk2_initial)

if __name__ == "__main__":
    alpha1, alpha2=0.99, 0.95
    kappa1, xi1=20.0, 5.0
    kappa2=6.0
    v=0.3

    # Truncation and grid
    Tmax=1000.0
    N=2000
    t=np.linspace(0.0, Tmax, N + 1)
    tk=t[1:]

    xi2_list=[2.05, 2.00, 1.95, 1.90, 1.85, 1.80]

    #print the results
    print("xi2 | status | risk1_X  risk2_X |    pi1    pi2 | IR1_gap   IR2_gap | SC1_gap   SC2_gap |   L1=max(I1) | I2_full_gap | totalProfit | obj_check")
    print("-"*165)

    for xi2 in xi2_list:
        S1=survival_lomax(tk, kappa1, xi1)
        S2=survival_lomax(tk, kappa2, xi2)
        g1S1=g_tvar(S1, alpha1)
        g2S2=g_var(S2, alpha2)      

        sol=solve_two_type_insurance_linprog(t, S1, S2, g1S1, g2S2, v, method="highs")

        # If optimization fails, print a brief message and skip this case
        if sol.status!=0:
            print(f"{xi2:>3.2f} |  {sol.status:>3d}   |  FAILED: {sol.message}")
            continue

        L1, full_gap2, obj_check=one_line_metrics(sol, t, S1, S2)
        pi1_imp, IR1_gap, pi2_imp, IR2_gap=IR_constraint_gap(sol, g1S1, g2S2)
        U11, U12, SC1_gap, U22, U21, SC2_gap=sc_constraint_gap(sol, g1S1, g2S2)
        risk1_initial, risk2_initial = initial_risk_values(t, S1, S2)
        print(f"{xi2:>3.2f} |  {sol.status:>3d}   | "
              f"{risk1_initial:7.4f} {risk2_initial:7.4f} | "
              f"{sol.pi1:7.4f} {sol.pi2:7.4f} | "
              f"{IR1_gap:9.2e} {IR2_gap:9.2e} | "
              f"{SC1_gap:9.2e} {SC2_gap:9.2e} | "
              f"{L1:11.4f} | "
              f"{full_gap2:10.3e} | "
              f"{sol.totalProfit:10.4f} | "
              f"{obj_check:9.2e}")


    cases = [
        ("Fig.2(a)", 2.05, [0.01, 0.5, 0.9, 0.99, 0.995]),
        ("Fig.2(b)", 1.80, [0.01, 0.3, 0.5, 0.7, 0.9]),
    ]

    for tag, xi2_fixed, v_list in cases:

        S1=survival_lomax(tk, kappa1, xi1)
        S2=survival_lomax(tk, kappa2, xi2_fixed)
        g1S1=g_tvar(S1, alpha1)
        g2S2=g_var(S2, alpha2)   

        print(f"\n--- {tag}: xi2 = {xi2_fixed:.2f} ---")
        print("v     | status | risk1_X  risk2_X |    pi1    pi2 | IR1_gap   IR2_gap | SC1_gap   SC2_gap |   L1=max(I1) | I2_full_gap | totalProfit | obj_check")
        print("-"*167)

        for v_test in v_list:
            sol_v=solve_two_type_insurance_linprog(t, S1, S2, g1S1, g2S2, v_test, method="highs")

            if sol_v.status!=0:
                print(f"{v_test:>5.3f} |  {sol_v.status:>3d}   |  FAILED: {sol_v.message}")
                continue

            L1, full_gap2, obj_check=one_line_metrics(sol_v, t, S1, S2)
            pi1_imp, IR1_gap, pi2_imp, IR2_gap=IR_constraint_gap(sol_v, g1S1, g2S2)
            U11, U12, SC1_gap, U22, U21, SC2_gap=sc_constraint_gap(sol_v, g1S1, g2S2)
            risk1_initial, risk2_initial = initial_risk_values(t, S1, S2)

            print(f"{v_test:>5.3f} |  {sol_v.status:>3d}   | "
                  f"{risk1_initial:7.4f} {risk2_initial:7.4f} | "
                  f"{sol_v.pi1:7.4f} {sol_v.pi2:7.4f} | "
                  f"{IR1_gap:9.2e} {IR2_gap:9.2e} | "
                  f"{SC1_gap:9.2e} {SC2_gap:9.2e} | "
                  f"{L1:11.4f} | "
                  f"{full_gap2:10.3e} | "
                  f"{sol_v.totalProfit:10.4f} | "
                  f"{obj_check:9.2e}") 

    # Plot the results
    def solve_I1_curve(xi2_val, v_val):
        S1_=survival_lomax(tk, kappa1, xi1)
        S2_=survival_lomax(tk, kappa2, xi2_val)
        g1S1_=g_tvar(S1_, alpha1)
        g2S2_=g_var(S2_, alpha2)   
        sol_=solve_two_type_insurance_linprog(t, S1_, S2_, g1S1_, g2S2_, v_val, method="highs")
        return sol_

    # Figure 1: Fix v = 0.3 and vary xi2
    v_fixed=0.3
    xi2_list_fig1=[2.05, 2.00, 1.95, 1.90, 1.85, 1.80]

    plt.figure()
    for xi2_val in xi2_list_fig1:
        sol_=solve_I1_curve(xi2_val, v_fixed)
        if sol_.status!=0:
            print(f"[Fig.1] xi2={xi2_val:.2f} FAILED: {sol_.message}")
            continue
        plt.plot(t, sol_.I1, label=rf"$\xi_2={xi2_val:.2f}$")

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure1: $I_1^*$ under different $\xi_2$ (fixed $v=0.3$)")
    plt.xlim(0, 1000)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Figure 2: Fix xi2 = 2.05 and vary v
    xi2_fixed_a=2.05
    v_list_a=[0.01, 0.5, 0.9, 0.99, 0.995]

    plt.figure()
    linestyles=["-", "--", "-.", ":", (0, (1, 5))]
    markers=["", "", "", "", "o"]

    for i, v_val in enumerate(v_list_a):
        sol_=solve_I1_curve(xi2_fixed_a, v_val)
        if sol_.status!=0:
            continue

        plt.plot(
            t,
            sol_.I1,
            linestyle=linestyles[i],
            marker=markers[i],
            markevery=80,
            label=rf"$v={v_val:g}$"
        )

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure 2: $I_1^*$ for different $v$ ($\xi_2=2.05$)")
    plt.xlim(0, 1000)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Figure 3: Fix xi2 = 1.8 and vary v
    xi2_fixed_b=1.80
    v_list_b=[0.01, 0.3, 0.5, 0.7, 0.9]

    plt.figure()
    linestyles=["-", "--", "-.", ":", (0, (1, 5))]
    markers=["", "", "", "", "o"]

    for i, v_val in enumerate(v_list_b):
        sol_=solve_I1_curve(xi2_fixed_b, v_val)
        if sol_.status!=0:
            continue
        plt.plot(
            t,
            sol_.I1,
            linestyle=linestyles[i],
            marker=markers[i],
            markevery=40,
            label=rf"$v={v_val:g}$"
        )

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure 3: $I_1^*$ for different $v$ ($\xi_2=1.8$)")
    plt.xlim(0, 400)  
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.show()




#Part 3
def survival_lomax(tk: np.ndarray, kappa: float, xi: float)->np.ndarray:
    return (kappa/(kappa + tk))**xi

def g_tvar(u: np.ndarray, alpha: float)->np.ndarray:
    return np.minimum(u/(1.0-alpha), 1.0)

def g_var(u: np.ndarray, alpha: float)->np.ndarray:         
    return (u > 1.0-alpha).astype(float)

def one_line_metrics(sol, t, S1, S2):
    tk=t[1:]
    L1=np.nanmax(sol.I1)        
    full_gap2=np.nanmax(np.abs(sol.I2[1:]-tk))  # Check whether I2 is close to full insurance
    obj_check=sol.totalProfit+sol.objectiveValueMinimized  # This should be close to zero
    return L1, full_gap2, obj_check

def IR_constraint_gap(sol, g1S1, g2S2):
    pi1_implied=np.dot(g1S1, sol.dI1)
    pi2_implied=np.dot(g2S2, sol.dI2)

    IR1_gap=sol.pi1-pi1_implied
    IR2_gap=sol.pi2-pi2_implied
    return float(pi1_implied), float(IR1_gap), float(pi2_implied), float(IR2_gap)

def sc_constraint_gap(sol, g1S1, g2S2):
    U11=np.dot(g1S1, sol.dI1)-sol.pi1
    U12=np.dot(g1S1, sol.dI2)-sol.pi2

    U22=np.dot(g2S2, sol.dI2)-sol.pi2
    U21=np.dot(g2S2, sol.dI1)-sol.pi1

    SC1_gap=U12-U11
    SC2_gap=U21-U22

    return float(U11), float(U12), float(SC1_gap), float(U22), float(U21), float(SC2_gap)

def original_risk_values(t, S1, S2):
    dt = np.diff(t)
    # Original risk value for Type 1 loss X1: E[X1]
    risk1_original = np.dot(S1, dt)
    # Original risk value for Type 2 loss X2: E[X2]
    risk2_original = np.dot(S2, dt)
    return float(risk1_original), float(risk2_original)

if __name__ == "__main__":
    alpha1, alpha2=0.9, 0.99
    kappa1, xi1=20.0, 5.0
    kappa2=6.0
    v=0.3

    # Truncation and grid
    Tmax=1000.0
    N=2000
    t=np.linspace(0.0, Tmax, N + 1)
    tk=t[1:]

    xi2_list=[2.05, 2.00, 1.95, 1.90, 1.85, 1.80]

    print("xi2 | status | Risk_X1  Risk_X2 |    pi1    pi2 | IR1_gap   IR2_gap | SC1_gap   SC2_gap |   L1=max(I1) | I2_full_gap | totalProfit | obj_check")
    print("-"*165)

    for xi2 in xi2_list:
        S1=survival_lomax(tk, kappa1, xi1)
        S2=survival_lomax(tk, kappa2, xi2)
        g1S1=g_tvar(S1, alpha1)
        g2S2=g_var(S2, alpha2)      

        sol=solve_two_type_insurance_linprog(t, S1, S2, g1S1, g2S2, v, method="highs")

        # If optimization fails, print a brief message and skip this case
        if sol.status!=0:
            print(f"{xi2:>3.2f} |  {sol.status:>3d}   |  FAILED: {sol.message}")
            continue

        L1, full_gap2, obj_check=one_line_metrics(sol, t, S1, S2)
        pi1_imp, IR1_gap, pi2_imp, IR2_gap=IR_constraint_gap(sol, g1S1, g2S2)
        U11, U12, SC1_gap, U22, U21, SC2_gap=sc_constraint_gap(sol, g1S1, g2S2)
        risk1_original, risk2_original = original_risk_values(t, S1, S2)

        print(f"{xi2:>3.2f} |  {sol.status:>3d}   | "
              f"{risk1_original:7.4f} {risk2_original:7.4f} | "
              f"{sol.pi1:7.4f} {sol.pi2:7.4f} | "
              f"{IR1_gap:9.2e} {IR2_gap:9.2e} | "
              f"{SC1_gap:9.2e} {SC2_gap:9.2e} | "
              f"{L1:11.4f} | "
              f"{full_gap2:10.3e} | "
              f"{sol.totalProfit:10.4f} | "
              f"{obj_check:9.2e}")


    cases = [
        ("Fig.2(a)", 2.05, [0.01, 0.5, 0.9, 0.99, 0.995]),
        ("Fig.2(b)", 1.80, [0.01, 0.3, 0.5, 0.7, 0.9]),
    ]

    for tag, xi2_fixed, v_list in cases:

        S1=survival_lomax(tk, kappa1, xi1)
        S2=survival_lomax(tk, kappa2, xi2_fixed)
        g1S1=g_tvar(S1, alpha1)
        g2S2=g_var(S2, alpha2)  

        print(f"\n--- {tag}: xi2 = {xi2_fixed:.2f} ---")
        print("v     | status | Risk_X1  Risk_X2 |    pi1    pi2 | IR1_gap   IR2_gap | SC1_gap   SC2_gap |   L1=max(I1) | I2_full_gap | totalProfit | obj_check")
        print("-"*167)

        for v_test in v_list:
            sol_v=solve_two_type_insurance_linprog(t, S1, S2, g1S1, g2S2, v_test, method="highs")

            if sol_v.status!=0:
                print(f"{v_test:>5.3f} |  {sol_v.status:>3d}   |  FAILED: {sol_v.message}")
                continue

            L1, full_gap2, obj_check=one_line_metrics(sol_v, t, S1, S2)
            pi1_imp, IR1_gap, pi2_imp, IR2_gap=IR_constraint_gap(sol_v, g1S1, g2S2)
            U11, U12, SC1_gap, U22, U21, SC2_gap=sc_constraint_gap(sol_v, g1S1, g2S2)
            risk1_original, risk2_original = original_risk_values(t, S1, S2)

            print(f"{v_test:>5.3f} |  {sol_v.status:>3d}   | "
                  f"{risk1_original:7.4f} {risk2_original:7.4f} | "
                  f"{sol_v.pi1:7.4f} {sol_v.pi2:7.4f} | "
                  f"{IR1_gap:9.2e} {IR2_gap:9.2e} | "
                  f"{SC1_gap:9.2e} {SC2_gap:9.2e} | "
                  f"{L1:11.4f} | "
                  f"{full_gap2:10.3e} | "
                  f"{sol_v.totalProfit:10.4f} | "
                  f"{obj_check:9.2e}") 

    # Plot the results
    def solve_I1_curve(xi2_val, v_val):
        S1_=survival_lomax(tk, kappa1, xi1)
        S2_=survival_lomax(tk, kappa2, xi2_val)
        g1S1_=g_tvar(S1_, alpha1)
        g2S2_=g_var(S2_, alpha2)   
        sol_=solve_two_type_insurance_linprog(t, S1_, S2_, g1S1_, g2S2_, v_val, method="highs")
        return sol_

    # Figure 1: Fix v = 0.3 and vary xi2
    v_fixed=0.3
    xi2_list_fig1=[2.05, 2.00, 1.95, 1.90, 1.85, 1.80]

    plt.figure()
    for xi2_val in xi2_list_fig1:
        sol_=solve_I1_curve(xi2_val, v_fixed)
        if sol_.status!=0:
            print(f"[Fig.1] xi2={xi2_val:.2f} FAILED: {sol_.message}")
            continue
        plt.plot(t, sol_.I1, label=rf"$\xi_2={xi2_val:.2f}$")

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure1: $I_1^*$ under different $\xi_2$ (fixed $v=0.3$)")
    plt.xlim(0, 1000)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Figure 2: Fix xi2 = 2.05 and vary v
    xi2_fixed_a=2.05
    v_list_a=[0.01, 0.5, 0.9, 0.99, 0.995]

    plt.figure()
    linestyles=["-", "--", "-.", ":", (0, (1, 5))]
    markers=["", "", "", "", "o"]

    for i, v_val in enumerate(v_list_a):
        sol_=solve_I1_curve(xi2_fixed_a, v_val)
        if sol_.status!=0:
            continue

        plt.plot(
            t,
            sol_.I1,
            linestyle=linestyles[i],
            marker=markers[i],
            markevery=80,
            label=rf"$v={v_val:g}$"
        )

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure 2: $I_1^*$ for different $v$ ($\xi_2=2.05$)")
    plt.xlim(0, 1000)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Figure 3: Fix xi2 = 1.8 and vary v
    xi2_fixed_b=1.80
    v_list_b=[0.01, 0.3, 0.5, 0.7, 0.9]

    plt.figure()
    linestyles=["-", "--", "-.", ":", (0, (1, 5))]
    markers=["", "", "", "", "o"]

    for i, v_val in enumerate(v_list_b):
        sol_=solve_I1_curve(xi2_fixed_b, v_val)
        if sol_.status!=0:
            continue
        plt.plot(
            t,
            sol_.I1,
            linestyle=linestyles[i],
            marker=markers[i],
            markevery=40,
            label=rf"$v={v_val:g}$"
        )

    plt.xlabel("Value of $X_1$")
    plt.ylabel("Indemnity for $X_1$")
    plt.title(r"Figure 3: $I_1^*$ for different $v$ ($\xi_2=1.8$)")
    plt.xlim(0, 400)  
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.show()