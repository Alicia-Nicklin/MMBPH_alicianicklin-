## Finding the current at which the resting and saddle equilibria meet

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import brentq

from Equlibrium1 import (PARAMS, I_MIN, I_MAX, PARAMETER_NOTE, equilibrium_current,
    equilibrium_jacobian, equilibrium_residual, w_nullcline, output_dir, current_label,
    render_figure, PINK, BLUE)


# 1. Calculating the Jacobian determinant

def determinant(V, params):
    """Find the determinant using our existing Jacobian."""
    J = equilibrium_jacobian(V, params)

    return np.linalg.det(J)


# 2. Checking that the equilibrium curve has a genuine turning point

def equilibrium_current_derivatives(V, params, h):
    """Calculate the gradient and curvature using central differences."""
    I_minus = equilibrium_current(V - h, params)
    I_centre = equilibrium_current(V, params)
    I_plus = equilibrium_current(V + h, params)
    first_derivative = (I_plus - I_minus) / (2 * h)
    second_derivative = (I_plus - 2 * I_centre + I_minus) / h**2

    return first_derivative, second_derivative


def verify_fold_derivatives(V_c, params):
    """Check that the gradient is approximately zero and the curvature is nonzero."""

    first, second = equilibrium_current_derivatives(V_c, params, h=0.0025)

    first_tolerance = 1e-5
    curvature_tolerance = 1e-4

    stationary_fold = (abs(first) <= first_tolerance)
    nonzero_curvature = (abs(second) > curvature_tolerance)

    nondegeneracy_verified = (stationary_fold and nonzero_curvature)

    return dict(first_derivative=first, second_derivative=second,
        nondegeneracy_verified=nondegeneracy_verified)


def main():
    """Identify the saddle-node and compare it with the observed firing threshold."""

    # 3. Finding the precise location of the saddle-node

    equilibrium = pd.read_csv(
        output_dir / "class1_equilibrium_branches.csv").sort_values("V_equilibrium")

    V_star = equilibrium["V_equilibrium"].to_numpy()
    det_values = np.array([determinant(V, PARAMS) for V in V_star])

    # Find where the determinant changes from positive to negative

    crossings = np.where((det_values[:-1] > 0) & (det_values[1:] <= 0))[0]
    candidates = []

    for i in crossings:

        V_fold = brentq(lambda V: determinant(V, PARAMS), V_star[i], V_star[i + 1])
        I_fold = equilibrium_current(V_fold, PARAMS)
        J = equilibrium_jacobian(V_fold, PARAMS)

        if I_MIN <= I_fold <= I_MAX and np.trace(J) < 0:
            candidates.append(V_fold)

    if len(candidates) != 1:
        raise RuntimeError("Inspect candidate saddle-node points.")

    V_c = candidates[0]
    I_c = equilibrium_current(V_c, PARAMS)
    w_c = w_nullcline(V_c, PARAMS)
    J_c = equilibrium_jacobian(V_c, PARAMS)
    eigenvalues = np.linalg.eigvals(J_c)
    eigenvalues = eigenvalues[np.argsort(np.abs(eigenvalues))]
    residual = equilibrium_residual(I_c, V_c, w_c, PARAMS)

    local_conditions_verified = (residual <= 1e-8 and abs(np.linalg.det(J_c)) <= 1e-8
        and abs(eigenvalues[0]) <= 1e-8 and eigenvalues[1].real < -1e-8
        and abs(eigenvalues[1].imag) <= 1e-8)

    if not local_conditions_verified:
        raise RuntimeError("Saddle-node candidate failed numerical checks.")

    derivative_results = verify_fold_derivatives(V_c, PARAMS)
    saddle_node_verified = (local_conditions_verified
        and derivative_results["nondegeneracy_verified"])

    if not saddle_node_verified:
        raise RuntimeError("Fold non-degeneracy checks failed.")

    print("\nSaddle-node bifurcation:")
    print("Critical current:", I_c)
    print("Critical voltage:", V_c)
    print("Saddle-node verified:", saddle_node_verified)

    # 4. Comparing the saddle-node with the observed firing threshold

    refined = pd.read_csv(output_dir / "class1_refined_onset.csv")
    resting = refined[refined["behaviour"] == "Subthreshold"]
    firing = refined[refined["behaviour"] == "Repetitive firing"]

    if resting.empty or firing.empty:
        raise RuntimeError("Cannot establish the firing-onset bracket.")

    I_lower = resting["I_stim"].max()
    I_upper = firing["I_stim"].min()

    if I_lower >= I_upper:
        raise RuntimeError("Observed firing-onset bracket is inconsistent.")

    within_bracket = (I_lower <= I_c <= I_upper)

    print("Observed onset bracket:", I_lower, "to", I_upper)
    print("Saddle-node within bracket:", within_bracket)

    # 5. Plotting the eigenvalue and determinant near the saddle-node

    V_local = np.linspace(V_c - 3, V_c + 3, 2001)
    I_local = equilibrium_current(V_local, PARAMS)

    max_real = np.array([np.linalg.eigvals(equilibrium_jacobian(V, PARAMS)).real.max()
        for V in V_local])

    det_local = np.array([determinant(V, PARAMS) for V in V_local])
    resting_branch = V_local <= V_c
    saddle_branch = V_local >= V_c

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")

    for mask, linestyle, label in ((resting_branch, "-", "resting branch"),
        (saddle_branch, ":", "saddle branch")):

        axes[0].plot(I_local[mask], max_real[mask], color=PINK, linestyle=linestyle,
            linewidth=1.8, label=label)

        axes[1].plot(I_local[mask], det_local[mask], color=PINK, linestyle=linestyle,
            linewidth=1.8, label=label)

    for ax in axes:

        ax.axhline(0, color="grey", linestyle=":")
        ax.axvline(I_c, color=BLUE, linestyle="--")
        ax.plot(I_c, 0, "o", color="black", markersize=5, label=fr"fold: $I_c={I_c:.5f}$")
        ax.set(xlabel=current_label, xlim=(I_c - 0.5, I_c + 0.05))
        ax.legend(fontsize=8, frameon=False)

    axes[0].set(ylabel=r"max Re(eigenvalue) (ms$^{-1}$)",
        title="(a) Leading eigenvalue approaches zero")

    axes[1].set(ylabel=r"Jacobian determinant (ms$^{-2}$)",
        title="(b) Determinant vanishes at the fold")

    fig.suptitle("Class-1 neuron: saddle-node identification" + "\n" + PARAMETER_NOTE)
    render_figure(fig, "class1-saddle-node-verification")

    # 6. Saving the saddle-node results

    results = pd.DataFrame([dict(kind="Saddle-node", I_stim=I_c, V_equilibrium=V_c,
        w_equilibrium=w_c, determinant=np.linalg.det(J_c), trace=np.trace(J_c),
        eigenvalue_1_real=eigenvalues[0].real,
        eigenvalue_2_real=eigenvalues[1].real,
        equilibrium_residual=residual,
        observed_lower=I_lower, observed_upper=I_upper,
        within_observed_bracket=within_bracket, **derivative_results,
        saddle_node_verified=saddle_node_verified)])

    results.to_csv(output_dir / "class1_bifurcation_points.csv", index=False)


# 7. Main

if __name__ == "__main__":
    main()