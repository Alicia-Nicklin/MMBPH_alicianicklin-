# Investigating how the Equilibrium position and stability changes as current increases

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import root
from pathlib import Path
import sys

from semtm0009 import continue_equilibrium

# 1. Importing functions from Investigations 1 and 2

project_dir = Path(__file__).resolve().parent.parent

for filename in ("Papermathematics1.py", "Nullclines1.py", "StabilityAnalysis2.py"):

    matches = list(project_dir.glob(f"*/{filename}"))

    if len(matches) != 1:
        raise RuntimeError(f"Expected one copy of {filename}, found {matches}")

    sys.path.insert(0, str(matches[0].parent))

from Papermathematics1 import (PARAMS, class1_neuron, m_inf, parameter_label,
    current_label, rest, equilibria, PINK, BLUE, PURPLE, render_figure, output_dir)

from Nullclines1 import w_nullcline
from StabilityAnalysis2 import class1_analytical_jacobian

I_MIN = 0.0
I_MAX = 80.0

PARAMETER_NOTE = parameter_label

# 2. Finding equilibria as current increases

def natural_continuation_visible(model, initial_state, currents, base_params, max_jump=1.0):
    """Track an equilibrium as the applied current increases."""
    state = np.asarray(initial_state, float); accepted = []; failure = None
    for current in currents:
        params = {**base_params, "I": float(current)}
        corrected = root(lambda value: model(0.0, value, params), state)
        residual = np.linalg.norm(corrected.fun, ord=np.inf)
        jump = np.linalg.norm(corrected.x-state)
        if not corrected.success or residual > 1e-8 or jump > max_jump:
            failure = dict(I=float(current), residual=float(residual), jump=float(jump))
            break
        state = corrected.x; accepted.append((float(current), *state))
    return np.asarray(accepted), failure


def class1_neuron_I(t, state, params):
    """Use our existing neuron model with the updated applied current."""

    return class1_neuron(t, state, {**params, "I_stim": params["I"]})

# 3. Testing equilibrium stability

def is_stable(J):
    return np.linalg.eigvals(J).real.max() < 0    # All eigenvalues must have negative real parts

# 4. Finding equilibria analytically

def equilibrium_current(V, params):
    """Find the applied current for a given equilibrium voltage"""
    m = m_inf(V, params)
    w = w_nullcline(V, params)
    I_leak = (params["g_leak"] * (V - params["E_leak"]))
    I_fast = (params["g_fast"] * m * (V - params["E_Na"]))
    I_slow = (params["g_slow"] * w * (V - params["E_K"]))

    return I_leak + I_fast + I_slow

def equilibrium_jacobian(V, params):
    """Use our existing Jacobian to assess equilibrium stability"""
    I = equilibrium_current(V, params)
    state = [V, w_nullcline(V, params)]

    return class1_analytical_jacobian(state, {**params, "I_stim": float(I)})


def equilibrium_residual(I, V, w, params):
    """Check how close both derivatives are to zero"""

    return np.linalg.norm(class1_neuron(0.0, [V, w], {**params, "I_stim": float(I)}), ord=np.inf)


def continuation_table(points, method, params):
    """Compare and verify the calculated equilibria"""
    records = []

    for I, V, w in points:

        records.append(dict(method=method, I_stim=I, V_equilibrium=V, w_equilibrium=w,
            residual=equilibrium_residual(I, V, w, params), current_error=abs(
                I - equilibrium_current(V, params)), recovery_error=abs(w - w_nullcline(V, params))
        ))

    return pd.DataFrame(records, columns=["method", "I_stim", "V_equilibrium", "w_equilibrium",
            "residual", "current_error", "recovery_error"])


def main():
    """Compare the three methods for finding equilibria."""

    # 5. Running the natural continuation
    # Investigating where and why firing begins

    currents = np.arange(I_MIN, I_MAX + 0.01, 0.05)

    if len(equilibria) != 3:
        raise RuntimeError("Expected three initial equilibria.")

    natural, natural_failure = natural_continuation_visible(class1_neuron_I, rest, currents, PARAMS)
    upper, upper_failure = natural_continuation_visible(class1_neuron_I, equilibria[-1], currents,
        PARAMS)

    if len(natural) == 0 or len(upper) == 0:
        raise RuntimeError("Natural continuation found no initial point.")

    print("Last accepted resting point:", natural[-1])

    natural_results = pd.concat([continuation_table(natural, "Natural: resting", PARAMS),
        continuation_table(upper, "Natural: upper", PARAMS)], ignore_index=True)

    failures = []

    for label, failure in (("Resting", natural_failure), ("Upper", upper_failure)):
        if failure is not None:
            failures.append(dict(branch=label, **failure))

    print("\nNatural continuation failures:")

    if failures:
        print(pd.DataFrame(failures).to_string(index=False))
    else:
        print("No failed continuation steps.")

    # 6. Running pseudo-arclength continuation
    # Following the equilibrium curve around the turning point

    pseudo = continue_equilibrium(class1_neuron, rest, "I_stim", PARAMS,
                                  initial_parameter_step=0.05, arclength_step=0.15, max_points=2000,
                                  parameter_bounds=(-45, I_MAX))

    ok = np.asarray(pseudo.converged, dtype=bool)
    I_branch = pseudo.parameters[ok]
    states_branch = pseudo.states[ok]

    if not len(I_branch):
        raise RuntimeError("No converged pseudo-arclength points.")

    pseudo_results = continuation_table(np.column_stack((I_branch, states_branch)),
                                        "Pseudo-arclength", PARAMS)

    # Verify stability using our analytical Jacobian from Investigation 2

    jacobians = [class1_analytical_jacobian(state, {**PARAMS, "I_stim": float(I)})
                 for I, state in zip(I_branch, states_branch)]

    stable_branch = np.array([is_stable(J) for J in jacobians])

    pseudo_results["stable"] = stable_branch
    pseudo_results["package_stable"] = np.asarray(pseudo.stable[ok], dtype=bool)

    # Keep verified equilibria within our chosen current range for plotting

    pseudo_results["verified"] = (pseudo_results["residual"] <= 1e-8)
    pseudo_results["in_range"] = (pseudo_results["I_stim"].between(I_MIN, I_MAX))

    pseudo_verified = pseudo_results[pseudo_results["verified"]]
    pseudo_plot = pseudo_verified[pseudo_verified["in_range"]]

    print("\nPseudo-arclength verification:")
    print("Unconverged points:", np.count_nonzero(~ok))
    print("Failed residual checks:", (~pseudo_results["verified"]).sum())
    print("Stability disagreements:", (pseudo_verified["stable"]
                                       != pseudo_verified["package_stable"]).sum())

    # 7. Calculating the equilibrium branches

    V_star = np.linspace(-90.0, 40.0, 13001)
    w_star = w_nullcline(V_star, PARAMS)
    I_curve = equilibrium_current(V_star, PARAMS)
    stable = np.array([is_stable(equilibrium_jacobian(V, PARAMS)) for V in V_star])
    in_range = ((I_curve >= I_MIN) & (I_curve <= I_MAX))

    # Estimate the fold where equilibrium stability changes

    fold_indices = [i for i in np.nonzero(np.diff(stable))[0] if stable[i] and not stable[i + 1]
                    and in_range[i] and in_range[i + 1]]

    if len(fold_indices) != 1:
        raise RuntimeError("Inspect stability changes on the equilibrium curve.")

    fold_index = fold_indices[0]
    I_fold = I_curve[fold_index]
    V_fold = V_star[fold_index]

    print("\nEstimated fold current:", I_fold)
    print("Estimated fold voltage:", V_fold)

    # Verify the equilibria

    residuals = np.array([equilibrium_residual(I, V, w, PARAMS) for I, V, w in zip(
        I_curve, V_star, w_star)])

    analytical_results = pd.DataFrame(dict(I_stim=I_curve, V_equilibrium=V_star,
                                           w_equilibrium=w_star, stable=stable, in_range=in_range, residual=residuals))

    # Save results for the remaining scripts as a CSV

    analytical_results.to_csv(output_dir / "class1_equilibrium_branches.csv", index=False)

    # 8. Comparing the continuation methods

    verification = pd.concat([natural_results, pseudo_verified], ignore_index=True)

    summary = verification.groupby("method").agg(points=("I_stim", "count"),
        max_residual=("residual", "max"), max_current_error=("current_error", "max"),
        max_recovery_error=("recovery_error", "max")).reset_index()

    print("\nContinuation verification:")
    print(summary.to_string(index=False))

    # 9. Plotting the equilibrium branches

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")

    for ax, marker_step in zip(axes, [15, 1]):

        ax.plot(natural[:, 0], natural[:, 1], ".", color=PURPLE, markersize=4,
            markevery=marker_step, label="natural continuation", zorder=2)

        ax.plot(upper[:, 0], upper[:, 1], ".", color=PURPLE, markersize=4, markevery=marker_step,
            zorder=2)

        ax.plot(pseudo_plot["I_stim"], pseudo_plot["V_equilibrium"], "o", color=BLUE,
            markerfacecolor="none", markersize=4, markevery=marker_step, label="pseudo-arclength",
            zorder=3)

        ax.plot(np.where(stable & in_range, I_curve, np.nan), V_star, color=PINK, linewidth=1.5,
            label="analytical: stable", zorder=4)

        ax.plot(np.where(~stable & in_range, I_curve, np.nan), V_star, ":", color=PINK,
            linewidth=1.8, label="analytical: unstable", zorder=4)

        ax.plot(I_fold, V_fold, "o", color="black", markersize=5, label="estimated fold", zorder=5)

        if natural_failure is not None:
            ax.axvline(natural_failure["I"], color="grey", linestyle="--",
                label="first rejected step")

        ax.set(xlabel=current_label, ylabel="equilibrium voltage (mV)")

    axes[0].set(xlim=(I_MIN, I_MAX), title="(a) Agreement between equilibrium methods")
    axes[1].set(xlim=(I_fold - 0.2, I_fold + 0.2), ylim=(V_fold - 3, V_fold + 3),
        title="(b) Resting and saddle branches meet")

    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Class-1 neuron: equilibrium continuation" + "\n" + PARAMETER_NOTE)
    render_figure(fig, "class1-equilibrium-continuation")

# 10. Main

if __name__ == "__main__":
    main()