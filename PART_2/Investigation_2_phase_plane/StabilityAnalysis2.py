# Analysing the stability of equilibria in the Class-1 neuron model
# Investigating how equilibrium stability changes with applied current

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import Nullclines1 first as it adds the Investigation 1 folder to the Python path
from Nullclines1 import (PARAMS, class1_neuron, w_nullcline, all_equilibria, analysis_currents)

from Papermathematics1 import (m_inf, tau_w, numerical_jacobian_visible, output_dir,
    render_figure, PINK, BLUE, PURPLE, parameter_label)


# 1. Calculating the analytical Jacobian matrix

def class1_analytical_jacobian(state, params):
    """Calculate the Jacobian matrix using the partial derivatives"""
    V, w = state
    m = m_inf(V, params)
    wi = w_nullcline(V, params)

    # Derivatives of the activation and recovery functions
    dm = (2 * m * (1 - m) / params["gamma_m"])
    dwi = (2 * wi * (1 - wi) / params["gamma_w"])

    # Calculating the recovery rate and its derivative
    z = ((V - params["beta_w"]) / (2 * params["gamma_w"]))
    a = params["phi_w"] / tau_w(V, params)
    da = (params["phi_w"] * np.sinh(z) / (2 * params["gamma_w"]))

    j11 = -(params["g_leak"] + params["g_fast"] * (dm * (V - params["E_Na"]) + m)
        + params["g_slow"] * w) / params["C"]

    j12 = (-params["g_slow"] * (V - params["E_K"]) / params["C"])

    j21 = a * dwi + da * (wi - w)
    j22 = -a

    return np.array([[j11, j12], [j21, j22]])


# 2. Classifying the equilibria using eigenvalues

def class1_classify_eigenvalues(eigenvalues, tol=1e-8):
    """Determine the stability of each equilibrium using its eigenvalues"""
    eigenvalues = np.asarray(eigenvalues)
    real = eigenvalues.real
    imag = eigenvalues.imag

    # Classifying equilibria as stable or unstable nodes, spirals, saddles or non-hyperbolic
    if np.any(np.abs(real) <= tol):
        return "Non-hyperbolic"

    elif np.any(real < 0) and np.any(real > 0):
        return "Saddle"

    elif np.all(real < 0):
        if np.any(np.abs(imag) > tol):
            return "Stable spiral"
        return "Stable node"

    elif np.all(real > 0):
        if np.any(np.abs(imag) > tol):
            return "Unstable spiral"
        return "Unstable node"

    return "Unclassified"


# 3. Calculating and verifying equilibrium stability
# Comparing stability classifications from both Jacobians to verify our calculations
# Storing the classifications for use in the phase portraits in script 3

def calculate_stability():
    """Calculate equilibrium stability and compare the analytical and numerical Jacobians"""
    records = []
    stability_by_current = {}

    for I in analysis_currents:

        params = {**PARAMS, "I_stim": I}
        stability_by_current[I] = []

        for state in all_equilibria[I]:

            equilibrium_residual = np.linalg.norm(class1_neuron(0.0, state, params), ord=np.inf)
            analytic = class1_analytical_jacobian(state, params)
            numeric = numerical_jacobian_visible(class1_neuron, state, params)
            eig = np.linalg.eigvals(analytic)
            eig_numeric = np.linalg.eigvals(numeric)
            error = np.max(np.abs(analytic - numeric))
            classification = class1_classify_eigenvalues(eig)
            numeric_classification = class1_classify_eigenvalues(eig_numeric)
            classification_agreement = (classification == numeric_classification)
            max_real = np.max(eig.real)

            stability_by_current[I].append((state, classification))

            records.append(dict(I_stim=I, V_equilibrium=state[0], w_equilibrium=state[1],
                eigenvalue_1_real=eig[0].real, eigenvalue_1_imag=eig[0].imag,
                eigenvalue_2_real=eig[1].real, eigenvalue_2_imag=eig[1].imag,
                jacobian_error=error, equilibrium_residual=equilibrium_residual,
                classification=classification, numeric_classification=numeric_classification,
                classification_agreement=classification_agreement, max_real_eigenvalue=max_real))

    return (pd.DataFrame(records), stability_by_current)


stability_results, all_stability = calculate_stability()


# 4. Saving the stability results
# All important results will be saved in the CSV

def save_stability_results():
    """Save the stability results to a CSV"""
    stability_results.to_csv(output_dir / "class1_equilibrium_stability.csv", index=False)


# 5. Plotting the local equilibrium stability

def plot_local_stability():
    """Plot the largest real part of the eigenvalues against equilibrium voltage"""
    fig, ax = plt.subplots(figsize=(8, 5))
    colours = (PINK, BLUE, PURPLE)
    markers = ("o", "s", "^", "D", "v", "P", "X")

    for index, I in enumerate(analysis_currents):

        selected = stability_results.loc[np.isclose(stability_results["I_stim"], I)]
        ax.scatter(selected["V_equilibrium"], selected["max_real_eigenvalue"],
            color=colours[index % len(colours)], marker=markers[index % len(markers)], s=42,
            edgecolors="black", linewidths=0.4, label=f"{I:g}", zorder=4)

    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Equilibrium V (mV)", ylabel=r"$\max\,\mathrm{Re}(\lambda)$ (ms$^{-1}$)",
        title=("Class-1 neuron: local equilibrium stability" + "\n" + parameter_label))

    ax.legend(title=r"$I_{\mathrm{stim}}$ ($\mu$A cm$^{-2}$)", fontsize=8, ncol=2)
    fig.tight_layout()
    render_figure(fig, "class1_local_stability.png")


# 6. Main

def main():
    """Save the stability results and plot the local equilibrium stability"""
    save_stability_results()
    plot_local_stability()

if __name__ == "__main__":
    main()