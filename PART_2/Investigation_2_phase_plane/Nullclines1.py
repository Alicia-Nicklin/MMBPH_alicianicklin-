# Calculating the nullclines of the Class-1 neuron model
# Investigating how the number and position of equilibria change with applied current

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
import sys

# Importing the model and functions from Investigation 1

project_dir = Path(__file__).resolve().parent.parent
investigation1_dir = project_dir / "Investigation1_simulations"

if str(investigation1_dir) not in sys.path:
    sys.path.insert(0, str(investigation1_dir))

from Papermathematics1 import (
    PARAMS, class1_neuron, find_equilibria_visible,
    m_inf, w_inf, output_dir, render_figure,
    PURPLE, BLUE, parameter_label
)


# 1. Defining the equations for the nullclines

# Finding where the recovery variable stops changing
def w_nullcline(V, params):
    """Calculate w where dw/dt = 0"""
    return w_inf(V, params)


# Finding where the membrane potential stops changing
def class1_v_nullcline(V, params):
    """Calculate w where dV/dt = 0"""
    m = m_inf(V, params)
    numerator = (params["I_stim"] - params["g_leak"] * (V - params["E_leak"])
        - params["g_fast"] * m * (V - params["E_Na"]))

    # Undefined when V = E_K as the denominator is zero
    denominator = params["g_slow"] * (V - params["E_K"])

    return numerator / denominator


# 2. Selecting the applied currents for analysis

selected_currents = (0.0, 36.0, 37.0, 42.0) # same as our investigation 1 script 3

onset_currents = (36.74, 36.75) # Currents immediately before and after the firing onset

paper_currents = (0.0, 40.0) # From Sejnowski paper

analysis_currents = sorted(set(selected_currents + onset_currents + paper_currents))


# 3. Finding the equilibria at each applied current

def calculate_equilibria(currents):
    """Find the equilibria at each selected current"""
    guesses = [[V, w] for V in np.linspace(-90, 40, 25) for w in np.linspace(0, 0.8, 6)]
    results = {}

    for I in currents:

        params = {**PARAMS, "I_stim": I}
        results[I] = find_equilibria_visible(class1_neuron, params, guesses)

        if len(results[I]) == 0:
            raise RuntimeError(f"No equilibria located at I={I}.") # We expect the Class-1 neuron model to have at least one equilibrium at each selected current

    return results


all_equilibria = calculate_equilibria(analysis_currents)


# 4. Verifying the mathematics and equilibrium calculations

def verify_nullclines():
    """Check the calculated nullclines and equilibria"""
    Vline = np.linspace(-90, 40, 900)    # stays above E_K = -100 mV
    records = []

    for I in analysis_currents:

        params = {**PARAMS, "I_stim": I}

        # Checking that dV/dt is approximately zero along the V-nullcline

        v_residuals = [class1_neuron(0.0, [V, class1_v_nullcline(V, params)], params)[0]
            for V in Vline]

        # Checking that dw/dt is approximately zero along the w-nullcline

        w_residuals = [class1_neuron(0.0, [V, w_nullcline(V, params)], params)[1] for V in Vline]
        max_v_residual = np.max(np.abs(v_residuals))
        max_w_residual = np.max(np.abs(w_residuals))
        equilibrium_residuals = [np.linalg.norm(class1_neuron(0.0, state, params), ord=np.inf)
            for state in all_equilibria[I]]

        max_equilibrium_residual = max(equilibrium_residuals)

        records.append(dict(I_stim=I, max_V_nullcline_residual=max_v_residual,
            max_w_nullcline_residual=max_w_residual, number_of_equilibria=len(all_equilibria[I]),
            max_equilibrium_residual=max_equilibrium_residual))

    return pd.DataFrame(records)


# 5. Creating the state-space grid

def state_grid_visible(v_bounds, w_bounds, nv=25, nw=21):
    """Create a grid of possible (V, w) states"""
    V = np.linspace(*v_bounds, nv)
    w = np.linspace(*w_bounds, nw)
    return np.meshgrid(V, w)


# 6. Calculating the vector field

def vector_field_visible(model, params, VV, WW):
    """Evaluate [dV/dt, dw/dt] at every grid point"""
    dV = np.empty_like(VV)
    dw = np.empty_like(WW)

    for index in np.ndindex(VV.shape):
        dV[index], dw[index] = model(0.0, [VV[index], WW[index]], params)

    return dV, dw


# 7. Plotting the analytical and numerical nullclines

def plot_nullcline_verification():
    """Compare the analytical and numerical nullclines"""
    fig, axes = plt.subplots(3, 2, figsize=(11, 11), layout="constrained")
    plot_currents = selected_currents + onset_currents

    for axis, I in zip(axes.flat, plot_currents):

        params = {**PARAMS, "I_stim": I}

        # Magnifying the nullclines around firing onset
        if I in onset_currents:
            V_bounds = (-42.0, -40.8)
            w_bounds = (0.00021, 0.00033)
        else:
            V_bounds = (-90.0, 40.0)
            w_bounds = (0.0, 0.35)

        VV, WW = state_grid_visible(V_bounds, w_bounds, nv=401, nw=301)
        dV, dw = vector_field_visible(class1_neuron, params, VV, WW)

        Vline = np.linspace(*V_bounds, 2000)

        # Solid lines: analytical nullclines
        axis.plot(Vline, class1_v_nullcline(Vline, params),
                  color=PURPLE, lw=2, label=r"Analytical $\dot V=0$")

        axis.plot(Vline, w_nullcline(Vline, params),
                  color=BLUE, lw=2, label=r"Analytical $\dot w=0$")

        # Dashed lines: numerical nullclines
        axis.contour(VV, WW, dV, levels=[0], colors=["black"],
                     linestyles="--", linewidths=1)

        axis.contour(VV, WW, dw, levels=[0], colors=["black"],
                     linestyles="--", linewidths=1)

        # Plotting the calculated equilibria
        for index, state in enumerate(all_equilibria[I]):
            axis.plot(*state, "o", color="black", ms=4,
                      label="Equilibrium" if index == 0 else None)

        display_w_bounds = (-0.005, 0.35) if I not in onset_currents else w_bounds

        axis.set(title=fr"$I_{{\mathrm{{stim}}}}={I:g}$ $\mu$A cm$^{{-2}}$",
                 xlabel="V (mV)", ylabel="w (dimensionless)",
                 xlim=V_bounds, ylim=display_w_bounds)

    axes[0, 0].plot([], [], color="black", linestyle="--",
                    label="Numerical nullclines")

    axes[0, 0].legend(frameon=False, fontsize=8)

    fig.suptitle("Class-1 neuron: analytical and numerical nullclines"
                 + "\n" + parameter_label)

    render_figure(fig, "class1_nullcline_verification.png")


# 8. Main

def main():
    """Print the verification results and plot the nullclines"""
    verification = verify_nullclines()
    print("\nNullcline verification summary:")
    print(verification.to_string(index=False))
    plot_nullcline_verification()

if __name__ == "__main__":
    main()