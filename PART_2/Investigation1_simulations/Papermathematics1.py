# Simulating the exact paper mathematics from Sejnowski 2008
# Using LSODA instead of Euler as it automatically adjusts its internal time step
# Numerical functions/docstrings taken from Practical 1
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.signal import find_peaks
from pathlib import Path

output_dir = Path(__file__).resolve().parent.parent / "Outputs"

BLUE = "#397DB8"
PINK = "#D45087"
PURPLE = "#8961B5"


def render_figure(fig, filename):
    """Always save the figure as a PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{Path(filename).stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


parameter_label = (
    r"$\beta_w=0$ mV; Sejnowski 2008" + "\n"
    r"$C=2,\ g_{fast}=20,\ g_{slow}=20,\ g_{leak}=2,\ "
    r"E_{Na}=50,\ E_K=-100,\ E_{leak}=-70$" + "\n"
    r"$\beta_m=-1.2,\ \gamma_m=18,\ \gamma_w=10,\ \phi_w=0.15$"
)

current_label = r"applied current ($\mu$A cm$^{-2}$)"

# 1 Model Parameters

PARAMS = dict(C=2.0, g_fast=20.0, g_slow=20.0, g_leak=2.0, E_Na=50.0, E_K=-100.0, E_leak=-70.0,
    beta_m=-1.2, gamma_m=18.0, beta_w=0.0, gamma_w=10.0, phi_w=0.15, I_stim=0.0)

# 2 Taking the paper's Class-1 neuron model

def m_inf(V, params):
    """Steady-state activation of the fast inward current."""
    return 0.5 * (1 + np.tanh((V - params["beta_m"]) / params["gamma_m"]))


def w_inf(V, params):
    """Steady-state activation of the slow outward current."""
    return 0.5 * (1 + np.tanh((V - params["beta_w"]) / params["gamma_w"]))


def tau_w(V, params):
    """Voltage-dependent recovery timescale factor."""
    return 1 / np.cosh((V - params["beta_w"]) / (2 * params["gamma_w"]))


def class1_neuron(t, state, params):
    """Evaluate the two-state Prescott Class-1 neuron vector field."""
    V, w = np.asarray(state, dtype=float)
    I_leak = params["g_leak"] * (V - params["E_leak"])
    I_fast = (params["g_fast"] * m_inf(V, params) * (V - params["E_Na"]))
    I_slow = (params["g_slow"] * w * (V - params["E_K"]))
    dV_dt = (params["I_stim"] - I_leak - I_fast - I_slow) / params["C"]
    dw_dt = (params["phi_w"] * (w_inf(V, params) - w) / tau_w(V, params))

    return np.array([dV_dt, dw_dt])

# 3 SIMULATING OVER TIME

def simulate_visible(model, initial_state, t_span, params, t_eval):
    """Integrate model from initial_state over t_span. Returns the solve_ivp result."""
    # Using LSODA instead of Euler as used in the paper
    # LSODA automatically adjusts its internal time step, while t_eval sets the output sampling times
    # Both methods will be compared to assess numerical accuracy in later scripts
    result = solve_ivp(lambda t, y: model(t, y, params), t_span,
                       np.asarray(initial_state, float), t_eval=t_eval,
                       method="LSODA", rtol=1e-8, atol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return result

# 4 FUNCTION FOR EQUILIBRIUM


def find_equilibria_visible(model, params, guesses):
    """Run root() from every guess. Keep distinct, genuine equilibria, sorted by V."""
    found = []
    for guess in guesses:
        answer = root(lambda state: model(0.0, state, params), guess)
        residual = np.linalg.norm(answer.fun, ord=np.inf)
        is_new = not any(np.linalg.norm(answer.x - x) < 1e-5 for x in found)
        if answer.success and residual < 1e-8 and is_new:
            found.append(answer.x)
    return sorted(found, key=lambda x: x[0])

# 5. Creating the Jacobian

def numerical_jacobian_visible(model, state, params, relative_step=1e-6):
    """Jacobian by central differences, one column (one state variable) at a time."""
    state = np.asarray(state, float); jac = np.empty((state.size, state.size))
    for column in range(state.size):
        h = relative_step*max(1.0, abs(state[column])); delta = np.zeros_like(state); delta[column] = h
        jac[:, column] = (model(0, state+delta, params)-model(0, state-delta, params))/(2*h)
    return jac

# 6 Finding the resting equilibrium
# Find one stable resting equilibrium for all investigations.

def find_resting_equilibrium(params):
    """Find the stable equilibrium with no applied current and return all detected roots."""
    resting_params = {**params, "I_stim": 0.0}
    guesses = [[V, w] for V in np.linspace(-90, 40, 12) for w in np.linspace(0, 0.8, 6)]
    found = find_equilibria_visible(class1_neuron, resting_params, guesses)
    stable = []

    for state in found:
        jacobian = numerical_jacobian_visible(class1_neuron, state, resting_params)
        eig = np.linalg.eigvals(jacobian)

        if np.all(eig.real < 0):
            stable.append(state)

    if len(stable) != 1:
        raise RuntimeError("Not one resting equilibrium, check the code ")
    # We want to find one resting equilibrium; this checks if there are zero or multiple stable equilibria.

    return stable[0], found

rest, equilibria = find_resting_equilibrium(PARAMS)

# 7 Analysing the simulation results

def analyse_trajectory(times, states, params, transient_end, sampling_aware=False):
    """Measure the voltage to see if the neuron settles or continues firing."""
    times = np.asarray(times)
    states = np.asarray(states)
    V, w = states
    late = times >= transient_end

    if np.count_nonzero(late) < 3:
        raise ValueError("Not enough simulation data.") # Ensure enough data remains after the transient.

    V_late = V[late]
    w_late = w[late]
    times_late = times[late]
    peaks_full, _ = find_peaks(V, prominence=20)
    peaks, _ = find_peaks(V_late, prominence=20)
    periods = np.diff(times_late[peaks])

    # Check whether the neuron is at a stable equilibrium

    stationary = False

    if (np.ptp(V_late) < 1e-3 and np.ptp(w_late) < 1e-6):

        final_equilibria = find_equilibria_visible(class1_neuron, params, [states[:, -1]])

        for eq in final_equilibria:
            eig = np.linalg.eigvals(numerical_jacobian_visible(class1_neuron, eq, params))

            if (np.all(eig.real < 0) and abs(V[-1] - eq[0]) < 1e-3 and abs(w[-1] - eq[1]) < 1e-6):
                stationary = True
                break

    # Check whether the neuron is firing repetitively.

    periodic = False

    if len(peaks) >= 3:
        mean_period = periods.mean()
        period_spread = np.ptp(periods)
        periodic = period_spread / mean_period < 0.01

        # Allow for small differences in recorded spike times

        if sampling_aware:
            sample_spacing = np.max(np.diff(times_late))
            periodic = periodic or (period_spread <= sample_spacing + 1e-9)

    period = np.nan
    frequency = np.nan

    if stationary:
        frequency = 0.0

        if len(peaks_full) > 0:
            behaviour = "Transient spiking"
        elif params["I_stim"] == 0:
            behaviour = "Resting"
        else:
            behaviour = "Subthreshold"

    elif periodic:
        period = periods.mean()
        frequency = 1000.0 / period
        behaviour = "Repetitive firing"

    else:
        behaviour = "Inconclusive"

    return dict(I_stim=params["I_stim"], spikes_full=len(peaks_full), spikes_late=len(peaks),
        V_min=V_late.min(), V_max=V_late.max(), V_peak_to_peak=np.ptp(V_late),
        w_peak_to_peak=np.ptp(w_late), period_ms=period, frequency_Hz=frequency, behaviour=behaviour
    )

# 8 Testing the neuron at different applied currents

def main():
    """Running at different applied currents"""
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Equilibria at zero applied current:")

    for state in equilibria:
        eig = np.linalg.eigvals(numerical_jacobian_visible(class1_neuron, state, PARAMS))
        residual = np.linalg.norm(class1_neuron(0, state, PARAMS), ord=np.inf)
        print("Equilibrium:", state)
        print("Eigenvalues:", eig)
        print("Residual:", residual)
        print()

    print("Stable resting equilibrium:", rest)
    scan_currents = np.arange(0.0, 81.0, 1.0)
    scan_times = np.linspace(0.0, 1000.0, 20001)
    records = []

    for I in scan_currents:
        params = {**PARAMS, "I_stim": I}
        solution = simulate_visible(class1_neuron, rest, (0, 1000), params, scan_times)

        # Store the results for each current

        records.append(analyse_trajectory(solution.t, solution.y, params, transient_end=500))

    # Save the simulation results into a CSV

    results = pd.DataFrame(records)
    results.to_csv(output_dir / "class1_current_sweep.csv", index=False)
    print("\nCounts by behaviour:")
    print(results["behaviour"].value_counts())

if __name__ == "__main__":
    main()