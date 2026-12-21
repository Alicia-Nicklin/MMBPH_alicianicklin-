# Plotting the phase portraits of the Class-1 neuron model
# Investigating the effects of applied current and initial conditions on neuron dynamics

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks

# Import Nullclines1 first as it adds the Investigation 1 folder to the Python path

from Nullclines1 import (PARAMS, class1_neuron, class1_v_nullcline, w_nullcline, selected_currents,
    onset_currents, analysis_currents, state_grid_visible, vector_field_visible)

from StabilityAnalysis2 import all_stability

from Papermathematics1 import (simulate_visible, analyse_trajectory, rest,
    render_figure, PINK, PURPLE, BLUE, parameter_label)


# 1. Drawing the direction field

def draw_direction_field(axis, XX, YY, dX, dY, x_span, y_span, arrow_length=0.035, **style):
    """Draw equal-length arrows that show direction only"""

    # Normalising the derivatives as they have different units
    dx_display = dX / x_span
    dy_display = dY / y_span
    norm = np.maximum(np.hypot(dx_display, dy_display), 1e-12)  # avoids 0/0

    axis.quiver(XX, YY,
        arrow_length * x_span * dx_display / norm,
        arrow_length * y_span * dy_display / norm,
        angles="xy", scale_units="xy", scale=1, **style)


# 2. Defining the plotting bounds
# Using the same bounds as Nullclines1

V_BOUNDS = (-90.0, 40.0)
W_BOUNDS = (0.0, 0.35)
W_DISPLAY = (-0.005, 0.35)

V_ZOOM = (-42.0, -40.8)
W_ZOOM = (0.00021, 0.00033)


# 3. Running the matched simulations

def matched_simulations():
    """Simulate each current using the same initial conditions and settings"""
    times = np.linspace(0.0, 4000.0, 80001)
    currents = selected_currents + onset_currents

    return {I: simulate_visible(class1_neuron, rest, (0, 4000), {**PARAMS, "I_stim": I}, times)
        for I in currents}


# 4. Plotting the equilibria on the phase portraits
# Using the equilibrium stability classifications from StabilityAnalysis2

def plot_class1_equilibria(axis, I):
    """Plot equilibria according to local stability"""
    marker_styles = {"Stable node": "o", "Stable spiral": "o", "Saddle": "x", "Unstable node": "o",
        "Unstable spiral": "o", "Non-hyperbolic": "D", "Unclassified": "s"}

    x_limits = axis.get_xlim()
    y_limits = axis.get_ylim()

    for state, classification in all_stability[I]:

        visible = (x_limits[0] <= state[0] <= x_limits[1] and y_limits[0] <= state[1] <= y_limits[1])

        if not visible:
            continue

        filled = classification in ("Stable node", "Stable spiral")

        axis.plot(state[0], state[1], marker=marker_styles[classification], linestyle="None",
            markerfacecolor="black" if filled else "none", markeredgecolor="black",
            markeredgewidth=1.4, markersize=6, label=classification, zorder=6)


# 5. Creating the legend

def unique_legend(axis, **kwargs):
    """Create a legend without duplicate labels"""
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axis.legend(unique.values(), unique.keys(), frameon=False, fontsize=8, **kwargs)


# 6. Extracting one firing cycle

def get_late_cycle(solution, transient_end=2000):
    """Extract one firing cycle between consecutive voltage peaks"""
    peaks, _ = find_peaks(solution.y[0], prominence=20)
    peaks = peaks[solution.t[peaks] >= transient_end]

    if len(peaks) < 2:
        return None

    start = peaks[-2]
    end = peaks[-1]

    return solution.y[:, start:end + 1]


# 7. Adding directional arrows to the firing cycle
# Following the direction arrows shown in Figure 2A in the paper

def add_trajectory_arrows(axis, V, w, fractions=(0.20, 0.45, 0.70, 0.90), color="black"):
    """Draw arrows along the trajectory to show the direction of movement"""
    V = np.asarray(V)
    w = np.asarray(w)

    if len(V) < 3:
        return

    x_span = np.ptp(axis.get_xlim())
    y_span = np.ptp(axis.get_ylim())

    # Spacing arrows by distance rather than time to avoid clustering in the slow region
    distance = np.hypot(np.diff(V) / x_span, np.diff(w) / y_span)
    cumulative = np.concatenate([[0.0], np.cumsum(distance)])
    total = cumulative[-1]

    if total <= 1e-12:
        return

    for fraction in fractions:

        target = fraction * total
        half_width = 0.015 * total
        start = np.searchsorted(cumulative, max(0.0, target - half_width))
        end = np.searchsorted(cumulative, min(total, target + half_width))
        start = min(start, len(V) - 2)
        end = min(end, len(V) - 1)

        if end <= start:
            continue

        axis.annotate("", xy=(V[end], w[end]), xytext=(V[start], w[start]),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11), zorder=7)


# 8. Plotting the matched phase portraits

def plot_matched_phase_portraits(simulations):
    """Plot the direction fields, nullclines, equilibria and trajectories"""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    VV, WW = state_grid_visible(V_BOUNDS, W_BOUNDS)
    Vline = np.linspace(*V_BOUNDS, 1500)

    for axis, I in zip(axes.flat, selected_currents):

        params = {**PARAMS, "I_stim": I}
        axis.set(title=(fr"$I_{{\mathrm{{stim}}}}={I:g}$ " r"$\mu$A cm$^{-2}$"), xlabel="V (mV)",
            ylabel="w (dimensionless)", xlim=V_BOUNDS, ylim=W_DISPLAY)

        dV, dw = vector_field_visible(class1_neuron, params, VV, WW)
        draw_direction_field(axis, VV, WW, dV, dw, np.ptp(V_BOUNDS), np.ptp(W_DISPLAY),
            color="grey", alpha=0.3)

        trajectory = simulations[I]
        axis.plot(trajectory.y[0], trajectory.y[1], color=PINK, lw=1.3, label="trajectory")
        axis.plot(Vline, class1_v_nullcline(Vline, params), color=PURPLE, lw=2, label=r"$\dot V=0$")
        axis.plot(Vline, w_nullcline(Vline, params), color=BLUE, lw=2, label=r"$\dot w=0$")
        plot_class1_equilibria(axis, I)

        if I == 0.0:
            axis.text(0.04, 0.06, "initial state = resting equilibrium", transform=axis.transAxes,
                fontsize=8)

        unique_legend(axis)

    fig.suptitle("Class-1 neuron: matched phase portraits" + "\n" + parameter_label)
    render_figure(fig, "class1_phase_portraits.png")


# 9. Plotting the phase plane around firing onset

def plot_onset_geometry(simulations):
    """Compare the nullclines immediately before and after firing onset"""
    I_below, I_above = onset_currents
    params_rest = {**PARAMS, "I_stim": 0.0}
    params_below = {**PARAMS, "I_stim": I_below}
    params_above = {**PARAMS, "I_stim": I_above}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    Vline = np.linspace(*V_BOUNDS, 1500)

    axis = axes[0]
    axis.set(title="(a) Full phase plane", xlabel="V (mV)", ylabel="w (dimensionless)",
        xlim=V_BOUNDS, ylim=W_DISPLAY)

    axis.plot(Vline, class1_v_nullcline(Vline, params_rest), color=PINK, lw=1.8,
        label=r"$\dot V=0$, $I=0$")

    axis.plot(Vline, class1_v_nullcline(Vline, params_above), color=BLUE, lw=1.8,
        label=fr"$\dot V=0$, $I={I_above:g}$")

    axis.plot(Vline, w_nullcline(Vline, PARAMS), color=PURPLE, lw=1.8, label=r"$\dot w=0$")

    trajectory_above = simulations[I_above]
    late = trajectory_above.t >= 2000

    axis.plot(trajectory_above.y[0, late], trajectory_above.y[1, late], color="black", lw=1.4,
        label="repetitive firing")

    plot_class1_equilibria(axis, 0.0)
    plot_class1_equilibria(axis, I_above)

    cycle = get_late_cycle(trajectory_above)

    if cycle is not None:
        add_trajectory_arrows(axis, cycle[0], cycle[1], color="black")

    unique_legend(axis, loc="upper left")

    # Magnifying the phase plane around firing onset

    axis = axes[1]
    axis.set(title="(b) Magnified firing-onset region", xlabel="V (mV)", ylabel="w (dimensionless)",
        xlim=V_ZOOM, ylim=W_ZOOM)

    V_zoom = np.linspace(*V_ZOOM, 2000)

    axis.plot(V_zoom, w_nullcline(V_zoom, PARAMS), color=PURPLE, lw=2, label=r"$\dot w=0$")

    axis.plot(V_zoom, class1_v_nullcline(V_zoom, params_below), color=PINK, lw=2,
        label=fr"$\dot V=0$, $I={I_below:g}$")

    axis.plot(V_zoom, class1_v_nullcline(V_zoom, params_above), color=BLUE, lw=2,
        label=fr"$\dot V=0$, $I={I_above:g}$")

    trajectory_below = simulations[I_below]
    axis.plot(trajectory_below.y[0], trajectory_below.y[1], color=PINK, ls="--", lw=1.2,
        label="subthreshold trajectory")

    axis.plot(trajectory_above.y[0, late], trajectory_above.y[1, late], color="black", lw=1.4,
        label="repetitive firing")

    plot_class1_equilibria(axis, I_below)

    # Showing the slow passage near firing onset
    # This explains why Class-1 neurons begin firing at very low frequencies

    peaks, _ = find_peaks(trajectory_above.y[0], prominence=20)
    peaks = peaks[trajectory_above.t[peaks] >= 2000]

    if len(peaks) >= 2:
        # Taking every 200th sample as the sampling interval is 0.05 ms
        markers = slice(peaks[-2], peaks[-1], 200)

        axis.scatter(trajectory_above.y[0, markers], trajectory_above.y[1, markers],
            color="black", s=12, label="10 ms intervals", zorder=5)

    unique_legend(axis, loc="upper left")
    fig.suptitle("Class-1 neuron: phase-plane geometry near firing onset" + "\n" + parameter_label)
    render_figure(fig, "class1_phase_plane_onset.png")


# 10. Simulating different initial conditions

def multiple_initial_conditions():
    """Investigate long-term behaviour from different initial states"""
    comparison_currents = (36.0, 37.0)

    initial_conditions = {"Resting initial state": np.asarray(rest),
        "IC 2": np.array([-60.0, 0.05]),
        "IC 3": np.array([-40.0, 0.001]),
        "IC 4": np.array([-20.0, 0.10]),
        "IC 5": np.array([20.0, 0.20])}

    # Investigating the effect of small perturbations near the saddle at I=36
    saddles = [state for state, classification in all_stability[36.0]
        if classification == "Saddle"]

    if len(saddles) == 1:
        saddle = saddles[0]
        initial_conditions["I=36 saddle - 0.5 mV"] = saddle + np.array([-0.5, 0.0])
        initial_conditions["I=36 saddle + 0.5 mV"] = saddle + np.array([0.5, 0.0])

    times = np.linspace(0.0, 4000.0, 80001)
    retained_start = 2000.0
    simulations = {}
    records = []

    for I in comparison_currents:

        params = {**PARAMS, "I_stim": I}
        simulations[I] = {}

        for label, initial_state in initial_conditions.items():

            solution = simulate_visible(class1_neuron, initial_state, (0, 4000), params, times)
            simulations[I][label] = solution

            measurements = analyse_trajectory(solution.t, solution.y, params,
                transient_end=retained_start)

            records.append(dict(initial_condition=label, initial_V=initial_state[0],
                initial_w=initial_state[1], final_V=solution.y[0, -1],
                final_w=solution.y[1, -1], **measurements))

    results = pd.DataFrame(records)

    return simulations, initial_conditions, results


# 11. Plotting trajectories from different initial conditions

def plot_multiple_initial_conditions(simulations, initial_conditions):
    """Compare phase trajectories from different initial states"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True,
        layout="constrained")

    Vline = np.linspace(*V_BOUNDS, 1500)
    wline = w_nullcline(Vline, PARAMS)

    colours = [PINK, BLUE, PURPLE, "#A62D66", "#255A8A", "#65418C", "#E68EB4"]
    line_styles = ["-", "-", "-", "--", "--", "-.", ":"]

    for axis, (I, trajectories) in zip(axes, simulations.items()):

        params = {**PARAMS, "I_stim": I}
        axis.set(title=(fr"$I_{{\mathrm{{stim}}}}={I:g}$ " r"$\mu$A cm$^{-2}$"),
            xlabel="V (mV)", ylabel="w (dimensionless)", xlim=V_BOUNDS, ylim=W_DISPLAY)

        axis.plot(Vline, class1_v_nullcline(Vline, params), color="grey",
            linestyle="--", lw=1.5, label=r"$\dot V=0$")

        axis.plot(Vline, wline, color="black", linestyle=":", lw=1.5,
            label=r"$\dot w=0$")

        for (label, solution), colour, linestyle in zip(trajectories.items(), colours, line_styles):

            axis.plot(solution.y[0], solution.y[1], color=colour, linestyle=linestyle,
                lw=1.1, alpha=0.7, label=label)

            initial_state = initial_conditions[label]
            axis.plot(initial_state[0], initial_state[1], marker="+", markersize=8,
                markeredgewidth=1.5, color=colour, linestyle="None", zorder=7)

        plot_class1_equilibria(axis, I)
        unique_legend(axis, loc="upper left")

    fig.suptitle("Class-1 neuron: dependence on initial conditions" + "\n" + parameter_label)
    render_figure(fig, "class1_multiple_initial_conditions.png")


# 12. Summarising long-term behaviour

def summarise_initial_conditions(results):
    """Compare long-term behaviour across different initial conditions"""

    print("\nBehaviour by applied current:")
    print(results.groupby(["I_stim", "behaviour"]).size().unstack(fill_value=0))

    for I in sorted(results["I_stim"].unique()):
        firing = results[(results["I_stim"] == I) &
            (results["behaviour"] == "Repetitive firing")]

        if not firing.empty:
            print(f"\nFrequency range at I={I:g} (Hz):",
                firing["frequency_Hz"].min(), firing["frequency_Hz"].max())


# 13. Main

def main():
    """Run all phase-plane investigations"""
    simulations = matched_simulations()
    plot_matched_phase_portraits(simulations)
    plot_onset_geometry(simulations)

    initial_simulations, initial_conditions, initial_results = multiple_initial_conditions()
    plot_multiple_initial_conditions(initial_simulations, initial_conditions)
    summarise_initial_conditions(initial_results)

if __name__ == "__main__":
    main()