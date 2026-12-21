# Keeping the applied current constant during each simulation
# Investigating how changing our free parameter I_stim affects the neuron

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Papermathematics1 import (PARAMS, class1_neuron, simulate_visible, analyse_trajectory,
    rest, output_dir, render_figure, PINK, PURPLE, parameter_label)

# 1 Simulating the neuron at different constant currents

def matched_simulations():
    """Run simulations at different currents from the same resting state"""
    times = np.linspace(0.0, 500.0, 10001)
    selected_currents = (0.0, 36.0, 37.0, 42.0)

    # Only applied current changes.

    simulations = {I: simulate_visible(class1_neuron, rest, (0, 500), {**PARAMS, "I_stim": I}, times
        ) for I in selected_currents}

    return simulations

# 2 Plotting the state variables against time

def plot_matched_simulations(simulations, title, filename, figsize,
    transient_end=None, display_xlim=None, current_format="g"):
    """Plot the membrane potential and recovery variable against time"""
    fig, axes = plt.subplots(len(simulations), 2, figsize=figsize, sharex=True, sharey="col",
        squeeze=False)

    for (ax_V, ax_w), (I, solution) in zip(axes, simulations.items()):

        keep = np.ones(len(solution.t), dtype=bool)

        if transient_end is not None:
            keep = solution.t >= transient_end

        ax_V.plot(solution.t[keep], solution.y[0, keep], color=PINK, lw=1.35)
        ax_w.plot(solution.t[keep], solution.y[1, keep], color=PURPLE, lw=1.35)
        ax_V.set_ylabel("V (mV)")
        ax_w.set_ylabel("w (dimensionless)")
        I_label = format(I, current_format)
        ax_V.set_title(fr"$I_{{\mathrm{{stim}}}}={I_label}$ " r"$\mu$A cm$^{-2}$", fontsize=10)

    axes[0, 0].set_title("Membrane potential\n" + axes[0, 0].get_title())
    axes[0, 1].set_title("Recovery variable")
    axes[-1, 0].set_xlabel("time (ms)")
    axes[-1, 1].set_xlabel("time (ms)")

    if display_xlim is not None:
        axes[-1, 0].set_xlim(*display_xlim)

    fig.suptitle(title + "\n" + parameter_label)
    fig.tight_layout()
    render_figure(fig, filename)

# 3. Measuring the simulation results


def measure_constant_current(simulations):
    """Measure the neuron's behaviour and extrema after the initial transient"""
    records = []

    for I, solution in simulations.items():

        params = {**PARAMS, "I_stim": I}
        measurements = analyse_trajectory(solution.t, solution.y, params, transient_end=250)
        records.append(measurements)

    # Print the results to the console as they are not saved to a CSV

    results = pd.DataFrame(records)
    print("\nConstant-current measurements:")
    print(results.to_string(index=False))

    return results

# 4. Finding out where the neuron switches from resting to repetitive firing

def refined_current_sweep():
    """Find firing onset using smaller current increments and longer simulations"""

    # Refine the spacing to 0.01
    scan_currents = np.linspace(36.0, 37.0, 101)

    # Longer integration near firing onset
    scan_times = np.linspace(0.0, 4000.0, 80001)
    refined_records = []

    for I in scan_currents:

        params = {**PARAMS, "I_stim": I}
        solution = simulate_visible(class1_neuron, rest, (0, 4000), params, scan_times)

        # Classify the neuron's behaviour using the function from Script 1

        measurements = analyse_trajectory(solution.t, solution.y, params, transient_end=2000)
        measurements.pop("spikes_full")
        refined_records.append(measurements)

    refined_results = pd.DataFrame(refined_records)

    # Save the results as a CSV for later investigations

    refined_results.to_csv(output_dir / "class1_refined_onset.csv", index=False)

    return refined_results

# 5 Identifying the interval where repetitive firing begins

def identify_onset(refined_results):
    """Find the interval between resting and repetitive firing"""
    resting = (refined_results["behaviour"] == "Subthreshold")
    firing = ((refined_results["behaviour"] == "Repetitive firing")
        & np.isfinite(refined_results["frequency_Hz"])
        & (refined_results["frequency_Hz"] > 0))

    if not resting.any() or not firing.any():
        raise RuntimeError("Could not identify firing onset") # Stop if the interval cannot be found

    highest_resting = refined_results.loc[resting, "I_stim"].max()
    lowest_firing = refined_results.loc[firing, "I_stim"].min()

    if highest_resting >= lowest_firing:
        raise RuntimeError("Resting and firing currents are in the wrong order") # Stop if the highest resting current is greater than or equal to the lowest firing current

    inconclusive = refined_results.loc[refined_results["behaviour"] == "Inconclusive"]

    print("\nHighest confirmed resting current:", highest_resting)
    print("Lowest confirmed repetitive firing current:", lowest_firing)
    print("Firing onset interval width:", lowest_firing - highest_resting)
    print("Total inconclusive currents:", len(inconclusive))

    if not inconclusive.empty:
        print("Inconclusive currents:", inconclusive["I_stim"].to_list())

    return highest_resting, lowest_firing

# 6 Plotting the neuron's behaviour immediately before and after firing onset


def plot_magnified_onset(highest_resting, lowest_firing):
    """Compare the neuron's behaviour just below and above firing onset"""
    onset_currents = (highest_resting, lowest_firing)
    scan_times = np.linspace(0.0, 4000.0, 80001)
    onset_simulations = {I: simulate_visible(class1_neuron, rest, (0, 4000),
            {**PARAMS, "I_stim": I}, scan_times) for I in onset_currents}

    plot_matched_simulations(onset_simulations,
        title="Class-1 neuron: immediately around firing onset",
        filename="class1_magnified_onset.png", figsize=(10, 5.8), transient_end=2000,
        display_xlim=(3000, 4000), current_format=".2f")

# 7 Main


def main():
    """Run the constant-current simulations and firing onset analysis"""
    output_dir.mkdir(parents=True, exist_ok=True)
    simulations = matched_simulations()
    plot_matched_simulations(simulations,
        title="Class-1 neuron: matched constant-current simulations",
        filename="class1_constant_current.png", figsize=(10, 9))

    measure_constant_current(simulations)
    refined_results = refined_current_sweep()
    highest_resting, lowest_firing = identify_onset(refined_results)
    plot_magnified_onset(highest_resting, lowest_firing)

if __name__ == "__main__":
    main()
