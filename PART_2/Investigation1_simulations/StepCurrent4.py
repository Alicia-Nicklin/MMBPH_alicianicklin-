# Investigating the neuron's response to step-current stimulation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks

from Papermathematics1 import (PARAMS, class1_neuron, simulate_visible, analyse_trajectory,
    rest, output_dir, render_figure, PINK, PURPLE, BLUE, parameter_label)

# 1. Defining when the current is applied and removed

# The timings are chosen to produce a figure similar to Figure 1B
# Rest: 100 ms, Stimulation: 900 ms, Recovery: 100 ms, Sampling interval: 0.05 ms

STIMULUS_START = 100.0
STIMULUS_END = 1000.0
SIMULATION_END = 1100.0

times_before = np.linspace(0.0, STIMULUS_START, 2001)

times_stimulus = np.linspace(STIMULUS_START, STIMULUS_END, 18001)

times_after = np.linspace(STIMULUS_END, SIMULATION_END, 2001)

# 2. Simulating the neuron before, during and after stimulation

def simulate_step_current(I):
    """Simulate the neuron before, during and after stimulation"""

    # Phase 1: resting state before stimulation

    before = simulate_visible(class1_neuron, rest, (0, STIMULUS_START), {**PARAMS, "I_stim": 0.0},
        times_before)

    # Phase 2: apply selected current

    stimulus = simulate_visible(class1_neuron, before.y[:, -1], (STIMULUS_START, STIMULUS_END),
        {**PARAMS, "I_stim": I}, times_stimulus)

    # Phase 3: remove applied current

    after = simulate_visible(class1_neuron, stimulus.y[:, -1], (STIMULUS_END, SIMULATION_END),
        {**PARAMS, "I_stim": 0.0}, times_after)

    # Join the three phases without repeating time points

    times = np.concatenate([before.t, stimulus.t[1:], after.t[1:]])
    states = np.concatenate([before.y, stimulus.y[:, 1:], after.y[:, 1:]], axis=1)

    return times, states

# 3. Simulating step currents at different applied currents

def matched_step_simulations():
    """Apply the same stimulation timings at different currents"""

    # Select currents using the results from class1_current_sweep.csv and class1_refined_onset.csv to compare different firing behaviours
    # This will then be compared with our paper

    selected_currents = (36.0, 36.75, 42.0, 80.0)

    return {I: simulate_step_current(I) for I in selected_currents}

# 4. Plotting the neuron's response to step-current stimulation

def plot_step_current(simulations):
    """Plot voltage, recovery and applied current for each step."""
    fig, axes = plt.subplots(len(simulations), 3, figsize=(13, 10), sharex=True, sharey="col")

    for (ax_V, ax_w, ax_I), (I, simulation) in zip(axes, simulations.items()):

        times, states = simulation
        V, w = states
        ax_V.plot(times, V, color=PINK, lw=1.35)
        ax_V.set_ylabel("V (mV)")
        ax_V.set_title(fr"$I_{{\mathrm{{stim}}}}={I:g}$ " r"$\mu$A cm$^{-2}$", fontsize=10)
        ax_w.plot(times, w, color=PURPLE, lw=1.35)
        ax_w.set_ylabel("w (dimensionless)")
        ax_I.step([0, STIMULUS_START, STIMULUS_END, SIMULATION_END], [0, I, 0, 0], where="post",
            color="black", lw=1.35)

        ax_I.set_ylabel(r"$I_{\mathrm{stim}}$ ($\mu$A cm$^{-2}$)")

        for axis in (ax_V, ax_w, ax_I):

            axis.axvline(STIMULUS_START, color=BLUE, linestyle=":")
            axis.axvline(STIMULUS_END, color=BLUE, linestyle=":")

    axes[0, 0].set_title("Membrane potential\n" + axes[0, 0].get_title())
    axes[0, 1].set_title("Recovery variable")
    axes[0, 2].set_title("Applied stimulus")

    for axis in axes[-1]:
        axis.set_xlabel("time (ms)")

    fig.suptitle("Class-1 neuron: step-current response" + "\n" + parameter_label)
    fig.tight_layout()
    render_figure(fig, "class1_step_current.png")

# 5. Zooming in on repetitive firing
# Using I_stim = 42 as we expect sustained repetitive firing


def plot_step_current_zoom(simulations):
    """Zoom in on the existing simulation"""
    times, states = simulations[42.0]
    V, w = states
    zoom = ((times >= 500.0) & (times <= 600.0))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    axes[0].plot(times[zoom], V[zoom], color=PINK, lw=1.35)
    axes[0].set(title="Membrane potential", ylabel="V (mV)")
    axes[1].plot(times[zoom], w[zoom], color=PURPLE, lw=1.35)
    axes[1].set(title="Recovery variable", ylabel="w (dimensionless)")

    for ax in axes:
        ax.set(xlabel="time (ms)", xlim=(500, 600))

    fig.suptitle(r"Step-current response: " r"$I_{\mathrm{stim}}=42$ $\mu$A cm$^{-2}$"
        + "\n" + parameter_label)

    fig.tight_layout()
    render_figure(fig, "class1_step_current_zoom.png")

# 6. Measuring the neuron's behaviour while the current is applied

def measure_step_current(simulations):
    """Measure the time to the first spike peak, spike count and sustained firing behaviour"""
    step_records = []

    for I, simulation in simulations.items():

        times, states = simulation
        V, w = states
        during = ((times >= STIMULUS_START) & (times < STIMULUS_END))
        V_during = V[during]
        times_during = times[during]
        states_during = states[:, during]
        peaks, _ = find_peaks(V_during, prominence=20)

        if len(peaks) > 0:
            latency = (times_during[peaks[0]] - STIMULUS_START)
        else:
            latency = np.nan

        # Use the second half of stimulation to ensure we are looking at its longer term behaviour

        retained_start = (STIMULUS_START + (STIMULUS_END - STIMULUS_START) / 2)
        measurements = analyse_trajectory(times_during, states_during, {**PARAMS, "I_stim": I},
            transient_end=retained_start)

        step_records.append(dict(I_stim=I, stimulus_duration_ms=STIMULUS_END - STIMULUS_START,
            spikes_during=len(peaks), first_peak_latency_ms=latency, V_min=V_during.min(),
            V_max=V_during.max(), retained_start_ms=retained_start,
            spikes_late=measurements["spikes_late"], sustained_period_ms=measurements["period_ms"],
            sustained_frequency_Hz=measurements["frequency_Hz"],
            sustained_V_peak_to_peak=measurements["V_peak_to_peak"],
            sustained_w_peak_to_peak=measurements["w_peak_to_peak"],
            behaviour=measurements["behaviour"]))

    return pd.DataFrame(step_records)

# 7 Main


def main():
    """Run the step-current simulations, save the figures and print the results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    simulations = matched_step_simulations()
    plot_step_current(simulations)
    plot_step_current_zoom(simulations)
    step_results = measure_step_current(simulations)
    print("\nStep-current results:")
    print(step_results.to_string(index=False))

if __name__ == "__main__":
    main()