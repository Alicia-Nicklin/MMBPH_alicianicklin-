# This builds on the first script
# The Sejnowski paper uses Euler, but we originally opted for LSODA as it automatically adjusts the time step
# This script compares the two methods

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp

from Papermathematics1 import (PARAMS, class1_neuron, analyse_trajectory, rest, output_dir,
    render_figure, BLUE, PINK, PURPLE, parameter_label)

# 1 Comparing Euler and LSODA

def simulate_euler(model, initial_state, t_span, params, h):
    """Run the model using Euler with a fixed time step"""
    times = np.linspace(t_span[0], t_span[1], int(round((t_span[1] - t_span[0]) / h)) + 1)
    states = np.empty((len(initial_state), len(times)))
    states[:, 0] = initial_state

    for i in range(len(times) - 1):
        states[:, i + 1] = (states[:, i] + h * model(times[i], states[:, i], params))

        if not np.all(np.isfinite(states[:, i + 1])):
            raise RuntimeError("Euler integration failed")

    return times, states


def verify_euler():
    """Compare Euler results with our existing LSODA results"""
    results = pd.read_csv(output_dir / "class1_current_sweep.csv")
    verification_currents = [0, 36, 37, 42, 80]
    step_sizes = [0.1, 0.05, 0.025]
    verification_records = []

    for I in verification_currents:

        params = {**PARAMS, "I_stim": I}
        selected = results.loc[np.isclose(results["I_stim"], I)]

        # Check that there is only one LSODA result for each applied current
        if len(selected) != 1:
            raise RuntimeError(f"Expected one LSODA result at I={I}.")

        lsoda_row = selected.iloc[0]
        lsoda_frequency = lsoda_row["frequency_Hz"]

        for h in step_sizes:

            times, states = simulate_euler(class1_neuron, rest, (0, 1000), params, h)
            measurements = analyse_trajectory(times, states, params, transient_end=500,
                sampling_aware=True)

            frequency = measurements["frequency_Hz"]
            frequency_difference = frequency - lsoda_frequency
            relative_error = np.nan

            if lsoda_frequency > 0:
                relative_error = (100 * abs(frequency_difference) / lsoda_frequency) # Show the size of the difference as a percentage

            verification_records.append(dict(I_stim=I, Euler_step_ms=h,
                Euler_frequency_Hz=frequency, LSODA_frequency_Hz=lsoda_frequency,
                frequency_difference_Hz=frequency_difference, Euler_V_min=measurements["V_min"],
                Euler_V_max=measurements["V_max"], LSODA_V_min=lsoda_row["V_min"],
                LSODA_V_max=lsoda_row["V_max"], absolute_frequency_error_Hz=abs(frequency_difference
                ), relative_frequency_error_percent=relative_error, V_min_difference=(
                    measurements["V_min"] - lsoda_row["V_min"]), V_max_difference=(
                    measurements["V_max"] - lsoda_row["V_max"]),
                Euler_behaviour=measurements["behaviour"], LSODA_behaviour=lsoda_row["behaviour"]))

    return pd.DataFrame(verification_records)

# 2 Saving these results as a CSV

def save_euler_results(verification_results):
    """Save the comparison results and print the maximum percentage frequency error"""
    verification_results.to_csv(output_dir / "class1_solver_verification.csv", index=False)
    print("\nMaximum absolute relative frequency error (%):", verification_results[
            "relative_frequency_error_percent"].max())

# 3 Plotting the difference between Euler and LSODA

def plot_euler_results(verification_results):
    """Plotting the frequency differences between Euler and LSODA"""
    # Compare different Euler time steps
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_colours = {37: BLUE, 42: PINK, 80: PURPLE}

    for I in (37, 42, 80):
        selected = verification_results[verification_results["I_stim"] == I]
        ax.plot(selected["Euler_step_ms"], selected["frequency_difference_Hz"], "o-",
            color=plot_colours[I], label=f"{I}")

    ax.axhline(0, color="black", linestyle="--", label="zero frequency difference")
    ax.set(xlabel="Euler time step (ms)", ylabel="Euler - LSODA firing frequency (Hz)", title=(
            "Numerical solver verification" + "\n" + parameter_label))

    ax.legend(title=r"$I_{\mathrm{stim}}$ ($\mu$A cm$^{-2}$)", fontsize=8)
    fig.tight_layout()
    render_figure(fig, "class1_solver_verification.png")

# 4 Checking the reliability of LSODA

def simulate_lsoda_settings(params, duration, sample_dt, rtol, atol):
    """Run LSODA with different error tolerances and sampling intervals"""
    times = np.linspace(0, duration, int(round(duration / sample_dt)) + 1)
    solution = solve_ivp(lambda t, y: class1_neuron(t, y, params), (0, duration), rest,
        t_eval=times, method="LSODA", rtol=rtol, atol=atol)

    # Stop the code if LSODA fails to solve the model.
    if not solution.success:
        raise RuntimeError(solution.message)

    return solution


def verify_lsoda():
    """Check how changing the LSODA settings affects the results"""
    verification_currents = [36.0, 36.75, 42.0, 80.0]

    # Change one numerical setting at a time

    settings = [("Baseline", 1e-8, 1e-10, 0.05), ("Tolerance", 1e-9, 1e-11, 0.05),
        ("Tolerance", 1e-10, 1e-12, 0.05), ("Sampling", 1e-8, 1e-10, 0.025),
        ("Sampling", 1e-8, 1e-10, 0.0125)]

    records = []

    for I in verification_currents:

        params = {**PARAMS, "I_stim": I}

        # Run the simulation for longer near firing onset to detect slow firing

        duration = 4000.0 if I == 36.75 else 1000.0
        baseline = None

        for test, rtol, atol, sample_dt in settings:

            solution = simulate_lsoda_settings(params, duration, sample_dt, rtol, atol)
            measurements = analyse_trajectory(solution.t, solution.y, params,
                transient_end=duration / 2, sampling_aware=True)

            if test == "Baseline":
                baseline = measurements.copy()

            records.append(dict(I_stim=I, test=test, rtol=rtol, atol=atol, sample_dt_ms=sample_dt,
                duration_ms=duration, behaviour=measurements["behaviour"],
                frequency_Hz=measurements["frequency_Hz"], period_ms=measurements["period_ms"],
                V_min=measurements["V_min"], V_max=measurements["V_max"],
                V_peak_to_peak=measurements["V_peak_to_peak"], frequency_difference_Hz=(
                    measurements["frequency_Hz"] - baseline["frequency_Hz"]), period_difference_ms=(
                    measurements["period_ms"] - baseline["period_ms"]), V_min_difference=(
                    measurements["V_min"] - baseline["V_min"]), V_max_difference=(
                    measurements["V_max"] - baseline["V_max"])))

    sensitivity = pd.DataFrame(records)

    # Print supplementary verification rather than creating an additional CSV file

    print("\nLSODA tolerance and sampling sensitivity:")
    print(sensitivity.to_string(index=False))

    return sensitivity

# 5 Main

def main():
    """Run both investigations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    verification_results = verify_euler()
    save_euler_results(verification_results)
    plot_euler_results(verification_results)
    verify_lsoda()

if __name__ == "__main__":
    main()
