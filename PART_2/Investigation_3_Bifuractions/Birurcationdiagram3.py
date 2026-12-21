# Combining the equilibria and periodic orbits into a bifurcation diagram
# SNIC bifurcation analysis

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from scipy.signal import find_peaks
from pathlib import Path
import sys

from semtm0009 import continue_periodic_orbit

# 1. Importing the existing neuron model

project_dir = Path(__file__).resolve().parent.parent

matches = list(project_dir.glob("*/Papermathematics1.py"))

if len(matches) != 1:
    raise RuntimeError("Expected one copy of Papermathematics1.py.")

sys.path.insert(0, str(matches[0].parent))

from Papermathematics1 import (PARAMS, class1_neuron, simulate_visible, rest,
    parameter_label, current_label, PINK, BLUE, PURPLE, render_figure, output_dir)

I_MIN = 0.0  # Consistent with previous investigations
I_MAX = 80.0

FIT_UPPER = 36.80

PERIOD_TOLERANCE_PERCENT = 1.0
VOLTAGE_TOLERANCE_MV = 0.5

# 2. Loading results from previous investigations

def load_equilibria():
    """Load the equilibrium branches."""

    return pd.read_csv(output_dir / "class1_equilibrium_branches.csv").sort_values("V_equilibrium")


def load_bifurcation():
    """Load the verified saddle-node."""
    bifurcation = pd.read_csv(output_dir / "class1_bifurcation_points.csv")

    I_c = float(bifurcation["I_stim"].iloc[0])
    V_c = float(bifurcation["V_equilibrium"].iloc[0])

    return I_c, V_c


def load_firing():
    """Combine the firing results from Investigation 1."""
    coarse = pd.read_csv(output_dir / "class1_current_sweep.csv")
    refined = pd.read_csv(output_dir / "class1_refined_onset.csv")

    results = pd.concat([coarse, refined], ignore_index=True)
    results["I_stim"] = results["I_stim"].round(8)
    results = results.drop_duplicates(subset="I_stim", keep="last")
    results = results.sort_values("I_stim")

    firing = results[(results["behaviour"] == "Repetitive firing")
        & np.isfinite(results["period_ms"])
        & (results["period_ms"] > 0)].copy()

    return firing

# 3. Correcting periodic orbits

def empty_orbit_result(I):
    """Store the results of a periodic orbit correction."""
    return dict(I_stim=I, converged=False, accepted=False, stable=None,
        simulated_period_ms=np.nan, sweep_period_ms=np.nan, period_ms=np.nan,
        period_difference_ms=np.nan, period_difference_percent=np.nan,
        sweep_period_difference_ms=np.nan, sweep_period_difference_percent=np.nan,
        V_min=np.nan, V_max=np.nan, simulated_V_min=np.nan, simulated_V_max=np.nan,
        V_min_difference_mV=np.nan, V_max_difference_mV=np.nan,
        period_agreement=False, extrema_agreement=False,
        status="Correction not completed")


def correct_periodic_orbit(I, rest, firing):
    """Correct a simulated periodic orbit at a given current."""
    params = {**PARAMS, "I_stim": float(I)}
    result = empty_orbit_result(I)

    matching = firing[np.isclose(firing["I_stim"], I, rtol=0, atol=1e-8)]

    if not matching.empty:
        sweep_period = float(matching["period_ms"].iloc[0])
        duration = max(2000.0, 20 * sweep_period)
    else:
        sweep_period = np.nan
        duration = 10000.0

    result["sweep_period_ms"] = sweep_period

    times = np.linspace(0, duration, int(np.ceil(duration / 0.01)) + 1)
    sol = simulate_visible(class1_neuron, rest, (0, duration), params, times)

    late = sol.t >= duration / 2
    t_kept = sol.t[late]
    peaks, _ = find_peaks(sol.y[0, late], prominence=20.0)

    if len(peaks) < 3:
        result["status"] = "Insufficient voltage peaks"
        return result

    periods = np.diff(t_kept[peaks])
    simulated_period = periods.mean()
    result["simulated_period_ms"] = simulated_period

    if np.ptp(periods) / simulated_period >= 0.01:
        result["status"] = "Firing period has not settled"
        return result

    one_cycle = slice(peaks[-2], peaks[-1] + 1)
    seed_orbit = sol.y[:, late][:, one_cycle]
    seed_times = t_kept[one_cycle] - t_kept[peaks[-2]]

    simulated_min = float(seed_orbit[0].min())
    simulated_max = float(seed_orbit[0].max())

    result["simulated_V_min"] = simulated_min
    result["simulated_V_max"] = simulated_max

    # Correct the periodic orbit at the selected current

    try:
        orbit_branch = continue_periodic_orbit(
            class1_neuron, seed_orbit, seed_times, "I_stim",
            params, parameter_values=[float(I)])

    except (RuntimeError, ValueError, FloatingPointError) as error:
        result["status"] = str(error)
        return result

    converged = np.asarray(orbit_branch.converged, dtype=bool)
    corrected_periods = np.asarray(orbit_branch.periods, dtype=float)

    if converged.size == 0 or corrected_periods.size == 0:
        result["status"] = "No corrected periodic orbit returned"
        return result

    result["converged"] = bool(converged[0])
    corrected_period = float(corrected_periods[0])

    if not converged[0] or not np.isfinite(corrected_period) or corrected_period <= 0.1:
        result["status"] = "Non-converged or degenerate periodic orbit"
        return result

    corrected_min = float(orbit_branch.minima[0, 0])
    corrected_max = float(orbit_branch.maxima[0, 0])

    if (not np.isfinite(corrected_min) or not np.isfinite(corrected_max)
        or corrected_max - corrected_min <= 20.0):
        result["status"] = "Insufficient voltage amplitude"
        return result

    # Compare the simulated and corrected periodic orbits

    period_difference = abs(corrected_period - simulated_period)
    period_difference_percent = 100 * period_difference / simulated_period

    sweep_period_difference = np.nan
    sweep_period_difference_percent = np.nan

    if np.isfinite(sweep_period) and sweep_period > 0:
        sweep_period_difference = abs(corrected_period - sweep_period)
        sweep_period_difference_percent = 100 * sweep_period_difference / sweep_period

    V_min_difference = abs(corrected_min - simulated_min)
    V_max_difference = abs(corrected_max - simulated_max)

    period_agreement = period_difference_percent <= PERIOD_TOLERANCE_PERCENT
    extrema_agreement = (V_min_difference <= VOLTAGE_TOLERANCE_MV
        and V_max_difference <= VOLTAGE_TOLERANCE_MV)

    # Check the stability of the corrected orbit

    corrected_stable = bool(orbit_branch.stable[0])
    accepted = period_agreement and extrema_agreement and corrected_stable

    result.update(accepted=accepted, stable=corrected_stable,
        period_ms=corrected_period,
        period_difference_ms=period_difference,
        period_difference_percent=period_difference_percent,
        sweep_period_difference_ms=sweep_period_difference,
        sweep_period_difference_percent=sweep_period_difference_percent,
        V_min=corrected_min, V_max=corrected_max,
        V_min_difference_mV=V_min_difference,
        V_max_difference_mV=V_max_difference,
        period_agreement=period_agreement,
        extrema_agreement=extrema_agreement,
        status="Accepted" if accepted else "Verification failed")

    return result


# 4. Verifying periodic orbits at selected currents

def verify_periodic_orbits(rest, firing, I_c):
    """Compare periodic orbits at selected applied currents."""
    selected_currents = [80.0, 60.0, 42.0, 38.0, 37.0, 36.9, 36.75]
    records = []

    for I in selected_currents:

        if not I_c < I <= I_MAX:
            result = empty_orbit_result(I)
            result["status"] = "Current outside post-fold range"
            records.append(result)
            continue

        try:
            result = correct_periodic_orbit(I, rest, firing)

        except (RuntimeError, ValueError, FloatingPointError) as error:
            result = empty_orbit_result(I)
            result["status"] = str(error)

        records.append(result)

    results = pd.DataFrame(records)
    results["period_tolerance_percent"] = PERIOD_TOLERANCE_PERCENT
    results["voltage_tolerance_mV"] = VOLTAGE_TOLERANCE_MV

    results.to_csv(output_dir / "class1_corrected_periodic_orbits.csv", index=False)

    accepted = results[results["accepted"]].copy()

    print(f"Periodic orbits accepted: {len(accepted)}/{len(results)}")

    if accepted.empty:
        print("Warning: no periodic orbit corrections accepted.")

    return accepted

# 5. Testing the SNIC period scaling

def fit_period_scaling(firing, I_c, upper):
    """Compare the firing period with the predicted SNIC scaling."""
    near = firing[(firing["I_stim"] > I_c)
        & (firing["I_stim"] <= upper)].copy()

    if len(near) < 3:
        return near, None

    delta_I = near["I_stim"].to_numpy() - I_c
    period = near["period_ms"].to_numpy()

    log_current = np.log(delta_I)
    log_period = np.log(period)

    # Fit the theoretical exponent of -0.5

    K = np.exp(np.mean(log_period + 0.5 * log_current))

    # Estimate the exponent from the simulation results

    slope, intercept = np.polyfit(log_current, log_period, 1)

    fitted = intercept + slope * log_current
    residuals = log_period - fitted
    total_variation = np.sum((log_period - log_period.mean())**2)

    R_squared = (1 - np.sum(residuals**2) / total_variation
        if total_variation > 0 else np.nan)

    near["distance_from_fold"] = delta_I
    near["SNIC_reference_period_ms"] = K * delta_I**(-0.5)
    near["fitted_period_ms"] = np.exp(intercept) * delta_I**slope

    fit = dict(requested_upper=upper, I_min=near["I_stim"].min(),
        I_max=near["I_stim"].max(), n_points=len(near),
        K=K, slope=slope, intercept=intercept, theoretical_slope=-0.5,
        absolute_slope_difference=abs(slope + 0.5), R_squared=R_squared)

    return near, fit

# 6. Checking the effect of the fitting interval

def period_scaling_sensitivity(firing, I_c):
    """Compare the fitted exponent across current intervals."""
    upper_limits = [36.78, 36.80, 36.85, 36.90]
    records = []

    for upper in upper_limits:
        near, fit = fit_period_scaling(firing, I_c, upper)

        records.append(dict(upper_current=upper, n_points=len(near),
                            slope=fit["slope"] if fit is not None else np.nan,
                            R_squared=fit["R_squared"] if fit is not None else np.nan))

    sensitivity = pd.DataFrame(records)
    sensitivity.to_csv(output_dir / "class1_period_scaling_sensitivity.csv", index=False)

    return sensitivity


def main():
    """Combine equilibrium, bifurcation and periodic-orbit results."""
    equilibrium = load_equilibria()
    I_c, V_c = load_bifurcation()
    firing = load_firing()
    corrected = verify_periodic_orbits(rest, firing, I_c)

    # Plotting the bifurcation diagram

    I_curve = equilibrium["I_stim"].to_numpy()
    V_star = equilibrium["V_equilibrium"].to_numpy()
    stable = equilibrium["stable"].to_numpy(dtype=bool)
    in_range = equilibrium["in_range"].to_numpy(dtype=bool)
    stable_eq = stable & in_range
    unstable_eq = ~stable & in_range

    fig, (ax, ax_T) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

    # Stable equilibria: solid pink.

    ax.plot(np.where(stable_eq, I_curve, np.nan), V_star, "-", color=PINK, linewidth=1.8,
        label="stable equilibrium")

    # Unstable equilibria: dotted pink.

    ax.plot(np.where(unstable_eq, I_curve, np.nan), V_star, ":", color=PINK, linewidth=1.8,
        label="unstable equilibrium")

    # Simulation-based periodic-orbit extrema.

    ax.plot(firing["I_stim"], firing["V_max"], "o", color=BLUE, markersize=3,
        label="simulated cycle extrema")

    ax.plot(firing["I_stim"], firing["V_min"], "o", color=BLUE, markersize=3)

    # Accepted corrected periodic orbits.

    if not corrected.empty:

        ax.plot(corrected["I_stim"], corrected["V_max"], "x", color=PURPLE, markersize=7,
            label="verified corrected orbits")

        ax.plot(corrected["I_stim"], corrected["V_min"], "x", color=PURPLE, markersize=7)

    ax.axvline(I_c, color="grey", linestyle=":")
    ax.plot(I_c, V_c, "o", color="black", markersize=5, label=fr"fold: $I_c={I_c:.3f}$")

    # The SNIC interpretation combines the firing
    # onset, phase-plane geometry, local saddle-node
    # verification and period scaling.
    # The local fold alone does not prove a SNIC.

    ax.annotate("saddle-node on\ninvariant circle (SNIC)", xy=(I_c, V_c),
        xytext=(I_c + 7, V_c + 18), fontsize=8, color=PURPLE, arrowprops=dict(arrowstyle="->",
            color=PURPLE))

    ax.set(xlabel=current_label, ylabel="voltage (mV)", xlim=(I_MIN, I_MAX), ylim=(-85, 45),
        title="(a) Equilibria and repetitive firing")

    ax.legend(fontsize=8, frameon=False, loc="upper left")

    # Plotting the firing period against applied current

    ax_T.plot(firing["I_stim"], firing["period_ms"], "o", markersize=3, color=BLUE,
        label="simulated period")

    if not corrected.empty:

        ax_T.plot(corrected["I_stim"], corrected["period_ms"], "x", markersize=7, color=PURPLE,
            label="corrected period")

    ax_T.axvline(I_c, color="grey", linestyle=":")
    ax_T.set(xlabel=current_label, ylabel="firing period (ms)", xlim=(I_c - 0.2, I_MAX),
        yscale="log", title="(b) Period increases towards firing onset")

    ax_T.legend(fontsize=8, frameon=False, loc="lower left")

    # Plotting the near-onset SNIC scaling

    firing["distance_from_fold"] = firing["I_stim"] - I_c

    if (firing["distance_from_fold"] <= 0).any():
        print("Warning: repetitive firing recorded at or below the saddle-node.")

    near, fit = fit_period_scaling(firing, I_c, FIT_UPPER)

    if fit is not None:

        delta_I = near["distance_from_fold"].to_numpy()
        period = near["period_ms"].to_numpy()
        K = fit["K"]
        slope = fit["slope"]
        intercept = fit["intercept"]

        print(f"SNIC exponent: {fit['slope']:.4f}, "
              f"difference from -0.5: {fit['absolute_slope_difference']:.4f}, "
              f"R-squared: {fit['R_squared']:.4f}")

        delta_reference = np.geomspace(delta_I.min(), delta_I.max(), 100)
        reference_period = K * delta_reference**(-0.5)
        fitted_period = np.exp(intercept) * delta_reference**slope

        inset = ax_T.inset_axes([0.48, 0.49, 0.48, 0.46])

        inset.loglog(delta_I, period, "o", color=BLUE, markersize=3,
                     label="simulated")

        inset.loglog(delta_reference, reference_period, "--", color=PURPLE,
                     label="theory: -0.5")

        inset.loglog(delta_reference, fitted_period, ":", color=PINK,
                     label=f"fit: {slope:.3f}")

        inset.set(xlabel=r"$I-I_c$ ($\mu$A cm$^{-2}$)", ylabel="period (ms)",
                  title="Near-onset scaling")

        inset.xaxis.label.set_size(7)
        inset.yaxis.label.set_size(7)
        inset.title.set_fontsize(8)
        inset.set_xticks([0.01, 0.02, 0.04, 0.06])
        inset.set_xticklabels(["0.01", "0.02", "0.04", "0.06"])
        inset.xaxis.set_minor_formatter(NullFormatter())

        inset.tick_params(labelsize=7)
        inset.legend(fontsize=6, frameon=False)

    else:
        print("Insufficient points for near-onset scaling.")

    # Save the numerical results

    near.to_csv(output_dir / "class1_near_onset_periods.csv", index=False)

    period_scaling_sensitivity(firing, I_c)

    firing[["I_stim", "period_ms", "frequency_Hz", "V_min", "V_max",
            "distance_from_fold"]].to_csv(output_dir / "class1_period_current.csv", index=False)

    fig.suptitle("Class-1 neuron: bifurcation and firing period" + "\n" + parameter_label)
    render_figure(fig, "class1-bifurcation-diagram")


if __name__ == "__main__":
    main()