# Analysing the results from our previous simulations
# Investigating how firing frequency and amplitude change with applied current

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Papermathematics1 import (output_dir, render_figure, BLUE, PURPLE, PINK,
    parameter_label, current_label)

# 1. Loading and combining previous simulation results to identify firing onset

# Load existing LSODA results

def load_results():
    """Load and sort the initial and refined simulation results"""
    coarse = pd.read_csv(output_dir / "class1_current_sweep.csv")
    refined = pd.read_csv(output_dir / "class1_refined_onset.csv")

    return (coarse.sort_values("I_stim"), refined.sort_values("I_stim"))

# Keep the refined results where currents overlap as these simulations ran for longer

def combine_results(coarse, refined):
    """Combine the initial and refined results, keeping the refined results where currents overlap"""
    coarse = coarse.copy()
    refined = refined.copy()
    coarse["source"] = "Initial results"
    refined["source"] = "Refined results"
    combined = pd.concat([coarse, refined], ignore_index=True)
    combined["I_stim"] = combined["I_stim"].round(8)
    combined = combined.drop_duplicates(subset="I_stim", keep="last")

    return combined.sort_values("I_stim").reset_index(drop=True)


def identify_onset(refined):
    """Find the firing onset interval and identify valid firing frequencies"""
    resting = refined["behaviour"] == "Subthreshold"
    firing = ((refined["behaviour"] == "Repetitive firing") & np.isfinite(refined["frequency_Hz"])
        & (refined["frequency_Hz"] > 0))

    if not resting.any() or not firing.any():
        raise RuntimeError("Firing onset was not bracketed.")

    I_lower = refined.loc[resting, "I_stim"].max()
    I_upper = refined.loc[firing, "I_stim"].min()

    # Stop if the highest resting current is greater than or equal to the lowest firing current
    if not I_lower < I_upper:
        raise RuntimeError("Resting and firing currents do not form an ordered bracket")

    print(f"Observed firing onset: {I_lower:.2f} to {I_upper:.2f}")

    return I_lower, I_upper, firing

# 2. Testing for SNIC scaling near firing onset
# Near a SNIC, f ∝ sqrt(I - I_threshold), so f² ≈ a * (I - I_threshold)

def fit_scaling(I, frequency):
    """Fit squared firing frequency against current to estimate the firing threshold"""
    I = np.asarray(I)
    frequency = np.asarray(frequency)

    if len(I) < 3 or np.ptp(I) == 0:
        raise RuntimeError("Too few distinct firing currents for the fit.")

    f_squared = frequency**2

    # Rescale the current values to between 0 and 1 to improve numerical conditioning

    I_ref = I.min()
    I_range = I.max() - I_ref
    I_scaled = (I - I_ref) / I_range

    A = np.column_stack((np.ones(len(I)), I_scaled))
    coefficients = np.linalg.lstsq(A, f_squared, rcond=None)[0]
    b, a_scaled = coefficients

    # Convert the slope back to the original current units
    a = a_scaled / I_range

    if a <= 0:
        raise RuntimeError("Nonpositive slope; inspect the scaling data.")

    fitted = A @ coefficients
    residuals = f_squared - fitted
    rmse = np.sqrt(np.mean(residuals ** 2))
    total_variation = np.sum((f_squared - f_squared.mean()) ** 2)

    if total_variation == 0:
        raise RuntimeError("Squared firing frequency has no variation.")

    R_squared = (1 - np.sum(residuals ** 2) / total_variation)
    I_threshold = I_ref - b / a

    return a, I_threshold, rmse, R_squared


def principal_scaling_fit(refined, firing, I_lower, I_upper):
    """Fit the firing data close to onset and prepare the results for plotting"""

    fit_upper = 36.80
    near = firing & (refined["I_stim"] <= fit_upper + 1e-9)

    I_fit = refined.loc[near, "I_stim"].to_numpy()
    f_fit = refined.loc[near, "frequency_Hz"].to_numpy()

    a, I_threshold, rmse, R_squared = fit_scaling(I_fit, f_fit)

    fit_results = pd.DataFrame([dict(
        I_min=I_fit.min(), I_max=I_fit.max(), n_points=len(I_fit),
        slope=a, estimated_onset=I_threshold, RMSE=rmse,
        R_squared=R_squared, last_quiescent=I_lower,
        first_firing=I_upper)])

    print("\nPrincipal SNIC fit:")
    print(fit_results.to_string(index=False))

    I_line = np.linspace(I_threshold, I_fit.max(), 100)
    f_squared_line = a * (I_line - I_threshold)

    return dict(I_fit=I_fit, f_fit=f_fit, a=a,
        I_threshold=I_threshold, rmse=rmse,
        R_squared=R_squared, I_line=I_line,
        f_squared_line=f_squared_line)

# 3. Plotting the frequency-current relationship
# Use the initial and refined simulation results to compare firing frequency with the SNIC fit near onset


def plot_frequency_current(coarse, refined, fit, I_lower, I_upper):
    """Plot firing frequency across the full current range and compare the refined onset results with the SNIC fit"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # Plot the initial simulation results across the full current range
    axes[0].plot(coarse["I_stim"], coarse["frequency_Hz"], "o-", color=BLUE, markersize=3)
    axes[0].set(title="(a) Full current range")
    # Use the refined simulation results from Script 3 to examine firing onset
    axes[1].plot(refined["I_stim"], refined["frequency_Hz"], "o", color=BLUE, markersize=3.5,
        label="simulated data")

    # Take the square root of the fitted values to recover firing frequency
    axes[1].plot(fit["I_line"], np.sqrt(fit["f_squared_line"]), "--", color=PURPLE,
        label=r"near-onset fit: $\sqrt{a(I-I_c)}$")

    # Mark the highest subthreshold and lowest repetitive firing currents

    axes[1].axvline(I_lower, color=PINK, ls=":", label=f"highest subthreshold: {I_lower:.2f}")
    axes[1].axvline(I_upper, color=PINK, ls="--", label=f"first firing: {I_upper:.2f}")
    axes[1].set(xlim=(36.65, 37.01), title="(b) Near firing onset")
    axes[1].legend(fontsize=8, loc="upper left")

    for ax in axes:
        ax.set(xlabel=current_label, ylabel="firing frequency (Hz)")

    fig.suptitle("Class-1 neuron: frequency-current relationship" + "\n" + parameter_label)
    fig.tight_layout()
    render_figure(fig, "class1_fI_refined.png")

# 4. Plotting squared firing frequency to assess agreement with SNIC scaling

def plot_SNIC_scaling(refined, firing, fit, I_lower, I_upper):
    """Plot squared firing frequency across the refined current range"""

    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot squared firing frequencies from the refined simulation results
    ax.plot(refined.loc[firing, "I_stim"], refined.loc[firing, "frequency_Hz"]**2, "o", color=BLUE,
        markerfacecolor="none", label="refined firing data")

    # Highlight the simulation points used to calculate the SNIC fit
    ax.plot(fit["I_fit"], fit["f_fit"]**2, "o", color=PURPLE, label="near-onset fit data")

    # Plot the fitted linear relationship
    ax.plot(fit["I_line"], fit["f_squared_line"], "--", color=PURPLE, label="linear fit")

    # Mark the highest subthreshold and lowest repetitive firing currents
    ax.axvline(I_lower, color=PINK, ls=":", label=f"highest subthreshold: {I_lower:.2f}")
    ax.axvline(I_upper, color=PINK, ls="--", label=f"first firing: {I_upper:.2f}")

    # Display the fitted threshold, slope and goodness of fit
    I_threshold = fit["I_threshold"]
    a = fit["a"]
    R_squared = fit["R_squared"]

    ax.text(0.14, 0.95, fr"Fitted $I_c$ = {I_threshold:.5f} " r"$\mu$A cm$^{-2}$" + "\n"
        + fr"$a$ = {a:.1f} " r"Hz$^2$/($\mu$A cm$^{-2}$)" + "\n" + fr"$R^2$ = {R_squared:.5f}",
        transform=ax.transAxes, va="top", fontsize=9)

    ax.set(xlabel=current_label, ylabel=r"squared firing frequency (Hz$^2$)", title=(
            "Class-1 neuron: near-onset SNIC scaling" + "\n" + parameter_label))

    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    render_figure(fig, "class1_SNIC_scaling.png")

# 5. Testing the sensitivity of the SNIC fit to the chosen current range

def fitting_window_sensitivity(refined, firing):
    """Compare the estimated firing threshold and fit quality across different current ranges"""
    records = []

    # selected from the same currents as script 3
    for upper in [36.78, 36.80, 36.85, 36.90]:

        selected = firing & (refined["I_stim"] <= upper + 1e-9)
        I = refined.loc[selected, "I_stim"].to_numpy()
        frequency = refined.loc[selected, "frequency_Hz"].to_numpy()
        slope, threshold, error, goodness = fit_scaling(I, frequency)
        records.append(dict(I_min=I.min(), I_max=I.max(), n_points=len(I), slope=slope,
            estimated_onset=threshold, RMSE=error, R_squared=goodness))

    sensitivity = pd.DataFrame(records)

    # Save results for Investigation 3
    sensitivity.to_csv(output_dir / "class1_SNIC_fit_sensitivity.csv", index=False)

    return sensitivity

# 6. Plotting the amplitude-current relationship

def plot_amplitude_current(combined, I_lower, I_upper):
    """Plot voltage and recovery amplitudes across the full current range"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    known = combined["behaviour"].isin(["Resting", "Subthreshold", "Transient spiking",
        "Repetitive firing"])

    V_amplitude = combined["V_peak_to_peak"].where(known)
    w_amplitude = combined["w_peak_to_peak"].where(known)
    axes[0].plot(combined["I_stim"], V_amplitude, "o-", color=PINK, markersize=3, lw=1.3)
    axes[0].set(title="(a) Membrane potential", ylabel="peak-to-peak voltage (mV)")
    axes[1].plot(combined["I_stim"], w_amplitude, "o-", color=PURPLE, markersize=3, lw=1.3)
    axes[1].set(title="(b) Recovery variable", ylabel="peak-to-peak w (dimensionless)")

    for ax in axes:

        ax.axvspan(I_lower, I_upper, color="grey", alpha=0.2)
        ax.axvline(I_lower, color=BLUE, linestyle=":", label="observed onset bracket")
        ax.axvline(I_upper, color=BLUE, linestyle=":")
        ax.set(xlabel=current_label)
        ax.legend(fontsize=8)

    fig.suptitle("Class-1 neuron: amplitude-current relationship" + "\n" + parameter_label)
    fig.tight_layout()
    render_figure(fig, "class1_amplitude_current.png")

# 7. Main

def main():
    """Analyse previous simulation results and save the SNIC analysis figures"""
    output_dir.mkdir(parents=True, exist_ok=True)
    coarse, refined = load_results()
    combined = combine_results(coarse, refined)
    I_lower, I_upper, firing = identify_onset(refined)
    fit = principal_scaling_fit(refined, firing, I_lower, I_upper)
    plot_frequency_current(coarse, refined, fit, I_lower, I_upper)
    plot_SNIC_scaling(refined, firing, fit, I_lower, I_upper)
    fitting_window_sensitivity(refined, firing)
    plot_amplitude_current(combined, I_lower, I_upper)

if __name__ == "__main__":
    main()