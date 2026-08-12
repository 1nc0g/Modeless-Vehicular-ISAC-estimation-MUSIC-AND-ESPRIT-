"""
simulate.py
End-to-end pipeline for Algorithm 1 (Model-Free Radar-Assisted
Predictive Beamforming). Runs the predict -> beamform -> measure ->
estimate -> localize -> AoA/combiner loop over a synthetic vehicle
trajectory, and reproduces paper-style diagnostic plots (cf. Fig. 3-4).
"""
import numpy as np
import matplotlib.pyplot as plt

from config import SystemConfig
from trajectory import generate_trajectory, true_state
from predictor import TrajectoryPredictor
from radar_model import generate_measurement
from estimator import ml_estimate
'''
replace "ESPRIT" with "music_aoa" if you want to use MUSIC instead of ESPRIT for AoA estimation
'''
from ESPRIT import estimate_aoa_esprit
from music_aoa import estimate_aoa
from comm_model import achievable_rate
from time import perf_counter


def run_simulation(cfg: SystemConfig, n_points=1350, seed=0):
    rng = np.random.default_rng(seed)

    x_true, y_true = generate_trajectory(n_points)
    theta_true, d_true, beta_true, phi_true = [np.zeros(n_points) for _ in range(4)]
    for i in range(n_points):
        th, d, b, ph = true_state(x_true[i], y_true[i])
        theta_true[i], d_true[i], beta_true[i], phi_true[i] = th, d, b, ph

    # ---- Initial Access: seed predictor with the first 3 TRUE points ----
    xy_init = [(x_true[i], y_true[i]) for i in range(3)]
    d_init = [d_true[1], d_true[2]]
    beta_init = [beta_true[1], beta_true[2]]
    predictor = TrajectoryPredictor(xy_init, d_init, beta_init)

    # storage for diagnostics
    log = {
        "epoch": [], "theta_err_deg": [], "d_err_m": [],
        "rate_bps_hz": [], "x_est": [], "y_est": [], "accepted": [],
        "rate_bps_hz_esprit": [], "time_music": 0, "time_esprit": 0,  
        "phi_hat_music_deg": [], "phi_hat_esprit_deg": [], "phi_error_esprit_deg": [], "phi_error_music_deg": [],
    }

    for n in range(2, n_points - 1):
        # ---- Step 1-3: predict state for epoch n+1 ----
        theta_pred, d_pred, beta_pred, (x_pred, y_pred) = predictor.predict()
        q_pred = (theta_pred, d_pred, beta_pred)

        # ---- Step 4: beamform toward predicted direction (f = a(theta_pred)) ----
        # (steering vector itself is used inside radar_model / comm_model)

        # ---- Step 5-7: simulate noisy radar measurement at the TRUE epoch n+1 state ----
        q_true_next = (theta_true[n + 1], d_true[n + 1], beta_true[n + 1])
        r_n, Q_n, _ = generate_measurement(q_true_next, theta_pred, cfg, rng)

        # ---- Step 8-9: linearize + ML estimate ----
        theta_hat, d_hat, beta_hat, accepted = ml_estimate(
            r_n, Q_n, q_pred, theta_pred, cfg, rng
        )

        # ---- Step 10: localize & update history for next iteration ----
        x_hat = d_hat * np.cos(theta_hat)
        y_hat = d_hat * np.sin(theta_hat)
        # Always push a fresh point (see estimator.ml_estimate: skipping
        # epochs breaks the predictor's even-time-spacing assumption
        # and causes far worse divergence than the rare clamp itself).
        # Light smoothing damps the cubic extrapolator's noise gain.
        predictor.update(
            x_hat, y_hat, d_hat, beta_hat,
            predicted=(theta_pred, d_pred, beta_pred, (x_pred, y_pred)),
            smoothing=1.0,
        )

        # ---- Step 11: vehicle-side AoA (MUSIC & ESPRIT) + combiner ----
        t1 = perf_counter()
        phi_hat, w = estimate_aoa(phi_true[n + 1], cfg, rng)
        t2 = perf_counter()
        phi_hat_esprit, w_esprit = estimate_aoa_esprit(phi_true[n + 1], cfg, rng)
        t3 = perf_counter()
        time_MUSIC = t2 - t1
        time_ESPRIT = t3 - t2

        # ---- Achievable rate for this epoch (eq. 9-11) ----
        rate, _ = achievable_rate(
            d_true[n + 1], theta_true[n + 1], theta_pred,
            phi_true[n + 1], phi_hat, cfg,
        )
        rate_esprit, _ = achievable_rate(
            d_true[n + 1], theta_true[n + 1], theta_pred,
            phi_true[n + 1], phi_hat_esprit, cfg,
        )

        log["epoch"].append(n + 1)
        log["theta_err_deg"].append(np.degrees(abs(theta_hat - theta_true[n + 1])))
        log["d_err_m"].append(abs(d_hat - d_true[n + 1]))
        log["rate_bps_hz"].append(rate)
        log["rate_bps_hz_esprit"].append(rate_esprit)
        log["x_est"].append(x_hat)
        log["y_est"].append(y_hat)
        log["accepted"].append(accepted)
        log["time_music"] = time_MUSIC
        log["time_esprit"] = time_ESPRIT
        log["phi_error_esprit_deg"].append(np.degrees(abs(phi_hat_esprit - phi_true[n + 1])))
        log["phi_error_music_deg"].append(np.degrees(abs(phi_hat - phi_true[n + 1])))
        log["phi_hat_music_deg"].append(np.degrees(phi_hat))
        log["phi_hat_esprit_deg"].append(np.degrees(phi_hat_esprit))

    for k in log:
        log[k] = np.array(log[k])

    return {
        "x_true": x_true, "y_true": y_true,
        "theta_true": theta_true, "d_true": d_true,
        "log": log, "phi_true": phi_true,
    }


def plot_results(results, save_prefix="final_results"):
    x_true, y_true, log, phi_true = results["x_true"], results["y_true"], results["log"], results["phi_true"]

    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.plot(x_true, y_true, label="True trajectory")
    ax1.plot(log["x_est"], log["y_est"], "--", label="Estimated trajectory")
    ax1.plot(0, 0, "k^", markersize=10, label="RSU")
    ax1.set_xlabel("X-axis (m)")
    ax1.set_ylabel("Y-axis (m)")
    ax1.set_title("V2I Trajectory: True vs. Estimated")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(f"{save_prefix}_trajectory.png", dpi=150)

    fig2, (ax2, ax3) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax2.plot(np.sort(log["theta_err_deg"]),
              np.linspace(0, 1, len(log["theta_err_deg"])))
    ax2.set_xlabel("Angle Estimation Error (deg)")
    ax2.set_ylabel("CDF")
    ax2.set_title("Angle Estimation Error CDF")
    ax2.grid(True, alpha=0.3)

    ax3.plot(np.sort(log["d_err_m"]),
              np.linspace(0, 1, len(log["d_err_m"])))
    ax3.set_xlabel("Distance Estimation Error (m)")
    ax3.set_ylabel("CDF")
    ax3.set_title("Distance Estimation Error CDF")
    ax3.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(f"{save_prefix}_error_cdf.png", dpi=150)

    fig3, ax4 = plt.subplots(figsize=(7, 4.5))
    ax4.plot(log["epoch"], log["rate_bps_hz"])
    ax4.plot(log["epoch"], log["rate_bps_hz_esprit"], '--', label="ESPRIT", color="red")
    ax4.set_xlabel("No. of Transmission Blocks")
    ax4.set_ylabel("Achievable Rate (bps/Hz)")
    ax4.set_title("Achievable Rate Along Trajectory")
    ax4.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(f"{save_prefix}_rate.png", dpi=150)

    fig4, ax5 = plt.subplots(figsize=(7, 4.5))
    ax5.plot(log["epoch"], np.degrees(phi_true[log["epoch"]]), label="True AoA")
    ax5.plot(log["epoch"], log["phi_hat_music_deg"], label="MUSIC AoA Estimate", linestyle='--', color = "orange")
    ax5.plot(log["epoch"], log["phi_hat_esprit_deg"], label="ESPRIT AoA Estimate", linestyle='--', color = "red")
    ax5.set_xlabel("No. of Transmission Blocks")
    ax5.set_ylabel("AoA (degrees)")
    ax5.set_title("AoA Estimation Along Trajectory")
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    fig4.tight_layout()
    fig4.savefig(f"{save_prefix}_aoa_estimation.png", dpi=150)

    fig5, ax6 = plt.subplots(figsize = (11, 4.5))
    ax6.plot(np.sort(log["phi_error_esprit_deg"]),
              np.linspace(0, 1, len(log["phi_error_esprit_deg"])), label="ESPRIT AoA Error CDF", color = "red")
    ax6.plot(np.sort(log["phi_error_music_deg"]),
              np.linspace(0, 1, len(log["phi_error_music_deg"])), label="MUSIC AoA Error CDF", color = "orange")
    ax6.set_xlabel("Angle Estimation Error (deg)")
    ax6.set_ylabel("CDF")
    ax6.set_title("Angle Estimation Error CDF")
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    fig5.tight_layout()
    fig5.savefig(f"{save_prefix}_aoa_error_cdf.png", dpi=150)
                 
    plt.close("all")    
    return [f"{save_prefix}_trajectory.png",
            f"{save_prefix}_error_cdf.png",
            f"{save_prefix}_rate.png",
            f"{save_prefix}_aoa_estimation.png",
            f"{save_prefix}_aoa_error_cdf.png"]

if __name__ == "__main__":
    SNR_sweep = False  # Set to True to run SNR sweep, False for single SNR simulation
    if SNR_sweep:
        snr_values = np.arange(0, 50, 5)  # SNR values from 0 dB to 45 dB in steps of 5 dB
        RMSE_values_music = []
        RMSE_values_esprit = []
        for snr_db in snr_values:
            print(f"\nRunning simulation for SNR = {snr_db} dB")
            cfg = SystemConfig(Nt=64, Nr=64, Nv=8, snr_db=snr_db)
            results = run_simulation(cfg, n_points=1350, seed=1)
            log = results["log"]
            print(f"Mean angle error: {log['theta_err_deg'].mean():.4f} deg")
            print(f"Mean distance error: {log['d_err_m'].mean():.4f} m")
            print(f"Mean achievable rate (MUSIC): {log['rate_bps_hz'].mean():.4f} bps/Hz")
            print(f"Mean achievable rate (ESPRIT): {log['rate_bps_hz_esprit'].mean():.4f} bps/Hz")
            print(f"Mean Phi estimation error (MUSIC): {log['phi_error_music_deg'].mean():.4f} deg")
            print(f"Mean Phi estimation error (ESPRIT): {log['phi_error_esprit_deg'].mean():.4f} deg")
            print(f"Fix acceptance rate: {log['accepted'].mean() * 100:.1f}%")
            RMSE_values_music.append((np.abs(log['phi_error_music_deg'])).mean())
            RMSE_values_esprit.append((np.abs(log['phi_error_esprit_deg'])).mean())
        fig1, ax1 = plt.subplots(figsize=(6, 5))
        ax1.plot(snr_values, RMSE_values_music, label="MUSIC")
        ax1.plot(snr_values, RMSE_values_esprit, label="ESPRIT")
        ax1.set_xlabel("SNR (dB)")
        ax1.set_ylabel("Mean Angle Estimation Error (deg)")
        ax1.set_title("Mean Angle Estimation Error vs. SNR")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        fig1.tight_layout()
        fig1.savefig("snr_sweep_aoa_RMSE.png", dpi=150)
        print("Saved plot: snr_sweep_aoa_RMSE.png")
    else:
        cfg = SystemConfig(Nt=64, Nr=64, Nv=8, snr_db=30)
        results = run_simulation(cfg, n_points=1350, seed=1)  
        files = plot_results(results)
        log = results["log"]
        print(f"Mean angle error: {log['theta_err_deg'].mean():.4f} deg")
        print(f"Mean distance error: {log['d_err_m'].mean():.4f} m")
        print(f"Mean achievable rate (MUSIC): {log['rate_bps_hz'].mean():.4f} bps/Hz")
        print(f"Mean achievable rate (ESPRIT): {log['rate_bps_hz_esprit'].mean():.4f} bps/Hz")
        print(f"Mean Phi estimation error (MUSIC): {log['phi_error_music_deg'].mean():.4f} deg")
        print(f"Mean Phi estimation error (ESPRIT): {log['phi_error_esprit_deg'].mean():.4f} deg")
        print(f"Fix acceptance rate: {log['accepted'].mean() * 100:.1f}%")
        print("Saved plots:", files)

        print(f"Time taken for MUSIC AoA estimation: {log['time_music']*1000:.6f} ms")
        print(f"Time taken for ESPRIT AoA estimation: {log['time_esprit']*1000:.6f} ms")
