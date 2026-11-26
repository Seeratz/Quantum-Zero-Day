"""
Phase 3: TVD attack detector for 4-qubit Grover.

Run from the project folder:   python scripts/phase3_detection.py

How shots are simulated: for every circuit (clean or attacked) we compute its exact noisy
output distribution once (Aer density-matrix + readout error), then draw shots from it with
NumPy. This is statistically identical to Aer shot sampling, and is checked against a real
Aer run at the start.

Outputs (results/phase3/):
  calibration.csv             threshold + held-out false-positive rate per shot budget
  tvd_histograms.png          what 'normal' and 'attacked' TVD scores look like
  detection.csv               detection rate (95% CI) for every attack, angle, shot budget
  detectability_map.png       detection rate: attack type x angle, one panel per shot budget
  detection_curves.png        detection rate vs angle with confidence bands
  damage_vs_detection.png     how much an attack hurts vs how often it is caught
  noise_shift.csv / .png      calibrate at one noise level, test at another
"""
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from attacks.fastsim import AXES, FastAttackEvaluator
from attacks.insertion import gate_list, insert_attacks
from detection.exact import noisy_distribution, scaled_noise
from detection.tvd import TVDDetector, rate, sample_batches, tvd
from grover.circuits import (build_grover, compile_circuit, optimal_iterations,
                             sample_counts)
from grover.noise import build_noise_model

t0 = time.time()
cfg = json.load(open("configs/base.json"))
P3 = cfg["phase3"]
N, SEED, TCFG, NCFG = cfg["n_qubits"], cfg["seed"], cfg["transpile"], cfg["noise"]
W = cfg["test_marked_state"]
w_idx = int(W, 2)
OUT = "results/phase3"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED + 3)
SHOTS_LIST = P3["shot_budgets"]
COLORS = {SHOTS_LIST[0]: "#DD8452", SHOTS_LIST[-1]: "#4C72B0"}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


compiled = compile_circuit(build_grover(N, W, optimal_iterations(N)), TCFG)
ev = FastAttackEvaluator(gate_list(compiled), N, W)
cands = ev.candidates()
clean = noisy_distribution(compiled, NCFG)
print(f"Phase 3 | w={W} | clean noisy P(w) = {clean[w_idx]:.4f}")

# ------------------------------------------------------------------ 0. validate fast shot sampling
VAL = P3["validation_shots"]
aer = sample_counts(compiled, VAL, SEED, build_noise_model(NCFG))
emp = np.zeros(2 ** N)
for k, v in aer.items():
    emp[int(k, 2)] = v / VAL
d = float(tvd(emp, clean))
assert d < 0.01, f"exact distribution disagrees with Aer shots (TVD={d:.4f})"
print(f"[ok] exact noisy distribution matches {VAL} real Aer shots (TVD = {d:.4f})")

# ------------------------------------------------------------------ 1. calibrate + held-out false positives
dets, calib_rows = {}, []
for S in SHOTS_LIST:
    det = TVDDetector(P3["target_fpr"]).calibrate(sample_batches(rng, clean, S, P3["calib_batches"]))
    fpr, lo, hi, k, n = rate(det.flags(sample_batches(rng, clean, S, P3["test_batches"])))
    dets[S] = det
    calib_rows.append({"shots": S, "threshold_tvd": round(det.threshold, 5),
                       "calib_batches": P3["calib_batches"], "test_batches": n,
                       "heldout_fpr": round(fpr, 4), "fpr_ci_low": round(lo, 4),
                       "fpr_ci_high": round(hi, 4)})
    print(f"[ok] {S:5d} shots: threshold TVD = {det.threshold:.4f}, "
          f"held-out false alarms = {fpr:.3f} [{lo:.3f}, {hi:.3f}]")
write_csv(f"{OUT}/calibration.csv", calib_rows)

# ------------------------------------------------------------------ 2. attacks to test
# best location for each axis at each angle (strongest attack of that kind),
# plus a fixed set of random locations (typical blind attack)
random_set = [cands[i] for i in rng.choice(len(cands), P3["random_locations"], replace=False)]
attack_types = [f"best_{a}" for a in AXES] + ["random"]
dist_cache = {}


def attacked_dist(p, q, a, th):
    key = (p, q, a, round(th, 9))
    if key not in dist_cache:
        circ = insert_attacks(compiled, [{"pos": p, "qubit": q, "axis": a, "theta": th}])
        dist_cache[key] = noisy_distribution(circ, NCFG)
    return dist_cache[key]


det_rows = []
for th in P3["theta_grid"]:
    red = ev.reductions(cands, th)
    for at in attack_types:
        if at == "random":
            locs = random_set
            M = P3["batches_per_random_location"]
        else:
            axis = at.split("_")[1]
            idx = [i for i, c in enumerate(cands) if c[2] == axis]
            locs = [cands[idx[int(np.argmax(red[idx]))]]]
            M = P3["attack_batches"]
        dists = [attacked_dist(p, q, a, s * th) for p, q, a, s in locs]
        drop_noisy = float(np.mean([clean[w_idx] - dd[w_idx] for dd in dists]))
        drop_ideal = float(np.mean([ev.p_clean - ev.success(p, q, a, s * th) for p, q, a, s in locs]))
        exact_tvd = float(np.mean([tvd(dd, clean) for dd in dists]))
        for S in SHOTS_LIST:
            flags = np.concatenate([dets[S].flags(sample_batches(rng, dd, S, M)) for dd in dists])
            r, lo, hi, k, n = rate(flags)
            loc = "" if at == "random" else f"pos{locs[0][0]}-q{locs[0][1]}-{'+' if locs[0][3] > 0 else '-'}"
            det_rows.append({"shots": S, "theta": th, "attack": at, "location": loc,
                             "drop_ideal": round(drop_ideal, 5), "drop_noisy": round(drop_noisy, 5),
                             "exact_tvd_from_clean": round(exact_tvd, 5),
                             "detection_rate": round(r, 4), "ci_low": round(lo, 4),
                             "ci_high": round(hi, 4), "n_batches": n})
write_csv(f"{OUT}/detection.csv", det_rows)
print(f"[ok] detection measured for {len(attack_types)} attack types x "
      f"{len(P3['theta_grid'])} angles x {len(SHOTS_LIST)} shot budgets")


def get(S, at, key):
    return [r[key] for r in det_rows if r["shots"] == S and r["attack"] == at]


ths = P3["theta_grid"]
labels = {"best_rx": "Best Rx", "best_ry": "Best Ry", "best_rz": "Best Rz", "random": "Random location"}

# detectability map
fig, axs = plt.subplots(1, len(SHOTS_LIST), figsize=(6 * len(SHOTS_LIST), 3.6), sharey=True)
for ax, S in zip(np.atleast_1d(axs), SHOTS_LIST):
    M = np.array([get(S, at, "detection_rate") for at in attack_types])
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] < 0.6 else "black")
    ax.set_xticks(range(len(ths)), [f"{t:g}" for t in ths], rotation=45)
    ax.set_yticks(range(len(attack_types)), [labels[a] for a in attack_types])
    ax.set_xlabel("Attack angle |θ| (rad)")
    ax.set_title(f"{S} shots")
fig.colorbar(im, ax=axs, label="Detection rate (at 5% false alarms)")
fig.suptitle(f"Detectability map (w={W})")
fig.savefig(f"{OUT}/detectability_map.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# detection curves with CI
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, at in zip(axs, ["best_ry", "random"]):
    for S in SHOTS_LIST:
        ax.plot(ths, get(S, at, "detection_rate"), "o-", c=COLORS[S], label=f"{S} shots")
        ax.fill_between(ths, get(S, at, "ci_low"), get(S, at, "ci_high"), color=COLORS[S], alpha=0.2)
    ax.axhline(P3["target_fpr"], ls=":", c="grey", label="False-alarm level (5%)")
    ax.set_title(labels[at])
    ax.set_xlabel("Attack angle |θ| (rad)")
    ax.legend(fontsize=8)
axs[0].set_ylabel("Detection rate (95% CI)")
fig.tight_layout()
fig.savefig(f"{OUT}/detection_curves.png", dpi=200)
plt.close(fig)

# damage vs detection
fig, ax = plt.subplots(figsize=(7, 4.5))
markers = {"best_rx": "^", "best_ry": "s", "best_rz": "D", "random": "o"}
for S in SHOTS_LIST:
    for at in attack_types:
        ax.scatter(get(S, at, "drop_noisy"), get(S, at, "detection_rate"), c=COLORS[S],
                   marker=markers[at], s=25, alpha=0.8)
for S in SHOTS_LIST:
    ax.scatter([], [], c=COLORS[S], label=f"{S} shots")
for at in attack_types:
    ax.scatter([], [], c="grey", marker=markers[at], label=labels[at])
ax.set_xlabel("Drop in noisy success P(w) caused by the attack")
ax.set_ylabel("Detection rate")
ax.set_title("Damage vs detectability")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/damage_vs_detection.png", dpi=200)
plt.close(fig)

# TVD histograms (largest shot budget)
S = SHOTS_LIST[-1]
det = dets[S]
red_h = {th: ev.reductions(cands, th) for th in P3["histogram_thetas"]}
fig, ax = plt.subplots(figsize=(7, 4.5))
bins = np.linspace(0, max(0.1, det.threshold * 3), 80)
ax.hist(det.scores(sample_batches(rng, clean, S, 3000)), bins, alpha=0.6, density=True,
        label="No attack (noise only)", color="grey")
for th in P3["histogram_thetas"]:
    idx = [i for i, c in enumerate(cands) if c[2] == "ry"]
    p, q, a, s = cands[idx[int(np.argmax(red_h[th][idx]))]]
    ax.hist(det.scores(sample_batches(rng, attacked_dist(p, q, a, s * th), S, 3000)), bins,
            alpha=0.5, density=True, label=f"Best Ry attack, θ={th}")
ax.axvline(det.threshold, c="r", ls="--", label=f"Threshold {det.threshold:.4f}")
ax.set_xlabel("TVD from reference distribution")
ax.set_ylabel("Density")
ax.set_title(f"What the detector sees ({S} shots per run)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/tvd_histograms.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 3. noise shift after calibration
th = P3["shift_attack_theta"]
red = ev.reductions(cands, th)
idx = [i for i, c in enumerate(cands) if c[2] == "ry"]
p0, q0, a0, s0 = cands[idx[int(np.argmax(red[idx]))]]
attack_circ = insert_attacks(compiled, [{"pos": p0, "qubit": q0, "axis": a0, "theta": s0 * th}])
shift_rows = []
for f in P3["noise_shift_factors"]:
    ncfg = scaled_noise(NCFG, f)
    clean_f = noisy_distribution(compiled, ncfg)
    att_f = noisy_distribution(attack_circ, ncfg)
    for S in SHOTS_LIST:
        fpr, flo, fhi, _, _ = rate(dets[S].flags(sample_batches(rng, clean_f, S, P3["test_batches"])))
        dr, dlo, dhi, _, _ = rate(dets[S].flags(sample_batches(rng, att_f, S, P3["attack_batches"])))
        shift_rows.append({"noise_factor": f, "shots": S, "clean_P_w": round(clean_f[w_idx], 4),
                           "tvd_shift_from_calibration": round(float(tvd(clean_f, clean)), 5),
                           "false_alarm_rate": round(fpr, 4), "fa_ci_low": round(flo, 4),
                           "fa_ci_high": round(fhi, 4),
                           f"detection_best_ry_theta_{th}": round(dr, 4),
                           "det_ci_low": round(dlo, 4), "det_ci_high": round(dhi, 4)})
write_csv(f"{OUT}/noise_shift.csv", shift_rows)
fs = P3["noise_shift_factors"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for S in SHOTS_LIST:
    rows = [r for r in shift_rows if r["shots"] == S]
    axs[0].plot(fs, [r["false_alarm_rate"] for r in rows], "o-", c=COLORS[S], label=f"{S} shots")
    axs[0].fill_between(fs, [r["fa_ci_low"] for r in rows], [r["fa_ci_high"] for r in rows],
                        color=COLORS[S], alpha=0.2)
    axs[1].plot(fs, [r[f"detection_best_ry_theta_{th}"] for r in rows], "s-", c=COLORS[S],
                label=f"{S} shots")
for ax in axs:
    ax.axvline(1.0, c="k", ls="--", lw=1)
    ax.set_xlabel("Test noise ÷ calibration noise")
    ax.legend(fontsize=8)
axs[0].axhline(P3["target_fpr"], ls=":", c="grey")
axs[0].set_ylabel("False-alarm rate on attack-free runs")
axs[0].set_title("Noise changes after calibration")
axs[1].set_ylabel("Detection rate")
axs[1].set_title(f"Same, for best Ry attack (θ={th})")
fig.tight_layout()
fig.savefig(f"{OUT}/noise_shift.png", dpi=200)
plt.close(fig)
base = [r for r in shift_rows if r["noise_factor"] == max(fs) and r["shots"] == SHOTS_LIST[-1]][0]
print(f"[ok] noise shift: at {max(fs)}x noise, {SHOTS_LIST[-1]}-shot false alarms = "
      f"{base['false_alarm_rate']:.2f}")

print(f"\nSaved everything to {OUT}/  ({time.time() - t0:.0f}s)")
