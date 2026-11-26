"""
Phase 1: build, validate and baseline 4-qubit Grover search.

Run from the project folder:   python scripts/phase1_baselines.py

Outputs (in results/phase1/):
  baselines.csv            ideal + noisy success for all 16 marked states
  iteration_sweep.csv      success vs number of Grover rounds (k = 0..max)
  compile_info.json        frozen compile settings, versions, gate counts
  gate_table_<w>.csv       every compiled gate + its block (attack positions for Phase 2)
  success_by_state.png     ideal vs noisy success, all marked states
  iteration_sweep.png      why 3 rounds is the right choice
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qiskit
import qiskit_aer

from grover.circuits import (build_grover, compile_circuit, gate_table, ideal_probabilities,
                             optimal_iterations, sample_counts, success_from_counts,
                             theoretical_success)
from grover.noise import build_noise_model

cfg = json.load(open("configs/base.json"))
N, SEED, SHOTS, TCFG = cfg["n_qubits"], cfg["seed"], cfg["shots"], cfg["transpile"]
K_MAX = cfg.get("phase1", {}).get("iteration_sweep_max", 6)
OUT = "results/phase1"
os.makedirs(OUT, exist_ok=True)

noise_model = build_noise_model(cfg["noise"])
k_opt = optimal_iterations(N)
p_theory = theoretical_success(N, k_opt)
states = [format(i, f"0{N}b") for i in range(2 ** N)]

# ------------------------------------------------------------------ 1. all marked states
print(f"Phase 1: {N} qubits, {k_opt} iterations, theory P(w) = {p_theory:.4f}\n")
print(f"{'w':>6} {'ideal':>7} {'ideal-shots':>12} {'noisy':>14} {'cx':>4} {'depth':>6}")
rows, compile_stats = [], {}
for i, w in enumerate(states):
    compiled = compile_circuit(build_grover(N, w, k_opt), TCFG)

    p_ideal = ideal_probabilities(compiled).get(w, 0.0)
    assert abs(p_ideal - p_theory) < 1e-6, f"circuit wrong for {w}: {p_ideal}"

    s = SEED + i  # a different but fixed seed for every marked state
    p_shot, se_shot = success_from_counts(sample_counts(compiled, SHOTS, s), w)
    noisy_counts = sample_counts(compiled, SHOTS, s, noise_model)
    p_noisy, se_noisy = success_from_counts(noisy_counts, w)
    top = max(noisy_counts, key=noisy_counts.get)

    ops = dict(compiled.count_ops())
    ops.pop("barrier", None)
    compile_stats[w] = {"depth": compiled.depth(), "ops": ops}
    rows.append({"marked": w, "seed": s, "p_theory": round(p_theory, 6),
                 "p_ideal_exact": round(p_ideal, 6),
                 "p_ideal_shots": round(p_shot, 4), "se_ideal_shots": round(se_shot, 4),
                 "p_noisy_shots": round(p_noisy, 4), "se_noisy_shots": round(se_noisy, 4),
                 "noisy_top_answer": top, "noisy_top_is_marked": top == w,
                 "cx_count": ops.get("cx", 0), "depth": compiled.depth()})
    print(f"{w:>6} {p_ideal:7.4f} {p_shot:12.4f} {p_noisy:8.4f}±{se_noisy:.4f} "
          f"{ops.get('cx', 0):4d} {compiled.depth():6d}")

    if w == cfg["test_marked_state"]:
        with open(f"{OUT}/gate_table_{w}.csv", "w", newline="") as f:
            gt = gate_table(compiled)
            wr = csv.DictWriter(f, fieldnames=["index", "gate", "qubits", "region"])
            wr.writeheader()
            for g in gt:
                wr.writerow({**g, "qubits": " ".join(map(str, g["qubits"]))})

with open(f"{OUT}/baselines.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)

noisy = np.array([r["p_noisy_shots"] for r in rows])
print(f"\nNoisy success: mean {noisy.mean():.3f}, min {noisy.min():.3f}, max {noisy.max():.3f}")
print(f"Marked state is still the top noisy answer for "
      f"{sum(r['noisy_top_is_marked'] for r in rows)}/{len(rows)} states")

# ------------------------------------------------------------------ 2. iteration sweep
w = cfg["test_marked_state"]
sweep = []
for k in range(K_MAX + 1):
    compiled = compile_circuit(build_grover(N, w, k), TCFG)
    p_ideal = ideal_probabilities(compiled).get(w, 0.0)
    p_noisy, se = success_from_counts(sample_counts(compiled, SHOTS, SEED + 100 + k, noise_model), w)
    sweep.append({"k": k, "p_theory": round(theoretical_success(N, k), 6),
                  "p_ideal_exact": round(p_ideal, 6),
                  "p_noisy_shots": round(p_noisy, 4), "se_noisy": round(se, 4),
                  "cx_count": compiled.count_ops().get("cx", 0)})
with open(f"{OUT}/iteration_sweep.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(sweep[0]))
    wr.writeheader()
    wr.writerows(sweep)
best_noisy = max(sweep, key=lambda r: r["p_noisy_shots"])["k"]
print(f"\nIteration sweep for w={w}: ideal best k={k_opt}, noisy best k={best_noisy}")

# ------------------------------------------------------------------ 3. compile documentation
info = {
    "versions": {"python": sys.version.split()[0], "qiskit": qiskit.__version__,
                 "qiskit_aer": qiskit_aer.__version__},
    "n_qubits": N, "iterations": k_opt, "transpile": TCFG, "barriers": True,
    "noise": cfg["noise"], "shots": SHOTS, "base_seed": SEED,
    "per_marked_state": compile_stats,
}
json.dump(info, open(f"{OUT}/compile_info.json", "w"), indent=2)

# ------------------------------------------------------------------ 4. plots
x = np.arange(len(states))
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.bar(x - 0.2, [r["p_ideal_shots"] for r in rows], 0.4, label="Ideal (4096 shots)", color="#4C72B0")
ax.bar(x + 0.2, noisy, 0.4, yerr=[r["se_noisy_shots"] for r in rows],
       label="Noisy (4096 shots)", color="#DD8452", capsize=2)
ax.axhline(p_theory, ls="--", c="k", lw=1, label=f"Theory {p_theory:.3f}")
ax.axhline(1 / 2 ** N, ls=":", c="grey", lw=1, label=f"Random guess {1 / 2 ** N:.3f}")
ax.set_xticks(x, states, rotation=60)
ax.set_xlabel("Marked state w")
ax.set_ylabel("Success probability P(w)")
ax.set_ylim(0, 1.05)
ax.set_title(f"{N}-qubit Grover, {k_opt} iterations: ideal vs noisy")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/success_by_state.png", dpi=200)

ks = [r["k"] for r in sweep]
kk = np.linspace(0, K_MAX, 200)
theta = np.arcsin(1 / np.sqrt(2 ** N))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(kk, np.sin((2 * kk + 1) * theta) ** 2, c="grey", lw=1, label="Theory sin²((2k+1)θ)")
ax.plot(ks, [r["p_ideal_exact"] for r in sweep], "o", c="#4C72B0", label="Ideal (exact)")
ax.errorbar(ks, [r["p_noisy_shots"] for r in sweep], yerr=[r["se_noisy"] for r in sweep],
            fmt="s-", c="#DD8452", capsize=3, label="Noisy (4096 shots)")
ax.axvline(k_opt, ls="--", c="k", lw=1)
ax.set_xlabel("Number of Grover iterations k")
ax.set_ylabel(f"P(w = {w})")
ax.set_title("Success vs iterations")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/iteration_sweep.png", dpi=200)

print(f"\nSaved everything to {OUT}/")
