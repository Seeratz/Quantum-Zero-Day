"""
Phase 2: attack study on 4-qubit Grover.

Run from the project folder:   python scripts/phase2_attacks.py

Outputs (results/phase2/):
  sensitivity_<w>.csv / heatmap_<w>.png    damage at every (position, qubit, axis)
  region_summary.csv / region_summary.png  which Grover block is most sensitive (all 16 states)
  budget_comparison.csv / .png             random vs guided, same angle + same number of tries
  strength.csv / strength.png              attack angle vs drop in success (ideal + noisy)
  bound_check.csv / bound_check.png        check of |dP(w)| <= min(1, B/2) (ideal)
"""
import csv
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from attacks.fastsim import AXES, FastAttackEvaluator
from attacks.insertion import gate_list, insert_attacks, position_regions, total_angle
from grover.circuits import (build_grover, compile_circuit, ideal_probabilities,
                             optimal_iterations, sample_counts, success_from_counts)
from grover.noise import build_noise_model

t0 = time.time()
cfg = json.load(open("configs/base.json"))
P2 = cfg["phase2"]
N, SEED, SHOTS, TCFG = cfg["n_qubits"], cfg["seed"], cfg["shots"], cfg["transpile"]
W = cfg["test_marked_state"]
K = optimal_iterations(N)
OUT = "results/phase2"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
noise_model = build_noise_model(cfg["noise"])


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def setup(marked):
    compiled = compile_circuit(build_grover(N, marked, K), TCFG)
    ev = FastAttackEvaluator(gate_list(compiled), N, marked)
    return compiled, ev, position_regions(compiled)


compiled, ev, regions = setup(W)
cands = ev.candidates()
print(f"Phase 2 | marked w={W} | {ev.G} gates -> {ev.G + 1} positions x {N} qubits x "
      f"3 axes x 2 signs = {len(cands)} candidate attacks")

# ------------------------------------------------------------------ 0. self-checks
p_exact = ideal_probabilities(compiled)[W]
assert abs(ev.p_clean - p_exact) < 1e-9, "fast simulator disagrees with Qiskit (clean)"
for _ in range(30):  # fast path must match a real Qiskit simulation of the attacked circuit
    p, q, a, s = cands[rng.integers(len(cands))]
    th = float(rng.uniform(0.05, math.pi))
    att = insert_attacks(compiled, [{"pos": p, "qubit": q, "axis": a, "theta": s * th}])
    assert abs(ideal_probabilities(att).get(W, 0) - ev.success(p, q, a, s * th)) < 1e-9, \
        "fast simulator disagrees with Qiskit (attacked)"
print("[ok] fast simulator matches Qiskit exactly")

# ------------------------------------------------------------------ 1. sensitivity scan (= guided ranking)
PROBE = P2["probe_theta"]
probe_red = ev.reductions(cands, PROBE)
ranking = np.argsort(-probe_red)            # guided attacker: most damaging first
write_csv(f"{OUT}/sensitivity_{W}.csv",
          [{"pos": p, "qubit": q, "axis": a, "sign": s, "region": regions[p],
            "reduction": round(float(r), 6)} for (p, q, a, s), r in zip(cands, probe_red)])
top = [cands[i] for i in ranking[:5]]
print(f"\nTop 5 locations at probe angle {PROBE} rad:")
for i in ranking[:5]:
    p, q, a, s = cands[i]
    print(f"  pos {p:3d} ({regions[p]:>11}) qubit {q} {a}({'+' if s > 0 else '-'}{PROBE})"
          f"  -> P(w) drops by {probe_red[i]:.4f}")

# heatmap: one panel per axis, value = worst sign
grid = np.full((3, N, ev.G + 1), np.nan)
for (p, q, a, s), r in zip(cands, probe_red):
    k = AXES.index(a)
    grid[k, q, p] = r if np.isnan(grid[k, q, p]) else max(grid[k, q, p], r)
vmax = np.nanmax(np.abs(grid))
starts = [p for p in range(1, ev.G + 1) if regions[p] != regions[p - 1]]
fig, axs = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
for k, ax in enumerate(axs):
    im = ax.imshow(grid[k], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    ax.set_yticks(range(N), [f"q{q}" for q in range(N)])
    ax.set_ylabel(AXES[k].upper())
    for p in starts:
        ax.axvline(p - 0.5, c="k", lw=0.6)
for p, nxt in zip([0] + starts, starts + [ev.G + 1]):
    axs[0].text((p + nxt) / 2, -0.8, regions[p], ha="center", fontsize=7)
axs[-1].set_xlabel("Position in compiled circuit (after gate #)")
fig.colorbar(im, ax=axs, label=f"Drop in P(w) at |θ|={PROBE}")
fig.suptitle(f"Sensitivity heatmap, w={W} (red = attack hurts, blue = attack helps)", y=0.99)
fig.savefig(f"{OUT}/heatmap_{W}.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ 2. region summary over all marked states
region_rows = []
states = [format(i, f"0{N}b") for i in range(2 ** N)] if P2["all_states_summary"] else [W]
for w in states:
    _, ev_w, reg_w = (compiled, ev, regions) if w == W else setup(w)
    red = ev_w.reductions(ev_w.candidates(), PROBE)
    per = {}
    for (p, q, a, s), r in zip(ev_w.candidates(), red):
        per.setdefault((reg_w[p], a), []).append(r)
    for (rg, a), vals in per.items():
        region_rows.append({"marked": w, "region": rg, "axis": a,
                            "max_reduction": round(float(np.max(vals)), 6),
                            "mean_reduction": round(float(np.mean(vals)), 6)})
write_csv(f"{OUT}/region_summary.csv", region_rows)
order = list(dict.fromkeys(regions))
fig, ax = plt.subplots(figsize=(10, 4))
for k, a in enumerate(AXES):
    m = [np.mean([r["max_reduction"] for r in region_rows if r["region"] == rg and r["axis"] == a])
         for rg in order]
    ax.bar(np.arange(len(order)) + (k - 1) * 0.27, m, 0.27, label=a.upper())
ax.set_xticks(range(len(order)), order, rotation=30)
ax.set_ylabel(f"Worst drop in P(w) at |θ|={PROBE}\n(mean over {len(states)} marked states)")
ax.set_title("Which part of Grover is most sensitive?")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/region_summary.png", dpi=200)
plt.close(fig)
print(f"\n[ok] region summary over {len(states)} marked state(s)")

# ------------------------------------------------------------------ 3. random vs guided, matched budgets
# Attack budget: same |θ|. Evaluation budget: same number E of attack simulations at that θ.
#   random  : try E random candidates, keep the most damaging
#   guided  : try the top-E candidates from the sensitivity ranking, keep the most damaging
TH, R = P2["budget_theta"], P2["random_trials"]
red_th = ev.reductions(cands, TH)
budget_rows = []
for E in P2["eval_budgets"]:
    guided = float(red_th[ranking[:E]].max())
    rand = np.array([red_th[rng.choice(len(cands), E, replace=False)].max() for _ in range(R)])
    budget_rows.append({"E": E, "guided": round(guided, 6), "random_mean": round(rand.mean(), 6),
                        "random_p5": round(np.percentile(rand, 5), 6),
                        "random_p95": round(np.percentile(rand, 95), 6),
                        "exhaustive_best": round(float(red_th.max()), 6)})
write_csv(f"{OUT}/budget_comparison.csv", budget_rows)
Es = [r["E"] for r in budget_rows]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.fill_between(Es, [r["random_p5"] for r in budget_rows], [r["random_p95"] for r in budget_rows],
                alpha=0.25, color="#DD8452", label="Random (5–95% range)")
ax.plot(Es, [r["random_mean"] for r in budget_rows], "o-", c="#DD8452", label="Random (average)")
ax.plot(Es, [r["guided"] for r in budget_rows], "s-", c="#4C72B0", label="Sensitivity-guided")
ax.axhline(red_th.max(), ls="--", c="k", lw=1, label="Best possible (check everything)")
ax.set_xscale("log")
ax.set_xlabel("Evaluation budget E (number of attacks the attacker may try)")
ax.set_ylabel(f"Drop in P(w), |θ| = {TH} rad")
ax.set_title("Random vs guided attack, matched budgets (ideal)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/budget_comparison.png", dpi=200)
plt.close(fig)
print(f"[ok] budget comparison at θ={TH}: guided E=1 -> {budget_rows[0]['guided']:.4f}, "
      f"random E=1 avg -> {budget_rows[0]['random_mean']:.4f}")

# ------------------------------------------------------------------ 4. attack strength vs damage
clean_noisy, _ = success_from_counts(sample_counts(compiled, SHOTS, SEED, noise_model), W)
NR = P2["noisy_random_trials"]
strength_rows = []
for i, th in enumerate(P2["theta_grid"]):
    red = ev.reductions(cands, th)
    best_guided = cands[ranking[0]]
    row = {"theta": th, "bound_B_over_2": round(min(1, th / 2), 6),
           "exhaustive_best": round(float(red.max()), 6),
           "guided_top1": round(float(red[ranking[0]]), 6),
           "random_mean": round(float(red.mean()), 6),
           "random_best_of_10": round(float(np.mean(
               [red[rng.choice(len(cands), 10, replace=False)].max() for _ in range(R)])), 6)}
    # noisy + 4096 shots: guided top-1 and the average of NR random single attacks
    p, q, a, s = best_guided
    att = insert_attacks(compiled, [{"pos": p, "qubit": q, "axis": a, "theta": s * th}])
    pn, _ = success_from_counts(sample_counts(att, SHOTS, SEED + 1000 + i, noise_model), W)
    row["noisy_guided_top1"] = round(clean_noisy - pn, 4)
    rr = []
    for j in range(NR):
        p, q, a, s = cands[rng.integers(len(cands))]
        att = insert_attacks(compiled, [{"pos": p, "qubit": q, "axis": a, "theta": s * th}])
        pn, _ = success_from_counts(sample_counts(att, SHOTS, SEED + 2000 + 100 * i + j,
                                                  noise_model), W)
        rr.append(clean_noisy - pn)
    row["noisy_random_mean"] = round(float(np.mean(rr)), 4)
    strength_rows.append(row)
write_csv(f"{OUT}/strength.csv", strength_rows)
ths = [r["theta"] for r in strength_rows]
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ths, [r["bound_B_over_2"] for r in strength_rows], "k:", label="Bound min(1, θ/2)")
ax.plot(ths, [r["exhaustive_best"] for r in strength_rows], "k-", lw=1, label="Best possible (ideal)")
ax.plot(ths, [r["guided_top1"] for r in strength_rows], "s-", c="#4C72B0", label="Guided top-1 (ideal)")
ax.plot(ths, [r["random_best_of_10"] for r in strength_rows], "^-", c="#55A868",
        label="Random best-of-10 (ideal)")
ax.plot(ths, [r["random_mean"] for r in strength_rows], "o-", c="#DD8452", label="Random single (ideal)")
ax.plot(ths, [r["noisy_guided_top1"] for r in strength_rows], "s--", c="#4C72B0", alpha=0.6,
        label="Guided top-1 (noisy, shots)")
ax.plot(ths, [r["noisy_random_mean"] for r in strength_rows], "o--", c="#DD8452", alpha=0.6,
        label="Random single (noisy, shots)")
ax.set_xlabel("Attack angle |θ| (radians)")
ax.set_ylabel("Drop in success probability P(w)")
ax.set_title(f"Attack strength vs damage (w={W}, single insertion)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/strength.png", dpi=200)
plt.close(fig)
print(f"[ok] strength sweep over {len(ths)} angles (noisy clean baseline P(w)={clean_noisy:.3f})")

# ------------------------------------------------------------------ 5. bound check (ideal, real Qiskit sims)
bound_rows, violations = [], 0
for i in range(P2["bound_samples"]):
    k = int(rng.integers(1, 5))  # 1-4 insertions
    attacks = []
    for _ in range(k):
        p, q, a, s = cands[rng.integers(len(cands))]
        mag = float(np.exp(rng.uniform(np.log(1e-3), np.log(math.pi))))  # spread small..large
        attacks.append({"pos": p, "qubit": q, "axis": a, "theta": s * mag})
    B = total_angle(attacks)
    dP = abs(ideal_probabilities(insert_attacks(compiled, attacks)).get(W, 0) - ev.p_clean)
    ok = dP <= min(1, B / 2) + 1e-9
    violations += not ok
    bound_rows.append({"n_insertions": k, "B": round(B, 6), "abs_dP": round(dP, 8),
                       "bound": round(min(1, B / 2), 6), "ok": ok})
write_csv(f"{OUT}/bound_check.csv", bound_rows)
Bs = np.array([r["B"] for r in bound_rows])
fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(Bs, [r["abs_dP"] for r in bound_rows], c=[r["n_insertions"] for r in bound_rows],
                cmap="viridis", s=12)
bb = np.logspace(-3, math.log10(Bs.max()), 200)
ax.plot(bb, np.minimum(1, bb / 2), "r-", label="min(1, B/2)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim(1e-9, 1.5)
ax.set_xlabel("Total attack angle B = Σ|θᵢ|")
ax.set_ylabel("|ΔP(w)|")
ax.set_title(f"Bound check: {len(bound_rows) - violations}/{len(bound_rows)} attacks under the line")
fig.colorbar(sc, label="number of insertions")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/bound_check.png", dpi=200)
plt.close(fig)
print(f"[ok] bound check: {violations} violations out of {len(bound_rows)}")

print(f"\nSaved everything to {OUT}/  ({time.time() - t0:.0f}s)")
