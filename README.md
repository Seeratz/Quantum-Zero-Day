# Quantum Zero-Day
**Budgeted attacks on Grover search and noise-aware detection**
Amn Naqvi · Seerat Zahra · Faraz Hussain, Habib University

Everything runs in a simulator (Qiskit Aer) on our own circuits. No real quantum hardware is needed.

---

## 1. The project in plain words

- **Grover's search** finds one hidden answer among many. With **4 qubits** there are 16 possible answers. Guessing gets the right one 6% of the time; Grover's search gets it about **96%** of the time.
- It works by repeating two steps 3 times:
  - the **oracle** tags the right answer
  - the **diffuser** makes the tagged answer more likely
- **Our question:** if someone secretly adds a tiny extra rotation (a "twist") somewhere in the circuit,
  1. how much does it break the search?
  2. can we tell that sabotage apart from the normal errors (noise) that every quantum computer has?

The work has 4 phases:

| Phase | What it does | Status |
|---|---|---|
| 0 | Set up tools and check they work | ✅ Done |
| 1 | Build Grover's search and measure the "healthy" baseline | ✅ Done |
| 2 | Attack it: insert twists and measure the damage | ✅ Done |
| 3 | Detector: catch attacks from measurement results only | 🟡 Code written, **not run yet** |
| 4 | Final package: report, demo, poster | ⬜ To do |

---

## 2. Setup (first time only)

**You need** Python 3.11–3.13 and Git. Nothing heavy, and no GPU.

```bash
git clone https://github.com/Seeratz/Quantum-Zero-Day.git
cd Quantum-Zero-Day
python -m venv venv
```

**Turn on the virtual environment.** You must do this every time you open a new terminal.

- **Windows (PowerShell):**
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
  venv\Scripts\activate
  ```
- **Mac/Linux:**
  ```bash
  source venv/bin/activate
  ```

You'll see `(venv)` at the start of the line when it's on.

**Install the packages** (exact versions are pinned, so everyone gets the same results):

```bash
pip install -r requirements.txt
```

**Check the setup:**

```bash
python smoke_test.py
```

The last line should say `ALL 7 CHECKS PASSED`.

> **PowerShell tip:** `mkdir a b c` does not work there. Use `mkdir a, b, c`.

---

## 3. How to run everything

Always run from the main project folder, in this order:

```bash
python smoke_test.py                 # Phase 0: setup check (seconds)
python scripts/phase1_baselines.py   # Phase 1: about 30 s
python scripts/phase2_attacks.py     # Phase 2: about 1 min
python scripts/phase3_detection.py   # Phase 3: about 1 min
```

Each script saves its numbers (CSV files) and plots (PNG files) to `results/phaseN/`.

**All settings live in one file: `configs/base.json`.** That includes the number of qubits, shots, noise strength, attack angles and the random **seed**. The seed makes every run give exactly the same numbers. To change an experiment, edit the config, not the code.

---

## 4. Folder map

```
configs/base.json          all settings + random seed
smoke_test.py              Phase 0 setup check
grover/
  circuits.py              builds Grover (oracle + diffuser), compiles it, runs it
  noise.py                 the noise model (gate errors + readout errors)
attacks/
  insertion.py             inserts a twist into the compiled circuit
  fastsim.py               fast exact scoring of thousands of attacks
detection/
  tvd.py                   the detector: calibration, threshold, confidence intervals
  exact.py                 exact noisy output probabilities of a circuit
scripts/                   one script per phase (makes all results + plots)
results/                   outputs (CSV + PNG)
requirements.txt           exact package versions
```

---

## 5. What we found so far

### Phase 1: healthy baseline (`results/phase1/`)
- **Ideal circuit:** success is **96.13% for all 16 answers**, matching the textbook formula exactly. So the circuit is correct.
- **With noise:** success drops to about **45%** (range 44–47%). The cause is that the compiled circuit has **84 two-qubit gates**, which are the most error-prone, and their errors pile up. The right answer is still the most common result in all 16 cases.
- **Number of rounds:** the ideal circuit does best with **3 rounds**, but the noisy one does best with **2**. Each extra round adds more errors than it gains.
- **Compiled circuit:** 252 gates, using `rz`, `sx`, `x` and `cx`. The settings are fixed (see `compile_info.json`), so the circuit is identical every time. `gate_table_1011.csv` lists every gate and which block it belongs to.

### Phase 2: attacks (`results/phase2/`)
An attack means inserting one rotation (Rx, Ry or Rz) by angle θ at one position (0–252) on one qubit. That gives about 6,000 possible single attacks, and all of them were scored.

- **No single weak spot.** Many locations, spread across every block, tie for "most damaging". 4-qubit Grover is fragile almost everywhere.
- **The type of twist matters most:**
  - **Ry** is the most damaging almost everywhere. It stays inside the "real-number plane" Grover uses to steer toward the answer.
  - **Rx** is as strong at its best spots but patchier.
  - **Rz** (phase) does about 1/3 of the damage, and nothing at all right before measurement. That's a good "failed attack" example for the report.
- **Random vs guided, with the same angle and the same number of tries:**
  - The **guided** attacker uses a sensitivity ranking and finds the best attack on its first try (drop of 0.083 at θ = 0.5).
  - The **random** attacker averages 0.046 on one try and needs about 20–50 tries to catch up.
- **Strength:** damage grows with angle. A twist of θ = π destroys the search completely (about 96% drop).
- **Hidden in noise:** in noisy runs, attacks of θ ≤ 0.3 cause drops of about 0.01–0.03. That's the same size as normal shot-to-shot wobble.
- **Bound check:** the proposal's bound |ΔP| ≤ min(1, B/2) held for **600/600** random attacks (1–4 twists each). The bound is safe but loose: at θ = 1 it allows 0.5, and the real worst case is 0.26.

### Phase 3: detector (code ready, `results/phase3/` after running)
How it works:

1. **Calibrate.** Run the clean circuit many times and build a "normal" reference from the results.
2. **Score each new run with TVD**, a distance from 0 (identical to normal) to 1 (completely different).
3. **Set the alarm threshold** so that only 5% of normal runs trigger it.

The script then:
- tests on **fresh** runs: false-alarm rate (should be about 5%) and detection rate, each with 95% confidence intervals
- makes a **detectability map** for attack type × angle × shots (1024 vs 4096)
- runs a **noise-shift test**: what happens when the hardware noise changes after calibration

Shots are drawn from the exact noisy probabilities. This is statistically the same as Aer shots, but much faster, and the script checks it against real Aer shots first.

---

## 6. What's left to do

1. **Run Phase 3** and check that false alarms come out at about 5%, and that angle 0 gives a detection rate of about 5%.
2. **Write the report**, including attacks that *failed* (e.g. Rz before measurement, attacks smaller than the noise).
3. **Live demo:** pick a marked state and an attack, then show the histogram and whether the detector flags it.
4. **Poster.**
5. *If time permits:* two-twist attacks, a "stealth" attack that does damage while staying under the alarm threshold, or a mirror-circuit integrity check.

---

## 7. Working together on GitHub

**Before you start working:**

```bash
git pull
```

**After making changes:**

```bash
git add .
git commit -m "short description of what you did"
git push
```

**Rules:**
- Never commit the `venv/` folder. It's already excluded in `.gitignore`.
- If you add a package, update the pinned list: `pip freeze > requirements.txt`, then commit it.
- If you change a setting in `configs/base.json`, say so in your commit message.

---

## 8. Mini glossary

| Term | Meaning |
|---|---|
| **Qubit** | A quantum bit. Measuring it gives 0 or 1, each with some probability. |
| **Shot** | One run + measurement. We repeat 1024 or 4096 shots and count the answers. |
| **Marked state (w)** | The hidden answer Grover's search looks for (we mostly test `1011`). |
| **P(w)** | Success probability: how often we get the right answer. |
| **Oracle / diffuser** | Grover's two steps: tag the answer, then boost it. |
| **Compile (transpile)** | Rewrite the circuit into the basic gates hardware supports. |
| **Noise** | Random errors: gates misfiring and wrong readouts. |
| **Rx / Ry / Rz (θ)** | Rotating a qubit by angle θ around the x, y or z axis. This is our "attack". |
| **Budget B** | The total attack angle, Σ\|θ\|. |
| **TVD** | Total variation distance: how different two answer-distributions are (0 to 1). |
| **False alarm** | The detector flags a clean run. We aim for 5%. |
| **Seed** | A fixed random number that makes results repeatable. |
