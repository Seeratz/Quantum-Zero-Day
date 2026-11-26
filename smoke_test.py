"""
Phase 0 smoke test for the Quantum Zero-Day project (4-qubit Grover).

Run:  python smoke_test.py
Every check prints PASS or FAIL. If all pass, your setup is ready for Phase 1.
"""
import json
import math
import sys

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# ---------------------------------------------------------------- 1. Imports
try:
    import numpy, scipy, matplotlib
    import qiskit, qiskit_aer
    from qiskit import QuantumCircuit, transpile
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
    check("Imports", True,
          f"python {sys.version.split()[0]}, qiskit {qiskit.__version__}, "
          f"qiskit-aer {qiskit_aer.__version__}, numpy {numpy.__version__}")
except Exception as e:
    check("Imports", False, repr(e))
    sys.exit(1)

# ---------------------------------------------------------------- 2. Config
try:
    with open("configs/base.json") as f:
        cfg = json.load(f)
    check("Config file loads", True, f"seed={cfg['seed']}, n_qubits={cfg['n_qubits']}")
except Exception as e:
    check("Config file loads", False, repr(e))
    sys.exit(1)

SEED = cfg["seed"]
N_QUBITS = cfg["n_qubits"]
SHOTS = cfg["shots"]
TCFG = cfg["transpile"]

# ---------------------------------------------------------------- 3. Simulator works (Bell state)
bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()
counts = AerSimulator().run(bell, shots=1000, seed_simulator=SEED).result().get_counts()
check("Aer simulator runs (Bell state gives only 00/11)",
      set(counts) <= {"00", "11"}, str(counts))


# ---------------------------------------------------------------- 4. 4-qubit Grover
def grover(n, marked):
    """marked is a bitstring in Qiskit's printed order (qubit n-1 ... qubit 0)."""
    qc = QuantumCircuit(n)
    qc.h(range(n))
    zeros = [i for i, b in enumerate(reversed(marked)) if b == "0"]
    iters = math.floor(math.pi / 4 * math.sqrt(2 ** n))
    for _ in range(iters):
        # Oracle: flip the sign of |marked>
        if zeros:
            qc.x(zeros)
        qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)
        if zeros:
            qc.x(zeros)
        # Diffuser: reflect about the average
        qc.h(range(n)); qc.x(range(n))
        qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)
        qc.x(range(n)); qc.h(range(n))
    return qc, iters


def compile_(qc):
    return transpile(qc, basis_gates=TCFG["basis_gates"],
                     optimization_level=TCFG["optimization_level"],
                     seed_transpiler=TCFG["seed_transpiler"])


# Expected ideal success for N=16, 3 iterations: sin^2(7*theta), theta = asin(1/4)
theta = math.asin(1 / math.sqrt(2 ** N_QUBITS))
_, iters = grover(N_QUBITS, "0" * N_QUBITS)
expected = math.sin((2 * iters + 1) * theta) ** 2

worst = 1.0
for k in range(2 ** N_QUBITS):
    w = format(k, f"0{N_QUBITS}b")
    qc, _ = grover(N_QUBITS, w)
    p = Statevector.from_instruction(compile_(qc)).probabilities_dict()[w]
    worst = min(worst, p)
check(f"Ideal Grover, all {2**N_QUBITS} marked states, {iters} iterations",
      abs(worst - expected) < 1e-6, f"worst P(w)={worst:.4f}, expected {expected:.4f}")

# ---------------------------------------------------------------- 5. Compilation is frozen
qc, _ = grover(N_QUBITS, cfg["test_marked_state"])
a, b = compile_(qc), compile_(qc)
check("Compiled circuit is identical every time", a == b,
      f"depth={a.depth()}, gates={dict(a.count_ops())}")

# ---------------------------------------------------------------- 6. Seeds give identical shots
tqc = compile_(qc)
tqc.measure_all()
sim = AerSimulator()
c1 = sim.run(tqc, shots=SHOTS, seed_simulator=SEED).result().get_counts()
c2 = sim.run(tqc, shots=SHOTS, seed_simulator=SEED).result().get_counts()
check("Same seed -> identical counts (reproducible)", c1 == c2)

# ---------------------------------------------------------------- 7. Noise model
n = cfg["noise"]
nm = NoiseModel()
nm.add_all_qubit_quantum_error(depolarizing_error(n["p1q"], 1), ["sx", "x"])
nm.add_all_qubit_quantum_error(depolarizing_error(n["p2q"], 2), ["cx"])
pr = n["readout"]
nm.add_all_qubit_readout_error(ReadoutError([[1 - pr, pr], [pr, 1 - pr]]))
noisy = AerSimulator(noise_model=nm).run(tqc, shots=SHOTS, seed_simulator=SEED)
noisy_counts = noisy.result().get_counts()
w = cfg["test_marked_state"]
p_ideal = c1.get(w, 0) / SHOTS
p_noisy = noisy_counts.get(w, 0) / SHOTS
top = max(noisy_counts, key=noisy_counts.get)
check("Noise lowers success but marked state is still the top answer",
      p_noisy < p_ideal and top == w,
      f"P(w) ideal-shots={p_ideal:.3f}, noisy={p_noisy:.3f}")

# ---------------------------------------------------------------- Summary
print()
if all(results):
    print(f"ALL {len(results)} CHECKS PASSED - Phase 0 done.")
else:
    print(f"{results.count(False)} CHECK(S) FAILED - see above.")
    sys.exit(1)
