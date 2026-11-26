"""
Grover circuit building, compiling and success-probability helpers.

Bit order: marked states are written the way Qiskit prints them,
i.e. "1011" means qubit3=1, qubit2=0, qubit1=1, qubit0=1.
"""
import math

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator


# ------------------------------------------------------------------ building blocks
def optimal_iterations(n_qubits):
    """Best number of Grover rounds: floor(pi/4 * sqrt(N))."""
    return math.floor(math.pi / 4 * math.sqrt(2 ** n_qubits))


def theoretical_success(n_qubits, iterations):
    """Ideal P(w) after k rounds: sin^2((2k+1) * theta), theta = asin(1/sqrt(N))."""
    theta = math.asin(1 / math.sqrt(2 ** n_qubits))
    return math.sin((2 * iterations + 1) * theta) ** 2


def _mcz(qc, n):
    """Multi-controlled Z on all n qubits (flips the sign of |11...1>)."""
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)


def add_oracle(qc, n, marked):
    """Flip the sign of |marked>: X on the 0-bits, MCZ, undo the X gates."""
    zeros = [i for i, b in enumerate(reversed(marked)) if b == "0"]
    if zeros:
        qc.x(zeros)
    _mcz(qc, n)
    if zeros:
        qc.x(zeros)


def add_diffuser(qc, n):
    """Reflect about the average amplitude: H X MCZ X H."""
    qc.h(range(n))
    qc.x(range(n))
    _mcz(qc, n)
    qc.x(range(n))
    qc.h(range(n))


def build_grover(n_qubits, marked, iterations=None, barriers=True):
    """
    Build Grover's search (no measurements).

    barriers=True puts a labelled barrier before every block
    ("init", "oracle_1", "diffuser_1", ...). The labels survive compilation,
    so in Phase 2 every compiled gate can be traced back to the block it came
    from. (Barriers also stop the compiler merging gates across blocks.)
    """
    if len(marked) != n_qubits or set(marked) - {"0", "1"}:
        raise ValueError(f"marked must be a {n_qubits}-bit string, got {marked!r}")
    if iterations is None:
        iterations = optimal_iterations(n_qubits)

    qc = QuantumCircuit(n_qubits, name=f"grover_{marked}_k{iterations}")
    if barriers:
        qc.barrier(label="init")
    qc.h(range(n_qubits))
    for k in range(1, iterations + 1):
        if barriers:
            qc.barrier(label=f"oracle_{k}")
        add_oracle(qc, n_qubits, marked)
        if barriers:
            qc.barrier(label=f"diffuser_{k}")
        add_diffuser(qc, n_qubits)
    if barriers:
        qc.barrier(label="end")
    return qc


# ------------------------------------------------------------------ compiling
def compile_circuit(qc, tcfg):
    """Compile with frozen settings so the result is identical every time."""
    return transpile(
        qc,
        basis_gates=tcfg["basis_gates"],
        optimization_level=tcfg["optimization_level"],
        seed_transpiler=tcfg["seed_transpiler"],
    )


def gate_table(compiled):
    """
    List every real gate in the compiled circuit with the block it belongs to.
    Returns a list of dicts: {index, gate, qubits, region}.
    These are the candidate attack positions for Phase 2.
    """
    rows, region, idx = [], "unlabelled", 0
    for inst in compiled.data:
        op = inst.operation
        if op.name == "barrier":
            if getattr(op, "label", None):
                region = op.label
            continue
        rows.append({
            "index": idx,
            "gate": op.name,
            "qubits": [compiled.find_bit(q).index for q in inst.qubits],
            "region": region,
        })
        idx += 1
    return rows


# ------------------------------------------------------------------ running
def ideal_probabilities(compiled):
    """Exact output probabilities (no noise, no shots). Circuit must have no measurements."""
    return Statevector.from_instruction(compiled).probabilities_dict()


def sample_counts(compiled, shots, seed, noise_model=None):
    """Run with measurement shots (optionally noisy). Returns a counts dict."""
    qc = compiled.copy()
    qc.measure_all()
    sim = AerSimulator(noise_model=noise_model) if noise_model else AerSimulator()
    return sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()


def success_from_counts(counts, marked):
    shots = sum(counts.values())
    p = counts.get(marked, 0) / shots
    stderr = math.sqrt(p * (1 - p) / shots)
    return p, stderr
