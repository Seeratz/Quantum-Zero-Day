"""
Inserting attack rotations into the compiled Grover circuit (Qiskit side).

An attack is a dict: {"pos": p, "qubit": q, "axis": "rx"|"ry"|"rz", "theta": angle}
  pos p = "after the first p real gates" of the compiled circuit
          (0 = before any gate, G = after the last gate, just before measurement)
"""
from qiskit.quantum_info import Operator


def gate_list(compiled):
    """[(matrix, qubit indices)] for every real gate (barriers skipped), for fastsim."""
    out = []
    for inst in compiled.data:
        if inst.operation.name == "barrier":
            continue
        out.append((Operator(inst.operation).data,
                    [compiled.find_bit(q).index for q in inst.qubits]))
    return out


def position_regions(compiled):
    """
    Region label for every position 0..G. Position p is 'after gate p-1',
    so it gets that gate's block label (position 0 -> 'init').
    """
    regions, current = ["init"], "init"
    for inst in compiled.data:
        op = inst.operation
        if op.name == "barrier":
            if getattr(op, "label", None):
                current = op.label
            continue
        regions.append(current)
    return regions


def insert_attacks(compiled, attacks):
    """Return a NEW circuit with the attack rotations inserted (original untouched)."""
    by_pos = {}
    for a in attacks:
        by_pos.setdefault(a["pos"], []).append(a)

    new = compiled.copy_empty_like()
    qubits = compiled.qubits

    def add(pos):
        for a in by_pos.get(pos, []):
            getattr(new, a["axis"])(a["theta"], qubits[a["qubit"]])

    idx = 0
    for inst in compiled.data:
        if inst.operation.name != "barrier":
            add(idx)          # attacks at position idx go right before gate idx
            idx += 1
        new.append(inst.operation, inst.qubits, inst.clbits)
    add(idx)                  # position G: after the last gate
    bad = [p for p in by_pos if not 0 <= p <= idx]
    if bad:
        raise ValueError(f"attack positions out of range 0..{idx}: {bad}")
    return new


def total_angle(attacks):
    """Attack budget B = sum of |theta_i|."""
    return sum(abs(a["theta"]) for a in attacks)
