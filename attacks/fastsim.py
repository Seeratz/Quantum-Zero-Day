"""
Fast exact (ideal, noiseless) evaluation of single-rotation attacks, in plain NumPy.

Idea: for an attack at position p (= "after the first p gates"), the final
amplitude of the marked state is
        amp = < phi_p | R | psi_p >
where psi_p = state after the first p gates (run forwards from |0000>)
and   phi_p = the remaining gates run *backwards* from |w>.
Both are computed once, so each candidate attack costs one tiny 16x16 product
instead of a whole circuit simulation. This makes scanning thousands of
attacks take seconds.

Bit order follows Qiskit: basis index = sum_q bit_q * 2**q.
"""
import numpy as np

AXES = ("rx", "ry", "rz")


def rotation(axis, theta):
    """2x2 matrix of Rx/Ry/Rz(theta) (same convention as Qiskit)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    if axis == "rx":
        return np.array([[c, -1j * s], [-1j * s, c]])
    if axis == "ry":
        return np.array([[c, -s], [s, c]], dtype=complex)
    if axis == "rz":
        return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])
    raise ValueError(axis)


def apply(vec, mat, qargs, n):
    """Apply a k-qubit matrix (Qiskit ordering, qargs[0] = least significant) to a state."""
    k = len(qargs)
    psi = vec.reshape([2] * n)                      # axis j <-> qubit n-1-j
    m = mat.reshape([2] * (2 * k))                  # out axes: qargs[k-1..0], in axes: same
    axes = [n - 1 - q for q in reversed(qargs)]
    out = np.tensordot(m, psi, axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(out, list(range(k)), axes).reshape(-1)


class FastAttackEvaluator:
    """
    gates: list of (matrix, qargs) for the compiled circuit, in order (no barriers).
    marked: bitstring like "1011".
    """

    def __init__(self, gates, n, marked):
        self.n, self.gates, self.G = n, gates, len(gates)
        dim = 2 ** n
        psi = np.zeros(dim, complex); psi[0] = 1
        self.psi = [psi]
        for mat, q in gates:
            psi = apply(psi, mat, q, n)
            self.psi.append(psi)
        phi = np.zeros(dim, complex); phi[int(marked, 2)] = 1
        phis = [phi]
        for mat, q in reversed(gates):
            phi = apply(phi, mat.conj().T, q, n)
            phis.append(phi)
        self.phi = phis[::-1]                       # phi[p] pairs with psi[p]
        self.p_clean = abs(np.vdot(self.phi[0], self.psi[0])) ** 2

    def success(self, p, q, axis, theta):
        """Ideal P(w) with one rotation inserted at position p on qubit q."""
        out = apply(self.psi[p], rotation(axis, theta), [q], self.n)
        return abs(np.vdot(self.phi[p], out)) ** 2

    def candidates(self):
        """Every (position, qubit, axis, sign). Positions 0..G (0 = before the first gate)."""
        return [(p, q, a, s) for p in range(self.G + 1) for q in range(self.n)
                for a in AXES for s in (1, -1)]

    def reductions(self, cands, theta):
        """Drop in P(w) (clean minus attacked) for every candidate at angle |theta|."""
        return np.array([self.p_clean - self.success(p, q, a, s * theta) for p, q, a, s in cands])
