"""Exact noisy output distribution of a circuit (density-matrix simulation + readout error)."""
import numpy as np
import qiskit_aer  # noqa: F401  (registers save_probabilities on QuantumCircuit)
from qiskit_aer import AerSimulator

from attacks.fastsim import apply
from grover.noise import build_noise_model


def scaled_noise(ncfg, factor):
    return {k: v * factor for k, v in ncfg.items()}


def noisy_distribution(circuit, ncfg):
    """
    Probabilities of all 2^n outcomes under the noise model, with no shot randomness.
    Gate noise: Aer density-matrix simulation. Readout error: applied exactly afterwards
    (each measured bit flips with probability ncfg['readout']).
    `circuit` must have no measurements.
    """
    n = circuit.num_qubits
    qc = circuit.copy()
    qc.save_probabilities()
    sim = AerSimulator(method="density_matrix", noise_model=build_noise_model(ncfg))
    data = sim.run(qc, shots=1).result().data(0)["probabilities"]
    if isinstance(data, dict):
        probs = np.zeros(2 ** n)
        for k, v in data.items():
            probs[int(k, 16) if str(k).startswith("0x") else int(k, 2)] = v
    else:
        probs = np.asarray(data, dtype=float)
    r = ncfg["readout"]
    flip = np.array([[1 - r, r], [r, 1 - r]])
    for q in range(n):
        probs = apply(probs, flip, [q], n).real
    probs = np.clip(probs, 0, None)
    return probs / probs.sum()
