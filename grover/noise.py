"""The one documented noise model used for baselines (settings in configs/base.json)."""
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error


def build_noise_model(ncfg):
    """
    - depolarizing error p1q on physical 1-qubit gates (sx, x)
      (rz is skipped: on real hardware it is a 'virtual' error-free gate)
    - depolarizing error p2q on 2-qubit gates (cx)
    - symmetric readout error: each measured bit flips with probability `readout`
    """
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(ncfg["p1q"], 1), ["sx", "x"])
    nm.add_all_qubit_quantum_error(depolarizing_error(ncfg["p2q"], 2), ["cx"])
    p = ncfg["readout"]
    nm.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return nm
