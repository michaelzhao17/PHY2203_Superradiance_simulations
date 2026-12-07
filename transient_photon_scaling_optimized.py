# QuTiP simulation of transient peak photon flux versus atom number
import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import qutip as qt
from qutip import piqs
from scipy.integrate import ode
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, csr_matrix

# Constants from the explicit single-cavity model
n_cav = 3          # Starting cavity cutoff, with states |0> through |n_cav-1>
kappa = 40.0       # Cavity linewidth
Omega = 4.0        # Rabi frequency
gamma = 0.1        # Atomic spontaneous emission rate
omega_a = 0.1      # Atomic transition frequency
omega_c = 0.1      # Cavity frequency

atom_numbers = np.array([4])
peak_rtol = 0.002  # Increase the cavity cutoff until the peak changes by <0.2%
t = np.linspace(0, 10, 1001)  # Simulate the pulse window


#%%
# Build the explicit atom-cavity Liouvillian in the allowed symmetry blocks.
def pulse_model(N, cavity_levels):
    J_minus = piqs.jspin(N, "-")
    n_spin = J_minus.shape[0]
    spin_labels = np.arange(N // 2 + 1)
    spin_sector = np.repeat(spin_labels, N + 1 - 2 * spin_labels)
    excited_atoms = np.rint(piqs.jspin(N, "z").diag().real + N / 2).astype(int)

    photons = np.repeat(np.arange(cavity_levels), n_spin)
    excitations = photons + np.tile(excited_atoms, cavity_levels)
    sectors = np.tile(spin_sector, cavity_levels)
    dimension = len(photons)

    # Both sides of a density-matrix element share the same j and total
    # excitation. Each dissipator preserves that structure and lowers or
    # leaves unchanged the total excitation, which initially equals N.
    blocks = {}
    for state in np.flatnonzero(excitations <= N):
        key = (sectors[state], excitations[state])
        blocks.setdefault(key, []).append(state)
    ket = np.concatenate([np.repeat(block, len(block)) for block in blocks.values()])
    bra = np.concatenate([np.tile(block, len(block)) for block in blocks.values()])
    source = np.arange(len(ket))
    index = csr_matrix((source + 1, (ket, bra)), shape=(dimension, dimension))

    rows, cols, values = [], [], []

    def add_terms(out_ket, out_bra, origins, coefficients):
        targets = np.asarray(index[out_ket, out_bra]).ravel() - 1
        if np.any(targets < 0):
            raise RuntimeError("Liouvillian transition left the allowed blocks")
        rows.append(targets)
        cols.append(origins)
        values.append(coefficients)

    # Work in the atomic rotating frame. The cavity frequency is now a detuning.
    ket_photons, bra_photons = photons[ket], photons[bra]
    detuning = omega_c - omega_a
    diagonal = -kappa / 2 * (ket_photons + bra_photons)
    if detuning:
        diagonal = diagonal - 1j * detuning * (ket_photons - bra_photons)
    add_terms(ket, bra, source, diagonal)
    cavity_jumps = (ket_photons > 0) & (bra_photons > 0)
    if np.any(cavity_jumps):
        add_terms(ket[cavity_jumps] - n_spin, bra[cavity_jumps] - n_spin,
                  source[cavity_jumps],
                  kappa * np.sqrt(ket_photons[cavity_jumps] * bra_photons[cavity_jumps]))

    exchange = qt.tensor(qt.destroy(cavity_levels).dag(), J_minus)
    H = (Omega / 2 * (exchange + exchange.dag())).to("csr").data.as_scipy().tocsc()
    # Rephase the cavity basis by i**n. The exchange contribution to
    # -i[H, rho] is then real, so the resonant model uses real arithmetic.
    left = H[:, ket].tocoo()
    right = H.T.tocsc()[:, bra].tocoo()
    if left.nnz:
        step = photons[left.row] - ket_photons[left.col]
        add_terms(left.row, bra[left.col], left.col, -step * left.data.real)
    if right.nnz:
        step = photons[right.row] - bra_photons[right.col]
        add_terms(ket[right.col], right.row, right.col, -step * right.data.real)

    # PIQS includes independent atomic emission and its transitions between j sectors.
    if gamma:
        atom_loss = piqs.Dicke(N, emission=gamma).lindbladian()
        atom_loss = atom_loss.to("csr").data.as_scipy().tocsc()
        atom_cols = ket % n_spin + n_spin * (bra % n_spin)
        jumps = atom_loss[:, atom_cols].tocoo()
        jumps.eliminate_zeros()
        if jumps.nnz:
            out_ket = ket_photons[jumps.col] * n_spin + jumps.row % n_spin
            out_bra = bra_photons[jumps.col] * n_spin + jumps.row // n_spin
            add_terms(out_ket, out_bra, jumps.col, jumps.data.real)

    matrix = coo_matrix((np.concatenate(values),
                        (np.concatenate(rows), np.concatenate(cols))),
                       shape=(len(ket), len(ket))).tocsr()
    matrix.eliminate_zeros()

    # Empty cavity and all atoms excited is (cavity index 0, Dicke index 0).
    initial = np.zeros(len(ket), dtype=matrix.dtype)
    initial[index[0, 0] - 1] = 1.0
    emitting = np.flatnonzero((ket == bra) & (ket_photons > 0))
    output_weights = kappa * ket_photons[emitting]
    return matrix, initial, emitting, output_weights


#%%
# Time evolution and peak extraction
def pulse_flux(N, cavity_levels):
    matrix, initial, emitting, output_weights = pulse_model(N, cavity_levels)
    solver = ode(lambda _, state: matrix @ state)
    integrator = "zvode" if np.iscomplexobj(initial) else "vode"
    solver.set_integrator(integrator, method="adams", rtol=1e-8, atol=1e-11, nsteps=10000)
    solver.set_initial_value(initial, t[0])
    flux = np.empty(len(t))
    flux[0] = output_weights @ initial[emitting].real
    for i, time in enumerate(t[1:], start=1):
        state = solver.integrate(time)
        if not solver.successful():
            raise RuntimeError(f"Time evolution failed at N={N}, t={time:g}")
        flux[i] = output_weights @ state[emitting].real
    return flux


def pulse_peak(flux):
    # Refine the peak between samples using a cubic interpolant.
    curve = CubicSpline(t, flux)
    stationary = curve.derivative().roots(extrapolate=False)
    candidates = np.r_[t[0], stationary, t[-1]]
    values = curve(candidates)
    maximum = np.argmax(values)
    if candidates[maximum] == t[-1]:
        raise RuntimeError("The pulse is still rising at the end of the time grid")
    return values[maximum]


def converged_pulse(N):
    # No more than N photons are accessible because there is no pump.
    levels = min(n_cav, N + 1)
    flux = pulse_flux(N, levels)
    peak = pulse_peak(flux)
    while levels < N + 1:
        levels = min(N + 1, max(levels + 1, int(np.ceil(1.5 * levels))))
        flux = pulse_flux(N, levels)
        next_peak = pulse_peak(flux)
        if np.isclose(next_peak, peak, rtol=peak_rtol, atol=0):
            return flux, next_peak, levels
        peak = next_peak
    return flux, peak, levels


#%%
# Run the sweep and save the time traces and fitted peaks to CSV
def save_results(csv_path):
    columns = ("atom_number", "time", "output_photon_flux", "peak_photon_flux", "cavity_levels")
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                            dir=csv_path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(columns)
            for N in atom_numbers:
                flux, peak, levels = converged_pulse(int(N))
                writer.writerows((N, time, value, peak, levels) for time, value in zip(t, flux))
                print(f"N = {N:2d}, peak photon flux = {peak:8.4f}, cavity levels = {levels}",
                      flush=True)
        temporary_path.replace(csv_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Saved {csv_path}", flush=True)


#%%
# Load the saved results and plot the photon pulses and peak flux
def plot_results(csv_path):
    results = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None,
                           encoding="utf-8", ndmin=1)
    saved_atoms, first_rows = np.unique(results["atom_number"], return_index=True)
    peak_photon = results["peak_photon_flux"][first_rows]

    fig, (ax_pulse, ax_peak) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for N in saved_atoms:
        pulse = results[results["atom_number"] == N]
        ax_pulse.plot(pulse["time"], pulse["output_photon_flux"], label=f"{N}")

    ax_pulse.set_xlabel("Time [A.U.]")
    ax_pulse.set_ylabel("Output photon flux (A.U.)")
    ax_pulse.set_xlim(results["time"].min(), results["time"].max())
    ax_pulse.legend(title="Atoms", ncol=2)
    ax_pulse.set_xlim(0, 3)
    ax_peak.loglog(saved_atoms, peak_photon, "o-", label="Peak photon flux")
    ax_peak.loglog(saved_atoms, peak_photon[-1] * (saved_atoms / saved_atoms[-1])**2,
                   "--", label=r"$N^2$ guide")
    ax_peak.loglog(saved_atoms, peak_photon[0] * (saved_atoms / saved_atoms[0])**1,
                   "--", label=r"$N$ guide")
    ax_peak.set_xscale("log", base=2)
    ax_peak.xaxis.set_major_formatter(ScalarFormatter())
    ax_peak.set_xlabel("Atom number")
    ax_peak.set_ylabel("Peak output photon flux (A.U.)")
    ax_peak.legend()
    fig.tight_layout()
    fig.savefig(csv_path.with_suffix(".png"), dpi=220)
    plt.show()


#%%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate or plot transient photon pulses.")
    parser.add_argument("mode", nargs="?", choices=("simulate", "plot"),
                        help="Default: simulate if the CSV is missing, then plot from the CSV.")
    args = parser.parse_args()
    csv_path = Path(__file__).with_suffix(".csv")

    if args.mode == "simulate" or (args.mode is None and not csv_path.is_file()):
        save_results(csv_path)
    if args.mode != "simulate":
        if not csv_path.is_file():
            parser.error(f"{csv_path.name} is missing. Run with 'simulate' to create it.")
        plot_results(csv_path)
