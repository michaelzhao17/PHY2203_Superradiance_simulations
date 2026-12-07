# QutiP cavity pulling
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
from pathlib import Path
from scipy.integrate import trapezoid
from scipy.optimize import minimize_scalar

# Constants for Hamiltonian
N = 4
n_cav = 3                 # Cavity states |0>, |1>, |2>
kappa = 20.0             # Cavity photon loss rate
gamma = 1.0               # Single-atom free-space decay rate
w = 2.0                   # Independent incoherent repump rate per atom
Omega = np.sqrt(0.4 * kappa)

cavity_detunings = np.array([-0.05, -0.01, 0.0, 0.01, 0.05]) 
t_settle = np.linspace(0, 40, 401)
tau = np.linspace(0, 40, 4001)
frequency = np.linspace(-3, 3, 301) # Emission frequency relative to the atoms
solver_opts = {"method": "bdf", "nsteps": 10000, "rtol": 1e-8, "atol": 1e-11}


# define atom basis and lowering operator 
g = qt.basis(2, 0)
e = qt.basis(2, 1)
lower = g * e.dag()

# define cavity annihilation operator a 
a = qt.tensor([qt.destroy(n_cav)] + [qt.qeye(2)] * N)

# define atomic lowering operator on full Hilbert space
# define atomic spin-z operator on full Hilbert space
at_lowers = []
at_spinzs = []
sz = qt.commutator(lower.dag(), lower) / 2

for i in range(N):
    factors = [qt.qeye(n_cav)] + [qt.qeye(2)] * N
    factors[i + 1] = lower
    at_lowers.append(qt.tensor(factors))

    factors[i + 1] = sz
    at_spinzs.append(qt.tensor(factors))
# Initial state: empty cavity and all atoms excited
psi0 = qt.tensor([qt.basis(n_cav, 0)] + [e] * N)



n_ph = a.dag() * a
exchange = a.dag() * sum(at_lowers)
H0 = (Omega / 2) * (exchange + exchange.dag())

w = 2.0
c_ops = [np.sqrt(kappa) * a]
c_ops += [np.sqrt(gamma) * s for s in at_lowers]
c_ops += [np.sqrt(w) * s.dag() for s in at_lowers]

def spectrum_at(delta, G1):
    """Output spectrum at one trial emission frequency."""
    return 2 * kappa * trapezoid((G1 * np.exp(-1j * delta * tau)).real, x=tau)

#%%
fig, ax_pull = plt.subplots(1, 1, figsize=(6, 4), layout="constrained")

#%%
peaks = []
for delta_c in cavity_detunings:
    # Work in the frame rotating at the atomic transition frequency.
    H = H0 + delta_c * a.dag() * a
    result = qt.mesolve(
        H, psi0, t_settle, c_ops=c_ops, e_ops=[a.dag() * a],
        options={**solver_opts, "store_final_state": True},
    )
    G1 = qt.correlation_2op_1t(
        H, result.final_state, tau, c_ops, a.dag(), a, options=solver_opts,
    )
    spectrum = np.array([spectrum_at(d, G1) for d in frequency])
    #ax_spec.plot(frequency, spectrum, label=f"{delta_c:+.2f}")

    # Locate the maximum on the coarse grid, then refine it using the
    # same Fourier integral. The pulling is smaller than one grid step.
    i = np.argmax(spectrum)
    if i == 0 or i == len(frequency) - 1:
        raise ValueError("The spectral maximum is at the edge. Widen the frequency grid.")
    fit = minimize_scalar(
        lambda d: -spectrum_at(d, G1),
        bounds=(frequency[i - 1], frequency[i + 1]),
        method="bounded", options={"xatol": 1e-9},
    )
    peaks.append(fit.x)
    print(f"Cavity detuning {delta_c:+.3f}   emission peak {fit.x:+.8f}"
          f"   mean photons {result.expect[0][-1]:.8f}", flush=True)

slope, intercept = np.polyfit(cavity_detunings, peaks, 1)
print(f"Pulling coefficient P = {slope:.6g}")
# ax_spec.set(xlabel=r"Emission detuning $\omega-\omega_a$", ylabel="Output spectrum")
# ax_spec.legend(title=r"$\Delta_c$", frameon=False)
ax_pull.plot(cavity_detunings/gamma, np.asarray(peaks)/gamma, "o", label=r'$\kappa$={}'.format(kappa))
ax_pull.plot(cavity_detunings/gamma, slope * cavity_detunings/gamma + intercept,
             '--', color='black')#label=f"P = {slope:.3g}"
ax_pull.set(xlabel=r"Cavity detuning $\omega_c-\omega_a$ (Unit of Frequency)",
            ylabel=r"Emission peak $\omega_{\rm peak}-\omega_a$ (Unit of Frequency)")
ax_pull.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax_pull.legend(frameon=False)
fig.savefig(Path(__file__).with_suffix(".png"), dpi=200)
plt.show()


























