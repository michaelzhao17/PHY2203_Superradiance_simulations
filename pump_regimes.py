# QuTiP simulation of Superradiance master equation evolution for different pump regimes
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
from pathlib import Path

# Constants for Hamiltonian
N = 5              # Number of atoms
n_cav = 3          # Truncate cavity basis |0>, |1>, 
kappa = 40000.0       # Cavity linewidth
Omega = np.sqrt(0.4 * kappa)  # Keep gamma_c = Omega**2 / kappa at 0.4
gamma = 0.1        # atom spont. emission rate
omega_a = 0.1      # atom transition frequency
omega_c = 0.1      # cavity frequency
gamma_c = Omega**2 / kappa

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

#%%
# define system Hamiltonian
H = omega_a * sum(at_spinzs) + omega_c * a.dag() * a + Omega / 2 * (a.dag() * sum(at_lowers) + (a.dag() * sum(at_lowers)).dag())

# define various dissipative processes
c_ops = [np.sqrt(kappa) * a] # cavity decay
c_ops += [np.sqrt(gamma) * at_lower for at_lower in at_lowers] # spontaneous emission

# observables to look at
excited_frac = sum([at_lower.dag() * at_lower for at_lower in at_lowers]) / N # excited fraction
photon_out = kappa * a.dag() * a
pair_corr = at_lowers[0].dag() * at_lowers[1] # pair correlation
pair_corr_real = (pair_corr + pair_corr.dag()) / 2

obs = (excited_frac, photon_out, pair_corr_real)





#%%
# time evolution
t_on = 2.0 # time when pump turns on
t_before = np.linspace(0, t_on, 201)

before = qt.mesolve(
    H, psi0, t_before,
    c_ops=c_ops,
    e_ops=obs,
    options={"method": "krylov", "krylov_dim": 35, "store_final_state": True},
)

# density matrix at time when pump switches on
rho_at_switch = before.final_state

t_after = np.linspace(t_on, 20.0, 501)
pump_rates = {"Off": 0.0, "Weak": 0.02, "Intermediate": 2.0, "Strong": 32.0}

after = {}
for label, w in pump_rates.items():
    pump_ops = [np.sqrt(w) * at_lower.dag() for at_lower in at_lowers] if w > 0 else []

    after[label] = qt.mesolve(
        H, rho_at_switch, t_after,
        c_ops=c_ops + pump_ops,
        e_ops=obs,
        options={"method": "krylov", "krylov_dim": 35},
    )
#%%
# Plotting
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
ylabels = ["Excited fraction", "Output photon flux", "Pair coherence"]

for i, ax in enumerate(axes):
    ax.plot(t_before, before.expect[i], color="black", label="Initial pulse")

    for label, result in after.items():
        ax.plot(t_after, result.expect[i], label=label)

    ax.axvline(t_on, color="0.5", ls="--", lw=1)
    ax.set_ylabel(ylabels[i])

axes[0].legend(ncol=3, fontsize=9)
axes[-1].set_xlabel("Time (model units)")
fig.tight_layout()
plt.show()

#%%
'''
Steady-state observables vs pump values
'''
pump_rates = np.logspace(-4, 3, 60)
excited_fracs, photon_outs, pair_corr_reals = [], [], []
for w in pump_rates:
    print(w)
    pump_ops = [np.sqrt(w) * at_lower.dag() for at_lower in at_lowers] if w > 0 else []
    rho_ss = qt.steadystate(H, c_ops+pump_ops, solver="spsolve")
    photon_out = qt.expect(kappa * a.dag() * a, rho_ss)
    photon_outs.append(photon_out)
    excited_frac = qt.expect(sum([at_lower.dag() * at_lower for at_lower in at_lowers]) / N , rho_ss)
    excited_fracs.append(excited_frac)
    pair_corr = at_lowers[0].dag() * at_lowers[1] # pair correlation
    pair_corr_real = qt.expect((pair_corr + pair_corr.dag()) / 2, rho_ss)
    pair_corr_reals.append(pair_corr_real)

#%%
# scale by gamma_c
pump_rates_scaled = np.asarray(pump_rates) / gamma_c
photon_outs_scaled = np.asarray(photon_outs) / gamma_c

# population-only reference from Meiser and Holland, Phys. Rev. A 81, 033847.
photon_outs_reference = gamma_c * N * np.array(excited_fracs)
# plotting
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
axes[0].semilogx(pump_rates, excited_fracs)
axes[0].set_ylabel('Excited Fractions')
axes[1].semilogx(pump_rates, photon_outs, label='Correlated atoms')
axes[1].semilogx(pump_rates, photon_outs_reference, '--', label='Uncorrelated atoms')

axes[1].set_ylabel(r'Output photon flux (A.U.)')
axes[1].set_xlim(1e-3, 5e2)
axes[1].set_xlabel(r'Repump rate ($w$)')
# axes[2].semilogx(pump_rates_scaled, pair_corr_reals)
# axes[2].set_xlabel(r'Pump strength ($w$)')
# axes[2].set_ylabel('Pair coherence')
# axes[2].set_xlim(1e-3, 5e2)
axes[1].legend()
axes[0].set_title('Steady-State Behaviors')
fig.tight_layout()
fig.savefig(Path(__file__).with_name('pump_regimes_three_panel.png'), dpi=220)
plt.show()


#%%
# Steady-state output photon flux and uncorrelated reference
# Use the excited population from each shared-cavity steady state.
# N_e = N * excited fraction; Gamma_c * <N_e> is the fast-cavity
# population-only reference from Meiser and Holland, Phys. Rev. A 81, 033847.
photon_outs_reference = gamma_c * N * np.array(excited_fracs)

fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.semilogx(pump_rates, photon_outs, label=r'Shared cavity $\kappa\langle a^\dagger a\rangle$')
ax.semilogx(pump_rates, photon_outs_reference, '--',
            label=r'Uncorrelated reference $\Gamma_c\langle N_e\rangle$')
ax.set_title(f'Steady-state emission, N = {N}')
ax.set_xlabel('Pump strength (model units)')
ax.set_ylabel('Output photon flux (model units)')
ax.legend()
fig.tight_layout()
fig.savefig(Path(__file__).with_name('pump_regimes_steady_state.png'), dpi=220)
plt.show()
