# QuTiP simulation for transient max photon counts
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt

# constants
cav_modes = 2      # Number of cavity modes
n_cav = 3          # Truncate cavity basis |0>, |1>, ..., |5>
kappa = 40.0       # Cavity linewidth
Omega = 4.0        # Rabi frequency
gamma = 0.1        # atom spont. emission rate
omega_a = 0.1      # atom transition frequency
omega_c = 0.1      # cavity frequency

atom_numbers = np.array([2, 3, 4, 5, 6, 7])
peak_photon = []

plt.figure()
for N in atom_numbers:
    print(N)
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
    
    # define system Hamiltonian
    H = omega_a * sum(at_spinzs) + omega_c * a.dag() * a + Omega / 2 * (a.dag() * sum(at_lowers) + (a.dag() * sum(at_lowers)).dag())

    # define various dissipative processes
    c_ops = [np.sqrt(kappa) * a] # cavity decay
    c_ops += [np.sqrt(gamma) * at_lower for at_lower in at_lowers] # spontaneous emission
    
    # observable
    photon_out = kappa * a.dag() * a
    
    # time evolution
    t = np.linspace(0, 10, 700)
    
    after = qt.mesolve(
        H, psi0, t,
        c_ops=c_ops,
        e_ops=photon_out,
        options={"store_final_state": True},
    )
    
    # find max of photon out
    photon_out_run = after.expect[0]
    max_out_run = np.max(photon_out_run)
    #
    plt.plot(t, photon_out_run, label='{}'.format(N))
    
    # store max 
    peak_photon.append(max_out_run)
plt.legend()
#%%
fig, ax = plt.subplots()
ax.plot(atom_numbers, peak_photon, '*')
ax.set_xlabel('time')
ax.set_ylabel('Photon out')
























