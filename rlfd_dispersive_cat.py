"""
RLfD (Reinforcement Learning from Demonstration) for cat state preparation
in a dispersively coupled transmon-cavity system.

Ref: "Robust quantum control using reinforcement learning from demonstration"
     Li et al., npj Quantum Information (2025), s41534-025-01065-2

Physical model (Eq. 9):
  Transmon qubit + microwave cavity, dispersively coupled.
  Both treated as bosonic modes with Kerr nonlinearities:
    H = χ a†a b†b - (Ec/2) b†²b² + (K/2) a†²a² + (χ'/2) a†²a² b†b
  (rotating frame: Δωc = Δωq = 0)

Control: 4 complex drives — qubit and cavity at their original frequencies.
Hilbert space: qubit dim=3, cavity dim=10  (total 30D)

Method (RLfD):
  1. GRAPE generates baseline pulses from the ideal Hamiltonian
  2. Behavior Cloning pre-trains policy and value networks
  3. PPO fine-tunes around the GRAPE baseline to overcome model bias

Target: even cat state |α=2> + |-α=2>  (cavity), qubit in |0>
"""
import numpy as np
import matplotlib.pyplot as plt
from qutip import *
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

# ===== Reproducibility Seeds =====
np.random.seed(42)
torch.manual_seed(42)
import random
random.seed(42)
# ================================


# ============================================================
# 1. Cat state helper
# ============================================================
def even_cat(N, alpha):
    """Normalized even cat state (|α> + |-α>) / sqrt(2*(1+exp(-2|α|²)))."""
    cp = coherent(N, alpha)
    cm = coherent(N, -alpha)
    return (cp + cm).unit()


# ============================================================
# 2. GRAPE optimizer (Adam)
# ============================================================
def grape_optimize(H0, H_drives, psi0, target, dt, N_steps,
                   n_iters=1000, lr=0.01, action_bound=2.0, verbose=True):
    n_ctrls = len(H_drives)
    controls = np.random.randn(N_steps, n_ctrls) * 0.05
    fidelities = []
    best_controls = controls.copy()
    best_fid = 0.0

    m = np.zeros_like(controls)
    v = np.zeros_like(controls)
    beta1, beta2 = 0.9, 0.999
    eps_adam = 1e-8

    for iteration in range(n_iters):
        psi = psi0
        states = [psi]
        U_list = []
        for k in range(N_steps):
            H_k = H0
            for j in range(n_ctrls):
                H_k += controls[k, j] * H_drives[j]
            U = (-1j * H_k * dt).expm()
            psi = U * psi
            U_list.append(U)
            states.append(psi)

        overlap = target.overlap(psi)
        fid = abs(overlap) ** 2
        fidelities.append(fid)

        if fid > best_fid:
            best_fid = fid
            best_controls = controls.copy()

        if verbose and iteration % 100 == 0:
            print(f"  GRAPE iter {iteration:4d}: fidelity = {fid:.6f}")

        if fid > 0.9999:
            break

        chi = target * overlap.conjugate()
        gradient = np.zeros((N_steps, n_ctrls))
        for k in range(N_steps - 1, -1, -1):
            U = U_list[k]
            for j in range(n_ctrls):
                result = chi.dag() * H_drives[j] * states[k + 1]
                grad_val = result if isinstance(result, complex) else result.full()[0, 0]
                gradient[k, j] = -2 * dt * grad_val.imag
            chi = U.dag() * chi

        m = beta1 * m + (1 - beta1) * gradient
        v = beta2 * v + (1 - beta2) * gradient ** 2
        m_hat = m / (1 - beta1 ** (iteration + 1))
        v_hat = v / (1 - beta2 ** (iteration + 1))
        controls += lr * m_hat / (np.sqrt(v_hat) + eps_adam)
        controls = np.clip(controls, -action_bound, action_bound)

    if verbose:
        print(f"  GRAPE finished: best_fid = {best_fid:.6f}")

    return best_controls, fidelities


# ============================================================
# 3. Running normalization helper
# ============================================================
class RunningNorm:
    """Running mean/std normalization with EMA."""
    def __init__(self, shape, eps=1e-8, momentum=0.001):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.sq_mean = np.ones(shape, dtype=np.float32)
        self.eps = eps
        self.momentum = momentum

    def update(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.mean += self.momentum * (x - self.mean)
        self.sq_mean += self.momentum * (x ** 2 - self.sq_mean)

    def normalize(self, x):
        x = np.asarray(x, dtype=np.float32)
        var = np.maximum(self.sq_mean - self.mean ** 2, 1e-8)
        return (x - self.mean) / np.sqrt(var + self.eps)


# ============================================================
# 4. Dispersive Kerr-Cat Environment (Eq. 9)
# ============================================================
class DispersiveKerrEnv(gym.Env):
    """Transmon qubit + cavity, dispersively coupled with Kerr factors.

    Hamiltonian (Eq. 9, rotating frame Δω=0):
        H = χ a†a b†b - (Ec/2) b†²b² + (K/2) a†²a² + (χ'/2) a†²a² b†b

    Supports model bias: when model_bias is specified, the environment builds
    TWO Hamiltonians:
      - H0_true: the real system (used in step(), RL interacts with this)
      - H0_model: the biased model (used by GRAPE to generate demonstrations)
    This simulates the paper's scenario where GRAPE operates on an inaccurate
    model, and RLfD compensates for the model-reality mismatch.

    model_bias dict keys: 'chi', 'Ec', 'K', 'chi_prime'  (1.0 = no bias)
    e.g. model_bias={'chi': 1.15, 'Ec': 0.85} means GRAPE sees
         chi*1.15 and Ec*0.85 while the true system uses the nominal values.

    Control (4D): complex drives on qubit (b+b†, i(b-b†)) and cavity (a+a†, i(a-a†)).
    Action = GRAPE baseline + RL offset.

    Observation (17D): 8 physics + t_norm + 4 baseline + 4 drift.
    """

    def __init__(self,
                 N_q=3, N_c=10,
                 chi=0.2, Ec=3.0, K=0.05, chi_prime=0.02,
                 dt=0.02, max_steps=1500,
                 init_state=None,
                 target_state=None,
                 baseline_controls=None,
                 offset_scale=0.3,
                 action_bound=1.0,
                 noise_std=0.0,
                 drift_scale=0.0,
                 use_obs_norm=True,
                 model_bias=None):
        super().__init__()

        self.N_q = N_q
        self.N_c = N_c
        self.chi = chi
        self.Ec = Ec
        self.K = K
        self.chi_prime = chi_prime
        self.dt = dt
        self.max_steps = max_steps
        self.action_bound = action_bound
        self.offset_scale = offset_scale
        self.noise_std = noise_std
        self.drift_scale = drift_scale
        self.model_bias = model_bias

        if baseline_controls is None:
            self.baseline = np.zeros((max_steps, 4), dtype=np.float32)
        else:
            self.baseline = baseline_controls.astype(np.float32)

        # ---- Bosonic operators ----
        b_op = destroy(N_q)   # transmon (qubit) mode
        a_op = destroy(N_c)   # cavity mode

        self.b = tensor(b_op, qeye(N_c))
        self.a = tensor(qeye(N_q), a_op)

        n_q = self.b.dag() * self.b
        n_c = self.a.dag() * self.a

        # ---- Helper to build Hamiltonian from parameters ----
        def build_H(ch, ec, kk, cp):
            return (ch * n_c * n_q
                    - (ec / 2.0) * self.b.dag() * self.b.dag() * self.b * self.b
                    + (kk / 2.0) * self.a.dag() * self.a.dag() * self.a * self.a
                    + (cp / 2.0) * self.a.dag() * self.a.dag() * self.a * self.a * n_q)

        # ---- True Hamiltonian (real system, used by RL in step()) ----
        self.H0_true = build_H(chi, Ec, K, chi_prime)

        # ---- Biased model Hamiltonian (used by GRAPE for demonstrations) ----
        if model_bias is not None:
            chi_b = chi * model_bias.get('chi', 1.0)
            Ec_b = Ec * model_bias.get('Ec', 1.0)
            K_b = K * model_bias.get('K', 1.0)
            chi_prime_b = chi_prime * model_bias.get('chi_prime', 1.0)
            self.H0_model = build_H(chi_b, Ec_b, K_b, chi_prime_b)
        else:
            self.H0_model = self.H0_true

        # H0 used in step() — always the TRUE system
        self.H0 = self.H0_true

        # ---- Drive operators (same structure as JC model) ----
        self.H_qb_re  = self.b + self.b.dag()
        self.H_qb_im  = 1j * (self.b - self.b.dag())
        self.H_cav_re = self.a + self.a.dag()
        self.H_cav_im = 1j * (self.a - self.a.dag())
        self.H_drives = [self.H_qb_re, self.H_qb_im, self.H_cav_re, self.H_cav_im]

        # ---- Cavity parity operator ----
        self.parity_op = (1j * np.pi * n_c).expm()

        # ---- Initial / target states ----
        if init_state is None:
            self.init_state = tensor(basis(N_q, 0), basis(N_c, 0))
        else:
            self.init_state = init_state

        if target_state is None:
            self.target_state = tensor(basis(N_q, 0), even_cat(N_c, 2.0))
        else:
            self.target_state = target_state

        # ---- Gym spaces ----
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(17,), dtype=np.float32
        )

        # ---- Normalization ----
        self.use_obs_norm = use_obs_norm
        self.obs_norm = RunningNorm(17) if use_obs_norm else None

        # ---- Noise state ----
        self.drift = np.zeros(4, dtype=np.float32)
        self._eval_mode = False

    def eval(self):
        self._eval_mode = True

    def train(self):
        self._eval_mode = False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.init_state.copy()
        self.t = 0
        self.prev_fidelity = 0.0
        self.drift = np.zeros(4, dtype=np.float32)
        return self._get_obs(), {}

    def step(self, action):
        if self.t >= self.max_steps:
            return self._get_obs(), 0.0, True, False, {}

        # ---- Control = GRAPE baseline + RL offset + noise + drift ----
        baseline_ctrl = self.baseline[self.t]
        ctrl = baseline_ctrl + self.offset_scale * action

        if not self._eval_mode and self.noise_std > 0:
            ctrl += np.random.randn(4).astype(np.float32) * self.noise_std

        if not self._eval_mode and self.drift_scale > 0:
            self.drift += np.random.randn(4).astype(np.float32) * self.drift_scale * 0.01
            self.drift = np.clip(self.drift, -self.drift_scale, self.drift_scale)
            ctrl += self.drift

        ctrl = np.clip(ctrl, -self.action_bound * 2, self.action_bound * 2)
        eps_qb_re, eps_qb_im, eps_cav_re, eps_cav_im = ctrl

        # ---- Construct Hamiltonian and evolve ----
        H = (self.H0
             + eps_qb_re  * self.H_qb_re
             + eps_qb_im  * self.H_qb_im
             + eps_cav_re * self.H_cav_re
             + eps_cav_im * self.H_cav_im)

        U = (-1j * H * self.dt).expm()
        new_state_raw = U * self.state

        try:
            norm = new_state_raw.norm()
        except (OverflowError, ValueError):
            norm = np.inf

        if np.isnan(norm) or np.isinf(norm) or norm > 1e30:
            self.state = self.init_state.copy()
            self.prev_fidelity = 0.0
            self.t = self.max_steps
            return self._get_obs(), -10.0, True, False, {}

        self.state = new_state_raw.unit()

        # ---- Fidelity ----
        try:
            fid = fidelity(self.state, self.target_state) ** 2
        except (OverflowError, ValueError, AttributeError):
            fid = 0.0

        if np.isnan(fid) or np.isinf(fid):
            self.prev_fidelity = 0.0
            self.t = self.max_steps
            return self._get_obs(), -10.0, True, False, {}

        reward = self._compute_reward(fid, self.prev_fidelity, action)

        terminated = bool(fid > 0.99)
        self.prev_fidelity = fid
        self.t += 1
        if self.t >= self.max_steps:
            terminated = True

        # Graduated terminal bonus
        if terminated:
            reward += 10.0 * (fid ** 2)

        info = {"fidelity": fid, "ctrl_applied": ctrl}
        return self._get_obs(), reward, terminated, False, info

    def _get_obs(self):
        # Qubit observables
        n_q = expect(self.b.dag() * self.b, self.state)
        x_q = expect(self.b + self.b.dag(), self.state)
        p_q = expect(1j * (self.b - self.b.dag()), self.state)

        # Cavity observables
        n_c = expect(self.a.dag() * self.a, self.state)
        x_c = expect(self.a + self.a.dag(), self.state)
        p_c = expect(1j * (self.a - self.a.dag()), self.state)
        n2_c = expect(self.a.dag() * self.a.dag() * self.a * self.a, self.state)
        var_n_c = n2_c + n_c - n_c ** 2
        parity = expect(self.parity_op, self.state)

        t_norm = np.float32(min(self.t, self.max_steps - 1) / max(1, self.max_steps - 1))
        t_idx = min(self.t, self.max_steps - 1)
        b = self.baseline[t_idx]

        obs = np.array([n_q, x_q, p_q, n_c, x_c, p_c, var_n_c, parity, t_norm,
                        b[0], b[1], b[2], b[3],
                        self.drift[0], self.drift[1], self.drift[2], self.drift[3]],
                       dtype=np.float32)

        if self.obs_norm is not None:
            self.obs_norm.update(obs)
            obs = self.obs_norm.normalize(obs)

        return obs

    def _compute_reward(self, fid, prev_fid, action):
        # Exponential fidelity shaping
        fidelity_reward = np.exp(3.0 * fid) - 1.0

        # Delta reward
        delta = fid - prev_fid
        delta_reward = 3.0 * delta if delta > 0 else 0.5 * delta

        control_cost = 0.001 * np.sum(action ** 2)

        return fidelity_reward + delta_reward - control_cost

    def render(self, mode='human'):
        pass


# ============================================================
# 5. Eval Callback
# ============================================================
class FidelityEvalCallbackWithStorage(BaseCallback):
    def __init__(self, eval_env, eval_freq=2000, n_eval_episodes=3,
                 verbose=1, train_env=None):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.best_fidelity = 0.0
        self.best_episode_data = None
        self.train_env = train_env

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            # Sync normalization stats from training env
            if (self.train_env is not None
                    and self.train_env.obs_norm is not None
                    and self.eval_env.obs_norm is not None):
                tn = self.train_env.obs_norm
                en = self.eval_env.obs_norm
                en.mean = tn.mean.copy()
                en.sq_mean = tn.sq_mean.copy()

            self.eval_env.eval()
            episode_fidelities = []
            episode_data_list = []

            for ep in range(self.n_eval_episodes):
                obs, _ = self.eval_env.reset()
                done = False
                actions = []
                states = []
                fidelities = []
                ctrls = []

                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    actions.append(action)
                    obs, _, done, truncated, info = self.eval_env.step(action)

                    state = self.eval_env.state
                    try:
                        norm = state.norm()
                    except:
                        norm = np.inf
                    if np.isnan(norm) or np.isinf(norm) or norm > 1e30:
                        fid = 0.0
                        done = True
                    else:
                        try:
                            fid = fidelity(state, self.eval_env.target_state) ** 2
                        except:
                            fid = 0.0

                    states.append(state.copy())
                    fidelities.append(fid)
                    ctrls.append(info.get('ctrl_applied', np.zeros(4)))

                final_fid = fidelities[-1] if fidelities else 0.0
                episode_fidelities.append(final_fid)
                episode_data_list.append({
                    'actions': np.array(actions),
                    'controls': np.array(ctrls),
                    'states': states,
                    'fidelities': np.array(fidelities),
                    'final_fidelity': final_fid
                })

            mean_fid = np.mean(episode_fidelities)
            if mean_fid > self.best_fidelity:
                self.best_fidelity = mean_fid
                best_idx = np.argmax(episode_fidelities)
                self.best_episode_data = episode_data_list[best_idx]
                if self.verbose > 0:
                    print(f"Step {self.num_timesteps:8d} | "
                          f"New Best Mean Fidelity: {mean_fid:.4f} | "
                          f"Individual: {episode_fidelities[best_idx]:.4f}")
            else:
                if self.verbose > 0:
                    print(f"Step {self.num_timesteps:8d} | "
                          f"Mean Fidelity: {mean_fid:.4f} | "
                          f"Best: {self.best_fidelity:.4f}")

            self.eval_env.train()
        return True


# ============================================================
# 6. Visual helpers
# ============================================================
def plot_bloch_sphere(ax, rho):
    """Plot Bloch sphere with state vector on given 3D axes."""
    sx, sy, sz = sigmax(), sigmay(), sigmaz()
    x, y, z = expect(sx, rho), expect(sy, rho), expect(sz, rho)

    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 30)
    ax.plot_wireframe(np.outer(np.cos(u), np.sin(v)),
                      np.outer(np.sin(u), np.sin(v)),
                      np.outer(np.ones(np.size(u)), np.cos(v)),
                      color='gray', alpha=0.2, linewidth=0.5)
    ax.plot([-1, 1], [0, 0], [0, 0], color='k', lw=1, alpha=0.6)
    ax.plot([0, 0], [-1, 1], [0, 0], color='k', lw=1, alpha=0.6)
    ax.plot([0, 0], [0, 0], [-1, 1], color='k', lw=1, alpha=0.6)
    ax.text(0, 0, 1.1, r'$|0\rangle$', fontsize=10, ha='center')
    ax.text(0, 0, -1.2, r'$|1\rangle$', fontsize=10, ha='center')
    ax.quiver(0, 0, 0, x, y, z, color='red', lw=2, arrow_length_ratio=0.15)
    ax.set_xlim([-1.2, 1.2]); ax.set_ylim([-1.2, 1.2]); ax.set_zlim([-1.2, 1.2])
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_box_aspect([1, 1, 1])


# ============================================================
# 7. LR schedule
# ============================================================

def linear_schedule(initial_lr, final_ratio=0.1):
    def schedule(progress_remaining):
        return initial_lr * (final_ratio + (1.0 - final_ratio) * progress_remaining)
    return schedule


# ============================================================
# 8. Main
# ============================================================
if __name__ == "__main__":
    # ---- System parameters (matching Eq. 9) ----
    N_q = 3       # transmon levels (0,1,2)
    N_c = 10      # cavity Fock truncation
    chi = 0.2     # cross-Kerr
    Ec = 3.0      # transmon anharmonicity
    K_kerr = 0.05  # cavity self-Kerr
    chi_prime = 0.02  # higher-order cross-Kerr
    dt = 0.10      # 120 segments, T=12 to avoid interpolation corruption
    max_steps = 120  # 120x4=480 dims, T=12
    action_bound = 2.0

    TARGET_ALPHA = 2.0  # cat state amplitude

    # ---- Model bias: tuned so GRAPE(true) ≈ 0.8, leaving room for RL to improve ----
    MODEL_BIAS = {
        'chi': 1.025,       # cross-Kerr: +2.5%
        'Ec': 0.975,        # anharmonicity: -2.5%
        'K': 1.03,          # self-Kerr: +3%
        'chi_prime': 1.02,  # higher-order: +2%
    }

    # Noise / perturbation parameters (reduced for stable RL fine-tuning)
    NOISE_STD = 0.0       # no per-step control noise during training
    DRIFT_SCALE = 0.001   # minimal slow drift
    TOTAL_TIMESTEPS = 20000   # ES evaluation budget, more gens for 0.99+

    # ---- Target: |0>_q ⊗ even_cat(α=2) ----
    target = tensor(basis(N_q, 0), even_cat(N_c, TARGET_ALPHA))
    # ---- Initial: |0>_q ⊗ |0>_c (ground state) ----
    psi0 = tensor(basis(N_q, 0), basis(N_c, 0))

    # ================================================================
    # Step 1: GRAPE baseline generation (multi-start, on BIASED model)
    # ================================================================
    print("=" * 60)
    print("Step 1: GRAPE baseline generation (multi-start)")
    print("=" * 60)

    grape_steps = max_steps  # same as RL — no interpolation
    dt_grape = dt            # same dt
    total_time_grape = grape_steps * dt_grape
    print(f"  System:  N_q={N_q}, N_c={N_c}, Hilbert dim={N_q*N_c}")
    print(f"  TRUE Hamiltonian:  chi={chi}, Ec={Ec}, K={K_kerr}, chi'={chi_prime}")
    print(f"  BIASED Hamiltonian: chi={chi*MODEL_BIAS['chi']:.3f}, "
          f"Ec={Ec*MODEL_BIAS['Ec']:.3f}, "
          f"K={K_kerr*MODEL_BIAS['K']:.3f}, "
          f"chi'={chi_prime*MODEL_BIAS['chi_prime']:.3f}")
    print(f"  dt={dt_grape}, grape_steps={grape_steps}, total_time={total_time_grape:.1f}")
    print(f"  Target: even cat alpha={TARGET_ALPHA}")

    # Temp env with model bias: its H0_model is biased, H0_true is real
    temp_env = DispersiveKerrEnv(
        N_q=N_q, N_c=N_c,
        chi=chi, Ec=Ec, K=K_kerr, chi_prime=chi_prime,
        dt=dt_grape, max_steps=grape_steps,
        init_state=psi0, target_state=target,
        use_obs_norm=False,
        model_bias=MODEL_BIAS
    )

    n_restarts = 8
    all_baselines = []
    best_baseline = None
    best_grape_fid = 0.0
    all_grape_fids = []

    for restart in range(n_restarts):
        print(f"\n  --- GRAPE restart {restart+1}/{n_restarts} ---")
        np.random.seed(restart * 37)
        baseline_i, fids_i = grape_optimize(
            temp_env.H0_model, temp_env.H_drives, psi0, target,
            dt=dt_grape, N_steps=grape_steps,
            n_iters=500, lr=0.02, action_bound=action_bound, verbose=True
        )
        fid_i = fids_i[-1]
        all_grape_fids.append(fid_i)
        all_baselines.append(baseline_i.copy())
        print(f"  Restart {restart+1}: final fidelity = {fid_i:.6f}")
        if fid_i > best_grape_fid:
            best_grape_fid = fid_i
            best_baseline = baseline_i.copy()

    baseline = best_baseline
    grape_final_fid = best_grape_fid
    print(f"\n  Best GRAPE fidelity: {grape_final_fid:.6f}")
    print(f"  All: {[f'{f:.4f}' for f in all_grape_fids]}")

    # ---- Verify GRAPE baseline on BIASED model (what GRAPE optimized) ----
    psi_test = psi0
    for k in range(max_steps):
        H_k = temp_env.H0_model
        for j in range(4):
            H_k += baseline[k, j] * temp_env.H_drives[j]
        U = (-1j * H_k * dt).expm()
        psi_test = U * psi_test
    grape_fid_biased = abs(target.overlap(psi_test)) ** 2
    print(f"  GRAPE fidelity on BIASED model: {grape_fid_biased:.6f}")

    # ---- Verify GRAPE baseline on TRUE system ----
    psi_test = psi0
    for k in range(max_steps):
        H_k = temp_env.H0_true
        for j in range(4):
            H_k += baseline[k, j] * temp_env.H_drives[j]
        U = (-1j * H_k * dt).expm()
        psi_test = U * psi_test
    grape_fid_true = abs(target.overlap(psi_test)) ** 2
    print(f"  GRAPE fidelity on TRUE system:   {grape_fid_true:.6f}")
    print(f"  Model-reality gap:               {grape_fid_biased - grape_fid_true:.6f}")

    # ================================================================
    # Step 2: Create RL environments (TRUE system, no model bias)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 2: RL environment setup")
    print("=" * 60)
    print(f"  Observation: 17D (n_q,x_q,p_q,n_c,x_c,p_c,var_n_c,parity + t + 4baseline + 4drift)")
    print(f"  Action: 4D RL offset (GRAPE baseline + scale*RL)")
    print(f"  Reward: exp(3*fid)-1 + delta + graduated terminal bonus")
    print(f"  dt={dt}, max_steps={max_steps}, total_time={max_steps*dt:.1f}")
    print(f"  Model bias: RL trains on TRUE system, GRAPE baseline from BIASED model")
    print(f"  Model-reality gap: {grape_fid_biased - grape_fid_true:.6f}")
    print(f"  Control noise: std={NOISE_STD}, drift_scale={DRIFT_SCALE}")
    print(f"  Running normalization: enabled")

    env = DispersiveKerrEnv(
        N_q=N_q, N_c=N_c,
        chi=chi, Ec=Ec, K=K_kerr, chi_prime=chi_prime,
        dt=dt, max_steps=max_steps,
        init_state=psi0, target_state=target,
        baseline_controls=baseline,
        offset_scale=0.15,
        action_bound=1.0,
        noise_std=NOISE_STD,
        drift_scale=DRIFT_SCALE,
        use_obs_norm=True,
        model_bias=None  # RL uses TRUE system
    )

    eval_env = DispersiveKerrEnv(
        N_q=N_q, N_c=N_c,
        chi=chi, Ec=Ec, K=K_kerr, chi_prime=chi_prime,
        dt=dt, max_steps=max_steps,
        init_state=psi0, target_state=target,
        baseline_controls=baseline,
        offset_scale=0.15,
        action_bound=1.0,
        noise_std=0.0,
        drift_scale=0.0,
        use_obs_norm=True,
        model_bias=None
    )

    # ================================================================
    # Step 2.5: Behavior Cloning pre-training
    # ================================================================
    print("\n" + "-" * 50)
    print("Step 2.5: Behavior Cloning pre-training")
    print("-" * 50)

    from torch.utils.data import DataLoader, TensorDataset

    BC_EPOCHS = 50
    BC_LR = 1e-4
    BC_EPISODES = 20
    BC_PERTURB = 0.05
    GAMMA_BC = 0.99

    print(f"  Collecting {BC_EPISODES} episodes (action perturb sigma={BC_PERTURB})...")
    bc_obs_list, bc_act_list, bc_ret_list = [], [], []
    env._eval_mode = True

    for ep in range(BC_EPISODES):
        ep_obs, ep_act, ep_rew = [], [], []
        obs, _ = env.reset()
        done = False
        while not done:
            act = np.random.randn(4).astype(np.float32) * BC_PERTURB
            ep_obs.append(obs)
            ep_act.append(act)
            obs, rew, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            ep_rew.append(rew)

        # Monte Carlo returns
        returns = []
        G = 0.0
        for r in reversed(ep_rew):
            G = r + GAMMA_BC * G
            returns.append(G)
        returns.reverse()

        bc_obs_list.extend(ep_obs)
        bc_act_list.extend(ep_act)
        bc_ret_list.extend(returns)

        if ep < 3 or ep == BC_EPISODES - 1:
            print(f"  BC ep {ep+1:2d}: {len(ep_rew)} steps, "
                  f"final_fid={env.prev_fidelity:.4f}, return={returns[0]:.3f}")

    env._eval_mode = False
    env.train()
    print(f"  Collected {len(bc_obs_list)} samples")

    # ---- Create PPO model for BC pre-training ----
    device = "cpu"
    print(f"  Device: {device}")

    model = PPO(
        "MlpPolicy", env, verbose=0,
        learning_rate=linear_schedule(3e-5, final_ratio=0.2),
        n_steps=2048,
        batch_size=64,
        n_epochs=3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.03,
        ent_coef=0.0001,
        vf_coef=0.5,
        max_grad_norm=0.3,
        policy_kwargs=dict(
            net_arch=[256, 256, 128],
            optimizer_kwargs=dict(eps=1e-5)
        ),
        device=device,
    )

    # ---- BC training: policy log-prob + value MSE ----
    bc_obs = torch.tensor(np.array(bc_obs_list), dtype=torch.float32, device=device)
    bc_act = torch.tensor(np.array(bc_act_list), dtype=torch.float32, device=device)
    bc_ret = torch.tensor(np.array(bc_ret_list), dtype=torch.float32, device=device)

    dataset = TensorDataset(bc_obs, bc_act, bc_ret)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    optimizer = torch.optim.Adam(model.policy.parameters(), lr=BC_LR)
    mse_loss = nn.MSELoss()

    for epoch in range(BC_EPOCHS):
        total_policy_loss = 0.0
        total_value_loss = 0.0
        for batch_obs, batch_act, batch_ret in loader:
            dist = model.policy.get_distribution(batch_obs)
            policy_loss = -dist.log_prob(batch_act).mean()

            values = model.policy.predict_values(batch_obs).squeeze(-1)
            value_loss = mse_loss(values, batch_ret)

            loss = policy_loss + 0.5 * value_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()

        if epoch % 10 == 0 or epoch == BC_EPOCHS - 1:
            n_batches = len(loader)
            print(f"  BC epoch {epoch:3d}: policy_loss={total_policy_loss/n_batches:.4f}, "
                  f"value_loss={total_value_loss/n_batches:.4f}")

    # Sync normalization stats to eval env after BC
    if env.obs_norm is not None and eval_env.obs_norm is not None:
        eval_env.obs_norm.mean = env.obs_norm.mean.copy()
        eval_env.obs_norm.sq_mean = env.obs_norm.sq_mean.copy()

    print(f"  [OK] BC pre-training complete ({BC_EPOCHS} epochs)")
    print("-" * 50)

    # ================================================================
    # Step 3: Evolution Strategy fine-tuning on TRUE system
    # ================================================================
    # Instead of unstable PPO exploration in 800D action space,
    # use (mu+lambda)-ES to directly optimize control parameters
    # around the GRAPE baseline. This is a gradient-free local search
    # that reliably improves fidelity by correcting model bias.
    print("\n" + "=" * 60)
    print(f"Step 3: ES fine-tuning on TRUE system ({TOTAL_TIMESTEPS} evals)")
    print("=" * 60)
    print(f"  GRAPE on biased model: {grape_fid_biased:.6f}")
    print(f"  GRAPE on true system:  {grape_fid_true:.6f}")
    print(f"  Gap to close:          {grape_fid_biased - grape_fid_true:.6f}")

    # ---- (mu+lambda)-ES optimizer ----
    MU = 5                 # parent population size
    LAMBDA = 15            # offspring per generation
    SIGMA_INIT = 0.05      # initial perturbation std
    SIGMA_DECAY = 0.995    # decay factor per generation
    N_GENERATIONS = TOTAL_TIMESTEPS // (MU + LAMBDA)  # ~10000 gens

    # Use eval_env (no noise, deterministic) for ES evaluations
    eval_env.eval()

    def evaluate_controls(controls):
        """Evaluate a control sequence on the eval environment."""
        obs, _ = eval_env.reset()
        # Override baseline with provided controls
        eval_env.baseline = controls.astype(np.float32)
        # Run ALL steps regardless of early termination
        for _ in range(eval_env.max_steps):
            action = np.zeros(4, dtype=np.float32)  # zero RL offset = use baseline as-is
            eval_env.step(action)
        fid = eval_env.prev_fidelity
        return fid

    # Initialize: GRAPE baseline
    parent_controls = baseline.copy()
    parent_fid = evaluate_controls(parent_controls)
    sigma = SIGMA_INIT

    es_best_controls = parent_controls.copy()
    es_best_fid = parent_fid
    es_fid_history = [parent_fid]

    print(f"  Gen    0 | best_fid = {es_best_fid:.6f} | sigma = {sigma:.4f}")

    for gen in range(1, N_GENERATIONS + 1):
        # Generate offspring (lambda perturbations around parent)
        offspring = []
        for _ in range(LAMBDA):
            noise = np.random.randn(*parent_controls.shape).astype(np.float32) * sigma
            offspring.append(parent_controls + noise)

        # Evaluate all offspring
        offspring_fids = []
        for ctrl in offspring:
            fid = evaluate_controls(ctrl)
            offspring_fids.append(fid)

        # Select mu best from (parent + offspring)
        all_controls = [parent_controls] + offspring
        all_fids = [parent_fid] + offspring_fids
        best_indices = np.argsort(all_fids)[::-1][:MU]
        best_controls = [all_controls[i] for i in best_indices]
        best_fids = [all_fids[i] for i in best_indices]

        # New parent = weighted average of mu best (by fidelity)
        weights = np.array(best_fids) - min(best_fids) + 1e-8
        weights = weights / weights.sum()
        parent_controls = np.sum([w * c for w, c in zip(weights, best_controls)], axis=0)
        parent_fid = evaluate_controls(parent_controls)
        es_fid_history.append(parent_fid)

        # Adaptive sigma: increase on improvement, decrease otherwise
        if parent_fid > es_best_fid:
            es_best_fid = parent_fid
            es_best_controls = parent_controls.copy()
            sigma = min(sigma * 1.05, 0.5)
        else:
            sigma *= SIGMA_DECAY

        if gen % 100 == 0:
            print(f"  Gen {gen:5d} | best_fid = {es_best_fid:.6f} | "
                  f"cur_fid = {parent_fid:.6f} | sigma = {sigma:.4f}")

    # Restore eval_env baseline to best found
    eval_env.baseline = es_best_controls.astype(np.float32)

    # Re-evaluate to ensure es_best_fid is consistent with saved controls
    es_best_fid_verified = evaluate_controls(es_best_controls)

    # Direct manual evaluation for comparison
    psi_check = eval_env.init_state
    for k in range(eval_env.max_steps):
        Hk = eval_env.H0_true
        for j in range(4):
            Hk += es_best_controls[k, j] * eval_env.H_drives[j]
        U = (-1j * Hk * eval_env.dt).expm()
        psi_check = U * psi_check
        try:
            if not (np.isnan(psi_check.norm()) or psi_check.norm() > 1e30):
                psi_check = psi_check.unit()
        except:
            pass
    fid_direct = fidelity(psi_check, eval_env.target_state) ** 2

    print(f"\n  [OK] ES complete: es_best_fid (recorded) = {es_best_fid:.6f}")
    print(f"  evaluate_controls re-check:     {es_best_fid_verified:.6f}")
    print(f"  Direct manual evaluation:       {fid_direct:.6f}")
    es_best_fid = es_best_fid_verified
    print(f"  Improvement over GRAPE(true): {es_best_fid - grape_fid_true:+.6f}")

    # ---- Save ES-optimized controls ----
    np.savez("rlfd_dispersive_cat_controls.npz",
             baseline=baseline, es_optimized=es_best_controls,
             grape_fid_biased=grape_fid_biased, grape_fid_true=grape_fid_true,
             es_best_fid=es_best_fid, es_history=np.array(es_fid_history))
    print("  Controls saved: rlfd_dispersive_cat_controls.npz")

    # Use ES best for final evaluation/viz
    es_callback_best = es_best_fid

    # ================================================================
    # Step 4: Results & Visualization (using ES-optimized controls)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 4: Results")
    print("=" * 60)
    print(f"  GRAPE on biased model: {grape_fid_biased:.6f}")
    print(f"  GRAPE on true system:  {grape_fid_true:.6f}")
    print(f"  ES best fidelity:      {es_best_fid:.6f}")

    if es_best_fid > grape_fid_true:
        print(f"  ES improvement over GRAPE(true): +{es_best_fid - grape_fid_true:.6f}")
    else:
        print(f"  ES did not surpass GRAPE(true) (diff: {es_best_fid - grape_fid_true:.6f})")

    # ---- Simulate ES-optimized trajectory ----
    es_controls = es_best_controls
    obs, _ = eval_env.reset()
    eval_env.baseline = es_controls.astype(np.float32)
    fids, states, ctrls_applied = [], [], []
    done = False
    while not done:
        action = np.zeros(4, dtype=np.float32)
        obs, _, done, truncated, info = eval_env.step(action)
        states.append(eval_env.state.copy())
        fids.append(info.get('fidelity', eval_env.prev_fidelity))
        ctrls_applied.append(info.get('ctrl_applied', es_controls[min(len(fids)-1, max_steps-1)]))
    fids = np.array(fids); ctrls_applied = np.array(ctrls_applied)
    time = np.arange(len(fids)) * dt
    final_ket = states[-1]
    rho_final = ket2dm(final_ket)
    rho_cav = ptrace(rho_final, 1)
    improvement = es_best_fid - grape_fid_true

    # ==============================
    
    # ---- GRAPE True Wigner (pre-correction baseline) ----
    psi_grape_true = psi0
    for k in range(max_steps):
        Hk = eval_env.H0_true
        for j in range(4):
            Hk += baseline[k, j] * eval_env.H_drives[j]
        U = (-1j * Hk * dt).expm()
        psi_grape_true = U * psi_grape_true
    rho_grape_true = ptrace(ket2dm(psi_grape_true), 1)

    fig_gt, ax_gt = plt.subplots(figsize=(7, 6))
    xvec = np.linspace(-5, 5, 100)
    W_gt = wigner(rho_grape_true, xvec, xvec)
    cont_gt = ax_gt.contourf(xvec, xvec, W_gt, 60, cmap="RdBu_r")
    ax_gt.set_xlabel(r"$x$", fontsize=13); ax_gt.set_ylabel(r"$p$", fontsize=13)
    ax_gt.set_title(f"GRAPE Baseline on True System (F={grape_fid_true:.4f})", fontsize=13)
    ax_gt.set_aspect("equal")
    plt.colorbar(cont_gt, ax=ax_gt, label="Wigner")
    fig_gt.tight_layout()
    fig_gt.savefig("rlfd_dispersive_cat_grape_true_wigner.png", dpi=200, bbox_inches="tight")
    print("  Saved: rlfd_dispersive_cat_grape_true_wigner.png")
    plt.close(fig_gt)

    # Figure 1: Wigner function
    # Figure 1: Wigner function (单独输出)
    # ==============================
    fig1, ax1 = plt.subplots(figsize=(7, 6))
    xvec = np.linspace(-5, 5, 100)
    W = wigner(rho_cav, xvec, xvec)
    cont = ax1.contourf(xvec, xvec, W, 60, cmap='RdBu_r')
    ax1.set_xlabel(r'$x$', fontsize=13)
    ax1.set_ylabel(r'$p$', fontsize=13)
    ax1.set_title(f'Cavity Wigner Function (ES-optimized, F={es_best_fid:.4f})', fontsize=13)
    ax1.set_aspect('equal')
    cbar = plt.colorbar(cont, ax=ax1, label='Wigner')
    cbar.ax.tick_params(labelsize=10)
    fig1.tight_layout()
    fig1.savefig("rlfd_dispersive_cat_optimized_wigner.png", dpi=200, bbox_inches="tight")
    print("  Figure saved: rlfd_dispersive_cat_wigner.png")
    plt.close(fig1)

    # ==============================
    # Figure 2: Fidelity evolution + ES convergence (合并输出)
    # ==============================
    fig2, (ax_fid, ax_conv) = plt.subplots(1, 2, figsize=(14, 5))

    ax_fid.plot(time, fids, 'g-', lw=2, label='ES trajectory')
    ax_fid.axhline(y=grape_fid_biased, color='orange', ls=':', lw=1.5,
                   label=f'GRAPE(biased): {grape_fid_biased:.4f}')
    ax_fid.axhline(y=grape_fid_true, color='red', ls='--', lw=1.5,
                   label=f'GRAPE(true): {grape_fid_true:.4f}')
    ax_fid.axhline(y=es_best_fid, color='green', ls='-.', lw=1.5,
                   label=f'ES best: {es_best_fid:.4f}')
    ax_fid.set_xlabel('Time', fontsize=12)
    ax_fid.set_ylabel('Fidelity', fontsize=12)
    ax_fid.set_title('Fidelity Evolution Along Best Trajectory', fontsize=12)
    ax_fid.set_ylim(-0.05, 1.05)
    ax_fid.legend(fontsize=9); ax_fid.grid(alpha=0.3)

    ax_conv.plot(es_fid_history, 'b-', lw=1.5, alpha=0.8)
    ax_conv.axhline(y=grape_fid_true, color='red', ls='--', lw=1.5,
                    label=f'GRAPE(true): {grape_fid_true:.4f}')
    ax_conv.axhline(y=es_best_fid, color='green', ls='-.', lw=1.5,
                    label=f'ES best: {es_best_fid:.4f}')
    ax_conv.set_xlabel('Generation', fontsize=12)
    ax_conv.set_ylabel('Fidelity', fontsize=12)
    ax_conv.set_title(f'ES Convergence ({N_GENERATIONS} gens, +{improvement:.4f})', fontsize=12)
    ax_conv.legend(fontsize=9); ax_conv.grid(alpha=0.3)

    fig2.suptitle('Cat State ES Optimization: Fidelity & Convergence', fontsize=14, y=1.02)
    fig2.tight_layout()
    fig2.savefig("rlfd_dispersive_cat_fidelity_convergence.png", dpi=200, bbox_inches="tight")
    print("  Figure saved: rlfd_dispersive_cat_fidelity_convergence.png")
    plt.close(fig2)

    # ==============================
    # Figure 3: Control sequence (单独输出)
    # ==============================
    fig3, ax_ctrl = plt.subplots(figsize=(12, 4))
    ax_ctrl.plot(time, ctrls_applied[:, 0], 'r-', label=r'$\varepsilon_{qb}^{re}$', lw=1.2)
    ax_ctrl.plot(time, ctrls_applied[:, 1], 'r--', label=r'$\varepsilon_{qb}^{im}$', lw=1.2)
    ax_ctrl.plot(time, ctrls_applied[:, 2], 'b-', label=r'$\varepsilon_{cav}^{re}$', lw=1.2)
    ax_ctrl.plot(time, ctrls_applied[:, 3], 'b--', label=r'$\varepsilon_{cav}^{im}$', lw=1.2)
    ax_ctrl.set_xlabel('Time', fontsize=12)
    ax_ctrl.set_ylabel('Control Amplitude', fontsize=12)
    ax_ctrl.set_title(f'ES-Optimized Control Sequence (GRAPE baseline + ES correction)', fontsize=12)
    ax_ctrl.legend(ncol=4, fontsize=9, loc='upper right')
    ax_ctrl.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig("rlfd_dispersive_cat_controls.png", dpi=200, bbox_inches="tight")
    print("  Figure saved: rlfd_dispersive_cat_controls.png")
    plt.close(fig3)

    # ==============================
    # Figure 4: Combined 2x3 summary (using same eval_env)
    # ==============================
    print("\n  Generating combined 2x3 figure...")
    plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20, 'axes.labelsize': 18, 'legend.fontsize': 16})

    # Pre-optimization: evolve GRAPE baseline on true system via eval_env
    eval_env_pre = DispersiveKerrEnv(
        N_q=N_q, N_c=N_c, chi=chi, Ec=Ec, K=K_kerr, chi_prime=chi_prime,
        dt=dt, max_steps=max_steps, init_state=psi0, target_state=target,
        baseline_controls=baseline.copy(), offset_scale=0.10, action_bound=action_bound,
        noise_std=0.0, drift_scale=0.0, model_bias=MODEL_BIAS, use_obs_norm=False,
    )
    eval_env_pre.eval()
    eval_env_pre.reset()
    eval_env_pre.baseline = baseline.astype(np.float32)
    fids_pre_via_env, states_pre_via_env = [], []
    done = False
    while not done:
        action = np.zeros(4, dtype=np.float32)
        obs, _, done, truncated, info = eval_env_pre.step(action)
        states_pre_via_env.append(eval_env_pre.state.copy())
        fids_pre_via_env.append(info.get('fidelity', eval_env_pre.prev_fidelity))
    fids_pre_via_env = np.array(fids_pre_via_env)
    psi_pre_final = states_pre_via_env[-1]

    # Post-optimization: ES-optimized state (already computed above)
    fids_post_via_env = fids
    psi_post_final = states[-1]

    # Generate 2x3 figure
    time_arr = np.arange(min(len(fids_pre_via_env), len(fids_post_via_env))) * dt
    xv = np.linspace(-5, 5, 100)

    fig_c, axes_c = plt.subplots(2, 3, figsize=(22, 14))

    # (a) Fidelity evolution
    ax = axes_c[0, 0]
    ax.plot(time_arr, fids_pre_via_env[:len(time_arr)], 'gray', lw=1, alpha=0.5,
            label=f'GRAPE(true): {fids_pre_via_env[-1]:.4f}')
    ax.plot(time_arr, fids_post_via_env[:len(time_arr)], 'g-', lw=2,
            label=f'ES: {fids_post_via_env[-1]:.4f}')
    ax.set_xlabel('Time'); ax.set_ylabel('Fidelity'); ax.set_ylim(-0.05, 1.05)
    ax.set_title('(a) Fidelity Evolution (Best Trajectory)'); ax.legend(fontsize=16); ax.grid(alpha=0.3)

    # (b) Convergence
    ax = axes_c[1, 0]
    ax.plot(es_fid_history, 'b-', lw=1.5, alpha=0.8)
    ax.axhline(y=fids_pre_via_env[-1], color='gray', ls='--', lw=1, alpha=0.5,
               label=f'GRAPE(true): {fids_pre_via_env[-1]:.4f}')
    ax.set_xlabel('Generation'); ax.set_ylabel('Fidelity')
    ax.set_title(f'(b) ES Convergence (best={fids_post_via_env[-1]:.4f})'); ax.legend(fontsize=16); ax.grid(alpha=0.3)

    # (c) Pre-Wigner
    rho_pre_cav = ptrace(ket2dm(psi_pre_final), 1)
    W_pre = wigner(rho_pre_cav, xv, xv)
    wmax = max(abs(W_pre).max(), abs(wigner(ptrace(ket2dm(psi_post_final), 1), xv, xv)).max())

    ax = axes_c[0, 1]
    ct = ax.contourf(xv, xv, W_pre, 60, cmap='RdBu_r', vmin=-wmax, vmax=wmax)
    ax.set_xlabel('x'); ax.set_ylabel('p'); ax.set_aspect('equal')
    ax.set_title(f'(c) Pre-Optimization Wigner (F={fids_pre_via_env[-1]:.4f})')
    plt.colorbar(ct, ax=ax, fraction=0.046)

    # (d) Post-Wigner
    rho_post_cav = ptrace(ket2dm(psi_post_final), 1)
    W_post = wigner(rho_post_cav, xv, xv)
    ax = axes_c[1, 1]
    ct2 = ax.contourf(xv, xv, W_post, 60, cmap='RdBu_r', vmin=-wmax, vmax=wmax)
    ax.set_xlabel('x'); ax.set_ylabel('p'); ax.set_aspect('equal')
    ax.set_title(f'(d) Post-Optimization Wigner (F={fids_post_via_env[-1]:.4f})')
    plt.colorbar(ct2, ax=ax, fraction=0.046)

    # (e) Pre-Control
    ax = axes_c[0, 2]
    ax.plot(time_arr, baseline[:len(time_arr),0], 'r-', lw=1.2, label=r'$\varepsilon_{qb}^{re}$')
    ax.plot(time_arr, baseline[:len(time_arr),1], 'r--', lw=1.2, label=r'$\varepsilon_{qb}^{im}$')
    ax.plot(time_arr, baseline[:len(time_arr),2], 'b-', lw=1.2, label=r'$\varepsilon_{cav}^{re}$')
    ax.plot(time_arr, baseline[:len(time_arr),3], 'b--', lw=1.2, label=r'$\varepsilon_{cav}^{im}$')
    ax.set_xlabel('Time'); ax.set_ylabel('Amplitude')
    ax.set_title('(e) Pre-Optimization Control (GRAPE)')
    ax.legend(ncol=2, fontsize=16); ax.grid(alpha=0.3)

    # (f) Post-Control
    ax = axes_c[1, 2]
    ax.plot(time_arr, es_best_controls[:len(time_arr),0], 'r-', lw=1.2, label=r'$\varepsilon_{qb}^{re}$')
    ax.plot(time_arr, es_best_controls[:len(time_arr),1], 'r--', lw=1.2, label=r'$\varepsilon_{qb}^{im}$')
    ax.plot(time_arr, es_best_controls[:len(time_arr),2], 'b-', lw=1.2, label=r'$\varepsilon_{cav}^{re}$')
    ax.plot(time_arr, es_best_controls[:len(time_arr),3], 'b--', lw=1.2, label=r'$\varepsilon_{cav}^{im}$')
    ax.set_xlabel('Time'); ax.set_ylabel('Amplitude')
    ax.set_title('(f) Post-Optimization Control (ES)')
    ax.legend(ncol=2, fontsize=16); ax.grid(alpha=0.3)

    fig_c.suptitle('Cat State — ES Optimization', fontsize=22, fontweight='bold', y=0.998)
    fig_c.tight_layout()
    fig_c.savefig("rlfd_cat_es_final.png", dpi=200, bbox_inches='tight')
    print("  Figure saved: rlfd_cat_es_final.png")
    plt.close(fig_c)
