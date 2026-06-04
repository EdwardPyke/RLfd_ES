"""
Full-sequence PPO with GRAPE + BC pre-training.
Action = entire control sequence (400 dims), 1-step episode.
GRAPE→BC warm-start → PPO fine-tune.
"""
import numpy as np
import matplotlib.pyplot as plt
from qutip import *
import torch, torch.nn as nn, gymnasium as gym

# ===== Reproducibility Seeds =====
np.random.seed(42)
torch.manual_seed(42)
import random
random.seed(42)
# ================================

from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

np.random.seed(42); torch.manual_seed(42); import random; random.seed(42)


def even_cat(N, alpha):
    cp, cm = coherent(N, alpha), coherent(N, -alpha)
    return (cp + cm).unit()


def grape_optimize(H0, H_drives, psi0, target, dt, N_steps,
                   n_iters=500, lr=0.02, action_bound=2.0, verbose=True):
    n_ctrls = len(H_drives)
    controls = np.random.randn(N_steps, n_ctrls) * 0.05
    best_controls, best_fid = controls.copy(), 0.0
    m = np.zeros_like(controls); v = np.zeros_like(controls)
    for iteration in range(n_iters):
        psi = psi0; states, U_list = [psi], []
        for k in range(N_steps):
            H_k = H0 + sum(controls[k, j] * H_drives[j] for j in range(n_ctrls))
            U = (-1j * H_k * dt).expm(); psi = U * psi
            U_list.append(U); states.append(psi)
        overlap = target.overlap(psi); fid = abs(overlap)**2
        if fid > best_fid: best_fid = fid; best_controls = controls.copy()
        if verbose and iteration % 100 == 0:
            print(f"  GRAPE iter {iteration:4d}: fidelity = {fid:.6f}")
        if fid > 0.9999: break
        chi = target * overlap.conjugate()
        gradient = np.zeros((N_steps, n_ctrls))
        for k in range(N_steps-1, -1, -1):
            for j in range(n_ctrls):
                result = chi.dag() * H_drives[j] * states[k+1]
                gradient[k, j] = -2*dt*(result if isinstance(result,complex) else result.full()[0,0]).imag
            chi = U_list[k].dag() * chi
        m = 0.9*m + 0.1*gradient; v = 0.999*v + 0.001*gradient**2
        controls += lr * (m/(1-0.9**(iteration+1))) / (np.sqrt(v/(1-0.999**(iteration+1)))+1e-8)
        controls = np.clip(controls, -action_bound, action_bound)
    if verbose: print(f"  GRAPE finished: best_fid = {best_fid:.6f}")
    return best_controls, best_fid


class RunningNorm:
    def __init__(self, shape, eps=1e-8, momentum=0.001):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.sq_mean = np.ones(shape, dtype=np.float32)
        self.eps, self.momentum = eps, momentum
    def update(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.mean += self.momentum*(x-self.mean); self.sq_mean += self.momentum*(x**2-self.sq_mean)
    def normalize(self, x):
        x = np.asarray(x, dtype=np.float32)
        return (x-self.mean)/np.sqrt(np.maximum(self.sq_mean-self.mean**2,1e-8)+self.eps)


class DispersiveKerrEnv(gym.Env):
    def __init__(self, N_q=3, N_c=10, chi=0.2, Ec=3.0, K=0.05, chi_prime=0.02,
                 dt=0.12, max_steps=100, init_state=None, target_state=None,
                 baseline_controls=None, offset_scale=0.10, action_bound=2.0,
                 model_bias=None):
        super().__init__()
        self.dt, self.max_steps = dt, max_steps
        self.N_q, self.N_c = N_q, N_c
        self.action_bound = action_bound
        self.offset_scale = offset_scale
        self.model_bias = model_bias
        self.action_dim = max_steps * 4

        if baseline_controls is None:
            self.baseline = np.zeros(max_steps*4, dtype=np.float32)
        else:
            self.baseline = baseline_controls.astype(np.float32).flatten()

        b_op, a_op = destroy(N_q), destroy(N_c)
        self.b = tensor(b_op, qeye(N_c)); self.a = tensor(qeye(N_q), a_op)
        n_q, n_c = self.b.dag()*self.b, self.a.dag()*self.a

        def build_H(ch, ec, kk, cp):
            return (ch*n_c*n_q - (ec/2)*self.b.dag()*self.b.dag()*self.b*self.b
                    + (kk/2)*self.a.dag()*self.a.dag()*self.a*self.a
                    + (cp/2)*self.a.dag()*self.a.dag()*self.a*self.a*n_q)

        self.H0_true = build_H(chi, Ec, K, chi_prime)
        if model_bias is not None:
            self.H0_model = build_H(chi*model_bias.get('chi',1.0), Ec*model_bias.get('Ec',1.0),
                                    K*model_bias.get('K',1.0), chi_prime*model_bias.get('chi_prime',1.0))
        else:
            self.H0_model = self.H0_true
        self.H0 = self.H0_true

        self.H_qb_re = self.b+self.b.dag(); self.H_qb_im = 1j*(self.b-self.b.dag())
        self.H_cav_re = self.a+self.a.dag(); self.H_cav_im = 1j*(self.a-self.a.dag())
        self.H_drives = [self.H_qb_re, self.H_qb_im, self.H_cav_re, self.H_cav_im]

        if init_state is None: self.init_state = tensor(basis(N_q,0), basis(N_c,0))
        else: self.init_state = init_state
        if target_state is None:
            fock_t = (basis(N_c,0)+basis(N_c,4)).unit(); self.target_state = tensor(basis(N_q,0), fock_t)
        else: self.target_state = target_state

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        ctrls = (self.baseline + self.offset_scale * action).reshape(self.max_steps, 4)
        ctrls = np.clip(ctrls, -self.action_bound*2, self.action_bound*2)
        psi = self.init_state
        for k in range(self.max_steps):
            H = (self.H0 + ctrls[k,0]*self.H_qb_re + ctrls[k,1]*self.H_qb_im
                 + ctrls[k,2]*self.H_cav_re + ctrls[k,3]*self.H_cav_im)
            U = (-1j*H*self.dt).expm(); psi = U*psi
            try:
                if np.isnan(psi.norm()) or psi.norm()>1e30: return np.zeros(1,dtype=np.float32), -10.0, True, False, {}
            except: return np.zeros(1,dtype=np.float32), -10.0, True, False, {}
            psi = psi.unit()
        try: fid = fidelity(psi, self.target_state)**2
        except: fid = 0.0
        return np.zeros(1,dtype=np.float32), fid*10.0, True, False, {"fidelity": fid}


class EvalCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=2000, n_eval=3, verbose=1):
        super().__init__(verbose); self.eval_env=eval_env; self.eval_freq=eval_freq; self.n_eval=n_eval
        self.best_fidelity=0.0; self.best_seq=None; self.fid_history=[]
    def _on_step(self) -> bool:
        if self.n_calls%self.eval_freq==0:
            fids=[]; best_act=None; best_f=0
            for _ in range(self.n_eval):
                action,_=self.model.predict(np.zeros(1,dtype=np.float32),deterministic=True)
                _,_,_,_,info=self.eval_env.step(action); fids.append(info["fidelity"])
                if info["fidelity"]>best_f: best_f=info["fidelity"]; best_act=action
            mean_fid=np.mean(fids)
            self.fid_history.append(mean_fid)
            if mean_fid>self.best_fidelity:
                self.best_fidelity=mean_fid; self.best_seq=best_act
                self.model.save("rlfd_fullseq_fast_best")
                print(f"Step {self.num_timesteps:8d} | New Best: {mean_fid:.4f}")
            else: print(f"Step {self.num_timesteps:8d} | Mean: {mean_fid:.4f} | Best: {self.best_fidelity:.4f}")
        return True


if __name__ == "__main__":
    N_q, N_c = 3, 10
    chi, Ec, K_kerr, chi_prime = 0.2, 3.0, 0.05, 0.02
    dt, max_steps = 0.10, 120
    action_bound = 2.0

    MODEL_BIAS = {'chi':1.025,'Ec':0.975,'K':1.03,'chi_prime':1.02}
    fock_target = (basis(N_c,0)+basis(N_c,4)).unit(); target = tensor(basis(N_q,0),fock_target)
    psi0 = tensor(basis(N_q,0),basis(N_c,0))

    # ===== Step 1: GRAPE =====
    print("="*60)
    print("Step 1: GRAPE baseline")
    print("="*60)
    temp_env = DispersiveKerrEnv(N_q=N_q,N_c=N_c,chi=chi,Ec=Ec,K=K_kerr,chi_prime=chi_prime,
                                dt=dt,max_steps=max_steps,init_state=psi0,target_state=target,
                                model_bias=MODEL_BIAS)
    all_baselines=[]; all_grape_fids=[]; best_fid=0
    for r in range(8):
        np.random.seed(r*37)
        bl, fid = grape_optimize(temp_env.H0_model,temp_env.H_drives,psi0,target,
                                 dt=dt,N_steps=max_steps,verbose=(r<2))
        all_baselines.append(bl.flatten()); all_grape_fids.append(fid); best_fid=max(best_fid,fid)
        if r<2: print(f"  Restart {r+1}: fid={fid:.6f}")
    # Select best baseline from GRAPE restarts
    best_idx = np.argmax(all_grape_fids) if all_grape_fids else 0
    baseline = all_baselines[best_idx]

    # Verify
    psi_t = psi0
    for k in range(max_steps):
        c = baseline.reshape(max_steps,4)[k]
        Hk = temp_env.H0_true; [Hk:=Hk+c[j]*temp_env.H_drives[j] for j in range(4)]
        psi_t = (-1j*Hk*dt).expm()*psi_t
    print(f"  GRAPE(true): {abs(target.overlap(psi_t))**2:.4f}")

    # ===== Step 2: RL env =====
    print("\nStep 2: Full-seq PPO + BC")
    env = DispersiveKerrEnv(N_q=N_q,N_c=N_c,chi=chi,Ec=Ec,K=K_kerr,chi_prime=chi_prime,
                            dt=dt,max_steps=max_steps,init_state=psi0,target_state=target,
                            baseline_controls=baseline.copy(),model_bias=None)
    eval_env = DispersiveKerrEnv(N_q=N_q,N_c=N_c,chi=chi,Ec=Ec,K=K_kerr,chi_prime=chi_prime,
                                 dt=dt,max_steps=max_steps,init_state=psi0,target_state=target,
                                 baseline_controls=baseline.copy(),model_bias=None)

    callback = EvalCallback(eval_env, eval_freq=2000, n_eval=3)

    # ===== BC Pre-training (more data, more epochs) =====
    from torch.utils.data import DataLoader, TensorDataset
    bc_obs = torch.zeros(800, 1, dtype=torch.float32)
    bc_act = torch.tensor(np.stack([baseline + np.random.randn(max_steps*4).astype(np.float32)*0.05 for _ in range(800)]), dtype=torch.float32)
    bc_ret = torch.ones(800, dtype=torch.float32)*8.4

    model = PPO("MlpPolicy", env, verbose=0,
                learning_rate=3e-4, n_steps=128, batch_size=32, n_epochs=20,
                gamma=1.0, gae_lambda=1.0, clip_range=0.2, ent_coef=0.005,
                vf_coef=0.5, max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=[512,256,128]),
                device="cpu")

    loader = DataLoader(TensorDataset(bc_obs,bc_act,bc_ret),batch_size=64,shuffle=True)
    opt = torch.optim.Adam(model.policy.parameters(),lr=3e-4)
    for epoch in range(400):
        total_loss = 0
        for bo, ba, br in loader:
            dist = model.policy.get_distribution(bo)
            policy_loss = -dist.log_prob(ba).mean()
            values = model.policy.predict_values(bo).squeeze(-1)
            value_loss = nn.MSELoss()(values, br)
            loss = policy_loss + 0.5*value_loss
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        if epoch%100==0: print(f"  BC epoch {epoch}: loss={total_loss/len(loader):.4f}")
    print("  BC complete")

    # ===== PPO training (compact: fewer steps, more updates) =====
    print(f"\nStep 3: PPO fine-tuning (50k steps, n_steps=128)")
    model.learn(total_timesteps=50000, callback=callback)
    model.save("rlfd_fullseq_fast_final")
    rl_best_fid = callback.best_fidelity
    print(f"\nBest fidelity: {rl_best_fid:.4f}")

    # Compute grape_fid_true for viz labels
    psi_t = psi0
    for k in range(max_steps):
        c = baseline.reshape(max_steps, 4)[k]
        Hk = eval_env.H0_true
        Hk += c[0]*eval_env.H_qb_re + c[1]*eval_env.H_qb_im + c[2]*eval_env.H_cav_re + c[3]*eval_env.H_cav_im
        psi_t = (-1j*Hk*dt).expm()*psi_t
    grape_fid_true = abs(target.overlap(psi_t))**2

    # ===== Visualization (ES-style 3-figure output) =====
    if callback.best_seq is not None:
        _, _, _, _, info = eval_env.step(callback.best_seq)
        ctrls = (baseline + eval_env.offset_scale * callback.best_seq).reshape(max_steps, 4)
        ctrls = np.clip(ctrls, -action_bound*2, action_bound*2)

        # Re-run to get trajectory
        psi = psi0; fids_list = []
        for k in range(max_steps):
            H = (eval_env.H0_true + ctrls[k,0]*eval_env.H_qb_re + ctrls[k,1]*eval_env.H_qb_im
                 + ctrls[k,2]*eval_env.H_cav_re + ctrls[k,3]*eval_env.H_cav_im)
            U = (-1j*H*dt).expm(); psi = U*psi
            try:
                if np.isnan(psi.norm()) or psi.norm()>1e30: fids_list.append(0)
                else: psi=psi.unit(); fids_list.append(fidelity(psi,target)**2)
            except: fids_list.append(0)
        time_arr = np.arange(len(fids_list))*dt
        rho_cav = ptrace(ket2dm(psi), 1)
        improvement = rl_best_fid - grape_fid_true

        
        # ---- GRAPE True Wigner (pre-correction baseline) ----
        psi_gt = psi0
        for k in range(max_steps):
            c = baseline.reshape(max_steps, 4)[k]
            Hk = eval_env.H0_true
            Hk += c[0]*eval_env.H_qb_re + c[1]*eval_env.H_qb_im + c[2]*eval_env.H_cav_re + c[3]*eval_env.H_cav_im
            psi_gt = (-1j*Hk*dt).expm()*psi_gt
        grape_fid_true_p = abs(target.overlap(psi_gt))**2
        rho_grape_true = ptrace(ket2dm(psi_gt), 1)

        fig_gt, ax_gt = plt.subplots(figsize=(7, 6))
        xvec = np.linspace(-5, 5, 100)
        W_gt = wigner(rho_grape_true, xvec, xvec)
        cont_gt = ax_gt.contourf(xvec, xvec, W_gt, 60, cmap="RdBu_r")
        ax_gt.set_xlabel(r"$x$", fontsize=13); ax_gt.set_ylabel(r"$p$", fontsize=13)
        ax_gt.set_title(f"GRAPE Baseline on True System (F={grape_fid_true_p:.4f})", fontsize=13)
        ax_gt.set_aspect("equal")
        plt.colorbar(cont_gt, ax=ax_gt, label="Wigner")
        fig_gt.tight_layout()
        fig_gt.savefig("rlfd_fullseq_fast_fock_grape_true_wigner.png", dpi=200, bbox_inches="tight")
        print("  Saved: rlfd_fullseq_fast_fock_grape_true_wigner.png")
        plt.close(fig_gt)

        # ---- Fig 1: Wigner
        # ---- Fig 1: Wigner function (matching ES format) ----
        fig1, ax1 = plt.subplots(figsize=(7, 6))
        xvec = np.linspace(-5, 5, 100); W = wigner(rho_cav, xvec, xvec)
        cont = ax1.contourf(xvec, xvec, W, 60, cmap="RdBu_r")
        ax1.set_xlabel(r"$x$", fontsize=13); ax1.set_ylabel(r"$p$", fontsize=13)
        ax1.set_title(f"Cavity Wigner (PPO, Fock, F={rl_best_fid:.4f})", fontsize=13)
        ax1.set_aspect("equal")
        plt.colorbar(cont, ax=ax1, label="Wigner")
        fig1.tight_layout()
        fig1.savefig(f"rlfd_fullseq_fast_fock_wigner.png", dpi=200, bbox_inches="tight")
        print("  Saved: rlfd_fullseq_fast_fock_wigner.png")
        plt.close(fig1)

        # ---- Fig 2: Fidelity evolution + PPO convergence (matching ES dual-panel) ----
        fig2, (ax_fid, ax_conv) = plt.subplots(1, 2, figsize=(14, 5))

        ax_fid.plot(time_arr, fids_list, "g-", lw=2, label="PPO trajectory")
        ax_fid.axhline(y=grape_fid_true_p, color="red", ls="--", lw=1.5,
                       label=f"GRAPE(true): {grape_fid_true_p:.4f}")
        ax_fid.axhline(y=rl_best_fid, color="green", ls="-.", lw=1.5,
                       label=f"PPO best: {rl_best_fid:.4f}")
        ax_fid.set_xlabel("Time", fontsize=12); ax_fid.set_ylabel("Fidelity", fontsize=12)
        ax_fid.set_title("Fidelity Evolution", fontsize=12); ax_fid.set_ylim(-0.05, 1.05)
        ax_fid.legend(fontsize=9); ax_fid.grid(alpha=0.3)

        if len(callback.fid_history) > 0:
            eval_steps = np.arange(1, len(callback.fid_history)+1) * 2000
            ax_conv.plot(eval_steps, callback.fid_history, "b-", lw=1.5, alpha=0.8)
            ax_conv.axhline(y=grape_fid_true_p, color="red", ls="--", lw=1.5,
                            label=f"GRAPE(true): {grape_fid_true_p:.4f}")
            ax_conv.axhline(y=rl_best_fid, color="green", ls="-.", lw=1.5,
                            label=f"PPO best: {rl_best_fid:.4f}")
            ax_conv.set_xlabel("Timesteps", fontsize=12); ax_conv.set_ylabel("Fidelity", fontsize=12)
            ax_conv.set_title(f"PPO Convergence (best={rl_best_fid:.4f}, +{improvement:.4f})", fontsize=12)
            ax_conv.legend(fontsize=9); ax_conv.grid(alpha=0.3)

        fig2.suptitle("Fock State PPO Optimization", fontsize=14, y=1.02)
        fig2.tight_layout()
        fig2.savefig("rlfd_fullseq_fast_fock_fidelity_convergence.png", dpi=200, bbox_inches="tight")
        print("  Saved: " + "rlfd_fullseq_fast_fock_fidelity_convergence.png")
        plt.close(fig2)

        # ---- Fig 3: Control sequence (matching ES format) ----
        fig3, ax_ctrl = plt.subplots(figsize=(12, 4))
        ax_ctrl.plot(time_arr, ctrls[:, 0], "r-", label=r"$\varepsilon_{qb}^{re}$", lw=1.2)
        ax_ctrl.plot(time_arr, ctrls[:, 1], "r--", label=r"$\varepsilon_{qb}^{im}$", lw=1.2)
        ax_ctrl.plot(time_arr, ctrls[:, 2], "b-", label=r"$\varepsilon_{cav}^{re}$", lw=1.2)
        ax_ctrl.plot(time_arr, ctrls[:, 3], "b--", label=r"$\varepsilon_{cav}^{im}$", lw=1.2)
        ax_ctrl.set_xlabel("Time", fontsize=12); ax_ctrl.set_ylabel("Control Amplitude", fontsize=12)
        ax_ctrl.set_title("PPO-Optimized Control Sequence (Fock state)", fontsize=12)
        ax_ctrl.legend(ncol=4, fontsize=9, loc="upper right"); ax_ctrl.grid(alpha=0.3)
        fig3.tight_layout()
        fig3.savefig(f"rlfd_fullseq_fast_fock_controls.png", dpi=200, bbox_inches="tight")
        print("  Saved: rlfd_fullseq_fast_fock_controls.png")
        plt.close(fig3)

        # ==============================
        # Figure 4: Combined 2x3 summary
        # ==============================
        print("\n  Generating combined 2x3 figure...")
        plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20, 'axes.labelsize': 18, 'legend.fontsize': 16})

        # Pre-optimization fidelity trajectory (GRAPE baseline on true)
        fids_pre, psi_pre_list = [], psi0
        for k in range(max_steps):
            c = baseline.reshape(max_steps, 4)[k]
            Hk = eval_env.H0_true + c[0]*eval_env.H_qb_re + c[1]*eval_env.H_qb_im + c[2]*eval_env.H_cav_re + c[3]*eval_env.H_cav_im
            U = (-1j*Hk*dt).expm(); psi_pre_list = U*psi_pre_list
            try:
                if np.isnan(psi_pre_list.norm()) or psi_pre_list.norm()>1e30: fids_pre.append(0)
                else: psi_pre_list=psi_pre_list.unit(); fids_pre.append(fidelity(psi_pre_list,target)**2)
            except: fids_pre.append(0)
        fids_pre = np.array(fids_pre)

        time_arr2 = np.arange(max_steps)*dt
        xv2 = np.linspace(-5,5,100)

        fig_c, axes_c = plt.subplots(2, 3, figsize=(22, 14))

        # (a) Fidelity evolution
        ax=axes_c[0,0]; ax.plot(time_arr2, fids_pre, 'gray', lw=1, alpha=0.5,label=f'GRAPE(true):{fids_pre[-1]:.4f}')
        ax.plot(time_arr, fids_list, 'g-', lw=2, label=f'PPO:{fids_list[-1]:.4f}')
        ax.set_xlabel('Time'); ax.set_ylabel('Fidelity'); ax.set_ylim(-0.05,1.05)
        ax.set_title('(a) Fidelity Evolution (Best Trajectory)'); ax.legend(fontsize=16); ax.grid(alpha=0.3)

        # (b) Convergence
        ax=axes_c[1,0]
        if len(callback.fid_history)>0:
            ax.plot(np.arange(0,len(callback.fid_history)*2000,2000), callback.fid_history, 'b-', lw=1.5, alpha=0.8)
            ax.axhline(y=fids_pre[-1], color='gray', ls='--', lw=1, alpha=0.5, label=f'GRAPE(true):{fids_pre[-1]:.4f}')
            ax.set_xlabel('Timesteps'); ax.set_ylabel('Fidelity')
            ax.set_title(f'(b) PPO Convergence (best={fids_list[-1]:.4f})'); ax.legend(fontsize=16); ax.grid(alpha=0.3)

        # (c) Pre-Wigner
        W_pre = wigner(ptrace(ket2dm(psi_gt),1), xv2, xv2)
        W_post = wigner(rho_cav, xv2, xv2)
        wmax = max(abs(W_pre).max(), abs(W_post).max())

        ax=axes_c[0,1]; ct=ax.contourf(xv2,xv2,W_pre,60,cmap='RdBu_r',vmin=-wmax,vmax=wmax)
        ax.set_xlabel('x'); ax.set_ylabel('p'); ax.set_aspect('equal')
        ax.set_title(f'(c) Pre-Optimization Wigner (F={fids_pre[-1]:.4f})')
        plt.colorbar(ct, ax=ax, fraction=0.046)

        # (d) Post-Wigner
        ax=axes_c[1,1]; ct2=ax.contourf(xv2,xv2,W_post,60,cmap='RdBu_r',vmin=-wmax,vmax=wmax)
        ax.set_xlabel('x'); ax.set_ylabel('p'); ax.set_aspect('equal')
        ax.set_title(f'(d) Post-Optimization Wigner (F={fids_list[-1]:.4f})')
        plt.colorbar(ct2, ax=ax, fraction=0.046)

        # (e) Pre-Control
        ax=axes_c[0,2]
        ax.plot(time_arr2, baseline.reshape(max_steps,4)[:,0],'r-',lw=1.2,label=r'$\varepsilon_{qb}^{re}$')
        ax.plot(time_arr2, baseline.reshape(max_steps,4)[:,1],'r--',lw=1.2,label=r'$\varepsilon_{qb}^{im}$')
        ax.plot(time_arr2, baseline.reshape(max_steps,4)[:,2],'b-',lw=1.2,label=r'$\varepsilon_{cav}^{re}$')
        ax.plot(time_arr2, baseline.reshape(max_steps,4)[:,3],'b--',lw=1.2,label=r'$\varepsilon_{cav}^{im}$')
        ax.set_xlabel('Time'); ax.set_ylabel('Amplitude')
        ax.set_title('(e) Pre-Optimization Control (GRAPE)')
        ax.legend(ncol=2,fontsize=16); ax.grid(alpha=0.3)

        # (f) Post-Control
        ax=axes_c[1,2]
        ax.plot(time_arr2, ctrls[:max_steps,0],'r-',lw=1.2,label=r'$\varepsilon_{qb}^{re}$')
        ax.plot(time_arr2, ctrls[:max_steps,1],'r--',lw=1.2,label=r'$\varepsilon_{qb}^{im}$')
        ax.plot(time_arr2, ctrls[:max_steps,2],'b-',lw=1.2,label=r'$\varepsilon_{cav}^{re}$')
        ax.plot(time_arr2, ctrls[:max_steps,3],'b--',lw=1.2,label=r'$\varepsilon_{cav}^{im}$')
        ax.set_xlabel('Time'); ax.set_ylabel('Amplitude')
        ax.set_title('(f) Post-Optimization Control (PPO)')
        ax.legend(ncol=2,fontsize=16); ax.grid(alpha=0.3)

        fig_c.suptitle('Binomial Code State — PPO Optimization', fontsize=22, fontweight='bold', y=0.998)
        fig_c.tight_layout()
        fig_c.savefig("rlfd_fock_ppo_final.png", dpi=200, bbox_inches='tight')
        print("  Figure saved: rlfd_fock_ppo_final.png")
        plt.close(fig_c)
