"""SFNO B1 Causal Reversal Verification & No-LLM Closed-Form Direction Baseline.

Validates the mechanistic claim of the SFNO run's round 1 (Sb1_01 -> Sb1_02):
  - Sb1_01 uses regression write-back direction u at B1 (fixes seasonal t2m bias a1,
    but introduces a spurious hemispheric surface-pressure dipole hmsl).
  - Sb1_02 replaces u with u' (U_NEW), solved by the student via perturbation responses
    to preserve temperature correction while halving the pressure dipole side effect.

This script performs two strict held-out (2020) tests with ZERO 2020 leakage:
  1. Fit No-LLM closed-form baselines on DEV data only (2017+2018):
     - u_old_matched: Sb1_01 u scaled on dev to match Sb1_02 u' mean 1-step a1 response.
     - delta_u = u_old_matched - u_new (the removed component).
     - u_cls_2scalar: fixed no-LLM script using 4 calendar dev states (Apr/Jun/Aug/Oct 2017)
       and 16 leading PCs of B1 P1 features, solving constrained least squares purely on
       the two scalars (delta_a1, delta_hmsl) without student heuristics.
     - u_ridge_r: pure ridge-readout vector r normalized and scaled on dev to match a1 response.
  2. Held-out 2020 Evaluation:
     - Part 1 (1-step intervention): all 24 warm-half-year (Apr-Sep) 2020 starts.
       Tests u(alpha) = u_new + alpha * delta_u for alpha in [0.0, 0.25, 0.5, 0.75, 1.0],
       plus u_old_raw, u_cls_2scalar, u_ridge_r.
     - Part 2 (5-day / 20-step closed-loop rollout): 12 warm-half-year 2020 starts
       (1st & 15th of Apr-Sep) using the actual Sb1 module h += -0.08*relu(a1)*sin(lat)*v.
       Measures Day-5 a1 shift, hmsl shift, z850 hemispheric shift, and Gate-2/msl RMSE.

Candidate files are read from the directory 'wsp_cands' of paths.json (default: two levels above 'wsp_final').

Usage:
  CUDA_VISIBLE_DEVICES=0 python sfno_b1_causal.py --out runs/b1_causal.json
"""
import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

H6 = C.H6
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def b1_grid(dev):
    n = 240
    j = torch.arange(n, device=dev, dtype=torch.float32)
    th = math.pi * (4.0 * j + 3.0) / (4.0 * n + 2.0)
    s = torch.cos(th)
    w = torch.sin(th)
    w = w / w.sum()
    return s, w


def one_step_response(A, ph, x, t, v_dir, s, dev, need):
    """Run one SFNO step with B1 shift h -> h - sin(lat) * v_dir, return 1.5-deg outputs."""
    sites = A.sites()
    vt = torch.tensor(v_dir, device=dev, dtype=torch.float32)

    def hook(mod, inp, out):
        h = C.MB._first(out)
        with torch.autocast('cuda', enabled=False):
            shift = -vt[None, :, None, None] * s[None, None, :, None]
        return C.MB._replace_first(out, h + shift.to(h.dtype))

    hk = sites['B1'].register_forward_hook(hook)
    try:
        with torch.no_grad():
            y = A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
    finally:
        hk.remove()
    return dict(zip(need, ph.to15(y, need)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-rollout', type=int, default=12, help='Number of 2020 Apr-Sep starts for 5-day rollout')
    a = ap.parse_args()

    t_start = time.time()
    dev = torch.device('cuda:0')
    A = C.load_model(dev)
    states = C.States(A)
    era = C.Era15(dev)
    ph = C.Phys(A, dev)
    s_b1, w_b1 = b1_grid(dev)

    # Load the exact Sb1_01 and Sb1_02 candidates of the SFNO run
    cands_dir = Path(C.P.get('wsp_cands') or Path(C.P['wsp_final']).parents[1])
    c1 = torch.load(cands_dir / 'Sb1_01' / '.candidate.pt', map_location='cpu', weights_only=True)
    c2 = torch.load(cands_dir / 'Sb1_02' / '.candidate.pt', map_location='cpu', weights_only=True)
    m1, m2 = c1['modules'][0], c2['modules'][0]
    assert m1['site'] == 'B1' and m2['site'] == 'B1'
    r_vec = m1['params']['r'].numpy().astype(np.float64)
    u_old = m1['params']['u'].numpy().astype(np.float64)
    u_new = m2['params']['u'].numpy().astype(np.float64)
    kappa = float(m1['params']['kappa'].item())
    src_b1 = m1['source']
    print(f'Loaded Sb1_01 & Sb1_02: |u_old|={np.linalg.norm(u_old):.4f}, |u_new|={np.linalg.norm(u_new):.4f}, '
          f'cos={float(np.dot(u_old, u_new)/(np.linalg.norm(u_old)*np.linalg.norm(u_new))):.4f}, kappa={kappa}', flush=True)

    # ------------------------------------------------------------------
    # Step 1: Collect B1 P1 features on 61 DEV states (2017+2018 ONLY)
    # ------------------------------------------------------------------
    dev_times = states.times(C.DEV_YEARS)
    idx61 = [int(round(i * (len(dev_times) - 1) / 60)) for i in range(61)]
    feat = {}
    hk = A.sites()['B1'].register_forward_hook(
        lambda mod, inp, out: feat.__setitem__('h', (C.MB._first(out)[0].float().mean(-1) * (w_b1 * s_b1)).sum(-1).double())
    )
    X_list = []
    with torch.no_grad():
        for i in idx61:
            t = dev_times[i]
            x = states(t).to(dev)
            A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
            X_list.append(feat['h'].cpu().numpy())
    hk.remove()
    X = np.stack(X_list, axis=0)  # [61, 384]
    Xc = X - X.mean(0, keepdims=True)
    _, S_sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    NB = 16
    V_pcs = np.array([Vt[k] * S_sv[k] / math.sqrt(len(Xc)) for k in range(NB)], dtype=np.float64)  # [16, 384]
    print(f'Computed 16 dev PCs from 61 dev states ({time.time()-t_start:.1f}s)', flush=True)

    # ------------------------------------------------------------------
    # Step 2: Fixed calendar dev states (Apr/Jun/Aug/Oct 2017) for calibration & No-LLM CLS
    # ------------------------------------------------------------------
    cal_targets = [dt.datetime(2017, m, 1, 0) for m in (4, 6, 8, 10)]
    cal_times = [min(dev_times, key=lambda t: abs((t - tgt).total_seconds())) for tgt in cal_targets]
    need_1step = ['t2m', 'msl', 'z850', 't500', 'z500']

    basis_dirs = [u_old, u_new, r_vec / np.linalg.norm(r_vec) * np.linalg.norm(u_old)] + list(V_pcs)
    # Measure 1-step responses on the 4 fixed calendar dev states
    resp_dev = {k: np.zeros((len(cal_times), len(basis_dirs)), dtype=np.float64) for k in ('a1', 'hmsl', 'hz850', 'ht500')}
    with torch.no_grad():
        for si, t in enumerate(cal_times):
            x = states(t).to(dev)
            y0 = A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
            f0 = dict(zip(need_1step, ph.to15(y0, need_1step)))
            base_vals = {
                'a1': float(ph.proj(f0['t2m'])),
                'hmsl': float(ph.proj(f0['msl'])),
                'hz850': float(ph.proj(f0['z850'])),
                'ht500': float(ph.proj(f0['t500'])),
            }
            for di, v in enumerate(basis_dirs):
                f1 = one_step_response(A, ph, x, t, v, s_b1, dev, need_1step)
                resp_dev['a1'][si, di] = float(ph.proj(f1['t2m'])) - base_vals['a1']
                resp_dev['hmsl'][si, di] = float(ph.proj(f1['msl'])) - base_vals['hmsl']
                resp_dev['hz850'][si, di] = float(ph.proj(f1['z850'])) - base_vals['hz850']
                resp_dev['ht500'][si, di] = float(ph.proj(f1['t500'])) - base_vals['ht500']

    # Dev calibration scale to match mean 1-step a1 response of u_new
    da1_old_dev = float(resp_dev['a1'][:, 0].mean())
    da1_new_dev = float(resp_dev['a1'][:, 1].mean())
    da1_r_dev = float(resp_dev['a1'][:, 2].mean())
    scale_old = da1_new_dev / da1_old_dev
    u_old_matched = scale_old * u_old
    delta_u = u_old_matched - u_new
    scale_r = da1_new_dev / da1_r_dev
    u_ridge_r = scale_r * (r_vec / np.linalg.norm(r_vec) * np.linalg.norm(u_old))

    # No-LLM Fixed-Script 2-Scalar Constrained Least Squares on [u_old] + V_pcs (17 dirs)
    # Purely minimize hmsl^2 while keeping a1 = target on the 4 fixed dev states (no 73-ch hand weighting)
    idx_cls = [0] + list(range(3, 3 + NB))  # 17 basis dirs: u_old + 16 PCs
    B_cls = np.vstack([u_old[None], V_pcs])  # [17, 384]
    A_a1 = resp_dev['a1'][:, idx_cls] / (abs(da1_old_dev) + 1e-12)      # [4, 17]
    A_msl = resp_dev['hmsl'][:, idx_cls] / (abs(float(resp_dev['hmsl'][:, 0].mean())) + 1e-12)  # [4, 17]
    # Weight pressure penalty = 3.0, ridge = 0.05 toward e0 (standard textbook regularized LS)
    w_p = 3.0
    A_mat = np.vstack([A_a1, w_p * A_msl])  # [8, 17]
    b_vec = np.concatenate([A_a1[:, 0], np.zeros(len(cal_times))])
    G_cls = A_mat.T @ A_mat
    lam_cls = 0.05 * np.trace(G_cls) / len(idx_cls)
    e0 = np.zeros(len(idx_cls)); e0[0] = 1.0
    c_cls = np.linalg.solve(G_cls + lam_cls * np.eye(len(idx_cls)), A_mat.T @ b_vec + lam_cls * e0)
    u_cls_raw = c_cls @ B_cls
    # Calibrate u_cls_raw on dev to match da1_new_dev
    da1_cls_dev = float((resp_dev['a1'][:, idx_cls] @ c_cls).mean())
    u_cls_2scalar = (da1_new_dev / da1_cls_dev) * u_cls_raw

    print(f'Dev calibration (4 fixed 2017 states): da1(u_old)={da1_old_dev:.5f} K, da1(u_new)={da1_new_dev:.5f} K, '
          f'scale_old={scale_old:.4f}, |u_cls|={np.linalg.norm(u_cls_2scalar):.4f}, |u_ridge_r|={np.linalg.norm(u_ridge_r):.4f}', flush=True)

    # Assemble all directions to test on held-out 2020
    test_dirs = {}
    for al in ALPHAS:
        test_dirs[f'alpha_{al:.2f}'] = u_new + al * delta_u
    test_dirs['u_old_raw'] = u_old
    test_dirs['u_cls_2scalar'] = u_cls_2scalar
    test_dirs['u_ridge_r'] = u_ridge_r

    # ------------------------------------------------------------------
    # Step 3: Held-out 2020 Part 1 — 1-step intervention on ALL 24 Apr-Sep 2020 starts
    # ------------------------------------------------------------------
    starts_2020_warm = [t for t in states.times(C.TEST_YEARS) if 4 <= t.month <= 9]
    print(f'Part 1: 1-step causal verification on {len(starts_2020_warm)} held-out 2020 Apr-Sep states...', flush=True)
    part1_rows = []
    with torch.no_grad():
        for t in starts_2020_warm:
            x = states(t).to(dev)
            y0 = A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
            f0 = dict(zip(need_1step, ph.to15(y0, need_1step)))
            b_a1 = float(ph.proj(f0['t2m']))
            b_hmsl = float(ph.proj(f0['msl']))
            b_hz850 = float(ph.proj(f0['z850']))
            b_ht500 = float(ph.proj(f0['t500']))
            row = {'time': C.tstr(t), 'base_a1': b_a1, 'base_hmsl': b_hmsl, 'dirs': {}}
            for name, v in test_dirs.items():
                f1 = one_step_response(A, ph, x, t, v, s_b1, dev, need_1step)
                row['dirs'][name] = {
                    'da1': float(ph.proj(f1['t2m'])) - b_a1,
                    'dhmsl': float(ph.proj(f1['msl'])) - b_hmsl,
                    'dhz850': float(ph.proj(f1['z850'])) - b_hz850,
                    'dht500': float(ph.proj(f1['t500'])) - b_ht500,
                }
            part1_rows.append(row)
    print(f'Part 1 done ({time.time()-t_start:.1f}s)', flush=True)

    # Summarize Part 1 immediately
    p1_summary = {}
    for name in test_dirs:
        da1 = np.array([r['dirs'][name]['da1'] for r in part1_rows])
        dhmsl = np.array([r['dirs'][name]['dhmsl'] for r in part1_rows])
        dhz850 = np.array([r['dirs'][name]['dhz850'] for r in part1_rows])
        dht500 = np.array([r['dirs'][name]['dht500'] for r in part1_rows])
        ratio = np.abs(dhmsl) / np.maximum(np.abs(da1), 1e-6)
        p1_summary[name] = {
            'da1_mean': float(da1.mean()), 'da1_std': float(da1.std()),
            'dhmsl_mean': float(dhmsl.mean()), 'dhmsl_std': float(dhmsl.std()),
            'dhz850_mean': float(dhz850.mean()), 'dhz850_std': float(dhz850.std()),
            'dht500_mean': float(dht500.mean()),
            'hmsl_per_K_mean': float(ratio.mean()), 'hmsl_per_K_std': float(ratio.std()),
        }
        print(f"  [1-step 2020] {name:14s}: da1={da1.mean():+.4f}±{da1.std():.4f} K | "
              f"dhmsl={dhmsl.mean():+.2f}±{dhmsl.std():.2f} Pa | dhz850={dhz850.mean():+.2f} m²/s² | "
              f"|hmsl/a1|={ratio.mean():.1f} Pa/K", flush=True)

    # ------------------------------------------------------------------
    # Step 4: Held-out 2020 Part 2 — 5-day (20-step) closed-loop rollout reversal
    # ------------------------------------------------------------------
    # Select evenly spaced 2020 Apr-Sep starts (1st and 15th of each month = 12 starts)
    roll_starts = [t for t in starts_2020_warm if t.day in (1, 15)][:a.n_rollout]
    if len(roll_starts) < a.n_rollout:
        roll_starts = starts_2020_warm[::max(1, len(starts_2020_warm) // a.n_rollout)][:a.n_rollout]
    print(f'Part 2: 5-day closed-loop rollout on {len(roll_starts)} held-out 2020 starts...', flush=True)

    gch = C.READ  # 10 gate2 vars + msl
    roll_variants = ['original'] + list(test_dirs.keys())
    part2_data = {vname: [] for vname in roll_variants}

    with torch.no_grad():
        for vname in roll_variants:
            if vname == 'original':
                mods = None
            else:
                v = test_dirs[vname]
                mod_spec = [{
                    'site': 'B1',
                    'source': src_b1,
                    'params': {
                        'r': torch.tensor(r_vec, dtype=torch.float32),
                        'u': torch.tensor(v, dtype=torch.float32),
                        'kappa': torch.tensor([kappa], dtype=torch.float32),
                    },
                }]
                mods = C.Modules(A, mod_spec, dev)
            try:
                for t0 in roll_starts:
                    x = states(t0).to(dev)
                    for k in range(1, 21):
                        t = t0 + (k - 1) * H6
                        x = A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
                    tv = t0 + 20 * H6
                    f = dict(zip(gch, ph.to15(x, gch)))
                    e = dict(zip(gch, era.get(tv, gch)))
                    rmse = {c: float(torch.sqrt(ph.gmean((f[c] - e[c]) ** 2))) for c in gch}
                    part2_data[vname].append({
                        'start': C.tstr(t0),
                        'a1_model': float(ph.proj(f['t2m'])),
                        'a1_era': float(ph.proj(e['t2m'])),
                        'hmsl_model': float(ph.proj(f['msl'])),
                        'hmsl_era': float(ph.proj(e['msl'])),
                        'hz850_model': float(ph.proj(f['z850'])),
                        'hz850_era': float(ph.proj(e['z850'])),
                        'rmse20': rmse,
                    })
            finally:
                if mods is not None:
                    mods.remove()
            print(f'  finished 5-day rollout for {vname} ({time.time()-t_start:.1f}s)', flush=True)

    # Summarize Part 2
    orig_rows = part2_data['original']
    orig_rmse = {c: float(np.mean([r['rmse20'][c] for r in orig_rows])) for c in gch}
    p2_summary = {}
    for vname in roll_variants:
        rows = part2_data[vname]
        da1_vs_orig = np.array([r['a1_model'] - o['a1_model'] for r, o in zip(rows, orig_rows)])
        dhmsl_vs_orig = np.array([r['hmsl_model'] - o['hmsl_model'] for r, o in zip(rows, orig_rows)])
        a1_err = np.array([r['a1_model'] - r['a1_era'] for r in rows])
        hmsl_err = np.array([r['hmsl_model'] - r['hmsl_era'] for r in rows])
        rmse_m = {c: float(np.mean([r['rmse20'][c] for r in rows])) for c in gch}
        G_ratio = float(np.mean([rmse_m[c] / orig_rmse[c] for c in C.GATE2]))
        p2_summary[vname] = {
            'da1_vs_orig_mean': float(da1_vs_orig.mean()),
            'dhmsl_vs_orig_mean': float(dhmsl_vs_orig.mean()),
            'a1_err_mean': float(a1_err.mean()),
            'hmsl_err_mean': float(hmsl_err.mean()),
            'hmsl_abs_err_mean': float(np.abs(hmsl_err).mean()),
            'G_ratio': G_ratio,
            'msl_rmse': rmse_m['msl'],
            'msl_rmse_ratio': rmse_m['msl'] / orig_rmse['msl'],
            'z850_rmse_ratio': rmse_m['z850'] / orig_rmse['z850'],
            't2m_rmse_ratio': rmse_m['t2m'] / orig_rmse['t2m'],
        }
        print(f"  [Day-5 2020] {vname:14s}: Δa1={da1_vs_orig.mean():+.3f} K (err={a1_err.mean():+.3f}) | "
              f"Δhmsl={dhmsl_vs_orig.mean():+.1f} Pa (err={hmsl_err.mean():+.1f}) | "
              f"msl_r={rmse_m['msl']/orig_rmse['msl']:.4f} z850_r={rmse_m['z850']/orig_rmse['z850']:.4f} G={G_ratio:.4f}",
              flush=True)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        'meta': {
            'cal_times_dev': [C.tstr(t) for t in cal_times],
            'n_part1_2020': len(starts_2020_warm),
            'n_part2_2020': len(roll_starts),
            'roll_starts_2020': [C.tstr(t) for t in roll_starts],
            'scale_old_matched': scale_old,
            'cos_u_old_u_new': float(np.dot(u_old, u_new) / (np.linalg.norm(u_old) * np.linalg.norm(u_new))),
            'cos_u_cls_u_new': float(np.dot(u_cls_2scalar, u_new) / (np.linalg.norm(u_cls_2scalar) * np.linalg.norm(u_new))),
            'elapsed_sec': round(time.time() - t_start, 1),
        },
        'part1_summary': p1_summary,
        'part1_rows': part1_rows,
        'part2_summary': p2_summary,
        'part2_rows': part2_data,
    }, indent=1))
    print(f'Saved {out_path} ({time.time()-t_start:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
