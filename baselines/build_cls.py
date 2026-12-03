"""Closed-form CLS candidate (no LLM), refit on the development years 2017-2018 (common.DEV_YEARS).

Same procedure as the original: 16 principal components of B1 features over 61 development states, one-step
responses of a1 and hmsl on four fixed 2017 states (April, June, August, October), constrained least squares that keeps
the a1 response and penalises the pressure dipole, scaled to the agent's u' one-step a1 response. The resulting B1
write-back replaces u in the final WSP candidate (Sb2_03).
  python build_cls.py OUT_DIR
"""
import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT_DIR = Path(sys.argv[1])
import common as C
CANDS = Path(C.P.get("wsp_cands") or Path(C.P["wsp_final"]).parents[1])   # built candidates of the SFNO run
dev = torch.device("cuda:0")
A = C.load_model(dev)
states = C.States(A)
ph = C.Phys(A, dev)
n = 240
j = torch.arange(n, device=dev, dtype=torch.float32)
th = math.pi * (4.0 * j + 3.0) / (4.0 * n + 2.0)
s_b1 = torch.cos(th)
w_b1 = torch.sin(th); w_b1 = w_b1 / w_b1.sum()

c1 = torch.load(CANDS / "Sb1_01" / ".candidate.pt", map_location="cpu", weights_only=True)
c2 = torch.load(CANDS / "Sb1_02" / ".candidate.pt", map_location="cpu", weights_only=True)
c_fin = torch.load(CANDS / "Sb2_03" / ".candidate.pt", map_location="cpu", weights_only=True)
u_old = c1["modules"][0]["params"]["u"].numpy().astype(np.float64)
u_new = c2["modules"][0]["params"]["u"].numpy().astype(np.float64)

dev_times = states.times(C.DEV_YEARS)
idx61 = [int(round(i * (len(dev_times) - 1) / 60)) for i in range(61)]
feat = {}
hk = A.sites()["B1"].register_forward_hook(
    lambda mod, inp, out: feat.__setitem__("h", (C.MB._first(out)[0].float().mean(-1) * (w_b1 * s_b1)).sum(-1).double())
)
X_list = []
with torch.no_grad():
    for i in idx61:
        t = dev_times[i]
        A.wrapper(states(t).to(dev), [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
        X_list.append(feat["h"].cpu().numpy())
hk.remove()
X = np.stack(X_list, axis=0)
Xc = X - X.mean(0, keepdims=True)
_, S_sv, Vt = np.linalg.svd(Xc, full_matrices=False)
NB = 16
V_pcs = np.array([Vt[k] * S_sv[k] / math.sqrt(len(Xc)) for k in range(NB)], dtype=np.float64)

cal_targets = [dt.datetime(2017, m, 1, 0) for m in (4, 6, 8, 10)]
cal_times = [min(dev_times, key=lambda t: abs((t - tgt).total_seconds())) for tgt in cal_targets]
need = ["t2m", "msl"]
basis_dirs = [u_old, u_new] + list(V_pcs)
resp_a1 = np.zeros((len(cal_times), len(basis_dirs)), dtype=np.float64)
resp_msl = np.zeros((len(cal_times), len(basis_dirs)), dtype=np.float64)

def one_step(x, t, v_dir):
    vt = torch.tensor(v_dir, device=dev, dtype=torch.float32)
    def hook(mod, inp, out):
        h = C.MB._first(out)
        with torch.autocast("cuda", enabled=False):
            shift = -vt[None, :, None, None] * s_b1[None, None, :, None]
        return C.MB._replace_first(out, h + shift.to(h.dtype))
    h0 = A.sites()["B1"].register_forward_hook(hook)
    try:
        with torch.no_grad():
            y = A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
    finally:
        h0.remove()
    return dict(zip(need, ph.to15(y, need)))

with torch.no_grad():
    for si, t in enumerate(cal_times):
        x = states(t).to(dev)
        y0 = A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
        f0 = dict(zip(need, ph.to15(y0, need)))
        ba1, bmsl = float(ph.proj(f0["t2m"])), float(ph.proj(f0["msl"]))
        for di, v in enumerate(basis_dirs):
            f1 = one_step(x, t, v)
            resp_a1[si, di] = float(ph.proj(f1["t2m"])) - ba1
            resp_msl[si, di] = float(ph.proj(f1["msl"])) - bmsl

da1_old = float(resp_a1[:, 0].mean())
da1_new = float(resp_a1[:, 1].mean())
idx_cls = [0] + list(range(2, 2 + NB))
B_cls = np.vstack([u_old[None], V_pcs])
A_a1 = resp_a1[:, idx_cls] / (abs(da1_old) + 1e-12)
A_msl = resp_msl[:, idx_cls] / (abs(float(resp_msl[:, 0].mean())) + 1e-12)
A_mat = np.vstack([A_a1, 3.0 * A_msl])
b_vec = np.concatenate([A_a1[:, 0], np.zeros(len(cal_times))])
G_cls = A_mat.T @ A_mat
lam_cls = 0.05 * np.trace(G_cls) / len(idx_cls)
e0 = np.zeros(len(idx_cls)); e0[0] = 1.0
c_cls = np.linalg.solve(G_cls + lam_cls * np.eye(len(idx_cls)), A_mat.T @ b_vec + lam_cls * e0)
u_cls_raw = c_cls @ B_cls
da1_cls = float((resp_a1[:, idx_cls] @ c_cls).mean())
u_cls_2scalar = (da1_new / da1_cls) * u_cls_raw

# Replace B1 u in Sb2_03 with u_cls_2scalar
c_fin["modules"][0]["params"]["u"] = torch.tensor(u_cls_2scalar, dtype=c_fin["modules"][0]["params"]["u"].dtype)
cls_dir = OUT_DIR / "Sb2_03_cls2scalar"
cls_dir.mkdir(parents=True, exist_ok=True)
torch.save(c_fin, cls_dir / ".candidate.pt")
print("Built Sb2_03_cls2scalar, |u_cls|=", float(np.linalg.norm(u_cls_2scalar)), flush=True)
del A; torch.cuda.empty_cache()

