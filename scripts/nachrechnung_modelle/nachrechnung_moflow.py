"""Unabhaengige Nachrechnung von 2.3.3 (eq:moflow_roh ... eq:moflow_dec_acc, Euler, Quantilgitter)
an den eingefrorenen Checkpoints. Liest nur, schreibt nichts ins Repo."""
import math, sys, copy, json
from pathlib import Path
from unittest import mock
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "moflow_official"))
torch.set_grad_enabled(False); torch.set_num_threads(2)

from saliency.runtime import _load_runtime, _load_teacher_runtime
from data.dataloader_juelich import JuelichDataset, seq_collate_juelich
from spdiff_baseline.compare import causal_moflow_batch
from moflow_objectives.flow_matcher import quantile_time_grid

T1 = ROOT / "outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt"
T43 = ROOT / "outputs/moflow_objectives/bi2009_v0d1_seed43_20261113/teacher_D1/D1_FM_S10_log_m1.6465_s1.5_dire_drop_None_m0.5_k20.0_IS_NN_S_REG_M_bi2009_min_max_LR0.0001_WD0.01_CLS_1.0_BS2_EP50/models/checkpoint_last.pt"
ST = ROOT / "outputs/moflow_objectives/student_d1_20261115/student_D1/student_D1_IMLE_gen_set_M_8_load_enc_GT_0.00_Chamfer_1.00_REG_M_bi2009_min_max_LR0.0001_WD0.01_BS2_EP50/models/checkpoint_last.pt"
DATA = {"directory": str(ROOT / "data/interim/moflow_bi2009"), "subset": "bi2009", "split": "train"}
R = {}
import os
FREQ32 = os.environ.get("FREQ32") == "1"


def load(kind, path):
    cfg = {"model": {"checkpoint": str(path), "device": "cpu"}, "data": DATA, "vector_field": {"enabled": False}}
    if kind == "student":
        return _load_runtime(cfg)
    cfg["teacher"] = {"enabled": True, **cfg["model"]}
    return _load_teacher_runtime(cfg)


# ----------------------------------------------------------------- Bausteine nach eq:moflow_mha / eq:moflow_te
def ln(z, w, b, eps=1e-5):
    zc = z - z.mean(-1, keepdim=True)
    return w * zc / torch.sqrt((zc * zc).mean(-1, keepdim=True) + eps) + b


def mha(Z, P, pre, heads, valid=None):
    d = Z.shape[-1]; dk = d // heads
    W = P[pre + "self_attn.in_proj_weight"]; bb = P[pre + "self_attn.in_proj_bias"]
    Q = Z @ W[:d].T + bb[:d]; K = Z @ W[d:2 * d].T + bb[d:2 * d]; V = Z @ W[2 * d:].T + bb[2 * d:]
    out = []
    for h in range(heads):
        s = slice(h * dk, (h + 1) * dk)
        logit = Q[..., s] @ K[..., s].transpose(-1, -2) / math.sqrt(dk)
        if valid is not None:
            omega = torch.where(valid[..., None, :], 0.0, -math.inf).to(logit.dtype)
            logit = logit + omega
        out.append(torch.softmax(logit, -1) @ V[..., s])
    return torch.cat(out, -1) @ P[pre + "self_attn.out_proj.weight"].T + P[pre + "self_attn.out_proj.bias"]


def te(Z, P, pre, heads, valid=None):
    Zt = ln(Z + mha(Z, P, pre, heads, valid), P[pre + "norm1.weight"], P[pre + "norm1.bias"])
    ffn = F.relu(Zt @ P[pre + "linear1.weight"].T + P[pre + "linear1.bias"]) @ P[pre + "linear2.weight"].T + P[pre + "linear2.bias"]
    return ln(Zt + ffn, P[pre + "norm2.weight"], P[pre + "norm2.bias"])


def lin(x, P, pre, bias=True):
    y = x @ P[pre + "weight"].T
    return y + P[pre + "bias"] if bias else y


# ----------------------------------------------------------------- Stufe 1 (eq:moflow_roh, eq:moflow_enc_ein, eq:moflow_encoder)
def features_from_raw(ds_item_list, cfg):
    """eq:moflow_roh + Normierung + eq:moflow_enc_ein aus Metern (obs_traj) neu gebildet, nicht aus dem Datenlader."""
    B = len(ds_item_list); A = max(s["obs"].shape[0] for s in ds_item_list)
    phi = torch.zeros(B, A, 8, 6, dtype=torch.float64); mag = torch.zeros(B, A, dtype=torch.bool)
    p_k = torch.zeros(B, A, 2, dtype=torch.float64); v_k = torch.zeros(B, A, 2, dtype=torch.float64)
    lo = torch.tensor(cfg.past_traj_min, dtype=torch.float64); hi = torch.tensor(cfg.past_traj_max, dtype=torch.float64)
    for q, s in enumerate(ds_item_list):
        obs, mp = s["obs"], s["valid"]; n = obs.shape[0]; mag[q, :n] = True
        anchor = obs[:, -1]
        for i in range(n):
            for u in range(8):
                if not mp[i, u]:
                    phi[q, i, u] = -2.0; continue
                mv = u > 0 and mp[i, u - 1]
                v = (obs[i, u] - obs[i, u - 1]) / 0.4 if mv else torch.zeros(2, dtype=torch.float64)
                roh = torch.cat((obs[i, u], obs[i, u] - anchor[i], v))
                phi[q, i, u] = 2 * (roh - lo) / (hi - lo) - 1
                if u == 7:
                    p_k[q, i] = obs[i, u]; v_k[q, i] = v
    return phi, mag, p_k, v_k


def encoder(phi, mag, P):
    pre = "model.context_encoder."
    x = phi.reshape(*phi.shape[:2], 48) * mag[..., None]
    e = lin(x, P, pre + "agent_social_encoder.encode_past.", bias=False) * mag[..., None]
    h = e
    for l in range(2):
        h = te(h, P, pre + f"agent_social_encoder.transformer_encoder.layers.{l}.", 2, mag)
    c = lin(e + h, P, pre + "agent_social_encoder.mlp_out.") * mag[..., None]
    for l in range(4):
        c = te(c, P, pre + f"transformer_encoder.layers.{l}.", 8, mag)
    return c * mag[..., None]


def mlp(x, P, pre, layers, act=F.relu, norm_at=None):
    for j, idx in enumerate(layers):
        x = lin(x, P, f"{pre}{idx}.")
        if j == len(layers) - 1:
            break
        if norm_at is not None and j == 0:
            x = ln(x, P[f"{pre}{norm_at}.weight"], P[f"{pre}{norm_at}.bias"])
        x = act(x)
    return x


# ----------------------------------------------------------------- Stufe 2 Teacher (eq:moflow_feld, eq:moflow_teacher_bb)
def teacher_backbone(Zs, tau, c, mag, P):
    """Zs: [N, A, 24] = Z / b_tau; tau: [N]; c: [N, A, 128]."""
    m = mag[..., None]
    ey = mlp(Zs * m, P, "model.noisy_y_mlp.", [0, 2, 4]) * m
    nu = torch.arange(64, dtype=torch.float64)
    freq = 10000.0 ** (-nu / 63)
    if FREQ32:   # Frequenztabelle wie im Code in float32 gebildet (torch.arange int64 * Python-float -> float32)
        freq = torch.exp(torch.arange(64) * -(math.log(10000) / 63)).to(torch.float64)
    arg = (1000.0 * tau)[:, None] * freq
    eta = torch.cat((torch.sin(arg), torch.cos(arg)), -1)
    etau = mlp(eta, P, "model.time_mlp.", [1, 3])
    q1 = P["model.motion_query_embedding.weight"][0]
    T = (ey + q1) * m
    U = te(T[:, :, None, :], P, "model.noisy_y_attn_k.", 4)[:, :, 0] * m     # Sequenzlaenge 1 je Person
    Et = te(U, P, "model.noisy_y_attn_a.", 4, mag) * m
    A = c.shape[1]
    fus = mlp(torch.cat((c * m, Et, etau[:, None].expand(-1, A, -1)), -1), P, "model.init_emb_fusion_mlp.", [0, 3], norm_at=1)
    q = mlp(fus + q1, P, "model.post_pe_cat_mlp.", [0, 3], norm_at=1) * m
    return q[:, None], etau                                                     # [N, 1, A, 128]


# ----------------------------------------------------------------- Stufe 3 Decoder (eq:moflow_zeitmod ... eq:moflow_dec_acc)
def gru(x, h, P, pre):
    Wi, Wh, bi, bh = P[pre + "weight_ih"], P[pre + "weight_hh"], P[pre + "bias_ih"], P[pre + "bias_hh"]
    gi = x @ Wi.T + bi; gh = h @ Wh.T + bh
    r = torch.sigmoid(gi[..., :128] + gh[..., :128]); z = torch.sigmoid(gi[..., 128:256] + gh[..., 128:256])
    n = torch.tanh(gi[..., 256:] + r * gh[..., 256:])
    return (1 - z) * n + z * h


def decoder(qin, etau, mag, p_k, v_k, P, lo, hi):
    """qin: [N, L, A, 128]; Rueckgabe: normierte Ausgabe [N, L, A, 24] und Beschleunigungen."""
    pre = "model.motion_decoder."
    m4 = mag[:, None, :, None]; N, L, A, _ = qin.shape
    q = qin * m4
    if etau is not None:                                                    # eq:moflow_zeitmod
        bg = lin(F.silu(etau), P, pre + "plan_encoder.t_adaLN.0.1.")
        beta, gamma = bg[:, :128], bg[:, 128:]
        q = (1 + gamma[:, None, None]) * q + beta[:, None, None]
    q = q * m4
    q = te(q.permute(0, 2, 1, 3), P, pre + "plan_encoder.self_attn_K.0.", 8).permute(0, 2, 1, 3)
    q = te(q, P, pre + "plan_encoder.self_attn_A.0.", 8, mag[:, None].expand(-1, L, -1)) * m4
    plan = q; h = plan
    dp = torch.zeros(N, L, A, 2, dtype=torch.float64)
    v = v_k[:, None].expand(-1, L, -1, -1) * m4
    pk = p_k[:, None].expand(-1, L, -1, -1)
    nact = mag.sum(-1).to(torch.float64)[:, None, None]
    out, accs = [], []
    for ell in range(12):
        p = pk + dp
        pbar = (p * m4).sum(2) / nact                                       # nur aktive Personen
        s = mlp(torch.cat((p - pbar[:, :, None], v), -1), P, pre + "state_encoder.", [0, 3], act=F.silu, norm_at=1) * m4
        e = P[pre + "step_embedding.weight"][ell]
        zs = h + s + e
        qs, ks, vs = zs @ P[pre + "social_query.weight"].T, zs @ P[pre + "social_key.weight"].T, zs @ P[pre + "social_value.weight"].T
        dP = p[:, :, None, :, :] - p[:, :, :, None, :]                      # [N,L,i,j,2] = p_j - p_i
        dV = v[:, :, None, :, :] - v[:, :, :, None, :]
        d = torch.sqrt((dP * dP).sum(-1) + 1e-12)
        dot = (dP * dV).sum(-1)
        tcpa = (-dot / torch.clamp((dV * dV).sum(-1), min=1e-6)).clamp(0.0, 4.8)
        dcpa = torch.sqrt(((dP + tcpa[..., None] * dV) ** 2).sum(-1) + 1e-12)
        vann = -dot / torch.clamp(d, min=1e-6)
        ggeo = torch.cat((dP, dV, d[..., None]), -1); gttc = torch.stack((vann, tcpa / 4.8, dcpa), -1)
        logit = qs @ ks.transpose(-1, -2) / math.sqrt(128) \
            + ggeo @ P[pre + "pair_bias.weight"][0] + P[pre + "pair_bias.bias"][0] \
            + gttc @ P[pre + "ttc_pair_bias.weight"][0] + P[pre + "ttc_pair_bias.bias"][0]
        eye = torch.eye(A, dtype=torch.bool)
        both = mag[:, None, :, None] & mag[:, None, None, :]
        nb = both & ((d <= 4.0) | eye)                                     # N_i(t)
        w = torch.softmax(torch.where(nb, logit, torch.tensor(-math.inf, dtype=logit.dtype)), -1)
        w = torch.nan_to_num(w) * nb
        mbar = ln(lin(w @ vs, P, pre + "social_output.0."), P[pre + "social_output.1.weight"], P[pre + "social_output.1.bias"]) * m4
        h = gru(torch.cat((plan, s, mbar, e[None, None, None].expand(N, L, A, -1)), -1), h, P, pre + "rollout_cell.") * m4
        hbar = (h * m4).sum(2) / nact
        hb = hbar[:, :, None].expand_as(h)
        ag = 4.0 * torch.tanh(mlp(torch.cat((plan, hb), -1), P, pre + "global_acceleration_head.", [0, 2], act=F.silu))
        al = 2.0 * torch.tanh(mlp(torch.cat((h - hb, s, mbar), -1), P, pre + "local_residual_head.", [0, 2], act=F.silu))
        a = 4.0 * torch.tanh((ag + al) / 4.0) * m4
        v = (v + a * 0.4) * m4
        dp = (dp + v * 0.4) * m4
        out.append(dp); accs.append(a)
    traj = torch.stack(out, -2)                                             # [N,L,A,12,2]
    norm = (2 * (traj - lo) / (hi - lo) - 1) * mag[:, None, :, None, None]
    return norm.flatten(-2), torch.stack(accs, -2)


# ----------------------------------------------------------------- Hilfen
def as64(state):
    return {k: v.to(torch.float64) for k, v in state.items()}


def scenes(ds, idx):
    out = []
    for i in idx:
        it = ds[i]
        obs = it["past_traj_original_scale"][..., :2].to(torch.float64)
        out.append({"obs": obs, "valid": it["past_valid_mask"].bool(), "item": it})
    return out


def batch(items):
    raw = seq_collate_juelich([s["item"] for s in items])
    return causal_moflow_batch(raw, torch.device("cpu"))


def maxdiff(a, b, mask=None):
    d = (a - b).abs()
    if mask is not None:
        d = d * mask
    return float(d.max())


# =================================================================== Teacher
def check_teacher(path, label, val_idx):
    rt = load("teacher", path)
    cfg = rt.cfg; model = rt.model.double().eval()
    P = as64(model.state_dict())
    lo = torch.as_tensor(cfg.fut_traj_min).to(torch.float64); hi = torch.as_tensor(cfg.fut_traj_max).to(torch.float64)
    val = JuelichDataset(cfg, training=False, data_dir=DATA["directory"], subset="bi2009", split="val")
    items = scenes(val, val_idx)
    xb = {k: (v.double() if v.is_floating_point() else v) for k, v in batch(items).items()}
    phi, mag, p_k, v_k = features_from_raw(items, cfg)
    res = {"checkpoint": str(path.relative_to(ROOT)), "scenes": list(val_idx),
           "N_k": [int(s["obs"].shape[0]) for s in items], "parameters": sum(p.numel() for p in model.parameters())}
    # (1) Encodereingang eq:moflow_roh/enc_ein gegen Datenlader + Encoder-Maskierung
    dl_in = xb["past_traj"].clone(); pv = xb["past_valid_mask"] & mag[..., None]
    dl_in = dl_in.masked_fill(~pv[..., None], 0).masked_fill((mag[..., None] & ~pv)[..., None], -2.0)
    res["enc_input_max_abs"] = maxdiff(phi, dl_in)
    anchor, vel = xb["past_traj_original_scale"][:, :, -1, :2], xb["past_traj_original_scale"][:, :, -1, 4:6]
    res["anchor_state_max_abs"] = max(maxdiff(p_k, anchor), maxdiff(v_k, vel))
    phi, p_k, v_k = dl_in, anchor * mag[..., None], vel * mag[..., None]      # gleiche float32-Eingaben wie das Modell
    # (2) Encoder eq:moflow_encoder
    c_ref = model.model.context_encoder(xb["past_traj"], context_mask=xb["context_mask"],
                                        agent_ids=xb["agent_ids"], past_valid_mask=xb["past_valid_mask"])
    c = encoder(phi, mag, P)
    res["encoder_max_abs"] = maxdiff(c, c_ref, mag[..., None])
    # (3) ein Netzaufruf (Backbone + Decoder) bei zufaelligem Z, tau: eq:moflow_feld ... eq:moflow_dec_acc
    g = torch.Generator().manual_seed(7)
    Bq, A = mag.shape
    Z = torch.randn(Bq, 1, A, 24, generator=g, dtype=torch.float64) * mag[:, None, :, None]
    tau = torch.tensor([0.05, 0.43, 0.97, 0.7][:Bq], dtype=torch.float64)
    sd = cfg.sigma_data
    b = torch.clamp(torch.sqrt(tau ** 2 * sd ** 2 + (1 - tau) ** 2), 1e-4, 1e4)
    ref, _ = model.model(Z / b[:, None, None, None], tau, x_data=xb)
    qin, etau = teacher_backbone(Z[:, 0] / b[:, None, None], tau, c, mag, P)
    own, acc = decoder(qin, etau, mag, p_k, v_k, P, lo, hi)
    res["netzaufruf_max_abs_norm"] = maxdiff(own, ref)
    res["max_abs_acceleration_component"] = float(acc.abs().max())
    # (4) Ziehen: S = 10 Euler-Schritte auf dem Quantilgitter, K = 20 Ziehungen im Stapel
    grid = quantile_time_grid(10, float(cfg.logit_norm_mean), float(cfg.logit_norm_std))
    own_grid = torch.cat((torch.zeros(1, dtype=torch.float64),
                          torch.sigmoid(cfg.logit_norm_mean + cfg.logit_norm_std * torch.special.ndtri(torch.arange(1, 10, dtype=torch.float64) / 10)),
                          torch.ones(1, dtype=torch.float64)))
    res["quantilgitter"] = [round(float(x), 4) for x in grid]
    res["quantilgitter_max_abs"] = maxdiff(grid, own_grid)
    calls = {"n": 0}
    orig_fwd = model.model.forward
    def counting(*a, **k):
        calls["n"] += 1; a = list(a); a[1] = a[1].double(); return orig_fwd(*a, **k)
    Kd = 20
    E0 = torch.randn((Bq * Kd, 1, A, 24), generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    with mock.patch.object(model.model, "forward", side_effect=counting), \
         mock.patch("torch.randn", lambda *a, **k: E0.clone()):
        ref_sample = model.sample(xb, num_trajs=20)[0]                     # [B, K, A, 24]
    res["netzaufrufe_je_ziehen"] = calls["n"]
    Zr = E0.clone()
    magK = mag.repeat_interleave(Kd, 0); Zr = Zr * magK[:, None, :, None]
    cK, pK, vK = c.repeat_interleave(Kd, 0), p_k.repeat_interleave(Kd, 0), v_k.repeat_interleave(Kd, 0)
    for r in range(10):
        tr, dtr = float(own_grid[r]), float(own_grid[r + 1] - own_grid[r])
        tn = float(torch.tensor(tr, dtype=torch.float32)) if FREQ32 else tr   # Sampler reicht tau als float32 ans Netz
        tvec = torch.full((Bq * Kd,), tn, dtype=torch.float64)
        br = float(torch.clamp(torch.sqrt(torch.tensor(tn, dtype=torch.float32 if FREQ32 else torch.float64) ** 2 * sd ** 2 + (1 - torch.tensor(tn, dtype=torch.float32 if FREQ32 else torch.float64)) ** 2), 1e-4, 1e4))
        qin, etau = teacher_backbone(Zr[:, 0] / br, tvec, cK, magK, P)
        Zhat, _ = decoder(qin, etau, magK, pK, vK, P, lo, hi)
        den = float(1 - torch.tensor(tn, dtype=torch.float32)) if FREQ32 else 1 - tr
        Zr = (Zr + dtr * (Zhat - Zr) / den) * magK[:, None, :, None]
        if r == 9:
            res["letzter_schritt_endpunkt_gleich_schaetzung_max_abs"] = maxdiff(Zr, Zhat)
    own_sample = Zr.reshape(Bq, Kd, A, 24)
    res["ziehen_max_abs_norm"] = maxdiff(own_sample, ref_sample.double())
    res["ziehen_max_abs_m"] = res["ziehen_max_abs_norm"] * float((hi - lo).max()) / 2
    # (5) Padding: jede Szene allein gegen Stapel (ein Netzaufruf)
    worst = 0.0
    for q in range(Bq):
        n = int(mag[q].sum())
        xs = {k: (v.double() if v.is_floating_point() else v) for k, v in batch([items[q]]).items()}
        single, _ = model.model(Z[q:q + 1, :, :n] / b[q], tau[q:q + 1], x_data=xs)
        worst = max(worst, maxdiff(single, ref[q:q + 1, :, :n]))
    res["padding_einzeln_vs_stapel_max_abs_norm"] = worst
    # (6) Q/K von TE_K und TE_K^plan stoeren: Ausgabe unveraendert?
    m2 = copy.deepcopy(model)
    qk = 0
    for mod in (m2.model.noisy_y_attn_k.self_attn, m2.model.motion_decoder.plan_encoder.self_attn_K[0].self_attn):
        mod.in_proj_weight[:256].normal_(0, 3.0); mod.in_proj_bias[:256].normal_(0, 3.0)
        qk += mod.in_proj_weight[:256].numel() + mod.in_proj_bias[:256].numel()
    pert, _ = m2.model(Z / b[:, None, None, None], tau, x_data=xb)
    res["qk_parameter_te_k"] = qk
    res["qk_gestoert_max_abs"] = maxdiff(pert, ref)
    # Gegenprobe: V gestoert aendert die Ausgabe
    m3 = copy.deepcopy(model); m3.model.noisy_y_attn_k.self_attn.in_proj_weight[256:].normal_(0, 0.3)
    res["v_gestoert_max_abs_gegenprobe"] = maxdiff(m3.model(Z / b[:, None, None, None], tau, x_data=xb)[0], ref)
    # (7) Permutation der Personen
    perm_q = 0
    n0 = int(mag[0].sum()); perm = torch.randperm(n0, generator=g)
    xs = {k: (v.double() if v.is_floating_point() else v) for k, v in batch([items[0]]).items()}
    xp = {}
    for k, v in xs.items():
        xp[k] = v[:, perm] if (torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == n0) else v
    a0, _ = model.model(Z[0:1, :, :n0] / b[0], tau[0:1], x_data=xs)
    a1, _ = model.model(Z[0:1, :, :n0][:, :, perm] / b[0], tau[0:1], x_data=xp)
    res["permutation_max_abs_norm"] = maxdiff(a1, a0[:, :, perm])
    # (8) Nullstart der Kopfausgaenge bei frischem Teacher (nur letzte Schicht)
    head_g = model.model.motion_decoder.global_acceleration_head
    res["schranke_4tanh1p5"] = 4 * math.tanh(1.5)
    return res, model, cfg, items, mag, p_k, v_k, phi, c


# =================================================================== Student
def check_student(path, val_idx):
    rt = load("student", path)
    cfg = rt.cfg; model = rt.model.double().eval()
    P = as64(model.state_dict())
    lo = torch.as_tensor(cfg.fut_traj_min).to(torch.float64); hi = torch.as_tensor(cfg.fut_traj_max).to(torch.float64)
    val = JuelichDataset(cfg, training=False, data_dir=DATA["directory"], subset="bi2009", split="val")
    items = scenes(val, val_idx)
    xb = {k: (v.double() if v.is_floating_point() else v) for k, v in batch(items).items()}
    phi, mag, p_k, v_k = features_from_raw(items, cfg)
    pv = xb["past_valid_mask"] & mag[..., None]
    phi = xb["past_traj"].masked_fill(~pv[..., None], 0).masked_fill((mag[..., None] & ~pv)[..., None], -2.0)
    p_k = xb["past_traj_original_scale"][:, :, -1, :2] * mag[..., None]; v_k = xb["past_traj_original_scale"][:, :, -1, 4:6] * mag[..., None]
    Bq, A = mag.shape
    res = {"checkpoint": str(path.relative_to(ROOT)), "parameters": sum(p.numel() for p in model.parameters())}
    zeta = torch.randn(Bq, 1, 128, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    with mock.patch("torch.randn", lambda *a, **k: zeta.clone()):
        ref = model.model(xb, num_to_gen=1)                                # [B, M, K, A, 24]
    c = encoder(phi, mag, P)
    m = mag[..., None]
    ez = mlp(zeta[:, 0], P, "model.noisy_vec_mlp.", [0, 2])               # [B,128]
    fus = mlp(torch.cat((c * m, ez[:, None].expand(-1, A, -1) * m), -1), P, "model.init_emb_fusion_mlp.", [0, 3], norm_at=1)
    qs = P["model.motion_query_embedding.weight"]                          # [20,128]
    qin = mlp(fus[:, None] + qs[None, :, None], P, "model.pe_mlp.", [0, 2]) * mag[:, None, :, None]
    own, acc = decoder(qin, None, mag, p_k, v_k, P, lo, hi)
    res["netzaufruf_max_abs_norm"] = maxdiff(own, ref[:, 0])
    res["ziehen_max_abs_m"] = res["netzaufruf_max_abs_norm"] * float((hi - lo).max()) / 2
    res["N_k"] = [int(s["obs"].shape[0]) for s in items]; res["scenes"] = list(val_idx)
    return res
    res["max_abs_acceleration_component"] = float(acc.abs().max())
    res["ausgabeform"] = list(ref.shape)
    worst = 0.0
    for q in range(Bq):
        n = int(mag[q].sum())
        xs = {k: (v.double() if v.is_floating_point() else v) for k, v in batch([items[q]]).items()}
        with mock.patch("torch.randn", lambda *a, **k: zeta[q:q + 1].clone()):
            single = model.model(xs, num_to_gen=1)
        worst = max(worst, maxdiff(single, ref[q:q + 1, :, :, :n]))
    res["padding_einzeln_vs_stapel_max_abs_norm"] = worst
    # Q/K von TE_K^plan wirken beim Student (L_mod = 20)
    m2 = copy.deepcopy(model)
    mod = m2.model.motion_decoder.plan_encoder.self_attn_K[0].self_attn
    mod.in_proj_weight[:256].normal_(0, 3.0)
    with mock.patch("torch.randn", lambda *a, **k: zeta.clone()):
        res["qk_te_k_plan_gestoert_max_abs_norm"] = maxdiff(m2.model(xb, num_to_gen=1), ref)
    return res


if __name__ == "__main__":
    val_idx = [int(x) for x in sys.argv[1].split(",")]
    was = sys.argv[2]
    r = check_student(ST, val_idx) if was == "student" else check_teacher(T1 if was == "42" else T43, was, val_idx)[0]
    print(was, json.dumps({k: v for k, v in r.items() if k in ("scenes", "N_k", "netzaufruf_max_abs_norm", "ziehen_max_abs_norm", "ziehen_max_abs_m", "encoder_max_abs", "enc_input_max_abs")}))
