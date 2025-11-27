    # eval.py — unit-level evaluation for proposed features
from __future__ import annotations
import os, json, argparse, random
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import UndefinedMetricWarning
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
import joblib

EPS = 1e-12


def _apply_orientation(scores: np.ndarray, flip: bool, domain: str) -> np.ndarray:
    if not flip:
        return scores
    return (1.0 - scores) if domain == "prob" else (-scores)

def _percentile_at_threshold(s_oriented: np.ndarray, thr_oriented: float) -> float:
    """Percent of oriented validation scores <= thr (in [0,100])."""
    if not np.isfinite(thr_oriented) or s_oriented.size == 0:
        return float('nan')
    return float(np.mean(s_oriented <= thr_oriented) * 100.0)

def _clean_scores(y: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Drop NaN/inf pairs; return (y_clean, s_clean, n_dropped)."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    mask = np.isfinite(s) & np.isfinite(y)
    return y[mask].astype(int), s[mask], int((~mask).sum())

def _is_prob_domain(s: np.ndarray, tol: float = 1e-6) -> bool:
    """Heuristic: scores in [0,1] (within small tol) => prob-like."""
    s = np.asarray(s)
    finite = np.isfinite(s)
    if not finite.any(): 
        return False
    lo, hi = np.nanmin(s[finite]), np.nanmax(s[finite])
    return (lo >= -tol) and (hi <= 1.0 + tol)

def _orient_scores_for_auc(y: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, bool, str, float]:
    """
    Return (s_oriented, flip, domain, auc_oriented).
    If AUROC < 0.5, flip: prob-domain -> 1-s, real-domain -> -s.
    """
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        # degenerate; no orientation possible
        return s, False, "unknown", 0.5
    domain = "prob" if _is_prob_domain(s) else "real"
    s_clip = np.clip(s, 0.0, 1.0) if domain == "prob" else s
    auc = roc_auc_score(y, s_clip)
    if auc >= 0.5:
        return s_clip, False, domain, auc
    # flip
    s_flip = (1.0 - s_clip) if domain == "prob" else (-s_clip)
    return s_flip, True, domain, 1.0 - auc

def _roc_points(y: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (FPR, TPR, thresholds) like sklearn.metrics.roc_curve with pos_label=1."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, s, pos_label=1, drop_intermediate=False)
    return fpr, tpr, thr

def _youden_tie_aware(y: np.ndarray, s_oriented: np.ndarray) -> Dict[str, Any]:
    """
    Tie-aware Youden selection on oriented scores.
    Returns dict with fields:
      youden_thr_oriented, youden_TPR_val, youden_FPR_val, youden_Acc_val
    """
    fpr, tpr, thr = _roc_points(y, s_oriented)
    J = tpr - fpr
    if len(J) == 0:
        return dict(youden_thr_oriented=np.nan, youden_TPR_val=np.nan,
                    youden_FPR_val=np.nan, youden_Acc_val=np.nan)
    Jmax = np.max(J)
    tol = 1e-6
    cand = np.where(np.abs(J - Jmax) <= tol)[0]
    # accuracy over validation at each candidate
    # For threshold t: predict 1 if s >= t (because scores are oriented ↑ ⇒ member)
    best_idx = cand[0]
    if Jmax > 0:
        best_acc = -1.0
        for i in cand:
            yhat = (s_oriented >= thr[i]).astype(int)
            acc = (yhat == y).mean()
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_idx = i
    else:
        # J==0: compare extremes explicitly
        acc_all0 = (y == 0).mean()
        acc_all1 = (y == 1).mean()
        if acc_all1 > acc_all0 + 1e-12:
            # pick a threshold that predicts all-1: below min(s) − tiny
            t_ext = (np.nanmin(s_oriented) - 1e-9)
            t_sel, f_sel, r_sel = t_ext, 1.0, 1.0
            acc_sel = acc_all1
            return dict(youden_thr_oriented=t_sel, youden_TPR_val=r_sel,
                        youden_FPR_val=f_sel, youden_Acc_val=acc_sel)
        else:
            # pick threshold that predicts all-0: above max(s) + tiny
            t_ext = (np.nanmax(s_oriented) + 1e-9)
            t_sel, f_sel, r_sel = t_ext, 0.0, 0.0
            acc_sel = acc_all0
            return dict(youden_thr_oriented=t_sel, youden_TPR_val=r_sel,
                        youden_FPR_val=f_sel, youden_Acc_val=acc_sel)

    t_sel = float(thr[best_idx])
    f_sel = float(fpr[best_idx])
    r_sel = float(tpr[best_idx])
    acc_sel = float(((s_oriented >= t_sel).astype(int) == y).mean())
    return dict(youden_thr_oriented=t_sel, youden_TPR_val=r_sel,
                youden_FPR_val=f_sel, youden_Acc_val=acc_sel)

def _fpr_target_policy(y: np.ndarray, s_oriented: np.ndarray, fpr_target: float) -> Dict[str, Any]:
    """
    Pick the lowest threshold achieving FPR <= target; if unattainable,
    pick the closest FPR just above target and flag unattainable=True.
    Returns fields:
      thr_oriented, achieved_FPR_val, TPR_val, unattainable (bool)
    """
    fpr, tpr, thr = _roc_points(y, s_oriented)
    if len(fpr) == 0:
        return dict(thr_oriented=np.nan, achieved_FPR_val=np.nan, TPR_val=np.nan, unattainable=True)
    # indices with FPR <= target
    ok = np.where(fpr <= fpr_target + 1e-12)[0]
    if ok.size:
        idx = ok[0]  
        return dict(thr_oriented=float(thr[idx]),
                    achieved_FPR_val=float(fpr[idx]),
                    TPR_val=float(tpr[idx]),
                    unattainable=False)
    # fallback: closest from above
    above = np.argmin(np.maximum(fpr - fpr_target, 0.0))
    return dict(thr_oriented=float(thr[above]),
                achieved_FPR_val=float(fpr[above]),
                TPR_val=float(tpr[above]),
                unattainable=True)

def _zstats_nonmember(y: np.ndarray, s_oriented: np.ndarray) -> Tuple[float, float]:
    """Mean/std of oriented scores restricted to nonmembers (y==0)."""
    nm = s_oriented[y == 0]
    if nm.size == 0:
        return float('nan'), float('nan')
    mu = float(np.mean(nm))
    sd = float(np.std(nm) + EPS)
    return mu, sd

def _map_thr_to_raw(thr_oriented: float, flip: bool, domain: str) -> float:
    """Map oriented threshold back to raw scale."""
    if not np.isfinite(thr_oriented):
        return float('nan')
    if not flip:
        return float(thr_oriented)
    if domain == "prob":
        return float(1.0 - thr_oriented)
    return float(-thr_oriented)

def _zscore(thr_raw: float, mu_nm: float, sd_nm: float) -> float:
    if not np.isfinite(thr_raw) or not np.isfinite(mu_nm) or not np.isfinite(sd_nm) or sd_nm <= 0:
        return float('nan')
    return float((thr_raw - mu_nm) / sd_nm)

# -----------------------------
# utils
# -----------------------------
def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def load_selector_dir(sel_dir: str):
    X_path = os.path.join(sel_dir, "X_selected.npy")
    y_path = os.path.join(sel_dir, "y.npy")
    idx_path = os.path.join(sel_dir, "index.csv")
    feats_json = os.path.join(sel_dir, "selected_features.json")

    if not (os.path.isfile(X_path) and os.path.isfile(y_path) and os.path.isfile(idx_path) and os.path.isfile(feats_json)):
        raise FileNotFoundError(f"Missing one of required files in {sel_dir}")

    X = np.load(X_path)
    y = np.load(y_path).astype(int)
    index = pd.read_csv(idx_path)
    with open(feats_json, "r") as fh:
        sel = json.load(fh)
    if isinstance(sel, dict) and "selected_features" in sel:
        feat_names = sel["selected_features"]
    else:
        feat_names = sel

    if len(y) != len(index) or X.shape[0] != len(index):
        raise ValueError(f"Length mismatch in {sel_dir}: X={X.shape[0]} y={len(y)} index={len(index)}")

    # masks per split (drop unlabeled)
    lab = y >= 0
    split = index["split"].values
    m_train = (split == "train") & lab
    m_val   = (split == "val")   & lab
    m_test  = (split == "test")  & lab

    return {
        "X": X, "y": y,
        "feat_names": feat_names,
        "masks": {"train": m_train, "val": m_val, "test": m_test},
        "index": index,
    }

# -----------------------------
# metrics & thresholding
# -----------------------------

def summarize_thresholds_oriented(scores_val_raw: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
    """
    Clean + orient on VAL, then compute Youden and FPR@{1,10}.
    Return RAW thresholds (back-mapped) plus oriented ones and validation metrics,
    along with flip/domain and non-member baseline stats (raw).
    """
    yv, sv, dropped = _clean_scores(y_val, scores_val_raw)
    # Orientation
    s_or, flip, domain, auc_or = _orient_scores_for_auc(yv, sv)
    # Youden (tie-aware)
    yout = _youden_tie_aware(yv, s_or)
    youden_thr_or = yout["youden_thr_oriented"]
    youden_thr_raw = _map_thr_to_raw(youden_thr_or, flip, domain)

    # FPR targets
    f1 = _fpr_target_policy(yv, s_or, 0.01)
    f10 = _fpr_target_policy(yv, s_or, 0.10)
    thr_FPR1_or = f1["thr_oriented"];  thr_FPR1_raw = _map_thr_to_raw(thr_FPR1_or, flip, domain)
    thr_FPR10_or = f10["thr_oriented"]; thr_FPR10_raw = _map_thr_to_raw(thr_FPR10_or, flip, domain)

    # Percentile locations on oriented VAL
    pct_youden = _percentile_at_threshold(s_or, youden_thr_or)
    pct_fpr1   = _percentile_at_threshold(s_or, thr_FPR1_or)
    pct_fpr10  = _percentile_at_threshold(s_or, thr_FPR10_or)

    # Non-member baseline (z-score) — map to RAW scale
    mu_nm_or, sd_nm_or = _zstats_nonmember(yv, s_or)
    if not flip:
        mu_nm_raw, sd_nm_raw = mu_nm_or, sd_nm_or
    else:
        mu_nm_raw = (1.0 - mu_nm_or) if domain == "prob" else (-mu_nm_or)
        sd_nm_raw = sd_nm_or

    return {
        "flip": bool(flip), "domain": domain,
        "AUROC_val": float(auc_or),
        "dropped_val": int(dropped),
        # Youden: raw & oriented + metrics
        "youden_thr": float(youden_thr_raw),
        "youden_thr_oriented": float(youden_thr_or),
        "youden_TPR_val": float(yout["youden_TPR_val"]),
        "youden_FPR_val": float(yout["youden_FPR_val"]),
        "youden_Acc_val": float(yout["youden_Acc_val"]),
        # FPR1
        "thr_FPR1": float(thr_FPR1_raw),
        "thr_FPR1_oriented": float(thr_FPR1_or),
        "TPR_at_FPR1": float(f1["TPR_val"]),
        "achieved_FPR1": float(f1["achieved_FPR_val"]),
        "FPR1_unattainable": bool(f1["unattainable"]),
        # FPR10
        "thr_FPR10": float(thr_FPR10_raw),
        "thr_FPR10_oriented": float(thr_FPR10_or),
        "TPR_at_FPR10": float(f10["TPR_val"]),
        "achieved_FPR10": float(f10["achieved_FPR_val"]),
        "FPR10_unattainable": bool(f10["unattainable"]),
        # z-score thresholds on RAW scale
        "mu_nm": float(mu_nm_raw), "sd_nm": float(sd_nm_raw),
        "youden_thr_zscore": _zscore(youden_thr_raw, mu_nm_raw, sd_nm_raw),
        "thr_FPR1_zscore": _zscore(thr_FPR1_raw, mu_nm_raw, sd_nm_raw),
        "thr_FPR10_zscore": _zscore(thr_FPR10_raw, mu_nm_raw, sd_nm_raw),
        # percentile of oriented score distribution where each thr lies (VAL)
        "youden_thr_pct_val": pct_youden,    
        "thr_FPR1_pct_val": pct_fpr1,
        "thr_FPR10_pct_val": pct_fpr10,
        "mean_nm_val": float(mu_nm_or),
        "std_nm_val":  float(sd_nm_or),
    }



def threshold_at_target_tpr(scores_val: np.ndarray, y_val: np.ndarray, target_tpr: float) -> float:
    fpr, tpr, thr = roc_curve(y_val, scores_val)
    idx = int(np.nanargmin(np.abs(tpr - target_tpr)))
    return float(thr[idx])

def compute_curves(scores: np.ndarray, y: np.ndarray):
    fpr, tpr, thr_roc = roc_curve(y, scores)
    prec, rec, thr_pr = precision_recall_curve(y, scores)
    return (fpr, tpr, thr_roc), (rec, prec, thr_pr)

def eval_at_threshold(scores: np.ndarray, y: np.ndarray, thr: float) -> Dict[str, float]:
    yhat = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0,1]).ravel()
    P = tp + fn
    N = tn + fp
    tpr = tp / P if P > 0 else np.nan
    fpr = fp / N if N > 0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    acc = (tp + tn) / (P + N) if (P + N) > 0 else np.nan
    f1 = 2*prec*tpr/(prec+tpr) if (prec + tpr) > 0 else np.nan
    return dict(TPR=tpr, FPR=fpr, Precision=prec, Accuracy=acc, F1=f1, TP=tp, FP=fp, TN=tn, FN=fn)

def metrics_threshold_free(scores: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    out = {}
    try:
        out["AUROC"] = float(roc_auc_score(y, scores))
    except Exception:
        out["AUROC"] = float("nan")
    try:
        out["AUPRC"] = float(average_precision_score(y, scores))
    except Exception:
        out["AUPRC"] = float("nan")
    return out

# -----------------------------
# Aggregators
# -----------------------------
def train_lr(Xtr, ytr, Xval, yval, Cs=(0.01, 0.1, 1, 10), seed=42):
    best = None
    best_auc = -1
    for C in Cs:
        lr = LogisticRegression(
            penalty="l2", C=C, class_weight="balanced", max_iter=2000,
            solver="liblinear", random_state=seed
        )
        lr.fit(Xtr, ytr)
        p = lr.predict_proba(Xval)[:,1]

        try:
            auc = roc_auc_score(yval, p)
        except ValueError as e:
            warnings.warn(f"roc_auc_score failed: {e}", UndefinedMetricWarning)
            auc = -1

        if auc > best_auc:
            best_auc = auc
            best = ("lr", C, lr)
    return best

class MLPNet(nn.Module):
    def __init__(self, d_in: int, hidden: Tuple[int, ...], dropout: float):
        super().__init__()
        seq = []
        last = d_in
        for h in hidden:
            seq += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
            last = h
        seq += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*seq)
    def forward(self, x):
        return self.net(x).squeeze(-1)  

@torch.no_grad()
def _pred_proba(model: nn.Module, X: np.ndarray, device="cpu", batch=2048) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i:i+batch], dtype=torch.float32, device=device)
        logits = model(xb)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0)

def train_mlp_once(Xtr, ytr, Xval, yval, hidden, dropout, lr, wd, max_epochs=100, patience=10, seed=42, device="cpu"):
    set_seeds(seed)
    d_in = Xtr.shape[1]
    model = MLPNet(d_in, hidden, dropout).to(device)
    n1 = max(int((ytr==1).sum()), 1)
    n0 = max(int((ytr==0).sum()), 1)
    pos_weight = torch.tensor(n0 / n1, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_auc = -1
    best_state = None
    bad = 0

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=device)

    for epoch in range(max_epochs):
        model.train()
        logits = model(Xtr_t)
        loss = criterion(logits, ytr_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        p_val = _pred_proba(model, Xval, device=device)
        try:
            auc = roc_auc_score(yval, p_val)
        except ValueError as e:
            warnings.warn(f"roc_auc_score failed: {e}", UndefinedMetricWarning)
            auc = -1

        if auc > best_auc + 1e-6:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_auc

def train_mlp_grid(Xtr, ytr, Xval, yval, seed=42, device="cpu"):
    grid_hidden = [(64,), (128, 64)]
    grid_dropout = [0.1, 0.2]
    grid_lr = [1e-3, 3e-4]
    grid_wd = [0.0, 1e-4, 1e-3]
    best = None
    best_auc = -1
    for h in grid_hidden:
        for dp in grid_dropout:
            for lr in grid_lr:
                for wd in grid_wd:
                    m, auc = train_mlp_once(Xtr, ytr, Xval, yval, h, dp, lr, wd, seed=seed, device=device)
                    if auc > best_auc:
                        best_auc = auc
                        best = ("mlp", (h, dp, lr, wd), m)
    return best  

def refit_mlp(Xtrval, ytrval, hyp, seed=42, device="cpu"):
    h, dp, lr, wd = hyp
    # train with modest epochs, no val
    set_seeds(seed)
    d_in = Xtrval.shape[1]
    model = MLPNet(d_in, h, dp).to(device)
    n1 = max(int((ytrval==1).sum()), 1)
    n0 = max(int((ytrval==0).sum()), 1)
    pos_weight = torch.tensor(n0 / n1, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    X_t = torch.tensor(Xtrval, dtype=torch.float32, device=device)
    y_t = torch.tensor(ytrval, dtype=torch.float32, device=device)
    max_epochs = 100
    for epoch in range(max_epochs):
        model.train()
        logits = model(X_t)
        loss = criterion(logits, y_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model

# -----------------------------
# MKMMD (multi-kernel mean difference) aggregator
# -----------------------------
def median_sqdist(X: np.ndarray, max_samples: int = 1024) -> float:
    n = len(X)
    if n <= 2:
        return 1.0
    idx = np.random.choice(n, size=min(n, max_samples), replace=False)
    A = X[idx]
    na = np.sum(A*A, axis=1, keepdims=True)
    D = na + na.T - 2 * (A @ A.T)
    D = D[np.triu_indices_from(D, k=1)]
    med = np.median(D[D>0]) if np.any(D>0) else 1.0
    return float(med if np.isfinite(med) and med > 0 else 1.0)

def rbf_kernel_diff_features(
    X_query: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    gammas: List[float],
    *,
    ref_cap_per_class: int = 20000,  
    block: int = 2048               
    ) -> np.ndarray:
    X0 = X_train[y_train == 0]
    X1 = X_train[y_train == 1]
    if len(X0) == 0 or len(X1) == 0:
        raise ValueError("MKMMD needs both classes in train.")

    # optional subsample references to keep memory bounded
    if ref_cap_per_class and len(X0) > ref_cap_per_class:
        idx = np.random.choice(len(X0), ref_cap_per_class, replace=False)
        X0 = X0[idx]
    if ref_cap_per_class and len(X1) > ref_cap_per_class:
        idx = np.random.choice(len(X1), ref_cap_per_class, replace=False)
        X1 = X1[idx]

    Q = len(X_query)
    M = len(gammas)
    out = np.zeros((Q, M), dtype=np.float64)

    # precompute norms of references
    n0 = np.sum(X0 * X0, axis=1)
    n1 = np.sum(X1 * X1, axis=1)

    for i in range(0, Q, block):
        Qb = X_query[i:i+block]
        nq = np.sum(Qb * Qb, axis=1, keepdims=True)  
        Q0 = nq + n0[None, :] - 2 * (Qb @ X0.T)
        Q1 = nq + n1[None, :] - 2 * (Qb @ X1.T)

        for m, g in enumerate(gammas):
            mu1 = np.exp(-g * Q1).mean(axis=1)  
            mu0 = np.exp(-g * Q0).mean(axis=1)
            out[i:i+len(Qb), m] = (mu1 - mu0)

    return out.astype(np.float32)

def fit_mkmmd(Xtr, ytr, Xval, yval, seed=42):
    set_seeds(seed)
    med2 = median_sqdist(Xtr)
    g0 = 1.0 / max(med2, 1e-12)
    gammas = [g0 * s for s in [0.25, 0.5, 1.0, 2.0, 4.0]]

    Ztr = rbf_kernel_diff_features(Xtr, Xtr, ytr, gammas)
    Zval = rbf_kernel_diff_features(Xval, Xtr, ytr, gammas)

    best = None
    best_auc = -1
    for C in (0.01, 0.1, 1, 10):
        clf = LogisticRegression(
            penalty="l2", C=C, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=seed
        )
        clf.fit(Ztr, ytr)
        p = clf.predict_proba(Zval)[:,1]
        
        try:
            auc = roc_auc_score(yval, p)
        except ValueError as e:
            warnings.warn(f"roc_auc_score failed: {e}", UndefinedMetricWarning)
            auc = -1

        if auc > best_auc:
            best_auc = auc
            best = (gammas, C, clf)

    return best  

def apply_mkmmd(best, Xtr, ytr, Xq):
    gammas, C, clf = best
    Zq = rbf_kernel_diff_features(Xq, Xtr, ytr, gammas)
    return clf.predict_proba(Zq)[:,1]


def make_oof_meta_features(Xtr, ytr, *, seed=42, device="cpu", n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    Z_oof = np.zeros((len(ytr), 2), dtype=float) 
    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xtr, ytr)):
        # base LR tuned on fold-val
        _, C_lr_f, lr_f = train_lr(Xtr[tr_idx], ytr[tr_idx], Xtr[va_idx], ytr[va_idx], seed=seed+fold)
        p_va_lr = lr_f.predict_proba(Xtr[va_idx])[:, 1]
        # base MLP tuned on fold-val
        _, hyp_mlp_f, mlp_f = train_mlp_grid(Xtr[tr_idx], ytr[tr_idx], Xtr[va_idx], ytr[va_idx],
                                             seed=seed+fold, device=device)
        p_va_mlp = _pred_proba(mlp_f, Xtr[va_idx], device=device)
        Z_oof[va_idx, 0] = p_va_lr
        Z_oof[va_idx, 1] = p_va_mlp
    return Z_oof

def fit_meta_on_oof(Z_oof, ytr, *, seed=42):
    best_auc, best_C, best_meta = -1, None, None
    Cs = (0.01, 0.1, 1, 10)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for C in Cs:
        aucs = []
        for tr_idx, va_idx in skf.split(Z_oof, ytr):
            meta = LogisticRegression(penalty="l2", C=C, class_weight="balanced",
                                      solver="liblinear", max_iter=2000, random_state=seed)
            meta.fit(Z_oof[tr_idx], ytr[tr_idx])
            p = meta.predict_proba(Z_oof[va_idx])[:, 1]
            try:
                aucs.append(roc_auc_score(ytr[va_idx], p))
            except Exception:
                pass
        mauc = np.mean(aucs) if aucs else -1
        if mauc > best_auc:
            best_auc, best_C = mauc, C
            best_meta = LogisticRegression(penalty="l2", C=C, class_weight="balanced",
                                           solver="liblinear", max_iter=2000, random_state=seed).fit(Z_oof, ytr)
    return best_meta, best_C
# -----------------------------
# main evaluation routine
# -----------------------------
def evaluate_selector(sel_name: str, sel_dir: str, out_root: str, device: str = "cpu", seed: int = 42):
    print(f"\n=== evaluating: {sel_name} ===")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    data = load_selector_dir(sel_dir)
    X, y = data["X"], data["y"]
    masks = data["masks"]
    feat_names = data["feat_names"]

    Xtr, ytr = X[masks["train"]], y[masks["train"]]
    Xval, yval = X[masks["val"]],   y[masks["val"]]
    Xte, yte   = X[masks["test"]],  y[masks["test"]]

    ntr, nval, nte = len(ytr), len(yval), len(yte)
    print(f"train={ntr}  val={nval}  test={nte}")

    out_dir = os.path.join(out_root, sel_name)
    ensure_dir(out_dir)
    ensure_dir(os.path.join(out_dir, "roc_pr_curves"))

    export_dir = os.path.join(out_dir, "export")
    ensure_dir(export_dir)

    # ------------------ single-feature baselines ------------------
    sf_rows = []
    for j, fname in enumerate(feat_names):
        s_val = Xval[:, j]   
        s_te  = Xte[:, j]    

        # --- derive thresholds on oriented VAL, then map back to RAW ---
        thrinfo = summarize_thresholds_oriented(s_val, yval)


        
        s_val_or = _apply_orientation(s_val, thrinfo["flip"], thrinfo["domain"])
        
        s_te_or  = _apply_orientation(s_te,  thrinfo["flip"], thrinfo["domain"])  # still used for thresholded evals
        # tf = metrics_threshold_free(s_te, yte)  # AUROC/AUPRC on RAW TEST
        tf_raw = metrics_threshold_free(s_te, yte)

        s_te_or_disp, flip_test, domain_test, _ = _orient_scores_for_auc(yte, s_te)
        tf_or  = metrics_threshold_free(s_te_or_disp, yte)

        row = {
            "feature": fname,
            "AUROC_test": tf_raw["AUROC"],
            "AUPRC_test": tf_raw["AUPRC"],
            "AUROC_test_oriented": tf_or["AUROC"],
            "AUPRC_test_oriented": tf_or["AUPRC"],

            "flip": thrinfo["flip"],
            "domain": thrinfo["domain"],
            "AUROC_val": thrinfo["AUROC_val"],
            "dropped_val": thrinfo["dropped_val"],

            "mu_nm": thrinfo["mu_nm"],
            "sd_nm": thrinfo["sd_nm"],

            "youden_thr_zscore": thrinfo["youden_thr_zscore"],
            "thr_FPR1_zscore": thrinfo["thr_FPR1_zscore"],
            "thr_FPR10_zscore": thrinfo["thr_FPR10_zscore"],

            "youden_thr_oriented": thrinfo["youden_thr_oriented"],
            "thr_FPR1_oriented": thrinfo["thr_FPR1_oriented"],
            "thr_FPR10_oriented": thrinfo["thr_FPR10_oriented"],
        }

        row["youden_thr_pct_val"] = thrinfo["youden_thr_pct_val"]
        row["thr_FPR1_pct_val"]   = thrinfo["thr_FPR1_pct_val"]
        row["thr_FPR10_pct_val"]  = thrinfo["thr_FPR10_pct_val"]
        row["mean_nm_val"] = thrinfo["mean_nm_val"]
        row["std_nm_val"]  = thrinfo["std_nm_val"]
        row["AUROC_test_sym"] = max(tf_raw["AUROC"], 1.0 - tf_raw["AUROC"])

        # --- LEGACY fields (RAW thresholds) kept for decisions.py ---

        ythr_or = thrinfo["youden_thr_oriented"]
        metr = eval_at_threshold(s_te_or, yte, ythr_or)
        row.update({
            "youden_thr": thrinfo["youden_thr"],  
            "youden_TPR": metr["TPR"], "youden_FPR": metr["FPR"],
            "youden_Acc": metr["Accuracy"], "youden_Prec": metr["Precision"], "youden_F1": metr["F1"],
            "youden_TPR_val": thrinfo["youden_TPR_val"],
            "youden_FPR_val": thrinfo["youden_FPR_val"],
            "youden_Acc_val": thrinfo["youden_Acc_val"],
        })

 
        for p in (1, 10):
            t_or = thrinfo[f"thr_FPR{p}_oriented"]
            metr = eval_at_threshold(s_te_or, yte, t_or)
            row[f"TPR_at_FPR{p}"] = metr["TPR"]
            row[f"thr_FPR{p}"] = thrinfo[f"thr_FPR{p}"] 
            # also export what VAL actually achieved
            row[f"achieved_FPR{p}"] = thrinfo[f"achieved_FPR{p}"]
            row[f"FPR{p}_unattainable"] = thrinfo[f"FPR{p}_unattainable"]

          
        tpr90_thr_or = threshold_at_target_tpr(s_val_or, yval, 0.90)
        metr = eval_at_threshold(s_te_or, yte, tpr90_thr_or)
        row["thr_TPR90"] = tpr90_thr_or
        row["FPR_at_TPR90"] = metr["FPR"]

        (fpr, tpr, thr_roc), (rec, prec, thr_pr) = compute_curves(s_te, yte)
        pd.DataFrame({"fpr":fpr, "tpr":tpr, "thr":thr_roc}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"{fname}_roc.csv"), index=False)
        pd.DataFrame({"recall":rec, "precision":prec}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"{fname}_pr.csv"), index=False)

        sf_rows.append(row)
        
    pd.DataFrame(sf_rows).to_csv(os.path.join(out_dir, "single_features.csv"), index=False)

    # ------------------ aggregators ------------------
    agg_rows = []

    # guards: need both classes in train/val
    def both_classes(yvec):
        u = np.unique(yvec)
        return (0 in u) and (1 in u)

    # A) Logistic Regression
    if both_classes(ytr) and both_classes(yval):
        tag, C, lr_model = train_lr(Xtr, ytr, Xval, yval, seed=seed)
        Xtv = np.vstack([Xtr, Xval]); ytv = np.concatenate([ytr, yval])
        lr_f = LogisticRegression(
            penalty="l2", C=C, class_weight="balanced", max_iter=2000,
            solver="liblinear", random_state=seed
        ).fit(Xtv, ytv)
        p_val = lr_model.predict_proba(Xval)[:,1]
        p_te  = lr_f.predict_proba(Xte)[:,1]

        np.save(os.path.join(out_dir, "LR_scores_test.npy"), p_te)
        np.save(os.path.join(out_dir, "LR_scores_val.npy"), p_val)
        np.save(os.path.join(out_dir, "LR_labels_test.npy"), yte)
        np.save(os.path.join(out_dir, "LR_labels_val.npy"), yval)
   
        thrinfo = summarize_thresholds_oriented(p_val, yval)
    
        p_te_or = _apply_orientation(p_te, thrinfo["flip"], thrinfo["domain"])  
        tf_raw = metrics_threshold_free(p_te, yte)       

        p_te_or_disp, flip_test_lr, domain_test_lr, _ = _orient_scores_for_auc(yte, p_te)
        tf_or  = metrics_threshold_free(p_te_or_disp, yte)

        row = {
            "aggregator":"LR",
            "AUROC_test": tf_raw["AUROC"], "AUPRC_test": tf_raw["AUPRC"],
            "AUROC_test_oriented": tf_or["AUROC"], "AUPRC_test_oriented": tf_or["AUPRC"],
            "flip": thrinfo["flip"], "domain": thrinfo["domain"], "AUROC_val": thrinfo["AUROC_val"],
            "dropped_val": thrinfo["dropped_val"],
            "mu_nm": thrinfo["mu_nm"], "sd_nm": thrinfo["sd_nm"],
            "youden_thr_zscore": thrinfo["youden_thr_zscore"],
            "thr_FPR1_zscore": thrinfo["thr_FPR1_zscore"],
            "thr_FPR10_zscore": thrinfo["thr_FPR10_zscore"],
            "youden_thr_oriented": thrinfo["youden_thr_oriented"],
            "thr_FPR1_oriented": thrinfo["thr_FPR1_oriented"],
            "thr_FPR10_oriented": thrinfo["thr_FPR10_oriented"],
        }
  
        
        ythr_or = thrinfo["youden_thr_oriented"]
        metr = eval_at_threshold(p_te_or, yte, ythr_or)
        row.update({
            "youden_thr": thrinfo["youden_thr"], 
            "youden_TPR": metr["TPR"], "youden_FPR": metr["FPR"],
            "youden_Acc": metr["Accuracy"], "youden_Prec": metr["Precision"], "youden_F1": metr["F1"],
            "youden_TPR_val": thrinfo["youden_TPR_val"],
            "youden_FPR_val": thrinfo["youden_FPR_val"],
            "youden_Acc_val": thrinfo["youden_Acc_val"],
        })


        for p in (1,10):
            t_or = thrinfo[f"thr_FPR{p}_oriented"]
            metr = eval_at_threshold(p_te_or, yte, t_or)
            row[f"TPR_at_FPR{p}"] = metr["TPR"]
            row[f"thr_FPR{p}"] = thrinfo[f"thr_FPR{p}"]  
            row[f"achieved_FPR{p}"] = thrinfo[f"achieved_FPR{p}"]
            row[f"FPR{p}_unattainable"] = thrinfo[f"FPR{p}_unattainable"]

        t_or = threshold_at_target_tpr(_apply_orientation(p_val, thrinfo["flip"], thrinfo["domain"]), yval, 0.90)
        metr = eval_at_threshold(p_te_or, yte, t_or)
        row["thr_TPR90"] = t_or
        row["FPR_at_TPR90"] = metr["FPR"]
        row["AUROC_test_sym"] = max(tf_raw["AUROC"], 1.0 - tf_raw["AUROC"])

        (fpr, tpr, thr_roc), (rec, prec, thr_pr) = compute_curves(p_te, yte)      
        pd.DataFrame({"fpr":fpr, "tpr":tpr, "thr":thr_roc}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"LR_roc.csv"), index=False)
        pd.DataFrame({"recall":rec, "precision":prec}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"LR_pr.csv"), index=False)

        # --- EXPORT LR for Step-2b ---
        lr_export = {
            "agg_id": f"{sel_name}::LR",
            "selector": sel_name,
            "model": "LR",
            "feature_names": feat_names,                 
            "weights": lr_f.coef_.ravel().tolist(),      
            "bias": float(lr_f.intercept_[0]),
            "transform": { "standardize": False }        
        }
        with open(os.path.join(export_dir, "lr_model.json"), "w") as fh:
            json.dump(lr_export, fh, indent=2)
        
        row["youden_thr_pct_val"] = thrinfo["youden_thr_pct_val"]
        row["thr_FPR1_pct_val"]   = thrinfo["thr_FPR1_pct_val"]
        row["thr_FPR10_pct_val"]  = thrinfo["thr_FPR10_pct_val"]
        row["mean_nm_val"] = thrinfo["mean_nm_val"]
        row["std_nm_val"]  = thrinfo["std_nm_val"]

        agg_rows.append(row)
    else:
        print("[warn] LR skipped: missing class in train/val")

    # B) MLP
    if both_classes(ytr) and both_classes(yval):
        tag, hyp, mlp_model_val = train_mlp_grid(Xtr, ytr, Xval, yval, seed=seed, device=device)
        p_val = _pred_proba(mlp_model_val, Xval, device=device)
        Xtv = np.vstack([Xtr, Xval]); ytv = np.concatenate([ytr, yval])
        mlp_f = refit_mlp(Xtv, ytv, hyp, seed=seed, device=device)
        p_te = _pred_proba(mlp_f, Xte, device=device)

        np.save(os.path.join(out_dir, "MLP_scores_test.npy"), p_te)
        np.save(os.path.join(out_dir, "MLP_scores_val.npy"), p_val)
        np.save(os.path.join(out_dir, "MLP_labels_test.npy"), yte)
        np.save(os.path.join(out_dir, "MLP_labels_val.npy"), yval)

      

        thrinfo = summarize_thresholds_oriented(p_val, yval)

        p_te_or = _apply_orientation(p_te, thrinfo["flip"], thrinfo["domain"])   
        tf_raw  = metrics_threshold_free(p_te, yte)

        # --- display-only TEST orientation ---
        p_te_or_disp, flip_test_mlp, domain_test_mlp, _ = _orient_scores_for_auc(yte, p_te)
        tf_or   = metrics_threshold_free(p_te_or_disp, yte)

        row = {
            "aggregator":"MLP",
            "AUROC_test": tf_raw["AUROC"], "AUPRC_test": tf_raw["AUPRC"],
            "AUROC_test_oriented": tf_or["AUROC"], "AUPRC_test_oriented": tf_or["AUPRC"],
            "flip": thrinfo["flip"], "domain": thrinfo["domain"], "AUROC_val": thrinfo["AUROC_val"],
            "dropped_val": thrinfo["dropped_val"],
            "mu_nm": thrinfo["mu_nm"], "sd_nm": thrinfo["sd_nm"],
            "youden_thr_zscore": thrinfo["youden_thr_zscore"],
            "thr_FPR1_zscore": thrinfo["thr_FPR1_zscore"],
            "thr_FPR10_zscore": thrinfo["thr_FPR10_zscore"],
            "youden_thr_oriented": thrinfo["youden_thr_oriented"],
            "thr_FPR1_oriented": thrinfo["thr_FPR1_oriented"],
            "thr_FPR10_oriented": thrinfo["thr_FPR10_oriented"],
        }
   
        
        ythr_or = thrinfo["youden_thr_oriented"]
        metr = eval_at_threshold(p_te_or, yte, ythr_or)
        row.update({
            "youden_thr": thrinfo["youden_thr"],  # keep RAW in CSV
            "youden_TPR": metr["TPR"], "youden_FPR": metr["FPR"],
            "youden_Acc": metr["Accuracy"], "youden_Prec": metr["Precision"], "youden_F1": metr["F1"],
            "youden_TPR_val": thrinfo["youden_TPR_val"],
            "youden_FPR_val": thrinfo["youden_FPR_val"],
            "youden_Acc_val": thrinfo["youden_Acc_val"],
        })
   
        for p in (1,10):
            t_or = thrinfo[f"thr_FPR{p}_oriented"]
            metr = eval_at_threshold(p_te_or, yte, t_or)
            row[f"TPR_at_FPR{p}"] = metr["TPR"]
            row[f"thr_FPR{p}"] = thrinfo[f"thr_FPR{p}"]  # RAW for logging
            row[f"achieved_FPR{p}"] = thrinfo[f"achieved_FPR{p}"]
            row[f"FPR{p}_unattainable"] = thrinfo[f"FPR{p}_unattainable"]

        t_or = threshold_at_target_tpr(_apply_orientation(p_val, thrinfo["flip"], thrinfo["domain"]), yval, 0.90)
        metr = eval_at_threshold(p_te_or, yte, t_or)
        row["thr_TPR90"] = t_or
        row["FPR_at_TPR90"] = metr["FPR"]
        row["AUROC_test_sym"] = max(tf_raw["AUROC"], 1.0 - tf_raw["AUROC"])

        (fpr, tpr, thr_roc), (rec, prec, thr_pr) = compute_curves(p_te, yte)      # curves on RAW TEST
        pd.DataFrame({"fpr":fpr, "tpr":tpr, "thr":thr_roc}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"MLP_roc.csv"), index=False)
        pd.DataFrame({"recall":rec, "precision":prec}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"MLP_pr.csv"), index=False)

        
        # --- EXPORT MLP for Step-2b ---
        mlp_ckpt = {
            "state_dict": {k: v.detach().cpu().numpy().tolist() for k, v in mlp_f.state_dict().items()},
            "hyp": [list(hyp[0]), float(hyp[1]), float(hyp[2]), float(hyp[3])],  # (hidden_list, dropout, lr, wd)
            "d_in": int(Xtv.shape[1])
        }
        with open(os.path.join(export_dir, "mlp.pt.json"), "w") as fh:
            json.dump(mlp_ckpt, fh)  

        mlp_meta = {
            "agg_id": f"{sel_name}::MLP",
            "selector": sel_name,
            "feature_names": feat_names,
            "transform": { "standardize": False }
        }
        with open(os.path.join(export_dir, "mlp_features.json"), "w") as fh:
            json.dump(mlp_meta, fh, indent=2)
        
        row["youden_thr_pct_val"] = thrinfo["youden_thr_pct_val"]
        row["thr_FPR1_pct_val"]   = thrinfo["thr_FPR1_pct_val"]
        row["thr_FPR10_pct_val"]  = thrinfo["thr_FPR10_pct_val"]
        row["mean_nm_val"] = thrinfo["mean_nm_val"]
        row["std_nm_val"]  = thrinfo["std_nm_val"]

        agg_rows.append(row)
    else:
        print("[warn] MLP skipped: missing class in train/val")

    # C) Stacking (LR+MLP → meta LR trained on OOF from TRAIN; thresholds from VAL)
    if both_classes(ytr) and both_classes(yval):
        # (1) Base models on TRAIN to get VAL features
        _, C_lr, lr_tr = train_lr(Xtr, ytr, Xval, yval, seed=seed)
        p_val_lr = lr_tr.predict_proba(Xval)[:, 1]
        _, hyp_mlp, mlp_tr = train_mlp_grid(Xtr, ytr, Xval, yval, seed=seed, device=device)
        p_val_mlp = _pred_proba(mlp_tr, Xval, device=device)
        Z_val = np.stack([p_val_lr, p_val_mlp], axis=1)

        # (2) OOF meta-training features from TRAIN only
        Z_oof = make_oof_meta_features(Xtr, ytr, seed=seed, device=device, n_splits=5)

        # (3) Fit meta on OOF with CV to pick C, then train on full OOF
        meta, C_meta = fit_meta_on_oof(Z_oof, ytr, seed=seed)

        # (4) Refit bases on TRAIN+VAL and build TEST features, then apply meta
        Xtv = np.vstack([Xtr, Xval]); ytv = np.concatenate([ytr, yval])
        lr_f = LogisticRegression(
            penalty="l2", C=C_lr, class_weight="balanced", solver="liblinear",
            max_iter=2000, random_state=seed
        ).fit(Xtv, ytv)
        mlp_f = refit_mlp(Xtv, ytv, hyp_mlp, seed=seed, device=device)

        p_te_lr  = lr_f.predict_proba(Xte)[:, 1]
        p_te_mlp = _pred_proba(mlp_f, Xte, device=device)
        Z_te = np.stack([p_te_lr, p_te_mlp], axis=1)

        # (5) Thresholds from VAL (meta applied to Z_val); evaluate on TEST
        p_val_meta = meta.predict_proba(Z_val)[:, 1]
        p_te_meta  = meta.predict_proba(Z_te)[:, 1]

        np.save(os.path.join(out_dir, "STACK_scores_test.npy"), p_te_meta)
        np.save(os.path.join(out_dir, "STACK_scores_val.npy"), p_val_meta)
        np.save(os.path.join(out_dir, "STACK_labels_test.npy"), yte)
        np.save(os.path.join(out_dir, "STACK_labels_val.npy"), yval)

   
        thrinfo = summarize_thresholds_oriented(p_val_meta, yval)


        p_te_meta_or = _apply_orientation(p_te_meta, thrinfo["flip"], thrinfo["domain"])  # for THRESHOLDED evals
        tf_raw = metrics_threshold_free(p_te_meta, yte)

        # --- display-only TEST orientation ---
        p_te_meta_or_disp, flip_test_meta, domain_test_meta, _ = _orient_scores_for_auc(yte, p_te_meta)
        tf_or  = metrics_threshold_free(p_te_meta_or_disp, yte)
        row = {
            "aggregator":"STACK",
            "AUROC_test": tf_raw["AUROC"], "AUPRC_test": tf_raw["AUPRC"],
            "AUROC_test_oriented": tf_or["AUROC"], "AUPRC_test_oriented": tf_or["AUPRC"],
            "flip": thrinfo["flip"], "domain": thrinfo["domain"], "AUROC_val": thrinfo["AUROC_val"],
            "dropped_val": thrinfo["dropped_val"],
            "mu_nm": thrinfo["mu_nm"], "sd_nm": thrinfo["sd_nm"],
            "youden_thr_zscore": thrinfo["youden_thr_zscore"],
            "thr_FPR1_zscore": thrinfo["thr_FPR1_zscore"],
            "thr_FPR10_zscore": thrinfo["thr_FPR10_zscore"],
            "youden_thr_oriented": thrinfo["youden_thr_oriented"],
            "thr_FPR1_oriented": thrinfo["thr_FPR1_oriented"],
            "thr_FPR10_oriented": thrinfo["thr_FPR10_oriented"],
        }
 

        ythr_or = thrinfo["youden_thr_oriented"]
        
        metr = eval_at_threshold(p_te_meta_or, yte, ythr_or)
        row.update({
            "youden_thr": thrinfo["youden_thr"],  # keep RAW in CSV
            "youden_TPR": metr["TPR"], "youden_FPR": metr["FPR"],
            "youden_Acc": metr["Accuracy"], "youden_Prec": metr["Precision"], "youden_F1": metr["F1"],
            "youden_TPR_val": thrinfo["youden_TPR_val"],
            "youden_FPR_val": thrinfo["youden_FPR_val"],
            "youden_Acc_val": thrinfo["youden_Acc_val"],
        })


        for p in (1,10):
            t_or = thrinfo[f"thr_FPR{p}_oriented"]
            metr = eval_at_threshold(p_te_meta_or, yte, t_or)
            row[f"TPR_at_FPR{p}"] = metr["TPR"]
            row[f"thr_FPR{p}"] = thrinfo[f"thr_FPR{p}"]  # RAW for logging
            row[f"achieved_FPR{p}"] = thrinfo[f"achieved_FPR{p}"]
            row[f"FPR{p}_unattainable"] = thrinfo[f"FPR{p}_unattainable"]

        t_or = threshold_at_target_tpr(_apply_orientation(p_val_meta, thrinfo["flip"], thrinfo["domain"]), yval, 0.90)

        metr = eval_at_threshold(p_te_meta_or, yte, t_or)
        row["thr_TPR90"] = t_or
        row["FPR_at_TPR90"] = metr["FPR"]
        row["AUROC_test_sym"] = max(tf_raw["AUROC"], 1.0 - tf_raw["AUROC"])

      
        (fpr, tpr, thr_roc), (rec, prec, thr_pr) = compute_curves(p_te_meta, yte)
        pd.DataFrame({"fpr":fpr, "tpr":tpr, "thr":thr_roc}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"STACK_roc.csv"), index=False)
        pd.DataFrame({"recall":rec, "precision":prec}).to_csv(
            os.path.join(out_dir, "roc_pr_curves", f"STACK_pr.csv"), index=False)

        
        # --- EXPORT STACK (meta LR) for Step-2b ---
    
        joblib.dump(meta, os.path.join(export_dir, "stack_meta.joblib"))
        stack_meta = {
            "agg_id": f"{sel_name}::STACK",
            "selector": sel_name,
            "base": ["LR", "MLP"],              # base learners required at inference
            "transform": { "standardize": False }
        }
        with open(os.path.join(export_dir, "stack_meta.json"), "w") as fh:
            json.dump(stack_meta, fh, indent=2)
        
        row["youden_thr_pct_val"] = thrinfo["youden_thr_pct_val"]
        row["thr_FPR1_pct_val"]   = thrinfo["thr_FPR1_pct_val"]
        row["thr_FPR10_pct_val"]  = thrinfo["thr_FPR10_pct_val"]
        row["mean_nm_val"] = thrinfo["mean_nm_val"]
        row["std_nm_val"]  = thrinfo["std_nm_val"]
        
        agg_rows.append(row)
    else:
        print("[warn] STACK skipped: missing class in train/val")

    # D) MKMMD (multi-kernel mean difference)
    if both_classes(ytr) and both_classes(yval):
        try:
            gammas, C_mmd, clf_mmd = fit_mkmmd(Xtr, ytr, Xval, yval, seed=seed)

            # ---- Refit on TRAIN+VAL with chosen C, and use TRAIN+VAL as reference set ----
            Xtv = np.vstack([Xtr, Xval]); ytv = np.concatenate([ytr, yval])

            # Rebuild features against TRAIN+VAL reference
            Z_val_tv = rbf_kernel_diff_features(Xval, Xtv, ytv, gammas)
            Z_tv     = rbf_kernel_diff_features(Xtv,  Xtv, ytv, gammas)
            clf_refit = LogisticRegression(
                penalty="l2", C=C_mmd, class_weight="balanced",
                solver="liblinear", max_iter=2000, random_state=seed
            ).fit(Z_tv, ytv)

            # Take thresholds from the refit model’s VAL predictions
            p_val = clf_refit.predict_proba(Z_val_tv)[:, 1]

            # TEST predictions
            Z_te = rbf_kernel_diff_features(Xte, Xtv, ytv, gammas)
            p_te = clf_refit.predict_proba(Z_te)[:, 1]

            np.save(os.path.join(out_dir, "MKMMD_scores_test.npy"), p_te)
            np.save(os.path.join(out_dir, "MKMMD_scores_val.npy"), p_val)
            np.save(os.path.join(out_dir, "MKMMD_labels_test.npy"), yte)
            np.save(os.path.join(out_dir, "MKMMD_labels_val.npy"), yval)

        

            thrinfo = summarize_thresholds_oriented(p_val, yval)
      

            p_te_or = _apply_orientation(p_te, thrinfo["flip"], thrinfo["domain"])  # for THRESHOLDED evals
            tf_raw  = metrics_threshold_free(p_te, yte)

            # --- display-only TEST orientation ---
            p_te_or_disp, flip_test_mmd, domain_test_mmd, _ = _orient_scores_for_auc(yte, p_te)
            tf_or   = metrics_threshold_free(p_te_or_disp, yte)

            row = {
                "aggregator":"MKMMD",
                "AUROC_test": tf_raw["AUROC"], "AUPRC_test": tf_raw["AUPRC"],
                "AUROC_test_oriented": tf_or["AUROC"], "AUPRC_test_oriented": tf_or["AUPRC"],
                "flip": thrinfo["flip"], "domain": thrinfo["domain"], "AUROC_val": thrinfo["AUROC_val"],
                "dropped_val": thrinfo["dropped_val"],
                "mu_nm": thrinfo["mu_nm"], "sd_nm": thrinfo["sd_nm"],
                "youden_thr_zscore": thrinfo["youden_thr_zscore"],
                "thr_FPR1_zscore": thrinfo["thr_FPR1_zscore"],
                "thr_FPR10_zscore": thrinfo["thr_FPR10_zscore"],
                "youden_thr_oriented": thrinfo["youden_thr_oriented"],
                "thr_FPR1_oriented": thrinfo["thr_FPR1_oriented"],
                "thr_FPR10_oriented": thrinfo["thr_FPR10_oriented"],
            }
        

            ythr_or = thrinfo["youden_thr_oriented"]
            metr = eval_at_threshold(p_te_or, yte, ythr_or)
            row.update({
                "youden_thr": thrinfo["youden_thr"],  # keep RAW in CSV
                "youden_TPR": metr["TPR"], "youden_FPR": metr["FPR"],
                "youden_Acc": metr["Accuracy"], "youden_Prec": metr["Precision"], "youden_F1": metr["F1"],
                "youden_TPR_val": thrinfo["youden_TPR_val"],
                "youden_FPR_val": thrinfo["youden_FPR_val"],
                "youden_Acc_val": thrinfo["youden_Acc_val"],
            })
        
            
            for p in (1,10):
                t_or = thrinfo[f"thr_FPR{p}_oriented"]
                metr = eval_at_threshold(p_te_or, yte, t_or)
                row[f"TPR_at_FPR{p}"] = metr["TPR"]
                row[f"thr_FPR{p}"] = thrinfo[f"thr_FPR{p}"]  # RAW for logging
                row[f"achieved_FPR{p}"] = thrinfo[f"achieved_FPR{p}"]
                row[f"FPR{p}_unattainable"] = thrinfo[f"FPR{p}_unattainable"]


            t_or = threshold_at_target_tpr(_apply_orientation(p_val, thrinfo["flip"], thrinfo["domain"]), yval, 0.90)
            metr = eval_at_threshold(p_te_or, yte, t_or)
            row["thr_TPR90"] = t_or
            row["FPR_at_TPR90"] = metr["FPR"]
            row["AUROC_test_sym"] = max(tf_raw["AUROC"], 1.0 - tf_raw["AUROC"])

            (fpr, tpr, thr_roc), (rec, prec, thr_pr) = compute_curves(p_te, yte)      # curves on RAW TEST
            pd.DataFrame({"fpr":fpr, "tpr":tpr, "thr":thr_roc}).to_csv(
                os.path.join(out_dir, "roc_pr_curves", f"MKMMD_roc.csv"), index=False)
            pd.DataFrame({"recall":rec, "precision":prec}).to_csv(
                os.path.join(out_dir, "roc_pr_curves", f"MKMMD_pr.csv"), index=False)

            
            # --- EXPORT MKMMD for Step-2b ---
            # Save reference set (Xtv, ytv), kernel gammas, chosen C, and the LR head.
            np.savez_compressed(
                os.path.join(export_dir, "mkmmd.npz"),
                gammas=np.asarray(gammas, dtype=np.float32),
                C_mmd=np.asarray(C_mmd, dtype=np.float32),
                X_train_ref=Xtv.astype(np.float32),
                y_train_ref=ytv.astype(np.int32),
            )
            joblib.dump(clf_refit, os.path.join(export_dir, "mkmmd_head.joblib"))
            mkmmd_meta = {
                "agg_id": f"{sel_name}::MKMMD",
                "selector": sel_name,
                "feature_names": feat_names,
                "transform": { "standardize": False }
            }
            with open(os.path.join(export_dir, "mkmmd_features.json"), "w") as fh:
                json.dump(mkmmd_meta, fh, indent=2)
            
            row["youden_thr_pct_val"] = thrinfo["youden_thr_pct_val"]
            row["thr_FPR1_pct_val"]   = thrinfo["thr_FPR1_pct_val"]
            row["thr_FPR10_pct_val"]  = thrinfo["thr_FPR10_pct_val"]
            row["mean_nm_val"] = thrinfo["mean_nm_val"]
            row["std_nm_val"]  = thrinfo["std_nm_val"]
            
            agg_rows.append(row)
        except Exception as e:
            print(f"[warn] MKMMD skipped: {e}")
    else:
        print("[warn] MKMMD skipped: missing class in train/val")

    pd.DataFrame(agg_rows).to_csv(os.path.join(out_dir, "aggregators.csv"), index=False)

    # stash thresholds used for aggregators (for reproducibility)
    for name, csv_name in [("LR","LR"),("MLP","MLP"),("STACK","STACK"),("MKMMD","MKMMD")]:
        p = os.path.join(out_dir, "roc_pr_curves", f"{csv_name}_roc.csv")
        if os.path.isfile(p):
            pass

def main():
    ap = argparse.ArgumentParser("Evaluate proposed features with single-feature & aggregators")
    ap.add_argument("--proposed_dir", default="workdir/proposed",
                    help="Directory containing selector subfolders (none_k.., mrmr_k.., etc.)")
    ap.add_argument("--out_dir", default="workdir/eval", help="Where to save evaluation artifacts")
    ap.add_argument("--selectors", nargs="+", default=None,
                    help="Selector folder names under proposed_dir. If omitted, auto-detect *k*_par* dirs.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seeds(args.seed)
    ensure_dir(args.out_dir)

    # discover selector folders if not provided
    if args.selectors is None:
        cands = []
        for d in os.listdir(args.proposed_dir):
            p = os.path.join(args.proposed_dir, d)
            if os.path.isdir(p) and os.path.isfile(os.path.join(p, "X_selected.npy")):
                cands.append(d)
        args.selectors = sorted(cands)

    print("selectors:", args.selectors)

    # run each
    for s in args.selectors:
        evaluate_selector(s, os.path.join(args.proposed_dir, s), args.out_dir)

    # summary join
    agg_rows = []
    feat_rows = []
    for s in args.selectors:
        # --- aggregators ---
        aggs_path = os.path.join(args.out_dir, s, "aggregators.csv")
        try:
            pd_aggs = pd.read_csv(aggs_path)
        except pd.errors.EmptyDataError:
            pd_aggs = pd.DataFrame()

        if not pd_aggs.empty:
            if "selector" in pd_aggs.columns:
                pd_aggs["selector"] = s
            else:
                pd_aggs.insert(0, "selector", s)
            agg_rows.append(pd_aggs)

        # --- single features ---
        feats_path = os.path.join(args.out_dir, s, "single_features.csv")
        try:
            pd_feats = pd.read_csv(feats_path)
        except pd.errors.EmptyDataError:
            pd_feats = pd.DataFrame()

        if not pd_feats.empty:
            if "selector" in pd_feats.columns:
                pd_feats["selector"] = s
            else:
                pd_feats.insert(0, "selector", s)
            feat_rows.append(pd_feats)

    if agg_rows:
        pd.concat(agg_rows, ignore_index=True).to_csv(
            os.path.join(args.out_dir, "summary_aggregators.csv"), index=False
        )
    if feat_rows:
        pd.concat(feat_rows, ignore_index=True).to_csv(
            os.path.join(args.out_dir, "summary_features.csv"), index=False
        )

if __name__ == "__main__":
    main()