#!/usr/bin/env python3
"""
Step 2b — Apply aggregator models (LR, MLP, STACK, MKMMD) to TARGET proposed features
and inject aggregator probabilities into scores/target.jsonl.

Exports expected per selector (e.g., <aggs_root>/<selector>/export/):
  - lr_model.json
  - mlp.pt.json, mlp_features.json
  - stack_meta.joblib, stack_meta.json
  - mkmmd.npz, mkmmd_head.joblib, mkmmd_features.json

Target proposed features:
  - --proposed_dir/<selector>/features.csv (preferred) or --proposed_dir/features.csv

This script computes per-unit probs:
  - <selector>::LR
  - <selector>::MLP
  - <selector>::STACK   (meta LR on [p_lr, p_mlp])
  - <selector>::MKMMD
"""

import argparse, json, csv, math
from pathlib import Path
import numpy as np
from joblib import load as joblib_load
from typing import Optional


# -------- Torch MLP rebuild --------
import torch
import torch.nn as nn

class MLPNet(nn.Module):
    def __init__(self, d_in: int, hidden: list[int], dropout: float):
        super().__init__()
        layers = []
        last = d_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
            last = h
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)

@torch.no_grad()
def _pred_proba_torch(model: nn.Module, X: np.ndarray, device="cpu", batch=2048) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i:i+batch], dtype=torch.float32, device=device)
        logits = model(xb)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0)

# -------- I/O helpers --------
def _load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            rows.append(json.loads(line))
    return rows

def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def _read_csv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        rows = list(rdr)
        cols = rdr.fieldnames or []
    return rows, cols

def _maybe_standardize(X: np.ndarray, tr: Optional[dict]) -> np.ndarray:
    if not tr: return X
    if not tr.get("standardize", False): return X
    means = np.asarray(tr.get("means", []), dtype=float)
    stds  = np.asarray(tr.get("stds",  []), dtype=float)
    if means.size and stds.size and means.size == X.shape[1] and stds.size == X.shape[1]:
        denom = np.where(stds == 0.0, 1.0, stds)
        return (X - means) / denom
    return X

def _build_X_from_features(rows: list[dict], feature_names: list[str]) -> np.ndarray:
    N = len(rows)
    D = len(feature_names)
    X = np.zeros((N, D), dtype=float)
    for i, r in enumerate(rows):
        for j, name in enumerate(feature_names):
            v = r.get(name)
            X[i, j] = float(v) if v not in (None, "", "nan") else 0.0
    return X

def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos]  = 1.0 / (1.0 + np.exp(-x[pos]))
    expx      = np.exp(x[~pos])
    out[~pos] = expx / (1.0 + expx)
    return out

def _apply_lr_scores(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    z = X @ weights + bias
    return _sigmoid(z)

# -------- MKMMD features --------
def _rbf_kernel_diff_features(X: np.ndarray, X_ref: np.ndarray, y_ref: np.ndarray,
                              gammas: np.ndarray, C_mmd: float) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    Xr = np.asarray(X_ref, dtype=float)
    yr = np.asarray(y_ref, dtype=int)
    M = X.shape[0]
    G = len(gammas)
    Z = np.zeros((M, G), dtype=float)
    Xm = Xr[yr == 1]; Xn = Xr[yr == 0]
    if Xm.size == 0 or Xn.size == 0:
        return Z
    def _rbf_mean(Xa, Xb, gamma):
        B = Xb.shape[0]; A = Xa.shape[0]
        xb2 = np.sum(Xb**2, axis=1).reshape(B, 1)
        xa2 = np.sum(Xa**2, axis=1).reshape(1, A)
        d2 = xb2 + xa2 - 2.0 * (Xb @ Xa.T)
        K  = np.exp(-gamma * d2)
        return K.mean(axis=1)
    for gi, gamma in enumerate(gammas):
        mm = _rbf_mean(Xm, X, gamma)
        mn = _rbf_mean(Xn, X, gamma)
        Z[:, gi] = mm - mn
    return Z

def _build_X_from_scores_rows(rows: list[dict], feature_names: list[str]) -> np.ndarray:
    """
    Build (N, D) from target scores JSONL by reading exactly the keys in feature_names.
    Missing keys default to 0.0.
    """
    N = len(rows)
    D = len(feature_names)
    X = np.zeros((N, D), dtype=float)
    for i, r in enumerate(rows):
        for j, name in enumerate(feature_names):
            v = r.get(name, 0.0)
            try:
                X[i, j] = float(v)
            except Exception:
                X[i, j] = 0.0
    return X

def main():
    ap = argparse.ArgumentParser(
    description="Apply LR/MLP/STACK/MKMMD aggregators to target scores and inject into target JSONL (no proposed on target)."
    )
    ap.add_argument("--target_scores_jsonl", required=True, help="work_target/scores/target.jsonl")
    ap.add_argument("--aggregators_dir", required=True, help="Proxy eval dir containing per-selector exports.")
    ap.add_argument("--selectors", default="mrmr", help="Space-separated: 'none mrmr cmi mine'")
    ap.add_argument("--out_jsonl", default=None, help="Optional output JSONL; default overwrites target.")
    ap.add_argument("--device", default="cpu", help="cpu|cuda|mps for MLP inference")
    args = ap.parse_args()

    target_jsonl = Path(args.target_scores_jsonl)
    aggs_root    = Path(args.aggregators_dir)

    target_rows = _load_jsonl(target_jsonl)
    if not target_rows:
        raise SystemExit(f"No rows in target scores: {target_jsonl}")
    N = len(target_rows)

    injected_any = 0

    for selector in args.selectors.split():
        # Where proxy exports live (from eval.py)
        sel_agg_dir = Path(args.aggregators_dir) / selector / "export"
        if not sel_agg_dir.exists():
            sel_agg_dir = Path(args.aggregators_dir) / selector
        if not sel_agg_dir.exists():
            print(f"[WARN] No exported aggregators for selector '{selector}' at {sel_agg_dir}")
            continue

        # ---------- LR ----------
        lr_json = sel_agg_dir / "lr_model.json"
        have_lr = False
        if lr_json.exists():
            with lr_json.open("r", encoding="utf-8") as f:
                lr = json.load(f)
            agg_id   = lr.get("agg_id", f"{selector}::LR")
            fnames   = lr.get("feature_names", [])
            weights  = np.asarray(lr.get("weights", []), dtype=float)
            bias     = float(lr.get("bias", 0.0))
            tr       = lr.get("transform")

            if len(fnames) and len(weights) == len(fnames):
                X = _build_X_from_scores_rows(target_rows, fnames)
                X = _maybe_standardize(X, tr)
                probs = _apply_lr_scores(X, weights, bias)
                for i in range(N):
                    target_rows[i][agg_id] = float(probs[i])
                print(f"[info] Injected LR aggregator: {agg_id} (selector={selector})")
                injected_any += 1
                lr_prob_col = agg_id  # remember the exact LR column name we wrote
                have_lr = True
            else:
                print(f"[WARN] Skipped LR for selector '{selector}': invalid model fields.")

        # ---------- MLP ----------
        mlp_ckpt = sel_agg_dir / "mlp.pt.json"
        mlp_meta = sel_agg_dir / "mlp_features.json"
        have_mlp = False
        if mlp_ckpt.exists() and mlp_meta.exists():
            with mlp_meta.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            agg_id = meta.get("agg_id", f"{selector}::MLP")
            fnames = meta.get("feature_names", [])
            tr     = meta.get("transform")
            with mlp_ckpt.open("r", encoding="utf-8") as f:
                ckpt = json.load(f)
            hyp   = ckpt.get("hyp")    # [hidden_list, dropout, lr, wd]
            d_in  = int(ckpt.get("d_in"))
            state = ckpt.get("state_dict", {})

            if len(fnames) and hyp and d_in > 0 and isinstance(state, dict):
                hidden  = list(map(int, hyp[0]))
                dropout = float(hyp[1])
                model   = MLPNet(d_in, hidden, dropout)
                sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in state.items()}
                missing, unexpected = model.load_state_dict(sd, strict=False)
                if missing or unexpected:
                    print(f"[WARN] MLP state_dict mismatch: missing={missing}, unexpected={unexpected}")
                X = _build_X_from_scores_rows(target_rows, fnames)
                X = _maybe_standardize(X, tr)
                model.to(args.device)
                probs = _pred_proba_torch(model, X, device=args.device)
                for i in range(N):
                    target_rows[i][agg_id] = float(probs[i])
                print(f"[info] Injected MLP aggregator: {agg_id} (selector={selector})")
                injected_any += 1
                have_mlp = True
                mlp_prob_col = agg_id   
            else:
                print(f"[WARN] Skipped MLP for selector '{selector}': missing hyp/d_in/state or feature_names.")

        # ---------- STACK (meta LR on [p_lr, p_mlp]) ----------
        stack_model = sel_agg_dir / "stack_meta.joblib"
        stack_meta  = sel_agg_dir / "stack_meta.json"
        if stack_model.exists() and stack_meta.exists():
            meta_clf = joblib_load(stack_model)
            with stack_meta.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            agg_id = meta.get("agg_id", f"{selector}::STACK")

            # Use the exact LR/MLP column names we actually injected above
            if not (have_lr and have_mlp) or (lr_prob_col is None) or (mlp_prob_col is None):
                print(f"[WARN] STACK needs LR & MLP probs injected first for selector '{selector}'. Skipping STACK.")
                continue

            if not (have_lr and have_mlp):
                print(f"[WARN] STACK needs LR & MLP probs injected first for selector '{selector}'. Skipping STACK.")
            else:
                Z = np.zeros((N, 2), dtype=float)
                for i in range(N):
                    Z[i, 0] = float(target_rows[i][lr_prob_col])
                    Z[i, 1] = float(target_rows[i][mlp_prob_col])
                if hasattr(meta_clf, "predict_proba"):
                    probs = meta_clf.predict_proba(Z)[:, 1]
                else:
                    scores = meta_clf.decision_function(Z)
                    probs = 1.0 / (1.0 + np.exp(-scores))
                for i in range(N):
                    target_rows[i][agg_id] = float(probs[i])
                print(f"[info] Injected STACK aggregator: {agg_id} (selector={selector})")
                injected_any += 1

        # ---------- MKMMD ----------
        mkmmd_npz  = sel_agg_dir / "mkmmd.npz"
        mkmmd_head = sel_agg_dir / "mkmmd_head.joblib"
        mkmmd_meta = sel_agg_dir / "mkmmd_features.json"
        if mkmmd_npz.exists() and mkmmd_head.exists() and mkmmd_meta.exists():
            data   = np.load(mkmmd_npz, allow_pickle=True)
            gammas = np.asarray(data["gammas"], dtype=float).ravel()
            C_mmd  = float(np.asarray(data["C_mmd"], dtype=float))
            X_ref  = np.asarray(data["X_train_ref"], dtype=float)
            y_ref  = np.asarray(data["y_train_ref"], dtype=int)
            clf    = joblib_load(mkmmd_head)
            with mkmmd_meta.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            agg_id = meta.get("agg_id", f"{selector}::MKMMD")
            fnames = meta.get("feature_names", [])
            tr     = meta.get("transform")

            if len(fnames) and gammas.size and X_ref.size and y_ref.size:
                X_base = _build_X_from_scores_rows(target_rows, fnames)
                X_base = _maybe_standardize(X_base, tr)
                # same feature map as in eval: class-wise kernel mean difference
                # (Note: C_mmd is stored for reproducibility, not used here because clf encapsulates it)
                def _rbf_mean(A, B, gamma):
                    Bn, An = B.shape[0], A.shape[0]
                    b2 = (B**2).sum(axis=1).reshape(Bn,1)
                    a2 = (A**2).sum(axis=1).reshape(1,An)
                    K  = np.exp(-gamma * (b2 + a2 - 2.0 * (B @ A.T)))
                    return K.mean(axis=1)
                Xm = X_ref[y_ref==1]; Xn = X_ref[y_ref==0]
                Z = np.zeros((N, len(gammas)), dtype=float)
                if Xm.size and Xn.size:
                    for gi,g in enumerate(gammas):
                        Z[:,gi] = _rbf_mean(Xm, X_base, g) - _rbf_mean(Xn, X_base, g)
                    if hasattr(clf, "predict_proba"):
                        probs = clf.predict_proba(Z)[:, 1]
                    else:
                        scores = clf.decision_function(Z)
                        probs = 1.0 / (1.0 + np.exp(-scores))
                    for i in range(N):
                        target_rows[i][agg_id] = float(probs[i])
                    print(f"[info] Injected MKMMD aggregator: {agg_id} (selector={selector})")
                    injected_any += 1
                else:
                    print(f"[WARN] MKMMD skipped for '{selector}': empty reference class.")
            else:
                print(f"[WARN] MKMMD skipped for '{selector}': missing fields or empty gammas/ref.")

    # track the exact columns we injected for this selector
    lr_prob_col = None
    mlp_prob_col = None
    have_lr = False
    have_mlp = False
    out_path = Path(args.out_jsonl) if args.out_jsonl else target_jsonl
    _write_jsonl(out_path, target_rows)

    if injected_any == 0:
        print("[done] No aggregators applied (none found or mismatched). Target JSONL unchanged (or only re-written).")
    else:
        print(f"[done] Applied and injected {injected_any} aggregator(s). Wrote: {out_path}")

if __name__ == "__main__":
    main()