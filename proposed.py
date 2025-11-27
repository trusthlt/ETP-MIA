# proposed.py  — Step 1: Load & validate (minimal)
from __future__ import annotations
import argparse, re
import numpy as np
import pandas as pd
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
import os

REQUIRED_COLS = ["doc_id", "unit_idx"]

FEATURE_PATTERNS = [
    r"^min_kpct_\d+$",
    r"^min_kpp_\d+$",
    r"^conrecall_(0\.[0-9]|1\.0)$",
    r"^recall$",
    r"^ppl$",
    r"^zlib$",
    r"^ref_phi$",
    r"^delta_phi$",
    r"^ngcov_L\d+_(max|mean)$",
    r"^tokmi_(hist|kde)_(sum|avg|max)$",
    r"^scaleup.*$",
]

def _find_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        for pat in FEATURE_PATTERNS:
            if re.match(pat, c):
                cols.append(c)
                break
    return sorted(cols, key=str.lower)

def load_and_validate(scores_jsonl: str, granularity_filter: str | None = None):
    """Load scores.jsonl, keep only rows with at least one numeric feature,
    and return (df, feature_cols, groups) where groups = df['doc_id']."""
    if not os.path.isfile(scores_jsonl):
        raise FileNotFoundError(f"[load] scores_jsonl not found: {scores_jsonl}")
    df = pd.read_json(scores_jsonl, lines=True)

    # try to merge ScaleUp doc-level score if available
    base = os.path.splitext(scores_jsonl)[0]
    scaleup_doc = base + ".scaleup_doc.jsonl"
    if os.path.isfile(scaleup_doc):
        sdoc = pd.read_json(scaleup_doc, lines=True)
        if "score" in sdoc.columns and "doc_id" in sdoc.columns:
            sdoc = sdoc[["doc_id", "score"]].rename(columns={"score": "scaleup_doc_score"})
            df = df.merge(sdoc, on="doc_id", how="left")

    # Basic column checks
    for col in REQUIRED_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if granularity_filter is not None:
        if "unit_granularity" not in df.columns:
            raise ValueError("granularity_filter set but 'unit_granularity' column not present.")
        df = df[df["unit_granularity"] == granularity_filter].copy()

    # Determine feature columns present in this file
    feat_cols = _find_feature_cols(df)
    if not feat_cols:
        raise ValueError("No feature columns matched known patterns. Check your scores.jsonl.")

    # Coerce features to numeric, replace inf with NaN
    for c in feat_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)

    #Drop feature columns that are entirely NaN
    non_all_nan_feats = [c for c in feat_cols if df[c].notna().any()]
    if len(non_all_nan_feats) < len(feat_cols):
        dropped = sorted(set(feat_cols) - set(non_all_nan_feats))
        print(f"[load] dropping {len(dropped)} all-NaN feature columns: {dropped[:6]}{' ...' if len(dropped)>6 else ''}")
    feat_cols = non_all_nan_feats
    if not feat_cols:
        raise ValueError("All candidate feature columns are NaN after cleaning.")

    # Drop rows that have all-NaN across feature columns
    before = len(df)
    mask_all_nan = df[feat_cols].isna().all(axis=1)
    df = df.loc[~mask_all_nan].copy()
    after = len(df)

    groups = df["doc_id"].copy()

    # Light summary
    n_labels = df["label"].notna().sum() if "label" in df.columns else 0
    print(f"[load] rows in: {before:,}  → kept: {after:,}")
    print(f"[load] features: {len(feat_cols)}  → {feat_cols[:6]}{' ...' if len(feat_cols)>6 else ''}")
    if "unit_granularity" in df.columns:
        print(df["unit_granularity"].value_counts(dropna=False).rename("granularity counts"))
    print(f"[load] labeled rows: {n_labels:,}")

    return df, feat_cols, groups


def build_Xy(df: pd.DataFrame, feat_cols: list[str], label_col: str="label"):
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).astype(float)
    X = X.fillna(X.median(numeric_only=True))
    X = X.fillna(0.0)
    y = df[label_col].values if label_col in df.columns else None
    return X.values.astype(np.float32), y


def doc_level_split(df: pd.DataFrame, test_size=0.2, val_size=0.1, seed=42):
    """
    Split by doc_id (no leakage). If no label column, or any unlabeled docs exist,
    or any class has <2 docs, fall back to unstratified splits.
    """
    doc_ids = df["doc_id"].unique().tolist()

    if "label" not in df.columns:
        # no labels at all → unstratified two-step split
        docs_train, docs_temp = train_test_split(
            doc_ids, test_size=(test_size + val_size), random_state=seed, shuffle=True
        )
        rel = val_size / (test_size + val_size) if (test_size + val_size) > 0 else 0.0
        docs_val, docs_test = train_test_split(
            docs_temp, test_size=(1.0 - rel), random_state=seed, shuffle=True
        )
        split_map = {d: "train" for d in docs_train}
        split_map.update({d: "val" for d in docs_val})
        split_map.update({d: "test" for d in docs_test})
        print("[split] no label column → unstratified doc split")
        return split_map

    # majority label per doc (if any window labeled); else NaN
    agg = (df.dropna(subset=["label"])
             .groupby("doc_id")["label"]
             .agg(lambda s: s.value_counts().index[0] if len(s) else np.nan))

    strat_arr = np.array([agg.get(d, np.nan) for d in doc_ids], dtype=float)

    def _safe_stratify(y):
        if np.isnan(y).any():
            return None
        vals, counts = np.unique(y, return_counts=True)
        return y if np.all(counts >= 2) else None

    strat_all = _safe_stratify(strat_arr)

    docs_train, docs_temp, _, _ = train_test_split(
        doc_ids,
        strat_arr,
        test_size=(test_size + val_size),
        random_state=seed,
        stratify=strat_all,
    )

    strat_temp_arr = np.array([agg.get(d, np.nan) for d in docs_temp], dtype=float)
    strat_temp_safe = _safe_stratify(strat_temp_arr)

    rel = val_size / (test_size + val_size) if (test_size + val_size) > 0 else 0.0
    docs_val, docs_test, _, _ = train_test_split(
        docs_temp,
        strat_temp_arr,
        test_size=(1.0 - rel),
        random_state=seed,
        stratify=strat_temp_safe,
    )

    if strat_all is None:
        print("[split] falling back to unstratified doc split (unlabeled docs or class count < 2)")
    if strat_temp_safe is None:
        print("[split] second split unstratified (val/test) for the same reason")

    split_map = {d: "train" for d in docs_train}
    split_map.update({d: "val" for d in docs_val})
    split_map.update({d: "test" for d in docs_test})
    return split_map


def attach_split_column(df: pd.DataFrame, split_map: dict) -> pd.DataFrame:
    df = df.copy()
    df["split"] = df["doc_id"].map(split_map).fillna("train")
    return df

def _mrmr_select(X: np.ndarray, y: np.ndarray, feat_names: list[str], k: int) -> list[str]:
    """
    Minimal mRMR (MI relevance, Pearson-corr redundancy).
    - relevance: I(x_j; y) via mutual_info_classif
    - redundancy: mean |corr(x_j, x_s)| over already selected s
    Select feature maximizing: relevance - redundancy_mean
    """
    k = min(k, X.shape[1])
    # Relevance (fit only on labeled rows)
    mi = mutual_info_classif(X, y, discrete_features=False, random_state=0)
    selected = []
    remaining = list(range(X.shape[1]))

    # pick the most relevant first
    first = int(np.nanargmax(mi))
    selected.append(first)
    remaining.remove(first)

    # precompute correlations for speed
    with np.errstate(invalid="ignore"):
        C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)

    while len(selected) < k and remaining:
        best_idx = None
        best_score = -1e9
        for j in remaining:
            # redundancy = mean |corr(j, s)| for s in selected
            red = np.mean(np.abs(C[j, selected])) if selected else 0.0
            score = mi[j] - red
            if score > best_score:
                best_score = score
                best_idx = j
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [feat_names[i] for i in selected]

def _select_features_dispatch(selector: str,
                              X_train: np.ndarray,
                              y_train: np.ndarray,
                              feat_cols: list[str],
                              k: int) -> list[str]:
    """
    Route to the chosen selector and return a list of selected feature names.
    - none: keep all
    - mrmr: greedy MI - redundancy
    - cmi: proxy via RF importances (ranks conditional informativeness)
    - mine: placeholder -> fallback to MI ranking (mutual_info_classif)
    """
    if selector == "none":
        return list(feat_cols)

    if selector == "mrmr":
        return _mrmr_select(X_train, y_train.astype(int), feat_cols, k=k)

    if selector == "cmi":
        # proxy: RF importances approximate conditional relevance
        rf = RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=0, n_jobs=-1
        )
        rf.fit(X_train, y_train.astype(int))
        importances = rf.feature_importances_
        order = np.argsort(importances)[::-1][:min(k, len(feat_cols))]
        return [feat_cols[i] for i in order]

    if selector == "mine":
        # lightweight fallback (no neural MINE here): MI ranking
        mi = mutual_info_classif(X_train, y_train.astype(int), random_state=0)
        order = np.argsort(mi)[::-1][:min(k, len(feat_cols))]
        return [feat_cols[i] for i in order]

    raise ValueError(f"Unknown selector: {selector}")


def _run_one_selector(selector: str,
                      Xs: np.ndarray,
                      y: np.ndarray | None,
                      df: pd.DataFrame,
                      feat_cols: list[str],
                      outdir_root: str,
                      k_features: int,
                      scaler) -> None:
    # Build masks
    train_mask = (df["split"] == "train").values
    if y is None:
        y_train = None
        X_train = Xs[train_mask]
    else:
        lbl_mask = df["label"].notna().values
        train_labeled = train_mask & lbl_mask
        X_train = Xs[train_labeled]
        y_train = y[train_labeled] 

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    # Choose features
    if y_train is None or np.isnan(y_train).all():
        selected_feats = list(feat_cols)
        selector_used = "none"
        print("[selector] No labels found → 'none' (keep all).")
    else:
        selected_feats = _select_features_dispatch(
            selector=selector,
            X_train=X_train,
            y_train=y_train,
            feat_cols=feat_cols,
            k=k_features
        )
        selector_used = selector

    print(f"[selector:{selector_used}] selected {len(selected_feats)} / {len(feat_cols)}")

    # Reduce X
    selected_idx = [feat_cols.index(c) for c in selected_feats]
    Xs_sel = Xs[:, selected_idx]

    # Include selector, k, and optional granularity in the folder name
    gran = df["unit_granularity"].iloc[0] if "unit_granularity" in df.columns else ""
    gran_str = f"_{gran}" if gran else ""
    outdir = os.path.join(outdir_root, f"{selector_used}")
    os.makedirs(outdir, exist_ok=True)

    # Save
    np.save(os.path.join(outdir, "X.npy"), Xs)                
    np.save(os.path.join(outdir, "X_selected.npy"), Xs_sel)  
    if y is not None:
        y_safe = np.where(np.isnan(y), -1, y).astype(int)
        np.save(os.path.join(outdir, "y.npy"), y_safe)
    df[["doc_id","unit_idx","split"]].to_csv(os.path.join(outdir, "index.csv"), index=False)
    with open(os.path.join(outdir, "features.json"), "w") as fh:
        json.dump(feat_cols, fh, indent=2)
    with open(os.path.join(outdir, "selected_features.json"), "w") as fh:
        json.dump({
            "selector": selector_used,
            "k_features": int(k_features),
            "selected_features": selected_feats
        }, fh, indent=2)
    with open(os.path.join(outdir, "scaler.pkl"), "wb") as fh:
        pickle.dump(scaler, fh)

    print(f"[saved → {outdir}] X.npy, X_selected.npy, y.npy, index.csv, features.json, selected_features.json, scaler.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Proposed pipeline — step 1: load/validate → split → scale → save")
    parser.add_argument("--scores_jsonl", required=True, help="Path to scores.jsonl produced by scores.py")
    parser.add_argument("--granularity_filter", choices=["as_is","sentence","paragraph","paragraph_tokens"], default=None,
                        help="Optional: filter by unit_granularity")
    parser.add_argument("--outdir_proposed", default="workdir/proposed", help="Where to save processed features")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selectors",
        nargs="+",
        choices=["none", "mrmr", "cmi", "mine"],
        default=["none"],
        help="One or more feature selection strategies to run.")

    parser.add_argument("--k_features", type=int, default=32,
                        help="Number of features to keep (top-K) for selectors that rank features.")

    args = parser.parse_args()

    os.makedirs(args.outdir_proposed, exist_ok=True)
    # 1) Load & validate (single source of truth)
    df, feat_cols, groups = load_and_validate(args.scores_jsonl, args.granularity_filter)

    # 2) Split by document (no leakage), then attach split to each unit
    split_map = doc_level_split(df, test_size=args.test_size, val_size=args.val_size, seed=args.seed)
    df = attach_split_column(df, split_map)

    # 3) Build X/y, impute NaNs with column medians, standardize on train only
    X, y = build_Xy(df, feat_cols, label_col="label" if "label" in df.columns else None)
    scaler = StandardScaler()
    train_mask = (df["split"] == "train").values
    scaler.fit(X[train_mask])
    Xs = scaler.transform(X)

    # ------------------------------
    # 4) Run one or more selectors and save each under outdir_proposed/<selector>/
    # ------------------------------
    for sel in args.selectors:
        _run_one_selector(
            selector=sel,
            Xs=Xs,
            y=y,
            df=df,
            feat_cols=feat_cols,
            outdir_root=args.outdir_proposed,
            k_features=args.k_features,
            scaler=scaler,
        )
    