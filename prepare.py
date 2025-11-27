
from __future__ import annotations

import os

import sys
import traceback

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import glob

import re
import json
import random
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
import numpy as np

import torch

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception:
    AutoTokenizer = None 
    AutoModelForCausalLM = None  

try:
    from datasets import load_dataset, Dataset
except Exception: 
    load_dataset = None 
    Dataset = object

if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


@dataclass
class PrepConfig:
    model_name: str
    dataset: str
    dataset_config: Optional[str] = None
    split: str = "train"
    workdir: str = "workdir"
    max_len: int = 512
    batch_size: int = 32
    text_field: Optional[str] = None
    prefix_field: Optional[str] = None
    suffix_field: Optional[str] = None
    add_bos: bool = False
    add_eos: bool = False
    trust_remote_code: bool = False
    use_fast_tokenizer: bool = True
    padding: str = "longest"
    trim_to_content: bool = False
    ensure_unique_ids: bool = False

    # --- Prefix pool generation (paper-exact ReCall / Con-ReCall) ---
    make_prefix_files: bool = False  
    prefix_member_count: int = 7    
    prefix_nonmember_count: int = 7
    label_field: str = "label"    
    member_label_value: int = 1
    nonmember_label_value: int = 0

    
    # Split-based membership (e.g., members=train, nonmembers=test).
    member_splits: Optional[str] = None 
    nonmember_splits: Optional[str] = None 
    split_field: Optional[str] = None 

    # Date-cutoff membership (evaluated within whatever ds we load)
    date_field: Optional[str] = None 
    date_cutoff: Optional[str] = None 
    member_if: str = "before" 
    include_cutoff: bool = False
    remove_prefix_examples: bool = True
    prefix_seed: Optional[int] = 0
    prefixes_dir_name: str = "prefixes"

    # --- LiRA corpora export ---
    make_lira_corpora: bool = False
    lira_members_count: int = 0
    lira_nonmembers_count: int = 0
    lira_min_chars: int = 20
    lira_max_tokens: Optional[int] = None
    lira_seed: int = 0
    lira_from_labels: bool = True 
    remove_lira_examples: bool = False 
    lira_dir_name: str = "lira"  

    # --- TokMI model export ---
    make_tokmi_model: bool = False
    tokmi_bins: int = 50
    tokmi_alpha: float = 0.5
    tokmi_q_low: float = 0.5
    tokmi_q_high: float = 99.5
    tokmi_max_docs_per_class: int = 5000 
    tokmi_max_tokens_per_doc: Optional[int] = None 
    tokmi_dir_name: str = "tokmi" 
    tokmi_kde_bw_rule: str = "default" 
    tokmi_kde_bandwidth: float | None = None

    keep_only_label: Optional[int] = None

    # JSON/JSONL sources
    member_files: Optional[str] = None
    nonmember_files: Optional[str] = None
    members_dir: Optional[str] = None
    nonmembers_dir: Optional[str] = None
    dataset_manifest: Optional[str] = None
    json_text_field: Optional[str] = None
    max_rows_per_file: Optional[int] = None

    # --- Long-text chunking (sliding windows over token ids) ---
    chunk_long_texts: bool = False
    chunk_overlap: int = 0
    chunk_min_tokens: int = 16
    chunk_tag_in_id: bool = True

    tokmi_space: str = "zscore"

    surprise_batch_size: int = 8
    tokmi_batch_size: int = 8


def load_model_and_tokenizer(
    model_name: str,
    *,
    device: Optional[str] = None,
    trust_remote_code: bool = False,
    use_fast_tokenizer: bool = True,
):
    import torch, os

    if AutoTokenizer is None or AutoModelForCausalLM is None:
        raise RuntimeError("transformers not installed. Please `pip install transformers`.")

    print(f"[prepare] torch cuda available: {torch.cuda.is_available()}")
    print(f"[prepare] cuda device count: {torch.cuda.device_count()}")

    tok = AutoTokenizer.from_pretrained(
        model_name, use_fast=use_fast_tokenizer, trust_remote_code=trust_remote_code
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else None

    def _build_max_memory():
        n = torch.cuda.device_count()
        if n == 0:
            return None
        return {i: "76GiB" for i in range(n)}

    max_mem = _build_max_memory()
    if torch.cuda.device_count() >= 1:
        print(f"[prepare] Loading model with device_map='auto' and max_memory={max_mem}")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
            device_map="auto",
            max_memory=max_mem,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",  
        )
        try:
            model.config.use_cache = False
        except Exception:
            pass
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=trust_remote_code, low_cpu_mem_usage=True
        )
        if device:
            model.to(device)
        try:
            model.config.use_cache = False
        except Exception:
            pass

    model.eval()

    return model, tok



def _token_chunks_from_text(
    text: str,
    tokenizer,
    *,
    max_len: int,
    overlap: int = 0,
    min_tokens: int = 1,
) -> List[str]:
    """
    Slice `text` into token windows (no special tokens) and return decoded chunk texts.
    Windows are length `max_len` with step = max_len - overlap.
    Chunks shorter than `min_tokens` are dropped.
    """
    if not text.strip():
        return []

    # tokenize without special tokens
    enc = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    ids = enc.get("input_ids", [])
    if not ids:
        return []

    if max_len <= 0:
        return []

    step = max(1, max_len - max(0, overlap))

    chunks = []
    for start in range(0, len(ids), step):
        end = start + max_len
        window = ids[start:end]
        if len(window) < min_tokens:
            break
        chunk_text = tokenizer.decode(window, skip_special_tokens=True)
        if chunk_text.strip():
            chunks.append(chunk_text)
        if end >= len(ids):
            break
    return chunks

def _split_csv(s: Optional[str]) -> List[str]:
    if not s:
        return []
    return [p.strip() for p in s.split(",") if p.strip()]

def _list_json_files_in_dir(d: Optional[str]) -> List[str]:
    if not d:
        return []
    if not os.path.isdir(d):
        return []
    out = []
    for ext in ("*.jsonl", "*.json"):
        out.extend(sorted(glob.glob(os.path.join(d, ext))))
    return out

def _iter_json_lines(path: str):
    try:
        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
        else:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, list):
                for row in obj:
                    if isinstance(row, dict):
                        yield row
            elif isinstance(obj, dict):
                yield obj
    except Exception:
        return

def _load_json_sources(cfg: PrepConfig) -> Optional[List[Dict[str, Any]]]:
    paths_mem, paths_non = [], []

    # Manifest?
    if cfg.dataset_manifest:
        try:
            with open(cfg.dataset_manifest, "r", encoding="utf-8") as f:
                man = json.load(f)
            paths_mem.extend(man.get("member", []) or [])
            paths_non.extend(man.get("nonmember", []) or [])
        except Exception:
            pass

    # Explicit lists
    paths_mem.extend(_split_csv(cfg.member_files))
    paths_non.extend(_split_csv(cfg.nonmember_files))

    # Directories
    paths_mem.extend(_list_json_files_in_dir(cfg.members_dir))
    paths_non.extend(_list_json_files_in_dir(cfg.nonmembers_dir))

    # Dedup & sort for determinism
    paths_mem = sorted(set(paths_mem))
    paths_non = sorted(set(paths_non))

    if not paths_mem and not paths_non:
        return None

    max_rows = cfg.max_rows_per_file if cfg.max_rows_per_file and cfg.max_rows_per_file > 0 else None
    rows: List[Dict[str, Any]] = []

    def _coerce_text(row: Dict[str, Any]) -> Dict[str, Any]:
        # Normalize text/prefix/suffix based on CLI hints
        if cfg.json_text_field and cfg.json_text_field in row and isinstance(row[cfg.json_text_field], str):
            if "text" not in row:
                row["text"] = row[cfg.json_text_field]
        return row

    # Load members
    for p in paths_mem:
        count = 0
        for row in _iter_json_lines(p):
            if not isinstance(row, dict):
                continue
            row = _coerce_text(row)
            # Set/override label by file set (safer)
            row["label"] = cfg.member_label_value
            row.setdefault("_source_file", p)
            if "id" not in row:
                row["id"] = f"{os.path.basename(p)}:{count}"
            rows.append(row)
            count += 1
            if max_rows and count >= max_rows:
                break

    # Load nonmembers
    for p in paths_non:
        count = 0
        for row in _iter_json_lines(p):
            if not isinstance(row, dict):
                continue
            row = _coerce_text(row)
            row["label"] = cfg.nonmember_label_value
            row.setdefault("_source_file", p)
            if "id" not in row:
                row["id"] = f"{os.path.basename(p)}:{count}"
            rows.append(row)
            count += 1
            if max_rows and count >= max_rows:
                break

    return rows

def load_split(dataset: str, split: str, name: Optional[str] = None):
    if load_dataset is None:
        raise RuntimeError("datasets not installed. Please `pip install datasets`.")

    # If dataset is a local directory, load parquet files (e.g., mirrored WikiMIA)
    if os.path.isdir(dataset):
        data_dir = os.path.join(dataset, "data")
        # Prefer a config name like "WikiMIA_length32"
        if name:
            patt = os.path.join(data_dir, f"{name}-*.parquet")
            files = glob.glob(patt)
            if files:
                # parquet builder returns DatasetDict; take "train" split
                return load_dataset("parquet", data_files={"train": patt})["train"]
        # Fallback: any parquet files directly in dataset/ or dataset/data/
        for d in (data_dir, dataset):
            patt = os.path.join(d, "*.parquet")
            files = glob.glob(patt)
            if files:
                return load_dataset("parquet", data_files={"train": patt})["train"]

    if name:
        return load_dataset(dataset, name, split=split)
    return load_dataset(dataset, split=split)


def detect_text_columns(ds) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    # HF Dataset path
    if hasattr(ds, "column_names") and len(ds) > 0:
        cols = set(ds.column_names)
        if {"prefix", "suffix"}.issubset(cols):
            return None, "prefix", "suffix"
        for c in ["text", "content", "sentence", "document", "raw", "article", "body", "review", "prompt", "input"]:
            if c in cols:
                return c, None, None
        for c in ds.column_names:
            try:
                if isinstance(ds[0][c], str):
                    return c, None, None
            except Exception:
                pass
        return None, None, None

    # list-of-dicts path
    try:
        if isinstance(ds, list) and len(ds) > 0 and isinstance(ds[0], dict):
            keys = set(ds[0].keys())
            if "prefix" in keys and "suffix" in keys:
                return None, "prefix", "suffix"
            for c in ["text", "content", "sentence", "document", "raw", "article", "body", "review", "prompt", "input"]:
                if c in keys and isinstance(ds[0].get(c, None), str):
                    return c, None, None
            for c in ds[0].keys():
                if isinstance(ds[0].get(c, None), str):
                    return c, None, None
    except Exception:
        pass

    return None, None, None


def _compose_text(ex: Dict[str, Any], *, text_field: Optional[str], prefix_field: Optional[str], suffix_field: Optional[str]) -> str:
    if prefix_field and suffix_field:
        p = (ex.get(prefix_field, "") or "").strip()
        s = (ex.get(suffix_field, "") or "").strip()
        return (p + " " + s).strip() if p and s else (p or s)
    if text_field:
        return (ex.get(text_field, "") or "").strip()
    return " ".join(str(v) for v in ex.values() if isinstance(v, str)).strip()

def _membership_view(ds, cfg: PrepConfig):
    # 0) Helper to coerce HF Dataset to list-of-dicts 
    def _as_list(dset):
        try:
            return [dset[i] for i in range(len(dset))]
        except Exception:
            return list(dset)

    # A) Split-based override (load additional splits)
    if (cfg.member_splits or cfg.nonmember_splits):
        mem_splits = [s.strip() for s in (cfg.member_splits or "").split(",") if s.strip()]
        non_splits = [s.strip() for s in (cfg.nonmember_splits or "").split(",") if s.strip()]

        # Case 1: explicit split column present (single table)
        if cfg.split_field:
            rows = _as_list(ds)
            mem, non = [], []
            for ex in rows:
                sv = str(ex.get(cfg.split_field, "")).strip()
                if mem_splits and sv in mem_splits:
                    mem.append(ex)
                elif non_splits and sv in non_splits:
                    non.append(ex)
            ds_view = mem + non
            labels = [cfg.member_label_value] * len(mem) + [cfg.nonmember_label_value] * len(non)
            return ds_view, labels

        # Case 2: HF DatasetDict via loader — load required splits explicitly
        mem_rows, non_rows = [], []
        for s in mem_splits:
            try:
                d = load_split(cfg.dataset, s, name=cfg.dataset_config)
                mem_rows.extend(_as_list(d))
            except Exception:
                pass
        for s in non_splits:
            try:
                d = load_split(cfg.dataset, s, name=cfg.dataset_config)
                non_rows.extend(_as_list(d))
            except Exception:
                pass
        ds_view = mem_rows + non_rows
        labels = [cfg.member_label_value] * len(mem_rows) + [cfg.nonmember_label_value] * len(non_rows)
        return ds_view, labels

    # B) Date-based override (evaluate within provided ds)
    if cfg.date_field and cfg.date_cutoff:
        import datetime as _dt
        try:
            from dateutil import parser as _dp
        except Exception:
            _dp = None

        rows = _as_list(ds)
        try:
            cutoff = _dp.parse(cfg.date_cutoff) if _dp else _dt.datetime.fromisoformat(cfg.date_cutoff)
        except Exception:
            try:
                cutoff = _dt.datetime.fromisoformat(cfg.date_cutoff)
            except Exception:
                cutoff = None

        labels = []
        for ex in rows:
            raw = ex.get(cfg.date_field, None)
            try:
                t = _dp.parse(str(raw)) if (_dp and raw is not None) else (
                    _dt.datetime.fromisoformat(str(raw)) if raw is not None else None
                )
            except Exception:
                try:
                    t = _dt.datetime.fromisoformat(str(raw)) if raw is not None else None
                except Exception:
                    t = None
            if t is None or cutoff is None:
                labels.append(cfg.nonmember_label_value)
                continue
            if cfg.member_if == "before":
                ok = (t <= cutoff) if cfg.include_cutoff else (t < cutoff)
            else:
                ok = (t >= cutoff) if cfg.include_cutoff else (t > cutoff)
            labels.append(cfg.member_label_value if ok else cfg.nonmember_label_value)
        return rows, labels

    # C) Default: use label_field from the dataset (current behavior)
    try:
        labels = ds[cfg.label_field]
        labels = [int(v) for v in labels]
        return ds, labels
    except Exception:
        try:
            if isinstance(ds, list) and len(ds) > 0 and isinstance(ds[0], dict):
                labels = []
                for ex in ds:
                    v = ex.get(cfg.label_field, None)
                    if isinstance(v, (int, bool)):
                        labels.append(int(v))
                    elif isinstance(v, str) and v.strip().isdigit():
                        labels.append(int(v.strip()))
                    else:
                        labels.append(cfg.nonmember_label_value)
                return ds, labels
        except Exception:
            pass
        return ds, []


def _safe_model_tag(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _maybe_trim_to_content(ids_t: torch.Tensor, attn_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    length = int(attn_t.sum().item())
    return ids_t[:length], attn_t[:length]


def _normalize_batch_to_examples(batch: Any) -> List[Dict[str, Any]]:
    # If it's a HF Dataset slice, it has .to_dict() -> dict of lists
    if hasattr(batch, "to_dict"):
        d = batch.to_dict()
        keys = list(d.keys())
        n = len(d[keys[0]]) if keys else 0
        return [{k: d[k][i] for k in keys} for i in range(n)]
    # dict-of-lists → list-of-dicts
    if isinstance(batch, dict):
        keys = list(batch.keys())
        n = len(batch[keys[0]]) if keys else 0
        return [{k: batch[k][i] for k in keys} for i in range(n)]
    # already list-of-dicts
    if isinstance(batch, list):
        return batch
    # single example dict passthrough
    return [batch]



# -----------------------------
# Prefix pool selection
# -----------------------------

def _choose_prefix_pools(ds, cfg, *, text_field, pref_field, suff_field):
    
    ds_view, labels = _membership_view(ds, cfg)
    if not labels:
        return [], [], [], []

    mem_idx = [i for i, v in enumerate(labels) if v == cfg.member_label_value]
    non_idx = [i for i, v in enumerate(labels) if v == cfg.nonmember_label_value]

    print(f"[prepare] membership: members={len(mem_idx)}, nonmembers={len(non_idx)} (prefix pools)")

    if not mem_idx or not non_idx:
        return [], [], [], []

    rng = random.Random(cfg.prefix_seed or 0)
    rng.shuffle(mem_idx)
    rng.shuffle(non_idx)

    mem_sel = mem_idx[: min(cfg.prefix_member_count, len(mem_idx))]
    non_sel = non_idx[: min(cfg.prefix_nonmember_count, len(non_idx))]

    def compose_at(idx: int) -> str:
        ex = ds_view[idx]
        return _compose_text(ex, text_field=text_field, prefix_field=pref_field, suffix_field=suff_field)

    mem_txts = [compose_at(i) for i in mem_sel if compose_at(i).strip()]
    non_txts = [compose_at(i) for i in non_sel if compose_at(i).strip()]
    return mem_sel, non_sel, mem_txts, non_txts


def _save_prefix_files(cfg, member_ids, nonmember_ids, member_texts, nonmember_texts):
    base = os.path.join(cfg.workdir, cfg.prefixes_dir_name)
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, "member_prefixes.txt"), "w", encoding="utf-8") as f:
        for t in member_texts:
            f.write(t.replace("\n", " ").strip() + "\n")
    with open(os.path.join(base, "nonmember_prefixes.txt"), "w", encoding="utf-8") as f:
        for t in nonmember_texts:
            f.write(t.replace("\n", " ").strip() + "\n")
    meta = {
        "member_ids": member_ids,
        "nonmember_ids": nonmember_ids,
        "counts": {"member": len(member_ids), "nonmember": len(nonmember_ids)},
        "label_field": cfg.label_field,
        "member_label_value": cfg.member_label_value,
        "nonmember_label_value": cfg.nonmember_label_value,
        "seed": cfg.prefix_seed,
    }
    with open(os.path.join(base, "prefix_ids.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _save_lira_files(cfg, member_texts: List[str], nonmember_texts: List[str]):
    base = os.path.join(cfg.workdir, cfg.lira_dir_name)
    os.makedirs(base, exist_ok=True)
    p_mem = os.path.join(base, "lira_members.txt")
    p_non = os.path.join(base, "lira_nonmembers.txt")
    with open(p_mem, "w", encoding="utf-8") as f:
        for t in member_texts:
            f.write(t.replace("\n", " ").strip() + "\n")
    with open(p_non, "w", encoding="utf-8") as f:
        for t in nonmember_texts:
            f.write(t.replace("\n", " ").strip() + "\n")
    return p_mem, p_non


def _build_lira_corpora(
    ds,
    cfg: PrepConfig,
    *,
    text_field: Optional[str],
    pref_field: Optional[str],
    suff_field: Optional[str],
    tokenizer=None,
):
    """Returns (member_indices, nonmember_indices, member_texts, nonmember_texts)."""
    
    ds_view, labels = _membership_view(ds, cfg)

    texts = []
    for i in range(len(ds_view)):
        ex = ds_view[i]
        txt = _compose_text(ex, text_field=text_field, prefix_field=pref_field, suffix_field=suff_field)
        if txt is None:
            txt = ""
        texts.append(txt)


    
    mem_idx, non_idx = [], []
    if labels:
        for i, v in enumerate(labels):
            if v == cfg.member_label_value:
                mem_idx.append(i)
            elif v == cfg.nonmember_label_value:
                non_idx.append(i)

    if not mem_idx or not non_idx:
        all_idx = list(range(len(ds_view)))
        rng = random.Random(cfg.lira_seed or 0)
        rng.shuffle(all_idx)
        half = len(all_idx) // 2
        mem_idx = all_idx[:half]
        non_idx = all_idx[half:]

    def _clean_and_trunc(idxs: List[int]) -> List[str]:
        seen = set()
        out: List[str] = []
        for i in idxs:
            t = (texts[i] or "").strip()
            if len(t) < cfg.lira_min_chars:
                continue
            if t in seen:
                continue
            if cfg.lira_max_tokens and tokenizer is not None:
                enc = tokenizer(t, add_special_tokens=False, return_attention_mask=False)
                ids = enc["input_ids"][: int(cfg.lira_max_tokens)]
                if not ids:
                    continue
                t = tokenizer.decode(ids, skip_special_tokens=True)
                if len(t) < cfg.lira_min_chars:
                    continue
            seen.add(t)
            out.append(t)
        return out

    mem_txts = _clean_and_trunc(mem_idx)
    non_txts = _clean_and_trunc(non_idx)

    print(f"[prepare] membership: members={len(mem_idx)}, nonmembers={len(non_idx)} (LiRA)")

    # 4) Shuffle deterministically and cap counts if requested
    rng = random.Random(cfg.lira_seed or 0)
    rng.shuffle(mem_txts)
    rng.shuffle(non_txts)
    if cfg.lira_members_count and cfg.lira_members_count > 0:
        mem_txts = mem_txts[: int(cfg.lira_members_count)]
    if cfg.lira_nonmembers_count and cfg.lira_nonmembers_count > 0:
        non_txts = non_txts[: int(cfg.lira_nonmembers_count)]

    return mem_idx, non_idx, mem_txts, non_txts



def _silverman_bandwidth(x: np.ndarray) -> float:
    """Silverman’s rule of thumb for 1D Gaussian KDE bandwidth."""
    x = np.asarray(x, dtype=float)
    n = max(len(x), 1)
    if n <= 1:
        return 1.0
    s = np.std(x, ddof=1) if n > 1 else 0.0
    iqr = np.subtract(*np.percentile(x, [75, 25])) if n > 1 else 0.0
    sigma = min(s, iqr / 1.34) if (s > 0 and iqr > 0) else s if s > 0 else 1.0
    return 0.9 * sigma * (n ** (-1/5))

def _scott_bandwidth(x: np.ndarray) -> float:
    """Scott’s rule of thumb for 1D Gaussian KDE bandwidth."""
    x = np.asarray(x, dtype=float)
    n = max(len(x), 1)
    if n <= 1:
        return 1.0
    s = np.std(x, ddof=1) if n > 1 else 1.0
    return 1.06 * s * (n ** (-1/5))


def _first_module_device(model) -> torch.device:
    try:
        dm = getattr(model, "hf_device_map", None)
        if isinstance(dm, dict):
            for k in ("model.embed_tokens", "transformer.wte", "model.model.embed_tokens", "embed_tokens"):
                if k in dm and isinstance(dm[k], str) and dm[k].startswith("cuda"):
                    return torch.device(dm[k])
            for v in dm.values():
                if isinstance(v, str) and v.startswith("cuda"):
                    return torch.device(v)
    except Exception:
        pass
    import torch
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def _batch_per_token_surprise(texts: List[str], model, tokenizer, batch_size: int = 8) -> List[List[float]]:

    """
    OPTIMIZED: Compute per-token surprise for multiple texts in batches.
    Much faster than processing one-by-one.
    """
    if not texts:
        return []
    
    device = _first_module_device(model)
    all_surprises = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_surprises = []
        
        try:
            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
                add_special_tokens=False
            )
            
            # Move to device
            for key in encoded:
                encoded[key] = encoded[key].to(device, non_blocking=True)
            
            with torch.inference_mode():
                if torch.cuda.is_available():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outputs = model(**encoded)
                else:
                    outputs = model(**encoded)
                
                logits = outputs.logits[:, :-1, :]  
                labels = encoded["input_ids"][:, 1:]  
                attention_mask = encoded.get("attention_mask", torch.ones_like(labels))[:, 1:]
                
                log_probs = torch.log_softmax(logits, dim=-1)
                token_log_probs = log_probs.gather(2, labels.unsqueeze(-1)).squeeze(-1)
                surprises = -token_log_probs 
                
                for j in range(len(batch_texts)):
                    mask = attention_mask[j].bool() if attention_mask is not None else torch.ones_like(surprises[j], dtype=bool)
                    valid_surprises = surprises[j][mask].detach().cpu().tolist()
                    batch_surprises.append([float(x) for x in valid_surprises])
            
            del outputs, logits, labels, log_probs, token_log_probs, surprises
            
        except Exception as e:
            print(f"[batch_surprise] Error processing batch: {e}")
            batch_surprises = [[] for _ in batch_texts]
        
        all_surprises.extend(batch_surprises)
        
        if i % (batch_size * 4) == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return all_surprises

@torch.no_grad()
def _per_token_surprise(text: str, model, tokenizer) -> List[float]:
    """
    Single-text wrapper for batch function (for compatibility).
    """
    batch_result = _batch_per_token_surprise([text], model, tokenizer, batch_size=1)
    return batch_result[0] if batch_result else []

def tokenize_examples(
    ds: "Dataset",
    tokenizer,
    cfg: PrepConfig,
    *,
    save: bool = True,
) -> str:
    if len(ds) == 0:
        token_dir = os.path.join(cfg.workdir, "tokens")
        _ensure_dir(token_dir)
        dataset_tag = _safe_model_tag(cfg.dataset)
        split_tag   = _safe_model_tag(cfg.split)
        out_path = os.path.join(
            token_dir,
            f"{dataset_tag}_{split_tag}__{_safe_model_tag(cfg.model_name)}__maxlen{cfg.max_len}__N0.pt",
        )
        torch.save({
            "ids": [],
            "texts": [],
            "input_ids": [],
            "attention_mask": [],
            "meta": {
                "dataset": cfg.dataset,
                "split": cfg.split,
                "model": cfg.model_name,
                "max_len": cfg.max_len,
                "count": 0,
                "padding": cfg.padding,
                "dropped_empty": 0,
                "prefix": {"made": False, "removed_from_eval": False, "member_pool": 0, "nonmember_pool": 0},
            },
        }, out_path)
        return out_path

    text_field, pref_field, suff_field = cfg.text_field, cfg.prefix_field, cfg.suffix_field
    if not any([text_field, (pref_field and suff_field)]):
        auto_text, auto_pref, auto_suff = detect_text_columns(ds)
        if not any([auto_text, (auto_pref and auto_suff)]):
            raise ValueError("Could not detect text columns; specify text_field or prefix/suffix.")
        text_field, pref_field, suff_field = auto_text, auto_pref, auto_suff

    # --- optional prefix pools ---
    member_idx_pool, nonmember_idx_pool, member_texts, nonmember_texts = [], [], [], []
    if cfg.make_prefix_files:
        member_idx_pool, nonmember_idx_pool, member_texts, nonmember_texts = _choose_prefix_pools(
            ds, cfg, text_field=text_field, pref_field=pref_field, suff_field=suff_field
        )
    
    # --- optional LiRA corpora ---
    lira_mem_idx_pool, lira_non_idx_pool, lira_member_texts, lira_nonmember_texts = [], [], [], []
    if cfg.make_lira_corpora:
        lira_mem_idx_pool, lira_non_idx_pool, lira_member_texts, lira_nonmember_texts = _build_lira_corpora(
            ds, cfg, text_field=text_field, pref_field=pref_field, suff_field=suff_field, tokenizer=tokenizer
        )

    model_tag = _safe_model_tag(cfg.model_name)
    dataset_tag = _safe_model_tag(cfg.dataset)
    split_tag   = _safe_model_tag(cfg.split)
    token_dir = os.path.join(cfg.workdir, "tokens")
    _ensure_dir(token_dir)
    out_path = os.path.join(
        token_dir,
        f"{dataset_tag}_{split_tag}__{model_tag}__maxlen{cfg.max_len}__N{len(ds)}.pt",
    )

    
    ids, texts, input_ids_list, attention_list = [], [], [], []
    dsidx_to_strid = {}
    pad_to_max = cfg.padding == "max_length"
    seen_ids = set()
    dropped_empty = 0

    labels_list: List[Optional[int]] = []

    
    for i in range(0, len(ds), cfg.batch_size):
        raw_batch = ds[i:i+cfg.batch_size]
        examples = _normalize_batch_to_examples(raw_batch)

        batch_texts, batch_ids, batch_labels = [], [], []

        for j, ex in enumerate(examples):
            idx = i + j

            # skip if in prefix pool and removal enabled
            if cfg.make_prefix_files and cfg.remove_prefix_examples:
                if idx in member_idx_pool or idx in nonmember_idx_pool:
                    continue
            # skip if selected for LiRA and removal enabled
            if cfg.make_lira_corpora and cfg.remove_lira_examples:
                if idx in lira_mem_idx_pool or idx in lira_non_idx_pool:
                    continue

            # compose text
            t = _compose_text(ex, text_field=text_field, prefix_field=pref_field, suffix_field=suff_field)
            if not t.strip():
                dropped_empty += 1
                continue

            lbl = None
            if cfg.label_field in ex:
                try:
                    lbl = int(ex[cfg.label_field])
                except Exception:
                    v = ex[cfg.label_field]
                    if isinstance(v, bool):
                        lbl = int(v)
                    elif isinstance(v, str) and v.strip().isdigit():
                        lbl = int(v.strip())
                    else:
                        lbl = None

            # OPTIONAL filter: keep only a specific label
            if cfg.keep_only_label is not None:
                if lbl is None or lbl != int(cfg.keep_only_label):
                    continue

            # now safe to keep ids/texts/labels *together*
            ex_id = ex.get("id", idx)
            id_val = str(ex_id)
            if cfg.ensure_unique_ids and id_val in seen_ids:
                id_val = f"{id_val}-{idx}"
            seen_ids.add(id_val)
            dsidx_to_strid[idx] = id_val

            # expand to chunks (if enabled), else keep as single text
            if cfg.chunk_long_texts:
                chunk_texts = _token_chunks_from_text(
                    t,
                    tokenizer,
                    max_len=cfg.max_len,
                    overlap=cfg.chunk_overlap,
                    min_tokens=cfg.chunk_min_tokens,
                )
                if not chunk_texts:
                    dropped_empty += 1
                    continue
                for c_idx, ct in enumerate(chunk_texts):
                    cid = id_val
                    if cfg.chunk_tag_in_id:
                        cid = f"{id_val}-c{c_idx}"
                    batch_texts.append(ct)
                    batch_ids.append(cid)
                    batch_labels.append(lbl)
            else:
                batch_texts.append(t)
                batch_ids.append(id_val)
                batch_labels.append(lbl)

            

        if not batch_texts:
            continue

        if cfg.add_bos and getattr(tokenizer, "bos_token", None):
            batch_texts = [f"{tokenizer.bos_token}{t}" for t in batch_texts]
        if cfg.add_eos and getattr(tokenizer, "eos_token", None):
            batch_texts = [f"{t}{tokenizer.eos_token}" for t in batch_texts]

        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=cfg.max_len,
            padding=("max_length" if pad_to_max else "longest"),
            return_tensors="pt"
        )

        for j, t in enumerate(batch_texts):
            ids.append(batch_ids[j])
            texts.append(t)
            ids_t = enc["input_ids"][j].clone().detach()
            attn_t = enc["attention_mask"][j].clone().detach()
            if cfg.trim_to_content:
                ids_t, attn_t = _maybe_trim_to_content(ids_t, attn_t)
            input_ids_list.append(ids_t)
            attention_list.append(attn_t)
            labels_list.append(batch_labels[j]) 

    payload = {
        "ids": ids,
        "texts": texts,
        "input_ids": input_ids_list,
        "attention_mask": attention_list,
        "labels": labels_list,
        "meta": {
            "dataset": cfg.dataset,
            "split": cfg.split,
            "model": cfg.model_name,
            "max_len": cfg.max_len,
            "count": len(ids),
            "padding": cfg.padding,
            "dropped_empty": dropped_empty,
            "label_field": cfg.label_field,
            "prefix": {
                "made": cfg.make_prefix_files,
                "removed_from_eval": cfg.make_prefix_files and cfg.remove_prefix_examples,
                "member_pool": len(member_idx_pool),
                "nonmember_pool": len(nonmember_idx_pool),
            }
        }
    }

    if save:
        payload["meta"]["chunking"] = {
        "enabled": cfg.chunk_long_texts,
        "overlap": cfg.chunk_overlap,
        "min_tokens": cfg.chunk_min_tokens,
        "tagged_ids": cfg.chunk_tag_in_id,
        }
        torch.save(payload, out_path)
    
    if cfg.make_lira_corpora:
        p_mem, p_non = _save_lira_files(cfg, lira_member_texts, lira_nonmember_texts)

    if cfg.make_prefix_files:
        member_ids = [dsidx_to_strid.get(k, str(k)) for k in member_idx_pool]
        nonmember_ids = [dsidx_to_strid.get(k, str(k)) for k in nonmember_idx_pool]
        _save_prefix_files(cfg, member_ids, nonmember_ids, member_texts, nonmember_texts)

    return out_path


def build_tokmi_model_json(
    ds,
    cfg: PrepConfig,
    *,
    model,
    tokenizer,
    text_field: Optional[str],
    pref_field: Optional[str],
    suff_field: Optional[str],
) -> str:
    """
    Create tokmi_model.json with both histogram and KDE branches:
      {
        "hist": {"edges":[...], "counts_mem":[...], "counts_non":[...], "alpha": float,
                 "q_low": float, "q_high": float},
        "kde":  {"s_mem":[...],  "s_non":[...],  "h_mem": float, "h_non": float,
                 "bw_rule": str}
      }
    Returns the path to the JSON.
    """
    if model is None or tokenizer is None:
        raise ValueError("TokMI needs model+tokenizer loaded (not --tokenize_only).")

    # Collect (balanced) docs with labels (from overrides or label_field)
    ds_view, labels = _membership_view(ds, cfg)
    if not labels:
        raise ValueError("TokMI requires membership labels (split/date overrides or label_field).")

    mem_idx = [i for i, v in enumerate(labels) if v == cfg.member_label_value]
    non_idx = [i for i, v in enumerate(labels) if v == cfg.nonmember_label_value]

    print(f"[prepare] membership: members={len(mem_idx)}, nonmembers={len(non_idx)} (TokMI)")

    if not mem_idx or not non_idx:
        raise ValueError("TokMI: need at least one member and one non-member example.")

    rng = random.Random(cfg.prefix_seed or 0)
    rng.shuffle(mem_idx)
    rng.shuffle(non_idx)
    mem_idx = mem_idx[: int(cfg.tokmi_max_docs_per_class)]
    non_idx = non_idx[: int(cfg.tokmi_max_docs_per_class)]


    s_mem_list: List[float] = []
    s_non_list: List[float] = []

    # --------- collect per-token surprises for both classes ----------
    def _compose_at(idx: int) -> str:
        ex = ds_view[idx]
        return _compose_text(ex, text_field=text_field, prefix_field=pref_field, suffix_field=suff_field)

    def _maybe_trunc_text(t: str) -> str:
        if cfg.tokmi_max_tokens_per_doc:
            enc = tokenizer(t, add_special_tokens=False, return_attention_mask=False)
            ids = enc.get("input_ids", [])[: int(cfg.tokmi_max_tokens_per_doc)]
            if ids:
                t = tokenizer.decode(ids, skip_special_tokens=True)
        return t

    mem_texts = []
    for i in mem_idx:
        t = _compose_at(i).strip()
        if t:
            mem_texts.append(_maybe_trunc_text(t))

    if mem_texts:
        print(f"[prepare] Processing {len(mem_texts)} member texts in batches...")
        batch_surprises = _batch_per_token_surprise(mem_texts, model, tokenizer, batch_size=cfg.surprise_batch_size)

        for surprises in batch_surprises:
            s_mem_list.extend(surprises)
    

    # non-members - BATCHED  
    non_texts = []
    for i in non_idx:
        t = _compose_at(i).strip()
        if t:
            non_texts.append(_maybe_trunc_text(t))

    if non_texts:
        print(f"[prepare] Processing {len(non_texts)} non-member texts in batches...")
        batch_surprises = _batch_per_token_surprise(non_texts, model, tokenizer, batch_size=cfg.surprise_batch_size)
        for surprises in batch_surprises:
            s_non_list.extend(surprises)


    # Convert to numpy and keep only finite values
    s_mem = np.asarray(s_mem_list, dtype=float)
    s_non = np.asarray(s_non_list, dtype=float)

    s_mem = s_mem[np.isfinite(s_mem)]
    s_non = s_non[np.isfinite(s_non)]

    if s_mem.size == 0:
        raise ValueError("TokMI: collected zero token surprises for members.")
    if s_non.size == 0:
        raise ValueError("TokMI: collected zero token surprises for non-members.")


    mu_non = float(np.mean(s_non))
    sd_non = float(np.std(s_non, ddof=1))
    if not np.isfinite(sd_non) or sd_non <= 0:
        sd_non = 1.0

    s_mem_z = (s_mem - mu_non) / sd_non
    s_non_z = (s_non - mu_non) / sd_non

    # --- common histogram/KDE params (used by both spaces) ---
    q_low = float(cfg.tokmi_q_low)
    q_high = float(cfg.tokmi_q_high)
    bins = max(int(cfg.tokmi_bins), 2)
    rule = cfg.tokmi_kde_bw_rule

    out = {}
    emit_z = cfg.tokmi_space in ("zscore", "both")
    emit_raw = cfg.tokmi_space in ("raw", "both")

    if emit_z:
        pooled_z = np.concatenate([s_mem_z, s_non_z], axis=0)
        a_z, b_z = np.nanpercentile(pooled_z, [q_low, q_high])
        if not np.isfinite(a_z) or not np.isfinite(b_z) or a_z >= b_z:
            a_z, b_z = float(np.nanmin(pooled_z)), float(np.nanmax(pooled_z))
            if not np.isfinite(a_z) or not np.isfinite(b_z) or a_z >= b_z:
                raise ValueError("TokMI: invalid histogram bounds (z-space).")
        edges_z = np.linspace(a_z, b_z, bins + 1)
        c1_z, _ = np.histogram(s_mem_z, bins=edges_z)
        c0_z, _ = np.histogram(s_non_z, bins=edges_z)

        if rule == "manual":
            h_mem_z = h_non_z = float(cfg.tokmi_kde_bandwidth)
        elif rule == "silverman":
            h_mem_z = float(_silverman_bandwidth(s_mem_z))
            h_non_z = float(_silverman_bandwidth(s_non_z))
        elif rule == "scott":
            h_mem_z = float(_scott_bandwidth(s_mem_z))
            h_non_z = float(_scott_bandwidth(s_non_z))
        else:
            h_mem_z = h_non_z = 1.0

        out["hist"] = {
            "edges": edges_z.tolist(),
            "counts_mem": [int(x) for x in c1_z.tolist()],
            "counts_non": [int(x) for x in c0_z.tolist()],
            "alpha": float(cfg.tokmi_alpha),
            "q_low": q_low, "q_high": q_high,
            "space": "zscore",
            "zscore_mu_non": mu_non, "zscore_sd_non": sd_non,
        }
        out["kde"] = {
            "s_mem": s_mem_z.astype(float).tolist(),
            "s_non": s_non_z.astype(float).tolist(),
            "h_mem": float(h_mem_z), "h_non": float(h_non_z),
            "bw_rule": rule,
            "zscore_mu_non": mu_non, "zscore_sd_non": sd_non,
            "space": "zscore",
        }

    if emit_raw:
        pooled_raw = np.concatenate([s_mem, s_non], axis=0)
        a_raw, b_raw = np.nanpercentile(pooled_raw, [q_low, q_high])
        if not np.isfinite(a_raw) or not np.isfinite(b_raw) or a_raw >= b_raw:
            a_raw, b_raw = float(np.nanmin(pooled_raw)), float(np.nanmax(pooled_raw))
            if not np.isfinite(a_raw) or not np.isfinite(b_raw) or a_raw >= b_raw:
                raise ValueError("TokMI: invalid histogram bounds (raw-space).")
        edges_raw = np.linspace(a_raw, b_raw, bins + 1)
        c1_raw, _ = np.histogram(s_mem, bins=edges_raw)
        c0_raw, _ = np.histogram(s_non, bins=edges_raw)

        if rule == "manual":
            h_mem_raw = h_non_raw = float(cfg.tokmi_kde_bandwidth)
        elif rule == "silverman":
            h_mem_raw = float(_silverman_bandwidth(s_mem))
            h_non_raw = float(_silverman_bandwidth(s_non))
        elif rule == "scott":
            h_mem_raw = float(_scott_bandwidth(s_mem))
            h_non_raw = float(_scott_bandwidth(s_non))
        else:
            h_mem_raw = h_non_raw = 1.0

        out["hist_raw"] = {
            "edges": edges_raw.tolist(),
            "counts_mem": [int(x) for x in c1_raw.tolist()],
            "counts_non": [int(x) for x in c0_raw.tolist()],
            "alpha": float(cfg.tokmi_alpha),
            "q_low": q_low, "q_high": q_high,
            "space": "raw",
        }
        out["kde_raw"] = {
            "s_mem": s_mem.astype(float).tolist(),
            "s_non": s_non.astype(float).tolist(),
            "h_mem": float(h_mem_raw), "h_non": float(h_non_raw),
            "bw_rule": rule,
            "space": "raw",
        }

    out_dir = os.path.join(cfg.workdir, cfg.tokmi_dir_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "tokmi_model.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out_path


# -----------------------------
# Main
# -----------------------------

def load_data(cfg: PrepConfig):
        # 1) JSON/JSONL sources?
        json_rows = _load_json_sources(cfg)
        if json_rows is not None:
            return json_rows  

        # 2) Otherwise fall back to HF dataset
        return load_split(cfg.dataset, cfg.split, name=cfg.dataset_config)

def prepare_tokens(cfg: PrepConfig, *, device: Optional[str] = None, load_model: bool = True):
    if load_model:
        model, tok = load_model_and_tokenizer(
            cfg.model_name,
            device=device,
            trust_remote_code=cfg.trust_remote_code,
            use_fast_tokenizer=cfg.use_fast_tokenizer
        )
    else:
        if AutoTokenizer is None:
            raise RuntimeError("transformers not installed. Please `pip install transformers`.")
        tok = AutoTokenizer.from_pretrained(
            cfg.model_name,
            use_fast=cfg.use_fast_tokenizer,
            trust_remote_code=cfg.trust_remote_code
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = None

    
    ds = load_data(cfg)
    try:
        _, labels_probe = _membership_view(ds, cfg)
        if labels_probe:
            m = sum(1 for v in labels_probe if v == cfg.member_label_value)
            n = sum(1 for v in labels_probe if v == cfg.nonmember_label_value)
            print(f"[prepare] membership (loaded): members={m}, nonmembers={n}")
    except Exception:
        pass
    
    tokens_path = tokenize_examples(ds, tok, cfg)

    # ---------------- TokMI build here ----------------
    tokmi_path = None
    if cfg.make_tokmi_model:
        tokmi_path = build_tokmi_model_json(
            ds,
            cfg,
            model=model,
            tokenizer=tok,
            text_field=cfg.text_field,
            pref_field=cfg.prefix_field,
            suff_field=cfg.suffix_field,
        )
    # --------------------------------------------------

    return tokens_path, model, tok, tokmi_path


if __name__ == "__main__": 
    import argparse

    parser = argparse.ArgumentParser("Tokenization prep")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--workdir", default="workdir")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--padding", choices=["longest", "max_length"], default="longest")
    parser.add_argument("--text_field")
    parser.add_argument("--prefix_field")
    parser.add_argument("--suffix_field")
    parser.add_argument("--add_bos", action="store_true")
    parser.add_argument("--add_eos", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--no_fast", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--trim_to_content", action="store_true")
    parser.add_argument("--ensure_unique_ids", action="store_true")
    parser.add_argument("--tokenize_only", action="store_true")

    # prefix pool args
    parser.add_argument("--make_prefix_files", action="store_true")
    parser.add_argument("--prefix_member_count", type=int, default=7)
    parser.add_argument("--prefix_nonmember_count", type=int, default=7)
    parser.add_argument("--label_field", default="label")
    parser.add_argument("--member_label_value", type=int, default=1)
    parser.add_argument("--nonmember_label_value", type=int, default=0)
    parser.add_argument("--remove_prefix_examples", action="store_true")
    parser.add_argument("--prefix_seed", type=int, default=0)
    parser.add_argument("--prefixes_dir_name", default="prefixes")
    parser.add_argument("--dataset_config", default=None, help="HF dataset config name")

    # LiRA corpora args
    parser.add_argument("--make_lira_corpora", action="store_true")
    parser.add_argument("--lira_members_count", type=int, default=10)
    parser.add_argument("--lira_nonmembers_count", type=int, default=10)
    parser.add_argument("--lira_min_chars", type=int, default=20)
    parser.add_argument("--lira_max_tokens", type=int, default=None)
    parser.add_argument("--lira_seed", type=int, default=0)
    parser.add_argument("--lira_from_labels", action="store_true")
    parser.add_argument("--remove_lira_examples", action="store_true")
    parser.add_argument("--lira_dir_name", default="lira")

    # TokMI args
    parser.add_argument("--make_tokmi_model", action="store_true")
    parser.add_argument("--tokmi_bins", type=int, default=80)
    parser.add_argument("--tokmi_alpha", type=float, default=0.5)
    parser.add_argument("--tokmi_q_low", type=float, default=0.5)
    parser.add_argument("--tokmi_q_high", type=float, default=99.5)
    parser.add_argument("--tokmi_max_docs_per_class", type=int, default=5000)
    parser.add_argument("--tokmi_max_tokens_per_doc", type=int, default=None)
    parser.add_argument("--tokmi_dir_name", default="tokmi")
    parser.add_argument(
        "--tokmi_kde_bw_rule",
        choices=["silverman", "scott", "manual", "default"],
        default="silverman",
        help="How to choose KDE bandwidth h. 'silverman' (default), 'scott', 'manual' (use --tokmi_kde_bandwidth), or 'default' (sklearn's default 1.0)."
        )
    parser.add_argument(
        "--tokmi_kde_bandwidth",
        type=float,
        default=None,
        help="If --tokmi_kde_bw_rule=manual, use this numeric bandwidth h."
    )

    # --- Membership overrides (optional; override label_field when provided) ---
    parser.add_argument("--member_splits", default=None, help="Comma-separated, e.g., 'train,validation'")
    parser.add_argument("--nonmember_splits", default=None, help="Comma-separated, e.g., 'test'")
    parser.add_argument("--split_field", default=None, help="Column name with split labels if not using DatasetDict")

    parser.add_argument("--date_field", default=None, help="Column name with date/timestamp")
    parser.add_argument("--date_cutoff", default=None, help="ISO-8601 cutoff, e.g. 2024-01-01 or 2024-01-01T00:00:00")
    parser.add_argument("--member_if", choices=["before", "after"], default="before")
    parser.add_argument("--include_cutoff", action="store_true")

    # --- Local JSON/JSONL inputs (mutually exclusive with --dataset/--split path) ---
    parser.add_argument("--member_files", default=None,
        help="Comma-separated list of JSON/JSONL files containing member data.")
    parser.add_argument("--nonmember_files", default=None,
        help="Comma-separated list of JSON/JSONL files containing non-member data.")
    parser.add_argument("--members_dir", default=None,
        help="Directory containing JSON/JSONL member files.")
    parser.add_argument("--nonmembers_dir", default=None,
        help="Directory containing JSON/JSONL non-member files.")
    parser.add_argument("--dataset_manifest", default=None,
        help='Path to a manifest JSON: {"member":[...], "nonmember":[...]}')
    # For JSON/JSONL rows that don’t have the text fields:
    parser.add_argument("--json_text_field", default=None,
        help="Field name containing text in JSON/JSONL rows (fallback if not using prefix/suffix).")
    # Robustness for big files
    parser.add_argument("--max_rows_per_file", type=int, default=None,
        help="Optional cap on number of rows read per file (per-file).")

    parser.add_argument(
    "--keep_only_label",
    type=int,
    default=None,
    help="If set, keep only examples whose --label_field equals this value."
    )
    
    # Long-text chunking
    parser.add_argument("--chunk_long_texts", action="store_true",
        help="Enable sliding-window chunking for texts longer than --max_len.")
    parser.add_argument("--chunk_overlap", type=int, default=0,
        help="Token overlap between consecutive chunks.")
    parser.add_argument("--chunk_min_tokens", type=int, default=16,
        help="Drop trailing chunks shorter than this.")
    parser.add_argument("--no_chunk_tag_in_id", action="store_true",
        help="Do not append -c{idx} to example IDs for chunks.")

    # argparse section (TokMI args)
    parser.add_argument(
        "--tokmi_space",
        choices=["zscore", "raw", "both"],
        default="zscore",
        help="Export TokMI distributions in z-score space, raw space, or both."
    )
    # Add batch processing options
    parser.add_argument("--surprise_batch_size", type=int, default=8,
                    help="Batch size for token surprise computation (default: 8)")
    parser.add_argument("--tokmi_batch_size", type=int, default=8,
                    help="Batch size for TokMI model building (default: 8)")
    

    args = parser.parse_args()

    if args.tokenize_only and args.make_tokmi_model:
        raise SystemExit("--make_tokmi_model requires the model; do not use --tokenize_only.")

    cfg = PrepConfig(
    model_name=args.model,
    dataset=args.dataset,
    dataset_config=args.dataset_config,
    split=args.split,
    workdir=args.workdir,
    max_len=args.max_len,
    batch_size=args.batch_size,
    text_field=args.text_field,
    prefix_field=args.prefix_field,
    suffix_field=args.suffix_field,
    add_bos=args.add_bos,
    add_eos=args.add_eos,
    trust_remote_code=args.trust_remote_code,
    use_fast_tokenizer=not args.no_fast,
    padding=args.padding,
    trim_to_content=args.trim_to_content,
    ensure_unique_ids=args.ensure_unique_ids,
    # prefix args
    make_prefix_files=args.make_prefix_files,
    prefix_member_count=args.prefix_member_count,
    prefix_nonmember_count=args.prefix_nonmember_count,
    label_field=args.label_field,
    member_label_value=args.member_label_value,
    nonmember_label_value=args.nonmember_label_value,
    remove_prefix_examples=args.remove_prefix_examples,
    prefix_seed=args.prefix_seed,
    prefixes_dir_name=args.prefixes_dir_name,
    # LiRA
    make_lira_corpora=args.make_lira_corpora,
    lira_members_count=args.lira_members_count,
    lira_nonmembers_count=args.lira_nonmembers_count,
    lira_min_chars=args.lira_min_chars,
    lira_max_tokens=args.lira_max_tokens,
    lira_seed=args.lira_seed,
    lira_from_labels=args.lira_from_labels,
    remove_lira_examples=args.remove_lira_examples,
    lira_dir_name=args.lira_dir_name,

    make_tokmi_model=args.make_tokmi_model,
    tokmi_bins=args.tokmi_bins,
    tokmi_alpha=args.tokmi_alpha,
    tokmi_q_low=args.tokmi_q_low,
    tokmi_q_high=args.tokmi_q_high,
    tokmi_max_docs_per_class=args.tokmi_max_docs_per_class,
    tokmi_max_tokens_per_doc=args.tokmi_max_tokens_per_doc,
    tokmi_dir_name=args.tokmi_dir_name,
    tokmi_kde_bw_rule = args.tokmi_kde_bw_rule,
    tokmi_kde_bandwidth = args.tokmi_kde_bandwidth,
    
    member_splits=args.member_splits,
    nonmember_splits=args.nonmember_splits,
    split_field=args.split_field,
    date_field=args.date_field,
    date_cutoff=args.date_cutoff,
    member_if=args.member_if,
    include_cutoff=args.include_cutoff,
    keep_only_label=args.keep_only_label,

    member_files=args.member_files,
    nonmember_files=args.nonmember_files,
    members_dir=args.members_dir,
    nonmembers_dir=args.nonmembers_dir,
    dataset_manifest=args.dataset_manifest,
    json_text_field=args.json_text_field,
    max_rows_per_file=args.max_rows_per_file,

    chunk_long_texts=args.chunk_long_texts,
    chunk_overlap=args.chunk_overlap,
    chunk_min_tokens=args.chunk_min_tokens,
    chunk_tag_in_id=not args.no_chunk_tag_in_id,
    tokmi_space=args.tokmi_space,

    surprise_batch_size=args.surprise_batch_size,
    tokmi_batch_size=args.tokmi_batch_size,
    )

    # --- RUN ---
    tokens_path, model, tok, tokmi_path = prepare_tokens(   
        cfg,
        device=args.device,
        load_model=not args.tokenize_only,
    )
    print(f"Saved tokens to: {tokens_path}")
    if cfg.make_prefix_files:
        print(f"Saved prefix pools to: {os.path.join(cfg.workdir, cfg.prefixes_dir_name)}")
    if model is None:
        print("Model was not loaded (tokenize_only mode).")
    if cfg.make_lira_corpora:
        print(f"Saved LiRA corpora to: {os.path.join(cfg.workdir, cfg.lira_dir_name)}")
    if tokmi_path:
        print(f"Saved TokMI model to: {tokmi_path}")
    