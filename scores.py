"""
Per-text scoring utilities - CORRECTED VERSION

Fixed issues:
1. Device handling for multi-GPU models
2. Attention mask dimension handling in batch NLL computation
3. Proper error handling and debugging
4. Correct indexing for logits and targets
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
import time
import torch
import argparse
import math
from typing import List, Optional, Dict, Any, Tuple

try:
    from mia import MIA
except Exception as e:
    MIA = None

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception:
    AutoTokenizer = None
    AutoModelForCausalLM = None

try:
    from accelerate import Accelerator
except Exception:
    Accelerator = None

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs): 
        return x

ACCEL = Accelerator() if Accelerator is not None else None

_CONRECALL_GAMMAS = [round(x, 1) for x in [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]]
K_LIST = [10,20,30,40,50,60,70,80,90,100]


@dataclass
class ScoresConfig:
    workdir: str = "workdir"
    out_name: str = "scores"
    granularity: str = "as_is"
    max_units_per_doc: Optional[int] = None
    min_unit_chars: int = 1
    do_min_k: bool = True
    do_min_kpp: bool = True
    do_recall: bool = True
    do_conrecall: bool = True
    do_ppl: bool = True
    do_zlib: bool = True
    do_ref_phi: bool = False
    do_delta_phi: bool = False
    k_percent: float = 10.0
    conrecall_gamma: float = 0.5
    recall_shots: int = 7
    conrecall_shots: int = 7
    prefix_separator: str = "\n\n"
    seq_len: int = 1024
    do_scaleup: bool = False
    scaleup_max_tokens: int = 1024
    scaleup_train_limit: int = 1000
    scaleup_collection: bool = False
    do_ngram_coverage: bool = False
    ngcov_L: int = 3
    ngcov_d: int = 50
    ngcov_split: str = "ratio"
    ngcov_prefix_ratio: float = 0.5
    ngcov_num_prefix_sentences: int = 1
    ngcov_gen_length: str = "suffix"
    ngcov_max_new_tokens_cap: int = 512
    ngcov_temperature: float = 1.0
    ngcov_top_p: float = 0.95
    ngcov_top_k: int = 0
    ngcov_do_sample: bool = True
    ngcov_agg: str = "max"
    paragraph_tokens: int = 512
    paragraph_overlap: int = 0
    dump_token_surprise: bool = False
    dump_token_text: bool = False
    tokmi_model_json: Optional[str] = None


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _load_tokens_cache(tokens_path: str) -> Dict[str, Any]:
    data = torch.load(tokens_path, map_location="cpu")
    assert "texts" in data and "ids" in data, "Token cache must include 'texts' and 'ids'"
    return data


def _is_hf_model(obj) -> bool:
    return hasattr(obj, "config") and hasattr(obj, "forward") and hasattr(obj, "generate")


def _is_hf_tokenizer(obj) -> bool:
    return hasattr(obj, "encode") and hasattr(obj, "decode") and hasattr(obj, "__call__")


def _get_model_device(model):
    """Get the device of a model, handling multi-GPU case."""
    if hasattr(model, 'hf_device_map') and model.hf_device_map:
        return next(model.parameters()).device
    elif hasattr(model, 'device'):
        return model.device
    else:
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _init_mia(model_name_or_obj, tokenizer_name_or_obj=None, *, device: Optional[str], seq_len: int) -> MIA:
    if MIA is None:
        raise RuntimeError("Could not import MIA class. Ensure mia.py is importable.")

    model_obj = None
    tok_obj = None

    if not isinstance(model_name_or_obj, str) and _is_hf_model(model_name_or_obj):
        model_obj = model_name_or_obj
    if tokenizer_name_or_obj is not None and not isinstance(tokenizer_name_or_obj, str) and _is_hf_tokenizer(tokenizer_name_or_obj):
        tok_obj = tokenizer_name_or_obj

    if model_obj is None or tok_obj is None:
        if AutoTokenizer is None or AutoModelForCausalLM is None:
            raise RuntimeError("transformers not installed. Please `pip install transformers`.")
        
        name = model_name_or_obj if isinstance(model_name_or_obj, str) else model_name_or_obj.name_or_path
        tok_name = (tokenizer_name_or_obj if (isinstance(tokenizer_name_or_obj, str) and tokenizer_name_or_obj) else name)
        
        tok_obj = tok_obj or AutoTokenizer.from_pretrained(tok_name)
        if tok_obj.pad_token is None:
            tok_obj.pad_token = tok_obj.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() else None

        if model_obj is None:
            if torch.cuda.device_count() > 1:
                print(f"[scores] Loading model across {torch.cuda.device_count()} GPUs")
                n = torch.cuda.device_count()
                max_mem = {i: "76GiB" for i in range(n)}
                model_obj = AutoModelForCausalLM.from_pretrained(
                    name,
                    torch_dtype=dtype,
                    device_map="auto",
                    max_memory=max_mem,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    attn_implementation="eager",
                    use_cache=False,
                )
            else:
                print(f"[scores] Loading model on single device")
                model_obj = AutoModelForCausalLM.from_pretrained(
                    name, 
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                )
                if device:
                    model_obj.to(device)

    # Determine effective device
    eff_device = device
    if hasattr(model_obj, "hf_device_map") and isinstance(model_obj.hf_device_map, dict):
        print(f"[scores] Model is sharded: {model_obj.hf_device_map}")
        eff_device = "cuda"
    else:
        if ACCEL is not None:
            model_obj = ACCEL.prepare(model_obj)
            eff_device = str(ACCEL.device)
        elif device:
            model_obj.to(device)
            eff_device = device
        else:
            eff_device = "cuda" if torch.cuda.is_available() else "cpu"

    model_obj.eval()
    
    return MIA(seq_len=seq_len, device=eff_device, model=model_obj, tokenizer=tok_obj)


_SENT_RE = re.compile(r'(?<=[.!?])\s+')
def _split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in _SENT_RE.split(text.strip()) if s and not s.isspace()]
    return parts


def _split_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r'\n\s*\n+', text.strip()) if p and not p.isspace()]
    return parts


def _segment_texts(
    ids: List[str],
    texts: List[str],
    *,
    granularity: str,
    max_units_per_doc: Optional[int],
    min_unit_chars: int,
    labels: Optional[List[Optional[int]]] = None,
) -> List[Tuple[str, int, str, Optional[int]]]:
    if labels is None:
        labels = [None] * len(ids)

    out: List[Tuple[str, int, str, Optional[int]]] = []
    for doc_id, t, lbl in zip(ids, texts, labels):
        if granularity == "as_is":
            units = [t]
        elif granularity == "sentence":
            units = _split_sentences(t)
        elif granularity == "paragraph":
            units = _split_paragraphs(t)
        elif granularity == "paragraph_tokens":
            units = _split_paragraphs(t)
        else:
            raise ValueError("granularity must be one of {'as_is','sentence','paragraph','paragraph_tokens'}")
        if max_units_per_doc is not None:
            units = units[:int(max_units_per_doc)]
        for j, u in enumerate(units):
            if len(u) >= int(min_unit_chars):
                out.append((doc_id, j, u, lbl))
    return out


def _split_token_windows(text: str, tokenizer, max_tokens: int, overlap: int) -> List[str]:
    if tokenizer is None or max_tokens <= 0:
        return [text] if text.strip() else []
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    step = max(1, max_tokens - max(0, overlap))
    out = []
    for i in range(0, len(ids), step):
        chunk = ids[i:i+max_tokens]
        if not chunk:
            break
        out.append(tokenizer.decode(chunk, skip_special_tokens=True).strip())
        if len(chunk) < max_tokens:
            break
    return [u for u in out if u]


def _segment_texts_with_tok(
    ids: List[str],
    texts: List[str],
    *,
    granularity: str,
    max_units_per_doc: Optional[int],
    min_unit_chars: int,
    labels: Optional[List[Optional[int]]],
    tokenizer,
    paragraph_tokens: int,
    paragraph_overlap: int,
) -> List[Tuple[str, int, str, Optional[int]]]:
    if labels is None:
        labels = [None] * len(ids)
    out = []
    for doc_id, t, lbl in zip(ids, texts, labels):
        if granularity == "as_is":
            units = [t]
        elif granularity == "sentence":
            units = _split_sentences(t)
        elif granularity == "paragraph":
            units = _split_paragraphs(t)
        elif granularity == "paragraph_tokens":
            units = _split_token_windows(t, tokenizer, paragraph_tokens, paragraph_overlap)
        else:
            raise ValueError("granularity must be one of {'as_is','sentence','paragraph','paragraph_tokens'}")
        if max_units_per_doc is not None:
            units = units[:int(max_units_per_doc)]
        for j, u in enumerate(units):
            if len(u) >= int(min_unit_chars):
                out.append((doc_id, j, u, lbl))
    return out


def _batch_compute_nlls(mia, texts: List[str], batch_size: int = 16) -> List[List[float]]:
    """
    CORRECTED: Compute NLLs for multiple texts in batches with proper dimension handling.
    """
    if not texts:
        return []
    
    all_nlls = []
    device = _get_model_device(mia.model)
    
    print(f"[batch_nlls] Processing {len(texts)} texts on device: {device}")
    
    pbar = tqdm(range(0, len(texts), batch_size), desc="Batch NLLs", unit="batch")

    
    for i in pbar:
        batch_texts = texts[i:i + batch_size]
        batch_nlls = []
        
        try:
            # Tokenize batch
            encoded = mia.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=mia.seq_len,
                return_tensors="pt"
            )
            
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded.get('attention_mask', torch.ones_like(input_ids)).to(device)
            
            with torch.inference_mode():
                if device.type == 'cuda':
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        outputs = mia.model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    outputs = mia.model(input_ids=input_ids, attention_mask=attention_mask)
                
                logits = outputs.logits  
                
                # Process each example in the batch
                for j in range(len(batch_texts)):
                    attn_mask = attention_mask[j, 1:].bool() 
                    
                    if attn_mask.sum() == 0:
                        batch_nlls.append([])
                        continue
                    
                    logits_j = logits[j, :-1, :]  
                    targets_j = input_ids[j, 1:]   
                    
                    valid_logits = logits_j[attn_mask]  
                    valid_targets = targets_j[attn_mask]  
                    
                    if len(valid_targets) == 0:
                        batch_nlls.append([])
                        continue
                    
                    log_probs = torch.log_softmax(valid_logits, dim=-1)
                    token_ll = log_probs.gather(1, valid_targets.unsqueeze(-1)).squeeze(-1)
                    nlls = (-token_ll).cpu().tolist()
                    batch_nlls.append(nlls)
            
            # Cleanup
            del logits, outputs
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        
        except Exception as e:
            print(f"[batch_nlls] ERROR at batch {i}: {e}")
            import traceback
            traceback.print_exc()
            batch_nlls = [[] for _ in batch_texts]
        
        all_nlls.extend(batch_nlls)

        pbar.set_postfix({'texts': f'{min(i+batch_size, len(texts))}/{len(texts)}'})
        
    pbar.close()  
    
    # Debug: Check for issues
    empty_count = sum(1 for nlls in all_nlls if not nlls)
    if empty_count > 0:
        print(f"[batch_nlls] WARNING: {empty_count}/{len(all_nlls)} texts produced empty NLLs")
    
    return all_nlls


from concurrent.futures import ThreadPoolExecutor

def _compute_zlib_scores_parallel(texts: List[str], num_workers: int = 4) -> List[float]:
    """Compute zlib scores in parallel."""
    import zlib
    
    def zlib_score(text: str) -> float:
        try:
            text_bytes = text.encode('utf-8')
            if len(text_bytes) == 0:
                return float("nan")
            compressed = zlib.compress(text_bytes, level=6)
            return len(compressed) / len(text_bytes)
        except:
            return float("nan")
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        return list(executor.map(zlib_score, texts))


def _batch_compute_recall_conrecall(
    mia, 
    texts: List[str],
    member_prefixes: List[str],
    nonmember_prefixes: List[str],
    shots: int = 7,
    prefix_separator: str = "\n\n",
    batch_size: int = 16
) -> Tuple[List[float], Dict[float, List[float]]]:
    """
    CORRECTED: Compute ReCall and ConReCall with proper batching.
    """
    Pm = prefix_separator.join(member_prefixes[:shots]).strip()
    Pn = prefix_separator.join(nonmember_prefixes[:shots]).strip()
    
    recall_scores = []
    conrecall_scores = {g: [] for g in _CONRECALL_GAMMAS}
    
    # Check if batch method exists
    has_batch = hasattr(mia, '_batch_ll') and callable(getattr(mia, '_batch_ll', None))
    
    if not has_batch:
        print("[recall] WARNING: MIA._batch_ll not found, using sequential processing")
    
    pbar = tqdm(range(0, len(texts), batch_size), desc="ReCall/ConReCall", unit="batch")
    
    for i in pbar:
        batch_texts = texts[i:i + batch_size]
        n = len(batch_texts)
        
        if has_batch:
            try:
                # TRUE BATCHING: Only 3 forward passes per batch
                ll_x_batch = mia._batch_ll([""] * n, batch_texts)
                ll_pn_batch = mia._batch_ll([Pn] * n, batch_texts)
                ll_pm_batch = mia._batch_ll([Pm] * n, batch_texts)
                
            except Exception as e:
                print(f"[recall] Batch failed: {e}, falling back")
                ll_x_batch = [mia._ll("", t) for t in batch_texts]
                ll_pn_batch = [mia._ll(Pn, t) for t in batch_texts]
                ll_pm_batch = [mia._ll(Pm, t) for t in batch_texts]
        else:
            # Sequential fallback
            ll_x_batch = [mia._ll("", t) for t in batch_texts]
            ll_pn_batch = [mia._ll(Pn, t) for t in batch_texts]
            ll_pm_batch = [mia._ll(Pm, t) for t in batch_texts]
        
        # Compute scores
        for ll_x, ll_pn, ll_pm in zip(ll_x_batch, ll_pn_batch, ll_pm_batch):
            # ReCall (gamma=0)
            if ll_x != 0 and abs(ll_x) > 1e-10:
                recall_scores.append(float(ll_pn / ll_x))
            else:
                recall_scores.append(float('nan'))
            
            # ConReCall (various gammas)
            for gamma in _CONRECALL_GAMMAS:
                if ll_x != 0 and abs(ll_x) > 1e-10:
                    score = float((ll_pn - gamma * ll_pm) / ll_x)
                else:
                    score = float('nan')
                conrecall_scores[gamma].append(score)
        
        pbar.set_postfix({'texts': f'{min(i+batch_size, len(texts))}/{len(texts)}'})
    
    pbar.close()  
    
    return recall_scores, conrecall_scores


def _batch_compute_token_surprisal(
    mia,
    texts: List[str],
    return_tokens: bool = False,
    batch_size: int = 32
) -> List[Dict[str, Any]]:
    """
    CORRECTED: Compute token surprisal for multiple texts in batches.
    """
    all_results = []
    device = _get_model_device(mia.model)
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        
        try:
            encoded = mia.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=mia.seq_len,
                return_tensors="pt",
                add_special_tokens=False
            )
            
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded.get('attention_mask', torch.ones_like(input_ids)).to(device)
            
            with torch.inference_mode():
                if device.type == 'cuda':
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        outputs = mia.model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    outputs = mia.model(input_ids=input_ids, attention_mask=attention_mask)
                
                logits = outputs.logits[:, :-1, :]  
                labels = input_ids[:, 1:]  
                
                probs = torch.softmax(logits, dim=-1)
                token_probs = probs.gather(2, labels.unsqueeze(-1)).squeeze(-1)
                surprises = -torch.log(token_probs + 1e-12)
                
                # Process each text
                for j in range(len(batch_texts)):
                    mask = attention_mask[j, 1:].bool()
                    valid_surprises = surprises[j][mask].cpu().tolist()
                    valid_ids = labels[j][mask].cpu().tolist()
                    
                    result = {
                        "surprise": valid_surprises,
                        "ids": valid_ids
                    }
                    
                    if return_tokens:
                        result["tokens"] = mia.tokenizer.convert_ids_to_tokens(valid_ids)
                    
                    all_results.append(result)
            
            del logits, probs, token_probs, surprises, outputs
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"[batch_surprisal] Error: {e}")
            all_results.extend([{"surprise": [], "ids": []}] * len(batch_texts))
    
    return all_results


def compute_and_save_scores(
    *,
    tokens_path: str,
    cfg: ScoresConfig,
    model_or_name,
    tokenizer_or_name=None,
    device: Optional[str] = None,
    member_prefixes: Optional[List[str]] = None,
    nonmember_prefixes: Optional[List[str]] = None,
    ref_model_or_name=None,
    ref_tokenizer_or_name=None,
) -> str:
    """Compute selected scores for each text in `tokens_path` and save JSONL."""
    
    cache = _load_tokens_cache(tokens_path)
    ids: List[str] = cache["ids"]
    texts: List[str] = cache["texts"]
    labels = cache.get("labels")

    # Init primary MIA
    mia = _init_mia(model_or_name, tokenizer_or_name or model_or_name, device=device, seq_len=cfg.seq_len)

    # TokMI
    tokmi_enabled = False
    if getattr(cfg, "tokmi_model_json", None):
        try:
            mia.load_tokmi(cfg.tokmi_model_json)
            tokmi_enabled = True
            print(f"[TokMI] Loaded: {cfg.tokmi_model_json}")
        except Exception as e:
            print(f"[TokMI] WARNING: Failed to load → {e}")

    # Segment texts
    if cfg.granularity == "paragraph_tokens":
        units = _segment_texts_with_tok(
            ids, texts,
            granularity=cfg.granularity,
            max_units_per_doc=cfg.max_units_per_doc,
            min_unit_chars=cfg.min_unit_chars,
            labels=labels,
            tokenizer=mia.tokenizer,
            paragraph_tokens=cfg.paragraph_tokens,
            paragraph_overlap=cfg.paragraph_overlap,
        )
    else:
        units = _segment_texts(
            ids, texts,
            granularity=cfg.granularity,
            max_units_per_doc=cfg.max_units_per_doc,
            min_unit_chars=cfg.min_unit_chars,
            labels=labels,
        )

    # Reference MIA
    mia_ref = None
    if (cfg.do_ref_phi or cfg.do_delta_phi) and ref_model_or_name is not None:
        mia_ref = _init_mia(ref_model_or_name, ref_tokenizer_or_name or ref_model_or_name, device=device, seq_len=cfg.seq_len)

    # ScaleUp setup
    do_scaleup = bool(cfg.do_scaleup)
    baseline_scores = []
    if do_scaleup:
        if not hasattr(mia, "scaleup_fit_aggregator"):
            raise RuntimeError("ScaleUp methods not found on MIA.")

        if labels is None:
            print("[WARN] ScaleUp: No labels; disabling")
            do_scaleup = False
        else:
            member_texts = [t for t, lbl in zip(texts, labels) if lbl == 1]
            nonmember_texts = [t for t, lbl in zip(texts, labels) if lbl == 0]

            if len(member_texts) == 0 or len(nonmember_texts) == 0:
                print("[WARN] ScaleUp: No usable labels; disabling")
                do_scaleup = False
            else:
                try:
                    mia.scaleup_fit_aggregator(
                        member_texts=member_texts,
                        nonmember_texts=nonmember_texts,
                        max_tokens=cfg.scaleup_max_tokens,
                        max_samples_per_class=cfg.scaleup_train_limit,
                    )
                    baseline_scores = mia.scaleup_get_reference_scores(
                        nonmember_texts, max_tokens=cfg.scaleup_max_tokens
                    )
                except Exception as e:
                    print(f"[WARN] ScaleUp disabled: {e}")
                    do_scaleup = False
    
    # Validate prefixes
    if (cfg.do_recall or cfg.do_conrecall) and (not member_prefixes or not nonmember_prefixes):
        raise ValueError("member_prefixes and nonmember_prefixes required for (Con-)ReCall")
     
    out_dir = os.path.join(cfg.workdir, "scores")
    _ensure_dir(out_dir)
    out_jsonl = os.path.join(out_dir, f"{cfg.out_name}.jsonl")

    surp_fh = None
    if cfg.dump_token_surprise:
        out_surp = os.path.join(out_dir, f"{cfg.out_name}.tokensurprise.jsonl")
        surp_fh = open(out_surp, "w", encoding="utf-8")

    BATCH_SIZE = 32

    # Pre-compute all features in batches
    unit_texts = [x for _, _, x, _ in units]
    
    precomputed_batch_nlls = None
    if cfg.do_min_k or cfg.do_ppl or cfg.do_min_kpp:
        print(f"[scores] Pre-computing NLLs for {len(unit_texts)} texts...")
        precomputed_batch_nlls = _batch_compute_nlls(mia, unit_texts, BATCH_SIZE)
    
    precomputed_zlib_scores = None
    if cfg.do_zlib:
        print("[scores] Pre-computing zlib scores...")
        precomputed_zlib_scores = _compute_zlib_scores_parallel(unit_texts)

    precomputed_recall = None
    precomputed_conrecall = None
    if (cfg.do_recall or cfg.do_conrecall) and member_prefixes and nonmember_prefixes:
        print(f"[scores] Pre-computing ReCall/ConReCall...")
        precomputed_recall, precomputed_conrecall = _batch_compute_recall_conrecall(
            mia, unit_texts, member_prefixes, nonmember_prefixes,
            shots=cfg.recall_shots, prefix_separator=cfg.prefix_separator,
            batch_size=BATCH_SIZE
        )
    
    precomputed_min_kpp_scores = None
    if cfg.do_min_kpp:
        print(f"[scores] Pre-computing Min-K++ z-scores...")
        precomputed_min_kpp_scores = []
        failed_count = 0
        
        for i, text in enumerate(tqdm(unit_texts, desc="Min-K++ z-scores", unit="text")):
            try:
                z_scores = mia.min_kpp_token_scores(text, prefix="")
                if not z_scores:
                    failed_count += 1
                    if failed_count <= 3: 
                        print(f"[min_kpp] WARNING: Empty z_scores for text {i}: '{text[:50]}...'")
                precomputed_min_kpp_scores.append(z_scores)
            except Exception as e:
                failed_count += 1
                if failed_count <= 3:
                    print(f"[min_kpp] ERROR for text {i}: {e}")
                precomputed_min_kpp_scores.append([])
        
        if failed_count > 0:
            print(f"[min_kpp] WARNING: {failed_count}/{len(unit_texts)} texts failed")
    
    precomputed_surprisal = None
    if cfg.dump_token_surprise:
        print(f"[scores] Pre-computing token surprisal...")
        precomputed_surprisal = _batch_compute_token_surprisal(
            mia, unit_texts, return_tokens=cfg.dump_token_text, batch_size=BATCH_SIZE
        )

    # Main scoring loop
    with open(out_jsonl, "w", encoding="utf-8") as f:
        pbar = tqdm(units, total=len(units), desc="Scoring units", unit="unit")
        for idx, (doc_id, unit_idx, x, lbl) in enumerate(pbar):
            record = {
                "doc_id": doc_id,
                "unit_idx": int(unit_idx),
                "unit_text": x,
                "label": None if lbl is None else int(lbl),
                "unit_granularity": cfg.granularity,
            }
            
            # Get Min-K++ z-scores
            z_scores = None
            if cfg.do_min_kpp and precomputed_min_kpp_scores and idx < len(precomputed_min_kpp_scores):
                z_scores = precomputed_min_kpp_scores[idx]

            # Min-K using precomputed NLLs
            if cfg.do_min_k:
                try:
                    if precomputed_batch_nlls and idx < len(precomputed_batch_nlls):
                        nlls = precomputed_batch_nlls[idx]
                        if nlls:
                            nll_sorted = sorted(nlls, reverse=True)
                            csum = [0.0]
                            for v in nll_sorted:
                                csum.append(csum[-1] + v)
                            N = len(nll_sorted)
                            for k in K_LIST:
                                key = f"min_kpct_{k}"
                                kk = max(1, math.ceil(N * (k / 100.0)))
                                record[key] = float(csum[kk] / kk)
                        else:
                            for k in K_LIST:
                                record[f"min_kpct_{k}"] = float("nan")
                    else:
                        for k in K_LIST:
                            record[f"min_kpct_{k}"] = float("nan")
                except Exception as e:
                    print(f"[min_k] Error at idx {idx}: {e}")
                    for k in K_LIST:
                        record[f"min_kpct_{k}"] = float("nan")

            # Min-K++ from precomputed z-scores
            if cfg.do_min_kpp:
                try:
                    if z_scores:
                        z_sorted = sorted(z_scores)
                        csum = [0.0]
                        for v in z_sorted:
                            csum.append(csum[-1] + v)
                        N = len(z_sorted)
                        for k in K_LIST:
                            key = f"min_kpp_{k}"
                            kk = max(1, math.ceil(N * (k / 100.0)))
                            record[key] = float(csum[kk] / kk)
                    else:
                        for k in K_LIST:
                            record[f"min_kpp_{k}"] = float("nan")
                except Exception as e:
                    print(f"[min_kpp] Error at idx {idx}: {e}")
                    for k in K_LIST:
                        record[f"min_kpp_{k}"] = float("nan")

            # PPL from precomputed NLLs
            if cfg.do_ppl:
                try:
                    if precomputed_batch_nlls and idx < len(precomputed_batch_nlls):
                        nlls = precomputed_batch_nlls[idx]
                        if nlls:
                            avg_nll = sum(nlls) / len(nlls)
                            record["ppl"] = float(math.exp(avg_nll))
                        else:
                            record["ppl"] = float("nan")
                    else:
                        record["ppl"] = float("nan")
                except Exception as e:
                    print(f"[ppl] Error at idx {idx}: {e}")
                    record["ppl"] = float("nan")

            # ReCall
            if cfg.do_recall:
                if precomputed_recall and idx < len(precomputed_recall):
                    record["recall"] = precomputed_recall[idx]
                else:
                    record["recall"] = float("nan")

            # Con-ReCall
            if cfg.do_conrecall:
                if precomputed_conrecall:
                    for g in _CONRECALL_GAMMAS:
                        key = f"conrecall_{g}"
                        if idx < len(precomputed_conrecall[g]):
                            record[key] = precomputed_conrecall[g][idx]
                        else:
                            record[key] = float("nan")

            # Zlib
            if cfg.do_zlib:
                try:
                    if precomputed_zlib_scores and idx < len(precomputed_zlib_scores):
                        record["zlib"] = precomputed_zlib_scores[idx]
                    else:
                        record["zlib"] = float("nan")
                except Exception:
                    record["zlib"] = float("nan")

            # N-gram coverage attack
            if cfg.do_ngram_coverage:
                try:
                    cov_agg, cov_list = mia.ngram_coverage_attack(
                        x,
                        d=cfg.ngcov_d,
                        temperature=cfg.ngcov_temperature,
                        top_p=cfg.ngcov_top_p,
                        top_k=cfg.ngcov_top_k,
                        do_sample=cfg.ngcov_do_sample,
                        seed=None,
                        L=cfg.ngcov_L,
                        split=cfg.ngcov_split,
                        prefix_ratio=cfg.ngcov_prefix_ratio,
                        num_prefix_sentences=cfg.ngcov_num_prefix_sentences,
                        gen_length=cfg.ngcov_gen_length,
                        max_new_tokens_cap=cfg.ngcov_max_new_tokens_cap,
                        agg=cfg.ngcov_agg
                    )
                    record[f"ngcov_L{cfg.ngcov_L}_{cfg.ngcov_agg}"] = float(cov_agg)
                except Exception as e:
                    print(f"[ngcov] Error at idx {idx}: {e}")
                    record[f"ngcov_L{cfg.ngcov_L}_{cfg.ngcov_agg}"] = float("nan")

            # Reference φ and Δφ
            if cfg.do_ref_phi or cfg.do_delta_phi:
                try:
                    phi_tgt = mia.lira_phi_lm(mia.model, x)
                    phi_ref = float("nan")
                    if mia_ref is not None:
                        phi_ref = mia_ref.lira_phi_lm(mia_ref.model, x)
                    if cfg.do_ref_phi:
                        record["ref_phi"] = phi_ref
                    if cfg.do_delta_phi:
                        record["delta_phi"] = (phi_tgt - phi_ref) if not math.isnan(phi_ref) else float("nan")
                except Exception as e:
                    print(f"[phi] Error at idx {idx}: {e}")
                    if cfg.do_ref_phi:
                        record["ref_phi"] = float("nan")
                    if cfg.do_delta_phi:
                        record["delta_phi"] = float("nan")

            # TokMI
            if tokmi_enabled:
                try:
                    tokmi = mia.tokmi_scores(x)
                except Exception:
                    tokmi = {}
                for k in [
                    "tokmi_hist_sum","tokmi_hist_avg","tokmi_hist_max",
                    "tokmi_kde_sum","tokmi_kde_avg","tokmi_kde_max"
                ]:
                    record[k] = float(tokmi[k]) if k in tokmi else float("nan")

            # Token surprise sidecar
            if surp_fh is not None and precomputed_surprisal and idx < len(precomputed_surprisal):
                try:
                    ts = precomputed_surprisal[idx]
                    side = {
                        "doc_id": doc_id,
                        "unit_idx": int(unit_idx),
                        "label": record["label"],
                        "unit_granularity": record["unit_granularity"],
                        "surprise": ts.get("surprise", []),
                    }
                    if cfg.dump_token_text and "tokens" in ts:
                        side["tokens"] = ts["tokens"]
                    if "ids" in ts:
                        side["token_ids"] = ts["ids"]
                    surp_fh.write(json.dumps(side, ensure_ascii=False) + "\n")
                except Exception:
                    pass

            # Write result
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            
            try:
                pbar.set_postfix_str(f"id={doc_id} idx={unit_idx}", refresh=False)
            except Exception:
                pass
    
    # Done messages
    if cfg.do_min_k:      print("[DONE] Min-K grid (10..100)")
    if cfg.do_min_kpp:    print("[DONE] Min-K++ grid (10..100)")
    if cfg.do_recall:     print("[DONE] ReCall")
    if cfg.do_conrecall:  print("[DONE] Con-ReCall gammas (0.1..1.0)")
    if cfg.do_ppl:        print("[DONE] Perplexity")
    if cfg.do_zlib:       print("[DONE] Zlib score")
    if cfg.do_ref_phi or cfg.do_delta_phi:
        print("[DONE] Reference φ / Δφ")
    if cfg.do_ngram_coverage: 
        print("[DONE] N-gram coverage attack")

    # ScaleUp document/collection outputs
    if do_scaleup:
        scaleup_dir = os.path.join(cfg.workdir, "scores")
        _ensure_dir(scaleup_dir)
        out_doc = os.path.join(scaleup_dir, f"{cfg.out_name}.scaleup_doc.jsonl")

        safe_labels = labels if labels is not None else [None] * len(texts)

        with open(out_doc, "w", encoding="utf-8") as fd:
            for doc_id, txt, lbl in tqdm(zip(ids, texts, safe_labels), total=len(texts), desc="ScaleUp docs", unit="doc"):
                try:
                    res = mia.scaleup_document_mia(
                        document=txt,
                        known_nonmember_scores=baseline_scores
                    )
                    res_record = {
                        "doc_id": doc_id,
                        "label": None if lbl is None else int(lbl),
                        "scale": res.get("scale"),
                        "test": res.get("test"),
                        "score": res.get("score"),
                        "p_value": res.get("p_value"),
                        "n_query_paragraphs": res.get("n_query_paragraphs"),
                        "n_reference_paragraphs": res.get("n_reference_paragraphs"),
                    }
                except Exception as e:
                    res_record = {
                        "doc_id": doc_id,
                        "label": None if lbl is None else int(lbl),
                        "error": str(e)
                    }
                fd.write(json.dumps(res_record, ensure_ascii=False) + "\n")

        print(f"[DONE] ScaleUp document results → {out_doc}")

        if cfg.scaleup_collection:
            try:
                coll_res = mia.scaleup_collection_mia(
                    documents=texts,
                    known_nonmember_scores=baseline_scores
                )
                out_coll = os.path.join(scaleup_dir, f"{cfg.out_name}.scaleup_collection.json")
                with open(out_coll, "w", encoding="utf-8") as fc:
                    json.dump({
                        "scale": coll_res.get("scale"),
                        "test": coll_res.get("test"),
                        "score": coll_res.get("score"),
                        "p_value": coll_res.get("p_value"),
                        "n_documents": coll_res.get("n_documents"),
                        "n_query_paragraphs": coll_res.get("n_query_paragraphs"),
                        "n_reference_paragraphs": coll_res.get("n_reference_paragraphs"),
                    }, fc, ensure_ascii=False, indent=2)
                print(f"[DONE] ScaleUp collection results → {out_coll}")
            except Exception as e:
                print(f"[WARN] ScaleUp collection failed: {e}")

    if surp_fh is not None:
        surp_fh.close()
        print(f"[DONE] Token-level surprise → {out_surp}")

    return out_jsonl


def _safe_load_lines(p: Optional[str]) -> Optional[List[str]]:
    if not p:
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return [ln.rstrip() for ln in fh]


if __name__ == "__main__":
    start_time = time.time()

    parser = argparse.ArgumentParser("Compute per-text MIA baseline scores")
    parser.add_argument("--tokens_path", required=True)
    parser.add_argument("--workdir", default="workdir")
    parser.add_argument("--out_name", default="scores")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--device", default=None)
    parser.add_argument("--member_prefixes")
    parser.add_argument("--nonmember_prefixes")
    parser.add_argument("--ref_model")
    parser.add_argument("--ref_tokenizer")
    parser.add_argument("--no_min_k", action="store_true")
    parser.add_argument("--no_min_kpp", action="store_true")
    parser.add_argument("--no_recall", action="store_true")
    parser.add_argument("--no_conrecall", action="store_true")
    parser.add_argument("--no_ppl", action="store_true")
    parser.add_argument("--no_zlib", action="store_true")
    parser.add_argument("--ref_phi", action="store_true")
    parser.add_argument("--delta_phi", action="store_true")
    parser.add_argument("--k_percent", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--recall_shots", type=int, default=7)
    parser.add_argument("--conrecall_shots", type=int, default=7)
    parser.add_argument("--prefix_separator", default="")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--granularity", choices=["as_is","sentence","paragraph","paragraph_tokens"], default="as_is")
    parser.add_argument("--max_units_per_doc", type=int, default=None)
    parser.add_argument("--min_unit_chars", type=int, default=1)
    parser.add_argument("--scaleup", action="store_true")
    parser.add_argument("--scaleup_max_tokens", type=int, default=1024)
    parser.add_argument("--scaleup_train_limit", type=int, default=1000)
    parser.add_argument("--scaleup_collection", action="store_true")
    parser.add_argument("--ngram_coverage", action="store_true")
    parser.add_argument("--ngcov_L", type=int, default=3)
    parser.add_argument("--ngcov_d", type=int, default=50)
    parser.add_argument("--ngcov_split", choices=["ratio","sentence"], default="ratio")
    parser.add_argument("--ngcov_prefix_ratio", type=float, default=0.5)
    parser.add_argument("--ngcov_num_prefix_sentences", type=int, default=1)
    parser.add_argument("--ngcov_gen_length", choices=["suffix","cap"], default="suffix")
    parser.add_argument("--ngcov_max_new_tokens_cap", type=int, default=512)
    parser.add_argument("--ngcov_temperature", type=float, default=1.0)
    parser.add_argument("--ngcov_top_p", type=float, default=0.95)
    parser.add_argument("--ngcov_top_k", type=int, default=0)
    parser.add_argument("--ngcov_do_sample", action="store_true", default=True)
    parser.add_argument("--ngcov_no_sample", dest="ngcov_do_sample", action="store_false")
    parser.add_argument("--ngcov_agg", choices=["max","mean"], default="max")
    parser.add_argument("--paragraph_tokens", type=int, default=512)
    parser.add_argument("--paragraph_overlap", type=int, default=0)
    parser.add_argument("--dump_token_surprise", action="store_true")
    parser.add_argument("--dump_token_text", action="store_true")
    parser.add_argument("--tokmi_model_json", default=None)

    args = parser.parse_args()

    members = _safe_load_lines(args.member_prefixes)
    nonmembers = _safe_load_lines(args.nonmember_prefixes)

    cfg = ScoresConfig(
        workdir=args.workdir,
        out_name=args.out_name,
        granularity=args.granularity,
        max_units_per_doc=args.max_units_per_doc,
        min_unit_chars=args.min_unit_chars,
        do_min_k=not args.no_min_k,
        do_min_kpp=not args.no_min_kpp,
        do_recall=not args.no_recall,
        do_conrecall=not args.no_conrecall,
        do_ppl=not args.no_ppl,
        do_zlib=not args.no_zlib,
        do_ref_phi=args.ref_phi,
        do_delta_phi=args.delta_phi,
        k_percent=args.k_percent,
        conrecall_gamma=args.gamma,
        recall_shots=args.recall_shots,
        conrecall_shots=args.conrecall_shots,
        prefix_separator=args.prefix_separator or "\n\n",
        seq_len=args.seq_len,
        do_scaleup=args.scaleup,
        scaleup_max_tokens=args.scaleup_max_tokens,
        scaleup_train_limit=args.scaleup_train_limit,
        scaleup_collection=args.scaleup_collection,
        do_ngram_coverage=args.ngram_coverage,
        ngcov_L=args.ngcov_L,
        ngcov_d=args.ngcov_d,
        ngcov_split=args.ngcov_split,
        ngcov_prefix_ratio=args.ngcov_prefix_ratio,
        ngcov_num_prefix_sentences=args.ngcov_num_prefix_sentences,
        ngcov_gen_length=args.ngcov_gen_length,
        ngcov_max_new_tokens_cap=args.ngcov_max_new_tokens_cap,
        ngcov_temperature=args.ngcov_temperature,
        ngcov_top_p=args.ngcov_top_p,
        ngcov_top_k=args.ngcov_top_k,
        ngcov_do_sample=args.ngcov_do_sample,
        ngcov_agg=args.ngcov_agg,
        paragraph_tokens=args.paragraph_tokens,
        paragraph_overlap=args.paragraph_overlap,
        dump_token_surprise=args.dump_token_surprise,
        dump_token_text=args.dump_token_text,
        tokmi_model_json=args.tokmi_model_json,
    )

    out_jsonl = compute_and_save_scores(
        tokens_path=args.tokens_path,
        cfg=cfg,
        model_or_name=args.model,
        tokenizer_or_name=(args.tokenizer or args.model),
        device=args.device,
        member_prefixes=(members or []),
        nonmember_prefixes=(nonmembers or []),
        ref_model_or_name=args.ref_model,
        ref_tokenizer_or_name=(args.ref_tokenizer or args.ref_model),
    )

    print(f"Saved scores to: {out_jsonl}")

    elapsed = time.time() - start_time
    m, s = divmod(int(elapsed), 60)
    print(f"[INFO] Finished scoring in {m}m {s}s")