# mia.py
"""
MIA Baselines

This file contains no __main__; call these methods from your runner.
"""

from pdb import pm
import torch
import zlib
import math
from typing import Optional, List, Tuple, Callable, Dict
import numpy as np

import re
from statistics import median
import pickle
import json

from math import log, sqrt, pi
from numpy import log as np_log
from scipy.special import logsumexp
from sklearn.neighbors import KernelDensity


try:
    from transformers import PreTrainedTokenizerBase, PreTrainedModel
except Exception:
    PreTrainedTokenizerBase = object
    PreTrainedModel = object

try:
    from accelerate import Accelerator
except Exception:
    Accelerator = None

try:
    from sklearn.linear_model import LogisticRegression
except Exception:
    LogisticRegression = None
try:
    from scipy import stats
except Exception:
    stats = None

if LogisticRegression is None:
    raise RuntimeError("scikit-learn required; pip install scikit-learn")
if stats is None:
    raise RuntimeError("scipy required; pip install scipy")

# ---- ScaleUp feature template (module-level) ----
SCALEUP_FEATURE_KEYS = [
    "perplexity",
    "lowercase_perplexity",
    "zlib",
    "min_k_5",
    "min_k_10",
    "min_k_20",
    "min_k_30",
    "min_k_40",
    "min_k_50",
    "min_k_60",
]

class MIA:
    """
    Container for MIA baselines.

    Use either:
      (A) Hugging Face causal LM `model` + `tokenizer`, OR
      (B) A custom scorer: loglikelihood_fn(prefix:str, target:str) -> float
          that returns LL(target | prefix) as a *sum* of per-token log-probs.

    seq_len: maximum tokens for [prefix + target] (longer inputs are truncated).
    """


    def __init__(
        self,
        *,
        seq_len: int = 1024,
        device: Optional[str] = None,
        model: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        loglikelihood_fn: Optional[Callable[[str, str], float]] = None,
        ):
        self.seq_len = int(seq_len)
        self.model = model
        self.tokenizer = tokenizer
        self.loglikelihood_fn = loglikelihood_fn
        self._tokmi_hist = None
        self._tokmi_kde  = None
        self.seq_len = min(self.seq_len, int(getattr(getattr(self.model, "config", None), "n_positions", getattr(getattr(self.model, "config", None), "max_position_embeddings", self.seq_len))))

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if self.model is not None:
            if device is not None and Accelerator is None:
                if hasattr(self.model, 'hf_device_map') and self.model.hf_device_map:
                    print(f"[MIA] Model already distributed: {self.model.hf_device_map}")
                    self.device = "cuda"  
                else:
                    self.model = self.model.to(self.device)
            self.model.eval()

        if self.loglikelihood_fn is None and (self.model is None or self.tokenizer is None):
            raise ValueError("Provide `loglikelihood_fn` or both `model` and `tokenizer`.")



    # --- TokMI API (minimal) ---
    def load_tokmi(self, json_path: str):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # ---------- Histogram branch ----------
        hist = data.get("hist", {})
        edges = np.array(hist.get("edges", []), dtype=float)
        c_mem = np.array(hist.get("counts_mem", []), dtype=float)
        c_non = np.array(hist.get("counts_non", []), dtype=float)
        alpha = float(hist.get("alpha", 0.0))

        hist_ready = False
        hist_logp_mem = None
        hist_logp_non = None

        if edges.size >= 2 and c_mem.size == c_non.size and c_mem.size == (edges.size - 1):
            sm_mem = c_mem + alpha
            sm_non = c_non + alpha
            Z_mem = sm_mem.sum()
            Z_non = sm_non.sum()
            if Z_mem > 0 and Z_non > 0:
                p_mem = sm_mem / Z_mem
                p_non = sm_non / Z_non
                hist_logp_mem = np.log(p_mem)
                hist_logp_non = np.log(p_non)
                hist_ready = True

        hist_space = hist.get("space", "raw")
        hist_mu = float(hist.get("zscore_mu_non", 0.0))
        hist_sd = float(hist.get("zscore_sd_non", 1.0))

        # ---------- KDE branch ----------
        kde = data.get("kde", {})
        s_mem = np.array(kde.get("s_mem", []), dtype=float)
        s_non = np.array(kde.get("s_non", []), dtype=float)
        h_mem = float(kde.get("h_mem", kde.get("bandwidth", 1.0)))
        h_non = float(kde.get("h_non", kde.get("bandwidth", 1.0)))
        bw_rule = kde.get("bw_rule", "unknown")

        kde_mem = None
        kde_non = None
        kde_ready = False
        if s_mem.size > 0 and s_non.size > 0 and np.isfinite(h_mem) and np.isfinite(h_non):
            try:
                kde_mem = KernelDensity(kernel="gaussian", bandwidth=h_mem).fit(s_mem.reshape(-1, 1))
                kde_non = KernelDensity(kernel="gaussian", bandwidth=h_non).fit(s_non.reshape(-1, 1))
                kde_ready = True
            except Exception:
                pass

        kde_space = kde.get("space", "raw")
        kde_mu = float(kde.get("zscore_mu_non", 0.0))
        kde_sd = float(kde.get("zscore_sd_non", 1.0))

        self._tokmi = {
            "hist": {
                "edges": edges,
                "logp_mem": hist_logp_mem,
                "logp_non": hist_logp_non,
                "ready": hist_ready,
                "space": hist_space,
                "mu": hist_mu,
                "sd": hist_sd,
            },
            "kde": {
                "kde_mem": kde_mem,
                "kde_non": kde_non,
                "h_mem": h_mem,
                "h_non": h_non,
                "bw_rule": bw_rule,
                "ready": kde_ready,
                "space": kde_space,
                "mu": kde_mu,
                "sd": kde_sd,
            }
        }

    # ---------- TokMI scorers ----------
    def _tokmi_hist_llr_tokens(self, surprises: np.ndarray) -> np.ndarray:
        H = self._tokmi_hist
        if H is None:
            return None
        edges = H["edges"]
        p1, p0 = H["p1"], H["p0"]
        K = len(p1)

        idx = np.digitize(surprises, edges) - 1
        idx = np.clip(idx, 0, K - 1)
        return np_log(p1[idx]) - np_log(p0[idx])

    def _tokmi_kde_logpdf(self, samples: np.ndarray, h: float, s: np.ndarray) -> np.ndarray:
        """
        log p(s | samples, h) for Gaussian KDE.
        log p = -log(N h sqrt(2π)) + logsumexp( -(s - x_j)^2 / (2h^2) , axis=j )
        """
        samples = samples[np.isfinite(samples)]
        N = max(len(samples), 1)
        if N == 0:
            return np.full_like(s, fill_value=-30.0, dtype=float)

        d2 = (s[:, None] - samples[None, :]) ** 2
        log_kernel_sum = logsumexp(-0.5 * d2 / (h * h), axis=1)  
        const = -np_log(N * h * sqrt(2.0 * pi))
        return const + log_kernel_sum

    def _tokmi_kde_llr_tokens(self, surprises: np.ndarray) -> np.ndarray:
        K = self._tokmi_kde
        if K is None:
            return None
        s = surprises
        logp1 = self._tokmi_kde_logpdf(K["s1"], K["h1"], s) 
        logp0 = self._tokmi_kde_logpdf(K["s0"], K["h0"], s) 
        return (logp1 - logp0)

    def tokmi_scores(self, text: str) -> dict:
        """
        Returns a dict with any of:
        - 'tokmi_hist_sum', 'tokmi_hist_avg', 'tokmi_hist_max'
        - 'tokmi_kde_sum',  'tokmi_kde_avg',  'tokmi_kde_max'
        Values are finite floats when possible; empty texts fall back to {}.
        """
        import numpy as np

        if not hasattr(self, "_tokmi") or self._tokmi is None:
            return {}

        try:
            s = self._per_token_nll("", text, stride=None) 
        except Exception:
            s = []
        s = np.array(s, dtype=float)
        if s.size == 0 or not np.any(np.isfinite(s)):
            return {}

        out = {}

        # ---------- Histogram LLR ----------
        H = self._tokmi.get("hist", {})
        if H.get("ready", False):
            s_hist = s
            if H.get("space", "raw") == "zscore":
                mu, sd = float(H.get("mu", 0.0)), float(H.get("sd", 1.0))
                if not np.isfinite(sd) or sd <= 0:
                    sd = 1.0
                s_hist = (s - mu) / sd

            edges   = H["edges"]
            logp_m  = H["logp_mem"]
            logp_n  = H["logp_non"]
            bin_idx = np.digitize(s_hist, edges) - 1
            bin_idx = np.clip(bin_idx, 0, len(logp_m) - 1)
            llr     = logp_m[bin_idx] - logp_n[bin_idx]
            if np.any(np.isfinite(llr)):
                llr = llr[np.isfinite(llr)]
                out["tokmi_hist_sum"] = float(np.sum(llr))
                out["tokmi_hist_avg"] = float(np.mean(llr))
                out["tokmi_hist_max"] = float(np.max(llr))

        # ---------- KDE LLR ----------
        K = self._tokmi.get("kde", {})
        if K.get("ready", False):
            kde_mem = K["kde_mem"]
            kde_non = K["kde_non"]

            s_kde = s
            if K.get("space", "raw") == "zscore":
                mu, sd = float(K.get("mu", 0.0)), float(K.get("sd", 1.0))
                if not np.isfinite(sd) or sd <= 0:
                    sd = 1.0
                s_kde = (s - mu) / sd

            try:
                X = s_kde.reshape(-1, 1)
                logp_m = kde_mem.score_samples(X)
                logp_n = kde_non.score_samples(X)
                llr_k = logp_m - logp_n
                if np.any(np.isfinite(llr_k)):
                    llr_k = llr_k[np.isfinite(llr_k)]
                    out["tokmi_kde_sum"] = float(np.sum(llr_k))
                    out["tokmi_kde_avg"] = float(np.mean(llr_k))
                    out["tokmi_kde_max"] = float(np.max(llr_k))
            except Exception:
                pass

        return out

    @torch.no_grad()
    def _per_token_nll_core(
        self,
        model,
        prefix: str,
        target: str,
    ) -> List[float]:
        """
        **MEMORY OPTIMIZED** Per-target-token NLL with chunking for large models.
        """
        assert self.tokenizer is not None, "tokenizer required"
        
        device_to_use = self.device
        if hasattr(model, 'hf_device_map') and model.hf_device_map:
            device_to_use = next(model.parameters()).device
        
        pref_ids = self.tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(torch.long)
        targ_ids = self.tokenizer(target, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(torch.long)
        
        if targ_ids.numel() == 0:
            return []
        
        # Handle start token for empty prefix
        start_id = None
        if pref_ids.numel() == 0:
            bos = getattr(self.tokenizer, "bos_token_id", None)
            if bos is not None:
                start_id = bos
        
        start_len = 1 if (start_id is not None and pref_ids.numel() == 0) else 0
        cap_after_start = self.seq_len - start_len
        
        if cap_after_start <= 1:
            return []
        
        tlen = int(targ_ids.numel())
        
        if tlen >= cap_after_start:
            keep_pref = 1 if (pref_ids.numel() > 0 and cap_after_start >= 2) else 0
            keep_t = cap_after_start - keep_pref
            
            if keep_t <= 0:
                return []
            
            kept_pref = pref_ids[-keep_pref:] if keep_pref > 0 else pref_ids[:0]
            kept_targ = targ_ids[:keep_t] 
            kept_prefix_len = start_len + keep_pref
        else:
            keep_pref = min(int(pref_ids.numel()), cap_after_start - tlen)
            kept_pref = pref_ids[-keep_pref:] if keep_pref > 0 else pref_ids[:0]
            kept_targ = targ_ids
            kept_prefix_len = start_len + keep_pref
        
        # Build the sequence
        parts = []
        if start_len:
            parts.append(torch.tensor([start_id], dtype=torch.long))
        if kept_pref.numel() > 0:
            parts.append(kept_pref)
        parts.append(kept_targ)
        
        ids_1d = torch.cat(parts).to(device_to_use).long()
        inp = ids_1d.unsqueeze(0)  # [1, L]
        attn = torch.ones_like(inp, dtype=torch.long)
        
        # **MEMORY OPTIMIZATION**: Use autocast and gradient context
        with torch.inference_mode():
            if device_to_use.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(inp, attention_mask=attn).logits
            else:
                logits = model(inp, attention_mask=attn).logits
            
            logprobs = torch.log_softmax(logits[:, :-1, :], dim=-1)
            labels = inp[:, 1:]
            
            # Calculate token-level log-likelihoods
            tok_ll = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # [1, L-1]
            
            # Start index for target tokens
            s = max(kept_prefix_len - 1, 0)
            
            if tok_ll.numel() == 0 or s >= tok_ll.shape[1]:
                return []
            
            # Convert to CPU immediately to free GPU memory
            result = (-tok_ll[:, s:].squeeze(0)).detach().cpu().tolist()
        
        del logits, logprobs, labels, tok_ll
        if device_to_use.type == 'cuda':
            torch.cuda.empty_cache()
        
        return result


    @torch.no_grad()
    def _batch_ll(self, prefixes: List[str], targets: List[str]) -> List[float]:
        """
        Compute LL(target|prefix) matching _per_token_nll_core truncation logic exactly.
        """
        if not prefixes or not targets or len(prefixes) != len(targets):
            return []
        
        if hasattr(self.model, "hf_device_map"):
            device = next(self.model.parameters()).device
        else:
            device = torch.device(self.device) if isinstance(self.device, str) else self.device

        results = []
        
        for prefix, target in zip(prefixes, targets):
            # Tokenize without special tokens
            pref_ids = self.tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
            targ_ids = self.tokenizer(target, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
            
            if len(targ_ids) == 0:
                results.append(0.0)
                continue
            
            # Handle BOS token for empty prefix
            start_id = None
            if len(pref_ids) == 0:
                bos = getattr(self.tokenizer, "bos_token_id", None)
                if bos is not None:
                    start_id = bos
            
            start_len = 1 if (start_id is not None and len(pref_ids) == 0) else 0
            cap_after_start = self.seq_len - start_len
            
            if cap_after_start <= 1:
                results.append(0.0)
                continue
            
            tlen = len(targ_ids)
            
            # EXACT truncation logic from _per_token_nll_core
            if tlen >= cap_after_start:
                # Target too long - keep 1 prefix token + truncate target HEAD
                keep_pref = 1 if (len(pref_ids) > 0 and cap_after_start >= 2) else 0
                keep_t = cap_after_start - keep_pref
                
                if keep_t <= 0:
                    results.append(0.0)
                    continue
                
                kept_pref = pref_ids[-keep_pref:] if keep_pref > 0 else []
                kept_targ = targ_ids[:keep_t] 
                kept_prefix_len = start_len + keep_pref
            else:
                # Normal case - keep tail of prefix + full target
                keep_pref = min(len(pref_ids), cap_after_start - tlen)
                kept_pref = pref_ids[-keep_pref:] if keep_pref > 0 else []
                kept_targ = targ_ids
                kept_prefix_len = start_len + keep_pref
            
            # Build sequence
            parts = []
            if start_len:
                parts.append([start_id])
            if kept_pref:
                parts.append(kept_pref)
            parts.append(kept_targ)
            
            combined = []
            for p in parts:
                combined.extend(p)
            
            if len(combined) == 0:
                results.append(0.0)
                continue
            
            # To tensors
            input_ids = torch.tensor([combined], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            
            # Forward pass
            with torch.inference_mode():
                if device.type == 'cuda':
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        logits = self.model(input_ids, attention_mask=attention_mask).logits
                else:
                    logits = self.model(input_ids, attention_mask=attention_mask).logits
            
            # Compute LL for TARGET tokens only
            logprobs = torch.log_softmax(logits[:, :-1, :], dim=-1) 
            labels = input_ids[:, 1:] 
            
            tok_ll = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1) 
            
            # Start index for target tokens
            s = max(kept_prefix_len - 1, 0)
            
            if tok_ll.numel() == 0 or s >= tok_ll.shape[1]:
                results.append(0.0)
                continue
            
            # Sum LL over target tokens only
            ll = tok_ll[:, s:].sum().item()
            results.append(float(ll))
        
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        
        return results



    @torch.no_grad()
    def _per_token_nll(self, prefix: str, target: str, stride: Optional[int] = None) -> List[float]:
        assert self.model is not None, "MIA._per_token_nll requires self.model"
        return self._per_token_nll_core(self.model, prefix, target)

    
    
    # -----------------------------
    # Conditional sequence LL (short)
    # -----------------------------
    @torch.no_grad()
    def _hf_sum_loglikelihood(self, prefix: str, target: str, stride: Optional[int] = None) -> float:
        """LL(target|prefix) = - sum per-token NLLs (uses target-only chunking)."""
        nlls = self._per_token_nll(prefix, target, stride=stride)
        return -float(sum(nlls)) if nlls else 0.0

    def _ll(self, prefix: str, target: str, stride: Optional[int] = None) -> float:
        if self.loglikelihood_fn is not None:
            return float(self.loglikelihood_fn(prefix, target))
        return self._hf_sum_loglikelihood(prefix, target, stride=stride)


    # -----------------------------
    # Con-ReCall (paper-exact)
    # -----------------------------
    def conrecall(
        self,
        x: str,
        member_prefixes: List[str],
        nonmember_prefixes: List[str],
        *,
        gamma: float = 0.5,
        shots: int = 7,
        prefix_separator: str = "\n\n",
    ) -> float:
        """
        Compute Con-ReCall exactly as defined in the paper.

        Args:
            x: target sentence (single sequence; truncation obeys `seq_len`).
            member_prefixes: pool of member contexts (strings).
            nonmember_prefixes: pool of non-member contexts (strings).
            gamma: contrast strength γ (γ=0 gives ReCall).
            shots: number of contexts concatenated into each prefix (e.g., 7).
            prefix_separator: string used when joining multiple contexts.

        Returns:
            Con-ReCall score for x.
        """
        Pm = prefix_separator.join(member_prefixes[:shots]).strip() 
        Pn = prefix_separator.join(nonmember_prefixes[:shots]).strip()

        ll_x  = self._ll("",  x)   
        ll_nm = self._ll(Pn, x)     
        ll_m  = self._ll(Pm, x)     

        return float((ll_nm - gamma * ll_m) / ll_x)

    # Optional: named helper for ReCall (γ=0)
    def recall(
        self,
        x: str,
        member_prefixes: List[str],
        nonmember_prefixes: List[str],
        *,
        shots: int = 7,
        prefix_separator: str = "\n\n",
    ) -> float:
        """ReCall = Con-ReCall with γ = 0."""
        return self.conrecall(
            x,
            member_prefixes,
            nonmember_prefixes,
            gamma=0.0,
            shots=shots,
            prefix_separator=prefix_separator,
        )

    # -----------------------------
    # Perplexity (target-chunked to keep prefix intact)
    # -----------------------------    
    @torch.no_grad()
    def perplexity(self, x: str, prefix: str = "", stride: Optional[int] = None) -> float:
        """
        PPL(x|prefix) = exp( mean per-token NLL ), using target-only chunking.
        """
        nlls = self._per_token_nll(prefix, x, stride=stride)
        if not nlls:
            return float("inf")
        avg_nll = sum(nlls) / len(nlls)
        return float(torch.exp(torch.tensor(avg_nll)))

    # -----------------------------
    # Zlib MIA score
    # -----------------------------
    def zlib_score(self, x: str, prefix: str = "", level: int = 9) -> float:
        """
        Compute the Zlib membership score:
            S_zlib(x) = Perplexity(x|prefix) / H_zlib(x)

        Args:
            x: target text
            prefix: optional conditioning prefix
            level: zlib compression level (0-9, default=9)

        Returns:
            float: Zlib MIA score
        """
        # Perplexity of x under LM
        ppl = self.perplexity(x, prefix)

        # Zlib entropy per byte
        b = x.encode("utf-8")
        if len(b) == 0:
            return float("inf")
        c = zlib.compress(b, level)
        h_zlib = 8.0 * len(c) / len(b)

        return ppl / h_zlib if h_zlib > 0 else float("inf")

    # -----------------------------
    # Min-k% attack (flexible; ready to extend to Min-k / Min-k++)
    # -----------------------------
    def min_k_percent(
        self,
        x: str,
        *,
        prefix: str = "",
        k_percent: float = 10.0,
        stride: Optional[int] = None,
    ) -> float:
        """
        Compute Min-k% score: mean of the top k% largest per-token NLLs over the target.
        Args:
            x: target text
            prefix: conditioning prefix
            k_percent: percentage of hardest tokens to keep (e.g., 10.0)
            stride: optional stride for chunking (default = non-overlapping)
        Returns:
            float score (higher = harder tokens; typically larger for non-members)
        """
        nlls = self._per_token_nll(prefix, x, stride=stride)
        if not nlls:
            return float("inf")
        n = len(nlls)
        k = max(1, math.ceil(n * (k_percent / 100.0)))
        hardest = sorted(nlls, reverse=True)[:k]
        return float(sum(hardest) / k)
    

    # -----------------------------
    # Min-K%++  (Zhang et al., 2024/25)
    # -----------------------------
    @torch.no_grad()
    def min_k_pp(
        self,
        x: str,
        *,
        prefix: str = "",
        k_percent: float = 10.0,
        stride: Optional[int] = None,
        eps: float = 1e-12,
    ) -> float:
        assert self.model is not None and self.tokenizer is not None

        # Tokenize (no special tokens)
        pref_ids = self.tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(torch.long)
        targ_ids = self.tokenizer(x,      add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(torch.long)
        if targ_ids.numel() == 0:
            return 0.0  

        # Optional start token if prefix is empty
        start_id = None
        if pref_ids.numel() == 0:
            bos = getattr(self.tokenizer, "bos_token_id", None)
            eos = getattr(self.tokenizer, "eos_token_id", None)
            start_id = bos if bos is not None else eos
        start_len = 1 if (start_id is not None and pref_ids.numel() == 0) else 0

        # Capacity for target tokens side-by-side with full prefix
        cap = self.seq_len - start_len - pref_ids.numel()
        if cap <= 0:
            return 0.0
        step = cap if (stride is None or stride <= 0 or stride > cap) else stride

        kept_prefix_len = start_len + pref_ids.numel()
        token_scores: List[float] = []

        def window_scores(ids_1d: torch.Tensor) -> List[float]:
            """Return Min-K++ token scores for the window's TARGET tokens only."""
            inp = ids_1d.long().unsqueeze(0).to(self.device) 
            logits = self.model(inp, attention_mask=torch.ones_like(inp)).logits   
            logprobs = torch.log_softmax(logits[:, :-1, :], dim=-1)          
            labels  = inp[:, 1:]                                            

            # token log p for the realized next token
            tok_logp = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1) 

            p = logprobs.exp()                                               
            mu = (p * logprobs).sum(dim=-1)                                  
            var = (p * (logprobs - mu.unsqueeze(-1))**2).sum(dim=-1)        
            sigma = (var + eps).sqrt() 

            s = max(kept_prefix_len - 1, 0)                                  
            if tok_logp.numel() == 0 or s >= tok_logp.shape[1]:
                return []
            z = (tok_logp - mu) / (sigma + eps)                           
            return z[:, s:].squeeze(0).tolist()                               

        # Case A: everything fits in one window
        if start_len + pref_ids.numel() + targ_ids.numel() <= self.seq_len:
            parts = ([torch.tensor([start_id], dtype=torch.long)] if start_len else []) + [pref_ids, targ_ids]
            token_scores = window_scores(torch.cat(parts))
        else:
            # Case B: chunk ONLY the target so each chunk + full prefix fits
            pos = 0
            while pos < targ_ids.numel():
                end = min(pos + cap, targ_ids.numel())
                chunk = targ_ids[pos:end]
                parts = ([torch.tensor([start_id], dtype=torch.long)] if start_len else []) + [pref_ids, chunk]
                token_scores.extend(window_scores(torch.cat(parts)))
                if end == targ_ids.numel():
                    break
                pos += step

        if not token_scores:
            return 0.0

        # Min-K%++ aggregates the BOTTOM k% token scores (smallest z) and averages them.
        n = len(token_scores)
        k = max(1, int(math.ceil(n * (k_percent / 100.0))))
        token_scores.sort()                      
        return float(sum(token_scores[:k]) / k)
    


    @torch.no_grad()
    def min_kpp_token_scores(
        self,
        x: str,
        *,
        prefix: str = "",
        stride: Optional[int] = None,
        eps: float = 1e-12,
    ) -> List[float]:
        """
        **CORRECTED** Min-K++ token z-scores for TARGET tokens only.
        Returns list of z-scores (can be negative).
        """
        assert self.model is not None and self.tokenizer is not None

        # **FIX 1**: Get proper device
        if hasattr(self.model, 'hf_device_map') and self.model.hf_device_map:
            device_to_use = next(self.model.parameters()).device
        elif hasattr(self, 'device') and self.device is not None:
            device_to_use = torch.device(self.device) if isinstance(self.device, str) else self.device
        else:
            device_to_use = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Tokenize (no special tokens)
        pref_ids = self.tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(torch.long)
        targ_ids = self.tokenizer(x, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(torch.long)
        
        if targ_ids.numel() == 0:
            return []

        # Optional start token if prefix is empty
        start_id = None
        if pref_ids.numel() == 0:
            bos = getattr(self.tokenizer, "bos_token_id", None)
            eos = getattr(self.tokenizer, "eos_token_id", None)
            start_id = bos if bos is not None else eos
        start_len = 1 if (start_id is not None and pref_ids.numel() == 0) else 0

        # Capacity for target tokens
        cap = self.seq_len - start_len - pref_ids.numel()
        if cap <= 0:
            return []
        step = cap if (stride is None or stride <= 0 or stride > cap) else stride

        kept_prefix_len = start_len + pref_ids.numel()
        token_scores: List[float] = []

        def window_scores(ids_1d: torch.Tensor) -> List[float]:
            """Return token z-scores for TARGET tokens only in this window."""
            inp = ids_1d.long().to(device_to_use)
            inp = inp.unsqueeze(0)
            
            try:
                with torch.inference_mode():
                    # **FIX 2**: Proper autocast handling
                    if device_to_use.type == 'cuda':
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                            outputs = self.model(inp, attention_mask=torch.ones_like(inp))
                            logits = outputs.logits
                    else:
                        outputs = self.model(inp, attention_mask=torch.ones_like(inp))
                        logits = outputs.logits
                    
                    logprobs = torch.log_softmax(logits[:, :-1, :], dim=-1)  
                    labels = inp[:, 1:]                                     

                    # Token log p for realized next token
                    tok_logp = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  

                    # μ = E_p[log p]; σ² = Var_p[log p]
                    p = logprobs.exp()                                       
                    mu = (p * logprobs).sum(dim=-1)                          
                    var = (p * (logprobs - mu.unsqueeze(-1))**2).sum(dim=-1)
                    sigma = (var + eps).sqrt()                            

                    s = max(kept_prefix_len - 1, 0)
                    if tok_logp.numel() == 0 or s >= tok_logp.shape[1]:
                        return []
                    
                    # **FIX 3**: Compute z-scores safely
                    z = (tok_logp - mu) / (sigma + eps)                    
                    result = z[:, s:].squeeze(0).detach().cpu().tolist()
                
                # **FIX 4**: Cleanup
                del logits, logprobs, labels, tok_logp, p, mu, var, sigma, z, outputs
                if device_to_use.type == 'cuda':
                    torch.cuda.empty_cache()
                
                return result
            
            except Exception as e:
                print(f"[min_kpp] ERROR in window_scores: {e}")
                import traceback
                traceback.print_exc()
                return []

        # Case A: everything fits
        if start_len + pref_ids.numel() + targ_ids.numel() <= self.seq_len:
            parts = ([torch.tensor([start_id], dtype=torch.long)] if start_len else []) + [pref_ids, targ_ids]
            token_scores = window_scores(torch.cat(parts))
        else:
            # Case B: chunk the target only
            pos = 0
            while pos < targ_ids.numel():
                end = min(pos + cap, targ_ids.numel())
                chunk = targ_ids[pos:end]
                parts = ([torch.tensor([start_id], dtype=torch.long)] if start_len else []) + [pref_ids, chunk]
                scores = window_scores(torch.cat(parts))
                token_scores.extend(scores)
                if end == targ_ids.numel():
                    break
                pos += step

        return token_scores

    # -----------------------------
 
    @torch.no_grad()
    def ngram_coverage_attack(
        self,
        x: str,
        *,
        # --- sampling ---
        d: int = 50,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 0,
        do_sample: bool = True,
        seed: Optional[int] = None,           
        # --- coverage ---
        L: int = 3,                          
        # --- prefix policy ---
        split: str = "ratio",                 
        prefix_ratio: float = 0.5,             
        num_prefix_sentences: int = 3,        
        # --- generation length policy ---
        gen_length: str = "suffix",         
        max_new_tokens_cap: int = 512,         
        # --- aggregation ---
        agg: str = "max",                     
    ) -> Tuple[float, List[float]]:
        """
        N-Gram Coverage Attack (flexible, paper- and repo-style):

        Pipeline:
        1) Build prefix/suffix from x:
            - split="ratio": prefix = first ratio of tokens; suffix = rest (paper).
            - split="sentence": prefix = first K sentences; suffix = rest (repo).
        2) Sample d continuations with sampling (temperature/top_p/top_k).
            - gen_length="suffix": generate exactly |suffix| tokens (paper).
            - gen_length="cap": generate up to max_new_tokens_cap tokens (repo).
        3) Coverage_L(gen, suffix): fraction of suffix tokens covered by any
            matching n-gram (length >= L) from the generation (whitespace words).
        4) Aggregate per-sample coverages (default: max).
        5) Return (agg_score, per_sample_scores).

        Notes:
        - Surface-form word tokens only (no lowercasing/punctuation stripping) for paper-exact behavior.
        - If len(suffix_words) < L, coverage is 0.0 by definition.
        - If `seed` is provided, the function is deterministic:
            * Newer transformers: uses a local torch.Generator in `generate`.
            * Older transformers: falls back to global seeding per-sample (seed + i).
        """

        if self.model is None or self.tokenizer is None:
            raise ValueError("ngram_coverage_attack requires HF `model` and `tokenizer`.")

        # ---------- 1) Build prefix / suffix ----------
        if split not in {"ratio", "sentence"}:
            raise ValueError("split must be 'ratio' or 'sentence'.")

        if split == "ratio":
            enc = self.tokenizer(x, add_special_tokens=False, return_tensors="pt")
            ids = enc["input_ids"][0]
            n_tokens = int(ids.numel())
            if n_tokens < 2:
                return 0.0, []
            k = max(1, min(n_tokens - 1, int(round(prefix_ratio * n_tokens))))
            pref_ids, suff_ids = ids[:k], ids[k:]
            prefix_text = self.tokenizer.decode(pref_ids, skip_special_tokens=True)
            suffix_text = self.tokenizer.decode(suff_ids, skip_special_tokens=True)
            suffix_len_tokens = int(suff_ids.numel())
        else:
            # sentence-based split (repo style)
            sents = [s for s in re.split(r'(?<=[.!?])\s+', x.strip()) if s]
            if len(sents) < 2:
                return 0.0, []
            k = max(1, min(len(sents) - 1, int(num_prefix_sentences)))
            prefix_text = " ".join(sents[:k])
            suffix_text = " ".join(sents[k:])
            # estimate suffix length in tokens for 'suffix' gen_length policy
            suffix_len_tokens = int(self.tokenizer(suffix_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].numel())

        # ---------- 2) Prepare prompt ids & attention mask ----------
        prompt_ids = self.tokenizer(prefix_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device).long()
        prompt_attn = torch.ones_like(prompt_ids)

        # generation length policy
        if gen_length not in {"suffix", "cap"}:
            raise ValueError("gen_length must be 'suffix' or 'cap'.")
        if gen_length == "suffix":
            max_new_tokens = max(1, suffix_len_tokens)
        else:
            max_new_tokens = max(1, int(max_new_tokens_cap))

        # optional reproducible RNG (newer transformers only)
        gen_rng = None
        if seed is not None:
            try:
                gen_rng = torch.Generator(device=self.device).manual_seed(int(seed))
            except Exception:
                gen_rng = None  # safe fallback; we'll use global seeding in the loop

        # ---------- coverage metric (whitespace words; no normalization) ----------
        def _words(txt: str) -> List[str]:
            return [w for w in txt.strip().split() if w]

        def _ngrams(seq: List[str], n: int) -> List[Tuple[str, ...]]:
            if n <= 0 or len(seq) < n:
                return []
            return [tuple(seq[i:i+n]) for i in range(0, len(seq)-n+1)]

        def _coverage_L(gen_txt: str, gold_suffix_txt: str, Lmin: int) -> float:
            x1 = _words(gen_txt)
            x2 = _words(gold_suffix_txt)
            
            if not x2:  # no suffix to cover
                return 0.0
            
            covered = [False] * len(x2)
            
            # Try n-grams from Lmin up to the max possible length
            max_possible_n = min(len(x1), len(x2))
            
            for n in range(Lmin, max_possible_n + 1):
                # Get all n-grams of length n from generation
                x1_ngrams = set(_ngrams(x1, n))
                if not x1_ngrams:
                    continue
                    
                # Find matching n-grams in suffix and mark tokens as covered
                for start in range(len(x2) - n + 1):
                    suffix_ngram = tuple(x2[start:start + n])
                    if suffix_ngram in x1_ngrams:
                        for pos in range(start, start + n):
                            covered[pos] = True
            
            return float(sum(covered)) / float(len(x2))

        # ---------- 3) Sample d generations and score ----------
        scores: List[float] = []
        for i in range(int(d)):
            # Attempt to use `generator` (newer transformers). If not accepted, fall back to global seeding.
            try:
                out = self.model.generate(
                    input_ids=prompt_ids,
                    attention_mask=prompt_attn,
                    do_sample=do_sample,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    max_new_tokens=int(max_new_tokens),
                    eos_token_id=getattr(self.tokenizer, "eos_token_id", None),
                    pad_token_id=getattr(self.tokenizer, "pad_token_id", getattr(self.tokenizer, "eos_token_id", None)),
                    generator=gen_rng if seed is not None else None,  # ignored by older versions
                    use_cache=True,
                )
            except ValueError as e:
                # Older transformers raise because `generator` is an unknown kwarg.
                if "model_kwargs" in str(e) and "generator" in str(e):
                    if seed is not None:
                        local_seed = int(seed) + i
                        torch.manual_seed(local_seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(local_seed)
                    out = self.model.generate(
                        input_ids=prompt_ids,
                        attention_mask=prompt_attn,
                        do_sample=do_sample,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        max_new_tokens=int(max_new_tokens),
                        eos_token_id=getattr(self.tokenizer, "eos_token_id", None),
                        pad_token_id=getattr(self.tokenizer, "pad_token_id", getattr(self.tokenizer, "eos_token_id", None)),
                        use_cache=True,
                    )
                else:
                    raise

            gen_cont = out[0, prompt_ids.shape[1]:]
            gen_text = self.tokenizer.decode(gen_cont, skip_special_tokens=True)
            scores.append(_coverage_L(gen_text, suffix_text, int(L)))

        # ---------- 4) Aggregate & return ----------
        if not scores:
            return 0.0, []

        if agg == "max":
            agg_score = max(scores)
        elif agg == "mean":
            agg_score = sum(scores) / len(scores)
        elif agg == "median":
            agg_score = float(median(scores))
        elif agg == "min":
            agg_score = min(scores)
        else:
            raise ValueError("agg must be one of {'max','mean','median','min'}")

        return float(agg_score), [float(s) for s in scores]

    # --- helper: stable logit ---
    @staticmethod
    def _stable_logit(p: float, eps: float = 1e-12) -> float:
        p = max(min(float(p), 1.0 - eps), eps)
        return float(torch.log(torch.tensor(p)) - torch.log1p(torch.tensor(-p)))
    

    # --- per-token NLL but with an arbitrary model (for shadows) ---
    @torch.no_grad()
    def _per_token_nll_with_model(self, model, prefix: str, target: str, stride: Optional[int] = None) -> List[float]:
        return self._per_token_nll_core(model, prefix, target)


    # --- φ(x) for WB-LiRA from a given model (LM): Gaussian-friendly ---
    def lira_phi_lm(self, model, x: str) -> float:
        """
        WB-LiRA statistic for LMs: φ = - mean_token_NLL(x)
        Larger φ ⇒ higher confidence ⇒ more likely member.
        """
        nlls = self._per_token_nll_with_model(model, "", x, stride=None)
        if not nlls:
            return 0.0
        loss = float(sum(nlls) / len(nlls))
        return -loss

    def _scaleup_tokenize_windows(self, text: str, max_tokens: Optional[int] = None) -> List[str]:
        """
        Split text into non-overlapping windows based on tokenizer.
        
        Args:
            text: Input text
            max_tokens: Maximum tokens per window (default: min(seq_len, 1024))
            
        Returns:
            List of text windows
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer required for windowing")
            
        if max_tokens is None:
            max_tokens = 1024  
        
        # Tokenize full text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        if len(tokens) <= max_tokens:
            return [text]
        
        # Split into non-overlapping windows
        windows = []
        for i in range(0, len(tokens), max_tokens):
            end = min(i + max_tokens, len(tokens))
            window_tokens = tokens[i:end]
            window_text = self.tokenizer.decode(window_tokens, skip_special_tokens=True)
            if window_text.strip():
                windows.append(window_text)
        
        return windows

    def _scaleup_compute_features(self, text: str) -> Dict[str, float]:
        """
        Compute all MIA features for a single text window.
        
        Args:
            text: Input text window
            
        Returns:
            Dictionary with exactly 10 features in fixed order
        """
        features = {}
        
        # Perplexity
        try:
            features['perplexity'] = self.perplexity(text)
        except:
            features['perplexity'] = float('inf')
        
        # Lowercase perplexity  
        try:
            features['lowercase_perplexity'] = self.perplexity(text.lower())
        except:
            features['lowercase_perplexity'] = float('inf')
        
        # Zlib score
        try:
            features['zlib'] = self.zlib_score(text)
        except:
            features['zlib'] = float('inf')
        
        # Min-K% statistics at {5,10,20,30,40,50,60}
        for k in [5, 10, 20, 30, 40, 50, 60]:
            try:
                features[f'min_k_{k}'] = self.min_k_percent(text, k_percent=k)
            except:
                features[f'min_k_{k}'] = float('inf')
        
        return features

    def _scaleup_features_to_vector(self, features: Dict[str, float]) -> np.ndarray:
        """
        Convert feature dict to numpy array in fixed order with safe numeric handling.
        
        Args:
            features: Feature dictionary
            
        Returns:
            Feature vector as numpy array
        """
        vector = []
        for key in SCALEUP_FEATURE_KEYS:
            val = features.get(key, float('inf'))
            vector.append(val)
        
        # Safe numeric handling - cap extreme values
        vector = np.array(vector, dtype=np.float64)
        vector = np.nan_to_num(vector, posinf=1e10, neginf=-1e10, nan=0.0)
        return vector

    def scaleup_fit_aggregator(
        self,
        member_texts: List[str],
        nonmember_texts: List[str],
        max_tokens: Optional[int] = None,
        max_samples_per_class: int = 1000
    ) -> None:
        """
        Fit the first-stage linear aggregator on known members/non-members.
        
        Args:
            member_texts: List of known member texts
            nonmember_texts: List of known non-member texts  
            max_tokens: Max tokens per window
            max_samples_per_class: Max training samples per class
        """
        if max_tokens is None:
            max_tokens = min(self.seq_len, 1024)
        
        X = []
        y = []
        
        # Process members (label = 1)
        member_sample = member_texts[:max_samples_per_class]
        for text in member_sample:
            windows = self._scaleup_tokenize_windows(text, max_tokens)
            for window in windows:
                features = self._scaleup_compute_features(window)
                vector = self._scaleup_features_to_vector(features)
                X.append(vector)
                y.append(1)
        
        # Process non-members (label = 0)  
        nonmember_sample = nonmember_texts[:max_samples_per_class]
        for text in nonmember_sample:
            windows = self._scaleup_tokenize_windows(text, max_tokens)
            for window in windows:
                features = self._scaleup_compute_features(window)
                vector = self._scaleup_features_to_vector(features)
                X.append(vector)
                y.append(0)
        
        if not X:
            raise ValueError("No training data available")
        
        # Train logistic regression aggregator
        X = np.array(X)
        y = np.array(y)
        
        self._scaleup_aggregator = LogisticRegression(max_iter=1000, random_state=42)
        self._scaleup_aggregator.fit(X, y)
        self._scaleup_max_tokens = max_tokens

    def _scaleup_get_paragraph_scores(self, text: str, *, max_tokens: Optional[int] = None) -> List[float]:
        """
        Get aggregated MIA scores for all paragraphs in a text.
        
        Args:
            text: Input text
            
        Returns:
            List of MIA scores (probabilities of membership)
        """
        if not hasattr(self, '_scaleup_aggregator'):
            raise ValueError("Must call scaleup_fit_aggregator first")
        
        mt = self._scaleup_max_tokens if max_tokens is None else max_tokens
        windows = self._scaleup_tokenize_windows(text, mt)
        scores = []
        
        for window in windows:
            features = self._scaleup_compute_features(window)
            vector = self._scaleup_features_to_vector(features)
            # Get probability of membership (class 1)
            prob = self._scaleup_aggregator.predict_proba(vector.reshape(1, -1))[0, 1]
            scores.append(float(prob))
        
        return scores

    def scaleup_sentence_mia(self, sentence: str) -> Dict[str, float]:
        """
        Sentence-level MIA using first-stage aggregator only.
        
        Args:
            sentence: Single sentence to test
            
        Returns:
            Dictionary with score and metadata
        """
        if not hasattr(self, '_scaleup_aggregator'):
            raise ValueError("Must call scaleup_fit_aggregator first")
        
        features = self._scaleup_compute_features(sentence)
        vector = self._scaleup_features_to_vector(features)
        score = self._scaleup_aggregator.predict_proba(vector.reshape(1, -1))[0, 1]
        
        return {
            'score': float(score),
            'scale': 'sentence',
            'p_value': None  
        }

    def scaleup_paragraph_mia(self, paragraph: str) -> Dict[str, float]:
        """
        Paragraph-level MIA using first-stage aggregator only.
        
        Args:
            paragraph: Single paragraph to test
            
        Returns:
            Dictionary with score and metadata
        """
        if not hasattr(self, '_scaleup_aggregator'):
            raise ValueError("Must call scaleup_fit_aggregator first")
        
        # Take first window as the paragraph
        windows = self._scaleup_tokenize_windows(paragraph, self._scaleup_max_tokens)
        if not windows:
            return {'score': 0.0, 'scale': 'paragraph', 'p_value': None}
        
        features = self._scaleup_compute_features(windows[0])
        vector = self._scaleup_features_to_vector(features)
        score = self._scaleup_aggregator.predict_proba(vector.reshape(1, -1))[0, 1]
        
        return {
            'score': float(score),
            'scale': 'paragraph', 
            'p_value': None  
        }

    def scaleup_document_mia(
        self, 
        document: str,
        known_nonmember_scores: List[float]
    ) -> Dict[str, float]:
        """
        Document-level MIA using Mann-Whitney U test.
        
        Args:
            document: Document text to test
            known_nonmember_scores: Paragraph scores from known non-members
            
        Returns:
            Dictionary with U statistic, p-value and metadata
        """
        query_scores = self._scaleup_get_paragraph_scores(document)
        
        if not query_scores or not known_nonmember_scores:
            return {
                'score': 0.0,
                'p_value': 1.0,
                'scale': 'document',
                'test': 'mann_whitney_u'
            }
        
        try:
            # Mann-Whitney U test with alternative='greater'
            # Returns U statistic and p-value
            u_statistic, p_value = stats.mannwhitneyu(
                query_scores, 
                known_nonmember_scores, 
                alternative='greater'
            )
            
            return {
                'score': float(u_statistic),
                'p_value': float(p_value), 
                'scale': 'document',
                'test': 'mann_whitney_u',
                'n_query_paragraphs': len(query_scores),
                'n_reference_paragraphs': len(known_nonmember_scores)
            }
        except Exception as e:
            return {
                'score': 0.0,
                'p_value': 1.0,
                'scale': 'document',
                'test': 'mann_whitney_u',
                'error': str(e)
            }

    def scaleup_collection_mia(
        self,
        documents: List[str], 
        known_nonmember_scores: List[float]
    ) -> Dict[str, float]:
        """
        Collection-level MIA using Student's t-test.
        
        Args:
            documents: List of documents to test as a collection
            known_nonmember_scores: Paragraph scores from known non-members
            
        Returns:
            Dictionary with t statistic, p-value and metadata
        """
        all_query_scores = []
        for doc in documents:
            doc_scores = self._scaleup_get_paragraph_scores(doc)
            all_query_scores.extend(doc_scores)
        
        if not all_query_scores or not known_nonmember_scores:
            return {
                'score': 0.0,
                'p_value': 1.0,
                'scale': 'collection',
                'test': 'student_t'
            }
        
        try:
            # Student's t-test as specified in paper for collection level (>=30 samples)
            t_statistic, p_value = stats.ttest_ind(
                all_query_scores,
                known_nonmember_scores, 
                alternative='greater',
                equal_var=True 
            )
            
            return {
                'score': float(t_statistic),
                'p_value': float(p_value),
                'scale': 'collection', 
                'test': 'student_t',
                'n_documents': len(documents),
                'n_query_paragraphs': len(all_query_scores),
                'n_reference_paragraphs': len(known_nonmember_scores)
            }
        except Exception as e:
            return {
                'score': 0.0,
                'p_value': 1.0,
                'scale': 'collection',
                'test': 'student_t',
                'error': str(e)
            }

    def scaleup_get_reference_scores(
        self,
        reference_texts: List[str],
        max_tokens: Optional[int] = None
    ) -> List[float]:
        """
        Get paragraph-level scores from reference texts (for statistical tests).
        
        Args:
            reference_texts: List of reference texts (typically known non-members)
            max_tokens: Max tokens per window
            
        Returns:
            List of all paragraph scores from reference texts
        """
        if max_tokens is None:
            max_tokens = getattr(self, '_scaleup_max_tokens', min(self.seq_len, 1024))
        
        all_scores = []
        for text in reference_texts:
            scores = self._scaleup_get_paragraph_scores(text, max_tokens=max_tokens)
            all_scores.extend(scores)
        
        return all_scores

    def scaleup_save_aggregator(self, filepath: str) -> None:
        """Save trained aggregator to file."""
        if not hasattr(self, '_scaleup_aggregator'):
            raise ValueError("No aggregator to save. Call scaleup_fit_aggregator first.")
        
        save_data = {
            'aggregator': self._scaleup_aggregator,
            'max_tokens': self._scaleup_max_tokens,
            'feature_keys': SCALEUP_FEATURE_KEYS
        }
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)

    def scaleup_load_aggregator(self, filepath: str) -> None:
        """Load trained aggregator from file."""
        
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)
        
        self._scaleup_aggregator = save_data['aggregator']
        self._scaleup_max_tokens = save_data['max_tokens']
        
        # Verify feature keys match
        if save_data['feature_keys'] != SCALEUP_FEATURE_KEYS:
            raise ValueError("Feature keys mismatch between saved model and current implementation")

    def token_surprisal(self, text: str, return_tokens: bool = False) -> dict:
        """
        Compute per-token surprise (−log p) for a given text.

        Returns:
            dict with:
                'surprise': list of float (per-token surprise values)
                'ids': list of token IDs
                'tokens': list of string tokens (if return_tokens=True)
        """
        if self.tokenizer is None or self.model is None:
            raise ValueError("Tokenizer and model must be set.")

        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            out = self.model(**enc)
            logits = out.logits[:, :-1, :]  
        labels = enc["input_ids"][:, 1:]   
        probs = torch.softmax(logits, dim=-1)
        token_probs = probs.gather(2, labels.unsqueeze(-1)).squeeze(-1)  
        surprise = (-torch.log(token_probs + 1e-12)).tolist()

        result = {
            "surprise": surprise,
            "ids": labels.squeeze(0).tolist()
        }
        if return_tokens:
            result["tokens"] = self.tokenizer.convert_ids_to_tokens(result["ids"])
        return result
