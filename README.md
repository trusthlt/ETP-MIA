# ETP-MIA: Enhanced Two-Phase Membership Inference Attacks

Official implementation of **"Enhanced Two-Phase Membership Inference Attacks on Large Language Models"** by Ahmad Mohammadi and Ivan Habernal.

The paper is accepted at the *Transactions of the Association for Computational Linguistics (TACL)*.

## Installation

```bash
pip install torch transformers accelerate scikit-learn scipy numpy pandas tqdm
```

## Quick Start

Two experiments:
1. **Benchmarking** - Test on WikiMIA/MIMIR/BookMIA with known labels
2. **Copyright Detection** - Detect books in LLaMA-3

---

## Experiment 1: Benchmarking

Test ETP-MIA on datasets with known member/non-member labels.

### Step 1: Prepare Data

```bash
python prepare.py \
  --model "meta-llama/Meta-Llama-3-70B" \
  --dataset "bookmia" \
  --split "bookmia_length2048" \
  --max_len 2048 \
  --workdir "work_bookmia" \
  --member_files "book_members.jsonl" \
  --nonmember_files "book_nonmembers.jsonl" \
  --json_text_field "snippet" \
  --label_field "label" \
  --member_label_value 1 \
  --nonmember_label_value 0 \
  --make_prefix_files \
  --prefix_member_count 7 \
  --prefix_nonmember_count 7
```

**Output:** Tokenized data + prefix pools in `work_bookmia/`

### Step 2: Compute MIA Scores

```bash
python scores.py \
  --tokens_path "work_bookmia/tokens/*.pt" \
  --model "meta-llama/Meta-Llama-3-70B" \
  --ref_model "meta-llama/Llama-2-7b-hf" \
  --member_prefixes "work_bookmia/prefixes/member_prefixes.txt" \
  --nonmember_prefixes "work_bookmia/prefixes/nonmember_prefixes.txt" \
  --granularity "paragraph_tokens" \
  --paragraph_tokens 2048 \
  --seq_len 2048 \
  --workdir "work_bookmia" \
  --out_name "scores" \
  --scaleup \
  --ref_phi \
  --delta_phi
```

**Output:** All MIA scores in `work_bookmia/scores/scores.jsonl`


### Step 3: Feature Selection

```bash
python proposed.py \
  --scores_jsonl "work_bookmia/scores/scores.jsonl" \
  --granularity_filter "paragraph_tokens" \
  --outdir_proposed "work_bookmia/proposed" \
  --selectors none mrmr cmi mine \
  --k_features N
```

**Output:** Trained models in `work_bookmia/proposed/`

### Step 4: Evaluate

```bash
python eval.py \
  --proposed_dir "work_bookmia/proposed" \
  --selectors none mrmr cmi mine \
  --out_dir "work_bookmia/eval"
```

**Output:** AUROC/TPR metrics in `work_bookmia/eval/`

---

## Experiment 2: Copyright Detection

Detect copyrighted books without access to training data.

### Data Setup

Prepare three folders with JSON files:

```
memberbooks/      # Known members (e.g., pre-1928 public domain books)
nonmemberbooks/   # Known non-members (e.g., 2024 books)
targetbooks/      # Unknown status (books to test)
```

Each JSON: `{"text": "book content...", "title": "...", "author": "..."}`

### Proxy Phase (Train on Known Labels)

**Step 1: Tokenize proxy data**

```bash
python prepare.py \
  --model "meta-llama/Meta-Llama-3-70B" \
  --dataset "proxy" \
  --split "proxy" \
  --workdir "work_proxy" \
  --max_len 2048 \
  --members_dir "memberbooks" \
  --nonmembers_dir "nonmemberbooks" \
  --json_text_field "text" \
  --make_prefix_files \
  --prefix_member_count 7 \
  --prefix_nonmember_count 7
```

**Step 2: Score proxy books**

```bash
python scores.py \
  --tokens_path "work_proxy/tokens/*.pt" \
  --model "meta-llama/Meta-Llama-3-70B" \
  --ref_model "meta-llama/Llama-2-7b-hf" \
  --member_prefixes "work_proxy/prefixes/member_prefixes.txt" \
  --nonmember_prefixes "work_proxy/prefixes/nonmember_prefixes.txt" \
  --granularity "paragraph_tokens" \
  --paragraph_tokens 1024 \
  --seq_len 1024 \
  --workdir "work_proxy" \
  --out_name "proxy" \
  --ref_phi \
  --delta_phi
```

**Step 3: Train feature selectors**

```bash
python proposed.py \
  --scores_jsonl "work_proxy/scores/proxy.jsonl" \
  --granularity_filter "paragraph_tokens" \
  --outdir_proposed "work_proxy/proposed" \
  --selectors none mrmr cmi mine \
  --k_features N
```

**Step 4: Export trained models**

```bash
python eval.py \
  --proposed_dir "work_proxy/proposed" \
  --selectors none mrmr cmi mine \
  --out_dir "work_proxy/eval"
```

### Target Phase (Detect Unknown Books)

**Step 1: Tokenize target books**

```bash
python prepare.py \
  --model "meta-llama/Meta-Llama-3-70B" \
  --dataset "target" \
  --split "target" \
  --workdir "work_target" \
  --max_len 2048 \
  --nonmembers_dir "targetbooks" \
  --json_text_field "text"
```

**Step 2: Score target books**

```bash
python scores.py \
  --tokens_path "work_target/tokens/*.pt" \
  --model "meta-llama/Meta-Llama-3-70B" \
  --ref_model "meta-llama/Llama-2-7b-hf" \
  --member_prefixes "work_proxy/prefixes/member_prefixes.txt" \
  --nonmember_prefixes "work_proxy/prefixes/nonmember_prefixes.txt" \
  --granularity "paragraph_tokens" \
  --paragraph_tokens 1024 \
  --seq_len 1024 \
  --workdir "work_target" \
  --out_name "target" \
  --ref_phi \
  --delta_phi
```

**Step 3: Apply trained models**

Add the aggregator scores to the target books:

```bash
python inject.py \
  --target_scores_jsonl "work_target/scores/target.jsonl" \
  --aggregators_dir "work_proxy/eval" \
  --selectors "none mrmr cmi mine"
```

Add the same aggregator scores to the proxy books. The decision step needs them to set the thresholds:

```bash
python inject.py \
  --target_scores_jsonl "work_proxy/scores/proxy.jsonl" \
  --aggregators_dir "work_proxy/eval" \
  --selectors "none mrmr cmi mine"
```

**Step 4: Make book-level decisions**

```bash
python decisions.py \
  --proxy_jsonl "work_proxy/scores/proxy.jsonl" \
  --target_jsonl "work_target/scores/target.jsonl" \
  --outdir "work_target/decisions"
```

**Output:** Book-level decisions in `work_target/decisions/target_decisions_multi.csv`. The thresholds are in `thresholds_multi.csv` and the proxy results in `proxy_decisions_multi.csv`.

---

## Configuration

### Key Parameters

```bash
--model              # Target model path
--ref_model          # Reference model for likelihood ratios
--max_len            # Tokenization window (2048 for books)
--paragraph_tokens   # Chunk size for scoring (1024)
--seq_len           # Context length for inference (1024)
--k_features        # Number of features to select (32)
--selectors         # Feature selection: none, mrmr, cmi, mine
```

---

## Citation

If you use this code, please cite our paper. We will update this entry when the paper is published.

```bibtex
@article{mohammadi2026etpmia,
  title   = {Enhanced Two-Phase Membership Inference Attacks on Large Language Models},
  author  = {Mohammadi, Ahmad and Habernal, Ivan},
  journal = {Transactions of the Association for Computational Linguistics},
  year    = {2026},
  note    = {To appear}
}
```

## License

This code is released under the Apache License 2.0. See the [LICENSE](LICENSE) file.

## Contact

For questions, please open an issue or write to ahmad.mohammadi@ruhr-uni-bochum.de.
