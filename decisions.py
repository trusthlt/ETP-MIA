
import argparse
import json
import csv
import math
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple
import numpy as np
from scipy import stats
from sklearn.metrics import roc_curve


def load_jsonl(path: Path) -> List[dict]:
    """Load JSONL file."""
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def group_by_book(units: List[dict]) -> Dict[str, List[dict]]:
    """Group units by book name."""
    books = defaultdict(list)
    for unit in units:
        doc_id = unit.get("doc_id", "")
        # Extract book name (before :N suffix)
        if ':' in doc_id:
            book_name = doc_id.rsplit(':', 1)[0]
        else:
            book_name = doc_id
        books[book_name].append(unit)
    return dict(books)


def get_all_features(units: List[dict]) -> List[str]:
    """Extract all numeric feature names from units."""
    if not units:
        return []
    
    features = set()
    for unit in units:
        for key, val in unit.items():
            if key in ["doc_id", "unit_idx", "unit_text", "label", "unit_granularity"]:
                continue
            try:
                float(val)
                features.add(key)
            except (ValueError, TypeError):
                continue
    return sorted(list(features))


def calculate_stats(values: List[float]) -> Tuple[float, float]:
    """Calculate mean and std from list of values."""
    clean = [v for v in values if math.isfinite(v)]
    if len(clean) == 0:
        return float('nan'), float('nan')
    
    mean = np.mean(clean)
    std = np.std(clean, ddof=1) if len(clean) > 1 else 0.0
    return float(mean), float(std)


# ============================================================================
# Statistical Methods
# ============================================================================

def calculate_shapiro_pvalue(values: List[float]) -> float:
       """Calculate Shapiro-Wilk normality test p-value"""
       clean = [v for v in values if math.isfinite(v)]
       if len(clean) < 3:  # Shapiro needs at least 3 samples
           return float('nan')
       try:
           statistic, pvalue = stats.shapiro(clean)
           return float(pvalue)
       except Exception:
           return float('nan')


def calculate_tscore(book_mean: float, book_std: float, 
                     ref_mean: float, ref_std: float) -> float:
    """T-score: (μ - μ_ref) / sqrt(s² + s²_ref)"""
    if not all(math.isfinite(x) for x in [book_mean, book_std, ref_mean, ref_std]):
        return float('nan')
    
    denominator = math.sqrt(book_std**2 + ref_std**2)
    if denominator == 0:
        return float('nan')
    
    return (book_mean - ref_mean) / denominator


def calculate_mann_whitney_u(book_values: List[float], ref_values: List[float]) -> float:
    """
    Mann-Whitney U test statistic.
    Higher U means book values rank higher than reference.
    Returns normalized U statistic in [0, 1].
    """
    book_clean = [v for v in book_values if math.isfinite(v)]
    ref_clean = [v for v in ref_values if math.isfinite(v)]
    
    if len(book_clean) == 0 or len(ref_clean) == 0:
        return float('nan')
    
    try:
        # U statistic
        statistic, pvalue = stats.mannwhitneyu(book_clean, ref_clean, alternative='greater')
        # Normalize U to [0, 1]: U / (n1 * n2)
        u_normalized = statistic / (len(book_clean) * len(ref_clean))
        return float(u_normalized)
    except Exception:
        return float('nan')


def calculate_anderson_darling(book_values: List[float], ref_values: List[float]) -> float:
    """
    Anderson-Darling test statistic.
    Measures how different book distribution is from reference.
    Higher AD means more different.
    """
    book_clean = np.array([v for v in book_values if math.isfinite(v)])
    ref_clean = np.array([v for v in ref_values if math.isfinite(v)])
    
    if len(book_clean) < 2 or len(ref_clean) < 2:
        return float('nan')
    
    try:
        # Two-sample Anderson-Darling
        result = stats.anderson_ksamp([book_clean, ref_clean])
        return float(result.statistic)
    except Exception:
        return float('nan')


def calculate_cohens_d(book_mean: float, book_std: float, book_n: int,
                       ref_mean: float, ref_std: float, ref_n: int) -> float:
    """
    Cohen's d effect size: (μ_book - μ_ref) / s_pooled
    Pooled std: sqrt(((n1-1)*s1² + (n2-1)*s2²) / (n1+n2-2))
    """
    if not all(math.isfinite(x) for x in [book_mean, book_std, ref_mean, ref_std]):
        return float('nan')
    
    if book_n < 2 or ref_n < 2:
        return float('nan')
    
    # Pooled standard deviation
    numerator = (book_n - 1) * book_std**2 + (ref_n - 1) * ref_std**2
    denominator = book_n + ref_n - 2
    
    if denominator == 0:
        return float('nan')
    
    s_pooled = math.sqrt(numerator / denominator)
    
    if s_pooled == 0:
        return float('nan')
    
    d = (book_mean - ref_mean) / s_pooled
    return float(d)


def calculate_ks_statistic(book_values: List[float], ref_values: List[float]) -> float:
    """
    Kolmogorov-Smirnov test statistic.
    Maximum distance between CDFs.
    Higher KS means distributions are more different.
    """
    book_clean = [v for v in book_values if math.isfinite(v)]
    ref_clean = [v for v in ref_values if math.isfinite(v)]
    
    if len(book_clean) == 0 or len(ref_clean) == 0:
        return float('nan')
    
    try:
        # Two-sample KS test
        statistic, pvalue = stats.ks_2samp(book_clean, ref_clean)
        return float(statistic)
    except Exception:
        return float('nan')


def find_youden_threshold(scores: List[float], labels: List[int]) -> Tuple[float, dict]:
    """
    Find optimal threshold using Youden's J statistic.
    Returns (threshold, metrics_dict)
    """
    # Default metrics structure
    default_metrics = {
        'threshold': 0.0,
        'youden_j': float('nan'),
        'tpr': float('nan'),
        'fpr': float('nan'),
        'accuracy': float('nan'),
        'auroc': float('nan'),
        'n_samples': 0
    }
    
    # Filter out NaN scores
    valid_pairs = [(s, l) for s, l in zip(scores, labels) if math.isfinite(s)]
    if len(valid_pairs) < 2:
        return 0.0, default_metrics
    
    scores_clean = [s for s, l in valid_pairs]
    labels_clean = [l for s, l in valid_pairs]
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(labels_clean, scores_clean)
    
    # Find threshold that maximizes Youden's J = TPR - FPR
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    
    best_threshold = float(thresholds[best_idx])
    best_tpr = float(tpr[best_idx])
    best_fpr = float(fpr[best_idx])
    
    # Calculate additional metrics
    predictions = [1 if s >= best_threshold else 0 for s in scores_clean]
    tp = sum(p == 1 and l == 1 for p, l in zip(predictions, labels_clean))
    tn = sum(p == 0 and l == 0 for p, l in zip(predictions, labels_clean))
    fp = sum(p == 1 and l == 0 for p, l in zip(predictions, labels_clean))
    fn = sum(p == 0 and l == 1 for p, l in zip(predictions, labels_clean))
    
    accuracy = (tp + tn) / len(labels_clean) if len(labels_clean) > 0 else 0.0
    
    # Calculate AUROC
    from sklearn.metrics import roc_auc_score
    auroc = roc_auc_score(labels_clean, scores_clean)
    
    metrics = {
        'threshold': best_threshold,
        'youden_j': float(j_scores[best_idx]),
        'tpr': best_tpr,
        'fpr': best_fpr,
        'accuracy': accuracy,
        'auroc': auroc,
        'n_samples': len(labels_clean)
    }
    
    return best_threshold, metrics


# ============================================================================
# Main Processing
# ============================================================================

def process_feature(feature: str, 
                    proxy_books: Dict[str, List[dict]],
                    proxy_labels: Dict[str, int],
                    target_books: Dict[str, List[dict]]) -> Tuple[List[dict], List[dict], dict]:
    """
    Process one feature with all 5 statistical methods.
    Returns: (target_results, proxy_results, threshold_info)
    """
    
    # Separate member and non-member proxy books
    member_books = {name: units for name, units in proxy_books.items() 
                    if proxy_labels.get(name) == 1}
    nonmember_books = {name: units for name, units in proxy_books.items() 
                       if proxy_labels.get(name) == 0}
    
    print(f"  Feature: {feature}")
    print(f"    Proxy: {len(member_books)} member books, {len(nonmember_books)} non-member books")
    
    # Collect all non-member values for reference
    all_nonmember_scores = []
    for units in nonmember_books.values():
        all_nonmember_scores.extend([float(u.get(feature, float('nan'))) for u in units])
    
    ref_mean_all, ref_std_all = calculate_stats(all_nonmember_scores)
    ref_n_all = len([s for s in all_nonmember_scores if math.isfinite(s)])
    
    # ========== Calculate statistics for all proxy books ==========
    
    # Storage for all methods
    proxy_stats = {
        'tscore': [], 'mann_whitney': [], 'anderson_darling': [],
        'cohens_d': [], 'ks_stat': []
    }
    proxy_labels_list = []
    
    # For non-member books: leave-one-out
    for book_name, units in nonmember_books.items():
        book_scores = [float(u.get(feature, float('nan'))) for u in units]
        shapiro_p = calculate_shapiro_pvalue(book_scores)
        book_mean, book_std = calculate_stats(book_scores)
        book_n = len([s for s in book_scores if math.isfinite(s)])
        if shapiro_p > 0.05:
            normal_stat = True
        else:
            normal_stat = False
        
        # Reference excluding this book
        ref_scores_loo = []
        for other_name, other_units in nonmember_books.items():
            if other_name != book_name:
                ref_scores_loo.extend([float(u.get(feature, float('nan'))) for u in other_units])
        
        ref_mean_loo, ref_std_loo = calculate_stats(ref_scores_loo)
        ref_n_loo = len([s for s in ref_scores_loo if math.isfinite(s)])
        
        # Calculate all statistics
        tscore = calculate_tscore(book_mean, book_std, ref_mean_loo, ref_std_loo)
        mw_u = calculate_mann_whitney_u(book_scores, ref_scores_loo)
        ad = calculate_anderson_darling(book_scores, ref_scores_loo)
        cohens = calculate_cohens_d(book_mean, book_std, book_n, ref_mean_loo, ref_std_loo, ref_n_loo)
        ks = calculate_ks_statistic(book_scores, ref_scores_loo)
        
        if math.isfinite(tscore):
            proxy_stats['tscore'].append(tscore)
            proxy_stats['mann_whitney'].append(mw_u if math.isfinite(mw_u) else 0.0)
            proxy_stats['anderson_darling'].append(ad if math.isfinite(ad) else 0.0)
            proxy_stats['cohens_d'].append(cohens if math.isfinite(cohens) else 0.0)
            proxy_stats['ks_stat'].append(ks if math.isfinite(ks) else 0.0)
            proxy_labels_list.append(0)
    
    # For member books: use all non-members as reference
    for book_name, units in member_books.items():
        book_scores = [float(u.get(feature, float('nan'))) for u in units]
        shapiro_p = calculate_shapiro_pvalue(book_scores)
        book_mean, book_std = calculate_stats(book_scores)
        book_n = len([s for s in book_scores if math.isfinite(s)])
        if shapiro_p > 0.05:
            normal_stat = True
        else:
            normal_stat = False
        
        # Calculate all statistics
        tscore = calculate_tscore(book_mean, book_std, ref_mean_all, ref_std_all)
        mw_u = calculate_mann_whitney_u(book_scores, all_nonmember_scores)
        ad = calculate_anderson_darling(book_scores, all_nonmember_scores)
        cohens = calculate_cohens_d(book_mean, book_std, book_n, ref_mean_all, ref_std_all, ref_n_all)
        ks = calculate_ks_statistic(book_scores, all_nonmember_scores)
        
        if math.isfinite(tscore):
            proxy_stats['tscore'].append(tscore)
            proxy_stats['mann_whitney'].append(mw_u if math.isfinite(mw_u) else 0.0)
            proxy_stats['anderson_darling'].append(ad if math.isfinite(ad) else 0.0)
            proxy_stats['cohens_d'].append(cohens if math.isfinite(cohens) else 0.0)
            proxy_stats['ks_stat'].append(ks if math.isfinite(ks) else 0.0)
            proxy_labels_list.append(1)
    
    # ========== Find thresholds for each method ==========
    thresholds = {}
    metrics_all = {}
    
    for method_name, scores in proxy_stats.items():
        threshold, metrics = find_youden_threshold(scores, proxy_labels_list)
        thresholds[method_name] = threshold
        metrics_all[method_name] = metrics
        print(f"    {method_name}: threshold={threshold:.4f}, AUROC={metrics.get('auroc', 0):.4f}")
    
    # Build threshold info dict
    threshold_info = {'feature': feature}
    for method_name in proxy_stats.keys():
        threshold_info[f'{method_name}_threshold'] = thresholds[method_name]
        threshold_info[f'{method_name}_auroc'] = metrics_all[method_name]['auroc']
        threshold_info[f'{method_name}_tpr'] = metrics_all[method_name]['tpr']
        threshold_info[f'{method_name}_fpr'] = metrics_all[method_name]['fpr']
    
    # ========== Create proxy results ==========
    proxy_results = []
    
    # Process non-members
    for book_name in nonmember_books.keys():
        units = nonmember_books[book_name]
        book_scores = [float(u.get(feature, float('nan'))) for u in units]
        book_mean, book_std = calculate_stats(book_scores)
        shapiro_p = calculate_shapiro_pvalue(book_scores)
        book_n = len([s for s in book_scores if math.isfinite(s)])
        if shapiro_p > 0.05:
            normal_stat = True
        else:
            normal_stat = False
        
        # Leave-one-out reference
        ref_scores_loo = []
        for other_name, other_units in nonmember_books.items():
            if other_name != book_name:
                ref_scores_loo.extend([float(u.get(feature, float('nan'))) for u in other_units])
        ref_mean_loo, ref_std_loo = calculate_stats(ref_scores_loo)
        ref_n_loo = len([s for s in ref_scores_loo if math.isfinite(s)])
        
        # Calculate all statistics
        tscore = calculate_tscore(book_mean, book_std, ref_mean_loo, ref_std_loo)
        mw_u = calculate_mann_whitney_u(book_scores, ref_scores_loo)
        ad = calculate_anderson_darling(book_scores, ref_scores_loo)
        cohens = calculate_cohens_d(book_mean, book_std, book_n, ref_mean_loo, ref_std_loo, ref_n_loo)
        ks = calculate_ks_statistic(book_scores, ref_scores_loo)
        
        # Make decisions
        t_decision = "member" if (math.isfinite(tscore) and tscore >= thresholds['tscore']) else "nonmember"
        mw_decision = "member" if (math.isfinite(mw_u) and mw_u >= thresholds['mann_whitney']) else "nonmember"
        ad_decision = "member" if (math.isfinite(ad) and ad >= thresholds['anderson_darling']) else "nonmember"
        cohens_decision = "member" if (math.isfinite(cohens) and cohens >= thresholds['cohens_d']) else "nonmember"
        ks_decision = "member" if (math.isfinite(ks) and ks >= thresholds['ks_stat']) else "nonmember"
        
        proxy_results.append({
            'book_name': book_name,
            'feature': feature,
            'shapiro_pvalue': shapiro_p,
            'Normal_stat' : normal_stat,
            't_score': tscore,
            't_threshold': thresholds['tscore'],
            't_decision': t_decision,
            'mann_whitney_u': mw_u,
            'mw_threshold': thresholds['mann_whitney'],
            'mw_decision': mw_decision,
            'anderson_darling': ad,
            'ad_threshold': thresholds['anderson_darling'],
            'ad_decision': ad_decision,
            'cohens_d': cohens,
            'cohens_d_threshold': thresholds['cohens_d'],
            'cohens_d_decision': cohens_decision,
            'ks_stat': ks,
            'ks_threshold': thresholds['ks_stat'],
            'ks_decision': ks_decision,
            'true_label': 0,
            'book_mean': book_mean,
            'book_std': book_std,
            'ref_mean': ref_mean_loo,
            'ref_std': ref_std_loo,
            'n_units': book_n
        })
    
    # Process members
    for book_name in member_books.keys():
        units = member_books[book_name]
        book_scores = [float(u.get(feature, float('nan'))) for u in units]
        book_mean, book_std = calculate_stats(book_scores)
        book_n = len([s for s in book_scores if math.isfinite(s)])
        
        # Calculate all statistics
        tscore = calculate_tscore(book_mean, book_std, ref_mean_all, ref_std_all)
        mw_u = calculate_mann_whitney_u(book_scores, all_nonmember_scores)
        ad = calculate_anderson_darling(book_scores, all_nonmember_scores)
        cohens = calculate_cohens_d(book_mean, book_std, book_n, ref_mean_all, ref_std_all, ref_n_all)
        ks = calculate_ks_statistic(book_scores, all_nonmember_scores)
        
        # Make decisions
        t_decision = "member" if (math.isfinite(tscore) and tscore >= thresholds['tscore']) else "nonmember"
        mw_decision = "member" if (math.isfinite(mw_u) and mw_u >= thresholds['mann_whitney']) else "nonmember"
        ad_decision = "member" if (math.isfinite(ad) and ad >= thresholds['anderson_darling']) else "nonmember"
        cohens_decision = "member" if (math.isfinite(cohens) and cohens >= thresholds['cohens_d']) else "nonmember"
        ks_decision = "member" if (math.isfinite(ks) and ks >= thresholds['ks_stat']) else "nonmember"
        
        proxy_results.append({
            'book_name': book_name,
            'feature': feature,
            'shapiro_pvalue': shapiro_p,
            'Normal_stat' : normal_stat,
            't_score': tscore,
            't_threshold': thresholds['tscore'],
            't_decision': t_decision,
            'mann_whitney_u': mw_u,
            'mw_threshold': thresholds['mann_whitney'],
            'mw_decision': mw_decision,
            'anderson_darling': ad,
            'ad_threshold': thresholds['anderson_darling'],
            'ad_decision': ad_decision,
            'cohens_d': cohens,
            'cohens_d_threshold': thresholds['cohens_d'],
            'cohens_d_decision': cohens_decision,
            'ks_stat': ks,
            'ks_threshold': thresholds['ks_stat'],
            'ks_decision': ks_decision,
            'true_label': 1,
            'book_mean': book_mean,
            'book_std': book_std,
            'ref_mean': ref_mean_all,
            'ref_std': ref_std_all,
            'n_units': book_n
        })
    
    # ========== Apply to target books ==========
    target_results = []
    
    for book_name, units in target_books.items():
        book_scores = [float(u.get(feature, float('nan'))) for u in units]
        shapiro_p = calculate_shapiro_pvalue(book_scores)
        book_mean, book_std = calculate_stats(book_scores)
        book_n = len([s for s in book_scores if math.isfinite(s)])
        if shapiro_p > 0.05:
            normal_stat = True
        else:
            normal_stat = False
        
        # Calculate all statistics using full reference
        tscore = calculate_tscore(book_mean, book_std, ref_mean_all, ref_std_all)
        mw_u = calculate_mann_whitney_u(book_scores, all_nonmember_scores)
        ad = calculate_anderson_darling(book_scores, all_nonmember_scores)
        cohens = calculate_cohens_d(book_mean, book_std, book_n, ref_mean_all, ref_std_all, ref_n_all)
        ks = calculate_ks_statistic(book_scores, all_nonmember_scores)
        
        # Make decisions
        t_decision = "member" if (math.isfinite(tscore) and tscore >= thresholds['tscore']) else "nonmember"
        mw_decision = "member" if (math.isfinite(mw_u) and mw_u >= thresholds['mann_whitney']) else "nonmember"
        ad_decision = "member" if (math.isfinite(ad) and ad >= thresholds['anderson_darling']) else "nonmember"
        cohens_decision = "member" if (math.isfinite(cohens) and cohens >= thresholds['cohens_d']) else "nonmember"
        ks_decision = "member" if (math.isfinite(ks) and ks >= thresholds['ks_stat']) else "nonmember"
        
        # Check if we have true labels in target
        true_label = None
        if units and 'label' in units[0]:
            labels = [u.get('label') for u in units]
            if all(l == labels[0] for l in labels):
                true_label = int(labels[0])
        
        target_results.append({
            'book_name': book_name,
            'feature': feature,
            'shapiro_pvalue': shapiro_p,
            'Normal_stat' : normal_stat,
            't_score': tscore,
            't_threshold': thresholds['tscore'],
            't_decision': t_decision,
            'mann_whitney_u': mw_u,
            'mw_threshold': thresholds['mann_whitney'],
            'mw_decision': mw_decision,
            'anderson_darling': ad,
            'ad_threshold': thresholds['anderson_darling'],
            'ad_decision': ad_decision,
            'cohens_d': cohens,
            'cohens_d_threshold': thresholds['cohens_d'],
            'cohens_d_decision': cohens_decision,
            'ks_stat': ks,
            'ks_threshold': thresholds['ks_stat'],
            'ks_decision': ks_decision,
            'true_label': true_label,
            'book_mean': book_mean,
            'book_std': book_std,
            'ref_mean': ref_mean_all,
            'ref_std': ref_std_all,
            'n_units': book_n
        })
    
    return target_results, proxy_results, threshold_info


def write_csv(path: Path, rows: List[dict]):
    """Write list of dicts to CSV."""
    if not rows:
        path.write_text("")
        return
    
    fieldnames = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Multi-method statistical membership inference")
    parser.add_argument("--proxy_jsonl", type=Path, required=True, 
                       help="Proxy data with labels (for threshold calculation)")
    parser.add_argument("--target_jsonl", type=Path, required=True,
                       help="Target data to test")
    parser.add_argument("--outdir", type=Path, required=True,
                       help="Output directory")
    args = parser.parse_args()
    
    args.outdir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    proxy_units = load_jsonl(args.proxy_jsonl)
    target_units = load_jsonl(args.target_jsonl)
    
    print(f"Loaded {len(proxy_units)} proxy units, {len(target_units)} target units")
    
    # Group by book
    proxy_books = group_by_book(proxy_units)
    target_books = group_by_book(target_units)
    
    print(f"Grouped into {len(proxy_books)} proxy books, {len(target_books)} target books")
    
    # Get labels for proxy books
    proxy_labels = {}
    for book_name, units in proxy_books.items():
        labels = [u.get('label') for u in units if 'label' in u]
        if labels and all(l == labels[0] for l in labels):
            proxy_labels[book_name] = int(labels[0])
    
    print(f"Found labels for {len(proxy_labels)} proxy books")
    
    # Get all features
    all_units = proxy_units + target_units
    features = get_all_features(all_units)
    
    print(f"Found {len(features)} features")
    print(f"Features: {features[:5]}..." if len(features) > 5 else f"Features: {features}")
    
    # Process each feature
    all_target_results = []
    all_proxy_results = []
    all_thresholds = []
    
    print("\nProcessing features with 5 statistical methods...")
    for feature in features:
        try:
            target_res, proxy_res, thresh_info = process_feature(
                feature, proxy_books, proxy_labels, target_books
            )
            all_target_results.extend(target_res)
            all_proxy_results.extend(proxy_res)
            all_thresholds.append(thresh_info)
        except Exception as e:
            print(f"  ERROR processing {feature}: {e}")
            continue
    
    print("\nWriting outputs...")
    write_csv(args.outdir / "target_decisions_multi.csv", all_target_results)
    write_csv(args.outdir / "proxy_decisions_multi.csv", all_proxy_results)
    write_csv(args.outdir / "thresholds_multi.csv", all_thresholds)
    
    print(f"\nDone! Results written to {args.outdir}")
    print(f"  - target_decisions_multi.csv ({len(all_target_results)} rows)")
    print(f"  - proxy_decisions_multi.csv ({len(all_proxy_results)} rows)")
    print(f"  - thresholds_multi.csv ({len(all_thresholds)} rows)")


if __name__ == "__main__":
    main()