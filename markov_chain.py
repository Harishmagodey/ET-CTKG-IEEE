import csv
import random
import time
from collections import Counter, defaultdict
import numpy as np
from split_data import load_temporal_split, normalize_label

SEEDS = [42, 43, 44, 45, 46]
TOP_K = 10

def normalized_set(values):
    return {normalize_label(v).lower() for v in values if normalize_label(v)}

def hit_at_k(true_values, ranked_values, k):
    return float(bool(normalized_set(true_values) & normalized_set(ranked_values[:k])))

def reciprocal_rank(true_values, ranked_values):
    true_set = normalized_set(true_values)
    for idx, pred in enumerate(ranked_values, start=1):
        if normalize_label(pred).lower() in true_set:
            return 1.0 / idx
    return 0.0

def f1_at_k(true_values, ranked_values, k=3):
    true_set, pred_set = normalized_set(true_values), normalized_set(ranked_values[:k])
    if not true_set or not pred_set:
        return 0.0
    tp = len(true_set & pred_set)
    p, r = tp / len(pred_set), tp / len(true_set)
    return (2 * p * r / (p + r)) if (p + r) else 0.0

def rank_from_scores(scores):
    return [item for item, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]

def run_seed(seed, train_samples, test_samples, techniques):
    random.seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    apt_start = defaultdict(Counter)
    apt_transition = defaultdict(Counter)
    software_counts = defaultdict(Counter)
    global_counts = Counter()

    for s in train_samples:
        apt, soft, seq = s["APT Group Name"], s["Software ID"], s["TechniqueSequence"]
        if seq:
            apt_start[apt][seq[0]] += 1
        for left, right in zip(seq, seq[1:]):
            apt_transition[apt][right] += 1
        for t in seq:
            software_counts[soft][t] += 1
            global_counts[t] += 1
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    rows = []
    for s in test_samples:
        scores = Counter()
        apt, soft = s["APT Group Name"], s["Software ID"]
        for tech in techniques:
            scores[tech] += 3.0 * apt_start[apt][tech]
            scores[tech] += 2.0 * apt_transition[apt][tech]
            scores[tech] += 2.0 * software_counts[soft][tech]
            scores[tech] += 0.1 * global_counts[tech]
        ranked = rank_from_scores(scores)
        rows.append({
            "Seed": seed,
            "SampleID": s["SampleID"],
            "Hits@1": hit_at_k(s["TrueTechniques"], ranked, 1),
            "Hits@3": hit_at_k(s["TrueTechniques"], ranked, 3),
            "MRR": reciprocal_rank(s["TrueTechniques"], ranked),
            "F1": f1_at_k(s["TrueTechniques"], ranked, 3),
        })
    infer_ms = ((time.perf_counter() - t1) / len(test_samples)) * 1000
    return rows, train_time, infer_ms

def main():
    train_samples, val_samples, test_samples, techniques = load_temporal_split()
    train_full = train_samples + val_samples

    all_rows, metrics = [], {m: [] for m in ["Hits@1", "Hits@3", "MRR", "F1"]}
    train_times, infer_times = [], []

    for seed in SEEDS:
        rows, tr_t, inf_ms = run_seed(seed, train_full, test_samples, techniques)
        all_rows.extend(rows)
        train_times.append(tr_t)
        infer_times.append(inf_ms)
        for m in metrics:
            metrics[m].append(np.mean([r[m] for r in rows]))

    with open("MarkovChain_TestResults.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {m: f"{np.mean(v):.4f} ± {np.std(v):.4f}" for m, v in metrics.items()}
    print({"Model": "Markov Chain", "TestSamples": len(test_samples), **summary,
           "TrainTime_s": round(float(np.mean(train_times)), 4), "Latency_ms": round(float(np.mean(infer_times)), 4)})

if __name__ == "__main__":
    main()