import csv
import random
import time
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from split_data import load_temporal_split, normalize_label

SEEDS = [42, 43, 44, 45, 46]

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

class TemporalGRN(nn.Module):
    def __init__(self, num_apts, num_software, num_techniques, hidden_dim=128):
        super().__init__()
        self.apt_emb = nn.Embedding(num_apts, hidden_dim)
        self.software_emb = nn.Embedding(num_software, hidden_dim)
        self.history_proj = nn.Linear(num_techniques, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.30)
        self.fc2 = nn.Linear(hidden_dim, num_techniques)

    def forward(self, apt_ids, software_ids, history):
        h = (
            self.apt_emb(apt_ids)
            + self.software_emb(software_ids)
            + torch.tanh(self.history_proj(history.float()))
        )
        h = self.dropout(F.relu(self.fc1(h)))
        return self.fc2(h)

def run_seed(seed, train_samples, test_samples, techniques, epochs=100):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.perf_counter()
    apts = sorted({s["APT Group Name"] for s in train_samples})
    software = sorted({s["Software ID"] for s in train_samples})
    apt_idx = {v: i for i, v in enumerate(apts)}
    software_idx = {v: i + 1 for i, v in enumerate(software)}
    tech_idx = {v: i for i, v in enumerate(techniques)}

    model = TemporalGRN(max(1, len(apts)), len(software) + 1, len(techniques))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    history = defaultdict(Counter)

    x_apt, x_soft, x_hist, y = [], [], [], []
    for s in train_samples:
        apt, soft = s["APT Group Name"], s["Software ID"]
        hist_vec = torch.zeros(len(techniques), dtype=torch.float32)
        for tech, count in history[apt].items():
            hist_vec[tech_idx[tech]] = float(count)
        if hist_vec.sum() > 0:
            hist_vec = hist_vec / hist_vec.sum()

        label = torch.zeros(len(techniques), dtype=torch.float32)
        for tech in s["TrueTechniques"]:
            label[tech_idx[tech]] = 1.0

        x_apt.append(apt_idx[apt])
        x_soft.append(software_idx[soft])
        x_hist.append(hist_vec)
        y.append(label)

        for tech in s["TrueTechniques"]:
            history[apt][tech] += 1

    x_apt = torch.tensor(x_apt, dtype=torch.long)
    x_soft = torch.tensor(x_soft, dtype=torch.long)
    x_hist = torch.stack(x_hist)
    y = torch.stack(y)

    model.train()
    for _ in range(epochs):
        logits = model(x_apt, x_soft, x_hist)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    model.eval()
    fallback = rank_from_scores(Counter(t for s in train_samples for t in s["TrueTechniques"]))
    rows = []
    with torch.no_grad():
        for s in test_samples:
            apt, soft = s["APT Group Name"], s["Software ID"]
            if apt not in apt_idx:
                ranked = fallback
            else:
                hist_vec = torch.zeros(len(techniques), dtype=torch.float32)
                for tech, count in history.get(apt, {}).items():
                    hist_vec[tech_idx[tech]] = float(count)
                if hist_vec.sum() > 0:
                    hist_vec = hist_vec / hist_vec.sum()

                logits = model(
                    torch.tensor([apt_idx[apt]], dtype=torch.long),
                    torch.tensor([software_idx.get(soft, 0)], dtype=torch.long),
                    hist_vec.unsqueeze(0),
                )[0]
                ranked = rank_from_scores({tech: float(logits[i]) for i, tech in enumerate(techniques)})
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
    torch.set_num_threads(1)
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

    with open("TemporalGNN_TestResults.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {m: f"{np.mean(v):.4f} ± {np.std(v):.4f}" for m, v in metrics.items()}
    print({"Model": "Temporal GNN", "TestSamples": len(test_samples), **summary,
           "TrainTime_s": round(float(np.mean(train_times)), 4), "Latency_ms": round(float(np.mean(infer_times)), 4)})

if __name__ == "__main__":
    main()