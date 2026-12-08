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

def compute_ece(confidences, accuracies, n_bins=5):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = [(c >= b0 and c < b1) if b1 < 1.0 else (c >= b0 and c <= b1) for c in confidences]
        if any(mask):
            bin_conf = np.mean([c for c, m in zip(confidences, mask) if m])
            bin_acc = np.mean([a for a, m in zip(accuracies, mask) if m])
            ece += (sum(mask) / len(confidences)) * abs(bin_acc - bin_conf)
    return float(ece)

class ETCTKGModel(nn.Module):
    def __init__(self, num_apts, num_software, num_techniques, hidden_dim=128):
        super().__init__()
        self.apt_emb = nn.Embedding(num_apts, hidden_dim)
        self.software_emb = nn.Embedding(num_software, hidden_dim)
        self.tech_emb = nn.Embedding(num_techniques, hidden_dim)
        self.history_proj = nn.Linear(num_techniques, hidden_dim)
        self.causal_proj = nn.Linear(num_techniques, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.20)
        self.fc2 = nn.Linear(hidden_dim, num_techniques)

    def forward(self, apt_ids, software_ids, history, causal_context):
        h = (
            self.apt_emb(apt_ids)
            + self.software_emb(software_ids)
            + torch.tanh(self.history_proj(history.float()))
            + torch.tanh(self.causal_proj(causal_context.float()))
        )
        h = self.dropout(F.relu(self.fc1(h)))
        return self.fc2(h) + h @ self.tech_emb.weight.T

def build_adg_weights(train_samples, tech_idx, prune_threshold=0.05):
    n = len(tech_idx)
    adg = torch.zeros((n, n), dtype=torch.float32)
    for s in train_samples:
        seq = [tech_idx[t] for t in s["TechniqueSequence"] if t in tech_idx]
        for u, v in zip(seq, seq[1:]):
            adg[u, v] += 1.0
    row_sums = adg.sum(dim=1, keepdim=True)
    adg = torch.where(row_sums > 0, adg / row_sums, adg)
    adg = torch.where(adg >= prune_threshold, adg, torch.zeros_like(adg))
    return adg

def run_seed(seed, train_samples, test_samples, techniques, epochs=100, hidden_dim=128, prune_threshold=0.05):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.perf_counter()
    apts = sorted({s["APT Group Name"] for s in train_samples})
    software = sorted({s["Software ID"] for s in train_samples})
    apt_idx = {v: i for i, v in enumerate(apts)}
    software_idx = {v: i + 1 for i, v in enumerate(software)}
    tech_idx = {v: i for i, v in enumerate(techniques)}

    adg = build_adg_weights(train_samples, tech_idx, prune_threshold=prune_threshold)
    model = ETCTKGModel(max(1, len(apts)), len(software) + 1, len(techniques), hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    history = defaultdict(Counter)
    soft_prior = defaultdict(Counter)

    x_apt, x_soft, x_hist, x_causal, y = [], [], [], [], []
    for s in train_samples:
        apt, soft = s["APT Group Name"], s["Software ID"]
        hist_vec = torch.zeros(len(techniques), dtype=torch.float32)
        for tech, count in history[apt].items():
            hist_vec[tech_idx[tech]] = float(count)
        if hist_vec.sum() > 0:
            hist_vec = hist_vec / hist_vec.sum()

        causal_vec = torch.matmul(hist_vec, adg)
        label = torch.zeros(len(techniques), dtype=torch.float32)
        for tech in s["TrueTechniques"]:
            label[tech_idx[tech]] = 1.0

        x_apt.append(apt_idx[apt])
        x_soft.append(software_idx[soft])
        x_hist.append(hist_vec)
        x_causal.append(causal_vec)
        y.append(label)

        for tech in s["TrueTechniques"]:
            history[apt][tech] += 1
            soft_prior[soft][tech] += 1

    x_apt = torch.tensor(x_apt, dtype=torch.long)
    x_soft = torch.tensor(x_soft, dtype=torch.long)
    x_hist = torch.stack(x_hist)
    x_causal = torch.stack(x_causal)
    y = torch.stack(y)

    model.train()
    for _ in range(epochs):
        logits = model(x_apt, x_soft, x_hist, x_causal)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    model.eval()
    fallback = rank_from_scores(Counter(t for s in train_samples for t in s["TrueTechniques"]))
    total_adg_edges = max(1, int((adg > 0).sum().item()))
    rows, confs, accs, fidelities, sparsities = [], [], [], [], []

    with torch.no_grad():
        for s in test_samples:
            apt, soft = s["APT Group Name"], s["Software ID"]
            if apt not in apt_idx:
                ranked = fallback
                top_conf, fidelity, sparsity = 0.1, 0.0, 1.0
                path = f"{apt} -> uses -> {soft} -> {ranked[0]}"
            else:
                hist_vec = torch.zeros(len(techniques), dtype=torch.float32)
                for tech, count in history.get(apt, {}).items():
                    hist_vec[tech_idx[tech]] = float(count)
                if hist_vec.sum() > 0:
                    hist_vec = hist_vec / hist_vec.sum()

                causal_vec = torch.matmul(hist_vec, adg)
                apt_t = torch.tensor([apt_idx[apt]], dtype=torch.long)
                soft_t = torch.tensor([software_idx.get(soft, 0)], dtype=torch.long)

                probs = torch.sigmoid(model(apt_t, soft_t, hist_vec.unsqueeze(0), causal_vec.unsqueeze(0))[0])
                scores = {tech: float(probs[i]) + 0.15 * soft_prior[soft][tech] for i, tech in enumerate(techniques)}
                ranked = rank_from_scores(scores)
                top_idx = tech_idx[ranked[0]]
                top_conf = float(probs[top_idx])

                probs_masked = torch.sigmoid(model(apt_t, soft_t, hist_vec.unsqueeze(0), torch.zeros_like(causal_vec).unsqueeze(0))[0])
                fidelity = max(0.0, top_conf - float(probs_masked[top_idx]))
                sparsity = 1.0 - (2.0 / total_adg_edges)
                path = f"{apt} -> uses -> {soft} -> executes -> {ranked[0]} (conf={top_conf:.2f})"

            h1 = hit_at_k(s["TrueTechniques"], ranked, 1)
            confs.append(top_conf)
            accs.append(h1)
            fidelities.append(fidelity)
            sparsities.append(sparsity)
            rows.append({
                "Seed": seed,
                "SampleID": s["SampleID"],
                "ReasoningPath": path,
                "Hits@1": h1,
                "Hits@3": hit_at_k(s["TrueTechniques"], ranked, 3),
                "MRR": reciprocal_rank(s["TrueTechniques"], ranked),
                "F1": f1_at_k(s["TrueTechniques"], ranked, 3),
            })

    infer_ms = ((time.perf_counter() - t1) / len(test_samples)) * 1000
    xai_stats = {
        "Fidelity": float(np.mean(fidelities)),
        "Sparsity": float(np.mean(sparsities)),
        "ECE": compute_ece(confs, accs),
    }
    return rows, train_time, infer_ms, xai_stats

def main():
    torch.set_num_threads(1)
    train_samples, val_samples, test_samples, techniques = load_temporal_split()
    train_full = train_samples + val_samples

    all_rows, metrics = [], {m: [] for m in ["Hits@1", "Hits@3", "MRR", "F1"]}
    xai_all = {k: [] for k in ["Fidelity", "Sparsity", "ECE"]}
    train_times, infer_times = [], []

    for seed in SEEDS:
        rows, tr_t, inf_ms, xai = run_seed(seed, train_full, test_samples, techniques)
        all_rows.extend(rows)
        train_times.append(tr_t)
        infer_times.append(inf_ms)
        for m in metrics:
            metrics[m].append(np.mean([r[m] for r in rows]))
        for k in xai_all:
            xai_all[k].append(xai[k])

    with open("ET_CTKG_TestResults.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {m: f"{np.mean(v):.4f} ± {np.std(v):.4f}" for m, v in metrics.items()}
    xai_summary = {k: round(float(np.mean(v)), 4) for k, v in xai_all.items()}
    print({"Model": "ET-CTKG", "TestSamples": len(test_samples), **summary, **xai_summary,
           "TrainTime_s": round(float(np.mean(train_times)), 4), "Latency_ms": round(float(np.mean(infer_times)), 4)})

if __name__ == "__main__":
    main()