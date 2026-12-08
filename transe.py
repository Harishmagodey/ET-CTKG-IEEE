import csv
import random
import time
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

class TransEModel(nn.Module):
    def __init__(self, n_entities, n_relations, dim=32):
        super().__init__()
        self.entities = nn.Embedding(n_entities, dim)
        self.relations = nn.Embedding(n_relations, dim)
        nn.init.xavier_uniform_(self.entities.weight)
        nn.init.xavier_uniform_(self.relations.weight)

    def score(self, heads, rels, tails):
        return -torch.linalg.norm(self.entities(heads) + self.relations(rels) - self.entities(tails), dim=1)

def run_seed(seed, train_samples, test_samples, techniques, epochs=45, dim=32):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.perf_counter()
    entities = sorted(
        {s["APT Group Name"] for s in train_samples}
        | {s["Software ID"] for s in train_samples}
        | set(techniques)
    )
    rels = ["USES", "USES_TECHNIQUE", "APT_USES_TECHNIQUE"]
    e_idx = {e: i for i, e in enumerate(entities)}
    r_idx = {r: i for i, r in enumerate(rels)}
    triples = []
    for s in train_samples:
        apt, soft = s["APT Group Name"], s["Software ID"]
        if apt in e_idx and soft in e_idx:
            triples.append((e_idx[apt], r_idx["USES"], e_idx[soft]))
        for t in s["TrueTechniques"]:
            if t in e_idx:
                triples.append((e_idx[soft], r_idx["USES_TECHNIQUE"], e_idx[t]))
                triples.append((e_idx[apt], r_idx["APT_USES_TECHNIQUE"], e_idx[t]))

    model = TransEModel(len(entities), len(rels), dim=dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    triples_t = torch.tensor(triples, dtype=torch.long)
    tech_ids = torch.tensor([e_idx[t] for t in techniques if t in e_idx], dtype=torch.long)

    for _ in range(epochs):
        perm = torch.randperm(len(triples_t))
        for start in range(0, len(perm), 256):
            batch = triples_t[perm[start : start + 256]]
            neg_tails = tech_ids[torch.randint(0, len(tech_ids), (len(batch),))]
            pos = model.score(batch[:, 0], batch[:, 1], batch[:, 2])
            neg = model.score(batch[:, 0], batch[:, 1], neg_tails)
            loss = F.margin_ranking_loss(pos, neg, torch.ones_like(pos), margin=1.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    model.eval()
    tech_pool = [t for t in techniques if t in e_idx]
    tech_tensor = torch.tensor([e_idx[t] for t in tech_pool], dtype=torch.long)
    rows = []
    with torch.no_grad():
        for s in test_samples:
            scores = {}
            for rel_name, source in [("USES_TECHNIQUE", s["Software ID"]), ("APT_USES_TECHNIQUE", s["APT Group Name"])]:
                if source not in e_idx:
                    continue
                heads = torch.full((len(tech_pool),), e_idx[source], dtype=torch.long)
                r_t = torch.full((len(tech_pool),), r_idx[rel_name], dtype=torch.long)
                vals = model.score(heads, r_t, tech_tensor).tolist()
                for tech, val in zip(tech_pool, vals):
                    scores[tech] = scores.get(tech, 0.0) + float(val)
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

    with open("TransE_TestResults.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {m: f"{np.mean(v):.4f} ± {np.std(v):.4f}" for m, v in metrics.items()}
    print({"Model": "TransE", "TestSamples": len(test_samples), **summary,
           "TrainTime_s": round(float(np.mean(train_times)), 4), "Latency_ms": round(float(np.mean(infer_times)), 4)})

if __name__ == "__main__":
    main()