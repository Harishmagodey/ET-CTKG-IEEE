import csv
import random
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from split_data import load_temporal_split
from et_ctkg import ETCTKGModel, build_adg_weights, hit_at_k, reciprocal_rank, f1_at_k, rank_from_scores, SEEDS

def evaluate_variant(variant, train_samples, test_samples, techniques, epochs=100, hidden_dim=128):
    use_temporal = variant != "w/o Temporal History"
    use_adg = variant != "w/o Dependency Graph (ADG)"
    use_prior = variant != "w/o Software Prior"

    metrics = {m: [] for m in ["Hits@1", "Hits@3", "MRR", "F1"]}
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        apts = sorted({s["APT Group Name"] for s in train_samples})
        software = sorted({s["Software ID"] for s in train_samples})
        apt_idx = {v: i for i, v in enumerate(apts)}
        software_idx = {v: i + 1 for i, v in enumerate(software)}
        tech_idx = {v: i for i, v in enumerate(techniques)}

        adg = build_adg_weights(train_samples, tech_idx, prune_threshold=0.05) if use_adg else torch.zeros((len(techniques), len(techniques)))
        model = ETCTKGModel(max(1, len(apts)), len(software) + 1, len(techniques), hidden_dim=hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        history = defaultdict(Counter)
        soft_prior = defaultdict(Counter)

        x_apt, x_soft, x_hist, x_causal, y = [], [], [], [], []
        for s in train_samples:
            apt, soft = s["APT Group Name"], s["Software ID"]
            hist_vec = torch.zeros(len(techniques), dtype=torch.float32)
            if use_temporal:
                for tech, count in history[apt].items():
                    hist_vec[tech_idx[tech]] = float(count)
                if hist_vec.sum() > 0:
                    hist_vec = hist_vec / hist_vec.sum()

            causal_vec = torch.matmul(hist_vec, adg) if use_adg else torch.zeros(len(techniques), dtype=torch.float32)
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
            loss = F.binary_cross_entropy_with_logits(model(x_apt, x_soft, x_hist, x_causal), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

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
                    if use_temporal:
                        for tech, count in history.get(apt, {}).items():
                            hist_vec[tech_idx[tech]] = float(count)
                        if hist_vec.sum() > 0:
                            hist_vec = hist_vec / hist_vec.sum()
                    causal_vec = torch.matmul(hist_vec, adg) if use_adg else torch.zeros(len(techniques), dtype=torch.float32)
                    probs = torch.sigmoid(model(
                        torch.tensor([apt_idx[apt]], dtype=torch.long),
                        torch.tensor([software_idx.get(soft, 0)], dtype=torch.long),
                        hist_vec.unsqueeze(0),
                        causal_vec.unsqueeze(0),
                    )[0])
                    prior_w = 0.15 if use_prior else 0.0
                    scores = {tech: float(probs[i]) + prior_w * soft_prior[soft][tech] for i, tech in enumerate(techniques)}
                    ranked = rank_from_scores(scores)

                rows.append({
                    "Hits@1": hit_at_k(s["TrueTechniques"], ranked, 1),
                    "Hits@3": hit_at_k(s["TrueTechniques"], ranked, 3),
                    "MRR": reciprocal_rank(s["TrueTechniques"], ranked),
                    "F1": f1_at_k(s["TrueTechniques"], ranked, 3),
                })

        for m in metrics:
            metrics[m].append(np.mean([r[m] for r in rows]))

    return {"Variant": variant, **{m: f"{np.mean(v):.4f} ± {np.std(v):.4f}" for m, v in metrics.items()}}

def main():
    torch.set_num_threads(1)
    train_samples, val_samples, test_samples, techniques = load_temporal_split()
    train_full = train_samples + val_samples
    variants = [
        "Full ET-CTKG",
        "w/o Temporal History",
        "w/o Dependency Graph (ADG)",
        "w/o Software Prior",
    ]
    results = [evaluate_variant(v, train_full, test_samples, techniques) for v in variants]
    with open("Ablation_Results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(r)

if __name__ == "__main__":
    main()