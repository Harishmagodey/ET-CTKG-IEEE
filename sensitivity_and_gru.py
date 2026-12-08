import csv
import random
import time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from split_data import load_temporal_split
from et_ctkg import run_seed, hit_at_k, reciprocal_rank, f1_at_k, rank_from_scores, SEEDS

class GRUSequenceBaseline(nn.Module):
    def __init__(self, num_apts, num_software, num_techniques, hidden_dim=128):
        super().__init__()
        self.apt_emb = nn.Embedding(num_apts, hidden_dim)
        self.soft_emb = nn.Embedding(num_software, hidden_dim)
        self.tech_emb = nn.Embedding(num_techniques + 1, hidden_dim, padding_idx=0)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, num_techniques)

    def forward(self, apt_ids, soft_ids, seq_ids):
        _, h_n = self.gru(self.tech_emb(seq_ids))
        ctx = self.apt_emb(apt_ids) + self.soft_emb(soft_ids)
        return self.fc(torch.cat([ctx, h_n.squeeze(0)], dim=-1))

def run_gru_baseline(train_samples, test_samples, techniques, epochs=80):
    apts = sorted({s["APT Group Name"] for s in train_samples})
    software = sorted({s["Software ID"] for s in train_samples})
    apt_idx = {v: i for i, v in enumerate(apts)}
    soft_idx = {v: i + 1 for i, v in enumerate(software)}
    tech_idx = {v: i for i, v in enumerate(techniques)}

    all_rows, metrics = [], {m: [] for m in ["Hits@1", "Hits@3", "MRR", "F1"]}
    train_times, infer_times = [], []

    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        t0 = time.perf_counter()
        model = GRUSequenceBaseline(len(apts), len(software) + 1, len(techniques))
        opt = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)

        apt_hist = {a: [] for a in apts}
        x_apt, x_soft, x_seq, y = [], [], [], []
        max_len = 20

        for s in train_samples:
            apt, soft = s["APT Group Name"], s["Software ID"]
            hist = apt_hist[apt][-max_len:]
            padded = [0] * (max_len - len(hist)) + [tech_idx[t] + 1 for t in hist]
            label = torch.zeros(len(techniques), dtype=torch.float32)
            for t in s["TrueTechniques"]:
                label[tech_idx[t]] = 1.0
            x_apt.append(apt_idx[apt])
            x_soft.append(soft_idx[soft])
            x_seq.append(padded)
            y.append(label)
            apt_hist[apt].extend(s["TrueTechniques"])

        x_apt = torch.tensor(x_apt, dtype=torch.long)
        x_soft = torch.tensor(x_soft, dtype=torch.long)
        x_seq = torch.tensor(x_seq, dtype=torch.long)
        y = torch.stack(y)

        model.train()
        for _ in range(epochs):
            loss = F.binary_cross_entropy_with_logits(model(x_apt, x_soft, x_seq), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        train_times.append(time.perf_counter() - t0)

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
                    hist = apt_hist.get(apt, [])[-max_len:]
                    padded = [0] * (max_len - len(hist)) + [tech_idx[t] + 1 for t in hist]
                    logits = model(
                        torch.tensor([apt_idx[apt]], dtype=torch.long),
                        torch.tensor([soft_idx.get(soft, 0)], dtype=torch.long),
                        torch.tensor([padded], dtype=torch.long),
                    )[0]
                    ranked = rank_from_scores({t: float(logits[i]) for i, t in enumerate(techniques)})
                rows.append({
                    "Seed": seed,
                    "SampleID": s["SampleID"],
                    "Hits@1": hit_at_k(s["TrueTechniques"], ranked, 1),
                    "Hits@3": hit_at_k(s["TrueTechniques"], ranked, 3),
                    "MRR": reciprocal_rank(s["TrueTechniques"], ranked),
                    "F1": f1_at_k(s["TrueTechniques"], ranked, 3),
                })
        infer_times.append(((time.perf_counter() - t1) / len(test_samples)) * 1000)
        all_rows.extend(rows)
        for m in metrics:
            metrics[m].append(np.mean([r[m] for r in rows]))

    with open("GRU_TestResults.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print({"Model": "GRU-Sequence", **{m: f"{np.mean(v):.4f} ± {np.std(v):.4f}" for m, v in metrics.items()},
           "TrainTime_s": round(float(np.mean(train_times)), 4), "Latency_ms": round(float(np.mean(infer_times)), 4)})

def main():
    torch.set_num_threads(1)
    train_samples, val_samples, test_samples, techniques = load_temporal_split()
    train_full = train_samples + val_samples

    run_gru_baseline(train_full, test_samples, techniques)

    sens_rows = []
    for dim in [32, 64, 128, 256]:
        for thresh in [0.0, 0.05, 0.10, 0.20]:
            m_vals = {m: [] for m in ["Hits@1", "Hits@3", "MRR", "F1"]}
            for seed in SEEDS:
                rows, _, _, _ = run_seed(seed, train_full, test_samples, techniques, hidden_dim=dim, prune_threshold=thresh)
                for m in m_vals:
                    m_vals[m].append(np.mean([r[m] for r in rows]))
            sens_rows.append({
                "HiddenDim": dim,
                "PruneThreshold": thresh,
                **{m: f"{np.mean(v):.4f} ± {np.std(v):.4f}" for m, v in m_vals.items()},
            })

    with open("Sensitivity_Results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sens_rows)
    print("Saved Sensitivity_Results.csv")

if __name__ == "__main__":
    main()