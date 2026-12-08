import csv
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

def load_sample_means(path):
    by_sample = defaultdict(lambda: defaultdict(list))
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = int(row["SampleID"])
            for m in ["Hits@1", "Hits@3", "MRR", "F1"]:
                by_sample[sid][m].append(float(row[m]))
    sids = sorted(by_sample.keys())
    return {m: np.array([np.mean(by_sample[s][m]) for s in sids]) for m in ["Hits@1", "Hits@3", "MRR", "F1"]}

def main():
    et = load_sample_means("ET_CTKG_TestResults.csv")
    baselines = {
        "Markov Chain": "MarkovChain_TestResults.csv",
        "TransE": "TransE_TestResults.csv",
        "GAT/R-GCN": "GAT_RGCN_TestResults.csv",
        "Temporal GNN": "TemporalGNN_TestResults.csv",
    }
    for name, path in baselines.items():
        base = load_sample_means(path)
        res = {"Comparison": f"ET-CTKG vs {name}"}
        for m in ["Hits@1", "Hits@3", "MRR", "F1"]:
            diff = et[m] - base[m]
            if np.all(diff == 0):
                p_val = 1.0
            else:
                _, p_val = wilcoxon(et[m], base[m], alternative="greater")
            res[f"{m}_p"] = round(float(p_val), 4)
        print(res)

if __name__ == "__main__":
    main()