# Explainable Temporal Cyber Threat Knowledge Graph (ET-CTKG) for Next-TTP Prediction

Official codebase, MITRE ATT&CK dataset, 5-seed evaluation benchmarks, ablation studies, statistical significance tests, and publication figures for **ET-CTKG**—a temporal and structural graph learning framework for next Tactics, Techniques, and Procedures (TTP) prediction in Advanced Persistent Threat (APT) campaigns.

---

## Key Results (Temporal Test Split — Mean ± Std across 5 Seeds)

| Model | Hits@1 | Hits@3 | MRR | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Markov Chain | 0.551 ± 0.000 | 0.705 ± 0.000 | 0.645 ± 0.000 | 0.271 ± 0.000 |
| TransE | 0.529 ± 0.049 | 0.697 ± 0.029 | 0.630 ± 0.027 | 0.251 ± 0.008 |
| GAT / R-GCN | 0.531 ± 0.067 | 0.683 ± 0.052 | 0.622 ± 0.052 | 0.281 ± 0.019 |
| Temporal GNN | 0.476 ± 0.046 | 0.684 ± 0.019 | 0.591 ± 0.029 | 0.262 ± 0.008 |
| GRU-Sequence | 0.546 ± 0.017 | 0.680 ± 0.024 | 0.638 ± 0.023 | 0.282 ± 0.014 |
| **ET-CTKG (Ours)** | **0.566 ± 0.045** | **0.707 ± 0.042** | **0.653 ± 0.037** | **0.300 ± 0.020** |

---

## Repository Structure

```text
ET-CTKG-IEEE/
├── attackmitre (1).xlsx             # MITRE ATT&CK APT campaign & TTP dataset
├── split_data.py                    # Leakage-free per-APT chronological train/val/test split
├── dataset_stats.py                 # Dataset & graph structural statistics
├── markov_chain.py                  # First-order Markov Chain baseline (5 seeds)
├── transe.py                        # TransE knowledge graph embedding baseline (5 seeds)
├── gat_rgcn.py                      # Relational Graph Attention / R-GCN baseline (5 seeds)
├── tgnn.py                          # Temporal Graph Neural Network baseline (5 seeds)
├── et_ctkg.py                       # Proposed ET-CTKG model (5 seeds)
├── ablation_study.py                # Component ablation (Temporal History, ADG, Software Prior)
├── significance_test.py             # Paired statistical significance testing (p-values)
├── sensitivity_and_gru.py           # GRU sequence baseline & (d, τ) hyperparameter grid search
├── generate_plots.py                # Dynamic figure generation directly from result CSVs
├── *_TestResults.csv                # Per-seed test evaluation outputs for all 6 models
├── Ablation_Results.csv             # Mean ± Std metrics across ablation variants
├── Sensitivity_Results.csv          # Hyperparameter sensitivity matrix (d ∈ {32,64,128,256}, τ ∈ {0.0,0.05,0.1,0.2})
├── figures/                         # Publication-ready 300-DPI PNG and vector PDF figures
│   ├── fig1_model_comparison.{png,pdf}
│   ├── fig2_ablation_study.{png,pdf}
│   └── fig3_sensitivity_heatmap.{png,pdf}
├── requirements.txt                 # Python package dependencies
└── README.md
```

---

## Environment Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Harishmagodey/ET-CTKG-IEEE.git](https://github.com/Harishmagodey/ET-CTKG-IEEE.git)
   cd ET-CTKG-IEEE
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

---

## Reproducing Experiments & Figures

All result CSVs and figures included in this repository are generated dynamically from code with zero hardcoded metrics. To reproduce the full pipeline from scratch, run the scripts in the following order:

1. **Inspect dataset & temporal split statistics:**
   ```bash
   python dataset_stats.py
   ```

2. **Run baseline models and ET-CTKG (5 seeds each):**
   ```bash
   python markov_chain.py
   python transe.py
   python gat_rgcn.py
   python tgnn.py
   python et_ctkg.py
   ```

3. **Run GRU baseline, hyperparameter sensitivity grid, ablation study, and significance tests:**
   ```bash
   python sensitivity_and_gru.py
   python ablation_study.py
   python significance_test.py
   ```

4. **Regenerate IEEE publication figures (`figures/`):**
   ```bash
   python generate_plots.py
   ```

---

## Citation

If you use this codebase or benchmark in your research, please cite our IEEE paper:

```bibtex
@article{etctkg2026,
  title   = {Explainable Temporal Cyber Threat Knowledge Graph (ET-CTKG) for Next-TTP Prediction},
  author  = {Magodey, Harish and Co-Authors},
  journal = {IEEE Transactions / Journal (Under Review)},
  year    = {2026}
}
```
