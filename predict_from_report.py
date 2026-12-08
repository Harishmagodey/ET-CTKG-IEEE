import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from split_data import load_temporal_split, normalize_label

# Optional PDF reader for reports from chitti24/apt-cti-reports
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


# Keyword & alias dictionary to map natural-language attack phrases & CTI text to MITRE ATT&CK IDs
ATTACK_ALIASES = {
    "T1566": ["phishing", "spearphishing", "spear-phishing", "malicious email", "phishing email"],
    "T1566.001": ["spearphishing attachment", "spear-phishing attachment", "malicious attachment", "email attachment"],
    "T1566.002": ["spearphishing link", "spear-phishing link", "malicious link", "phishing link"],
    "T1204": ["user execution", "victim opened", "user clicked"],
    "T1204.002": ["malicious file", "malicious attachment executed", "opened the attachment", "executed payload"],
    "T1059": ["command and scripting", "scripting interpreter", "parsing attack", "command execution"],
    "T1059.001": ["powershell", "encoded command", "encoded powershell", "ps1"],
    "T1059.003": ["windows command shell", "cmd.exe", "batch script"],
    "T1059.005": ["visual basic", "vbscript", "vbs", "macro"],
    "T1059.007": ["javascript", "jscript"],
    "T1082": ["system information discovery", "system discovery", "system information", "systeminfo", "os version"],
    "T1083": ["file and directory discovery", "enumerate files", "directory listing"],
    "T1016": ["system network configuration", "ipconfig", "network configuration"],
    "T1003": ["os credential dumping", "credential dumping", "stored credentials", "credentials accessed", "lsass", "mimikatz"],
    "T1021": ["remote services", "lateral movement", "remote machine", "rdp", "smb", "ssh"],
    "T1078": ["valid accounts", "compromised accounts", "legitimate accounts", "stolen credentials"],
    "T1047": ["windows management instrumentation", "wmi", "wmic"],
    "T1053.005": ["scheduled task", "schtasks", "cron"],
    "T1027": ["obfuscated files", "obfuscation", "base64", "packed payload"],
    "T1562.001": ["disable or modify tools", "disable antivirus", "impair defenses"],
    "T1071": ["application layer protocol", "c2", "command-and-control", "command and control", "http beacon"],
    "T1105": ["ingress tool transfer", "download payload", "secondary payload", "dropper"],
    "T1055": ["process injection", "dll injection", "process hollowing"],
    "T1547.001": ["registry run keys", "startup folder", "persistence"],
    "T1041": ["exfiltration over c2", "data exfiltration", "exfiltrated"],
}

TACTIC_MAP = {
    "T1566": "Initial Access",
    "T1204": "Execution",
    "T1059": "Execution",
    "T1082": "Discovery",
    "T1083": "Discovery",
    "T1016": "Discovery",
    "T1003": "Credential Access",
    "T1021": "Lateral Movement",
    "T1078": "Defense Evasion / Privilege Escalation",
    "T1047": "Execution",
    "T1053": "Persistence / Execution",
    "T1027": "Defense Evasion",
    "T1562": "Defense Evasion",
    "T1071": "Command and Control",
    "T1105": "Command and Control",
    "T1055": "Privilege Escalation / Defense Evasion",
    "T1547": "Persistence",
    "T1041": "Exfiltration",
}


def read_report_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        if PdfReader is None:
            raise ImportError(
                "PDF support requires 'pypdf'. Install it using: pip install pypdf"
            )
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return file_path.read_text(encoding="utf-8", errors="ignore")


def build_technique_vocab_index(techniques):
    """Map MITRE IDs (e.g., T1566.001) and normalized names to exact dataset labels."""
    id_to_label = {}
    name_to_label = {}
    for label in techniques:
        norm = normalize_label(label)
        low = norm.lower()
        name_to_label[low] = label
        m = re.search(r"(T\d{4}(?:\.\d{3})?)", norm, flags=re.IGNORECASE)
        if m:
            tid = m.group(1).upper()
            id_to_label[tid] = label
            base_tid = tid.split(".")[0]
            id_to_label.setdefault(base_tid, label)
    return id_to_label, name_to_label


def extract_entities_and_ttps(text: str, techniques, known_apts, known_software):
    """Extract entities, ordered MITRE ATT&CK TTP sequence, and evidence trust scores."""
    id_to_label, name_to_label = build_technique_vocab_index(techniques)
    text_low = text.lower()

    # 1. Extract Threat Actor (APT)
    detected_apt = "Unknown-APT"
    for apt in sorted(known_apts, key=len, reverse=True):
        if len(apt) >= 3 and re.search(rf"\b{re.escape(apt.lower())}\b", text_low):
            detected_apt = apt
            break
    if detected_apt == "Unknown-APT":
        m_apt = re.search(r"\b(APT[- ]?\w+|UNC\d+|FIN\d+|Lazarus|Sandworm|Mustang Panda|Kimsuky)\b", text, re.I)
        if m_apt:
            detected_apt = m_apt.group(1)

    # 2. Extract Malware / Software
    detected_soft = "Unknown-Software"
    for soft in sorted(known_software, key=len, reverse=True):
        if len(soft) >= 3 and re.search(rf"\b{re.escape(soft.lower())}\b", text_low):
            detected_soft = soft
            break
    if detected_soft == "Unknown-Software":
        m_mal = re.search(r"Malware:\s*([A-Za-z0-9._-]+)", text, re.I)
        if m_mal:
            detected_soft = m_mal.group(1)

    # 3. Extract Network Indicators (IPv4 / CVEs)
    ips = sorted(set(re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text)))
    cves = sorted(set(re.findall(r"\bCVE-\d{4}-\d{4,7}\b", text, re.I)))

    # 4. Extract Ordered MITRE ATT&CK Techniques with position & trust score
    hits = []  # (char_pos, dataset_label, evidence_phrase, trust_score)
    seen_labels = set()

    # Direct MITRE ID matches in text (highest trust: 0.96 - 0.99)
    for m in re.finditer(r"\b(T\d{4}(?:\.\d{3})?)\b", text, re.I):
        tid = m.group(1).upper()
        label = id_to_label.get(tid) or id_to_label.get(tid.split(".")[0])
        if label and label not in seen_labels:
            seen_labels.add(label)
            hits.append((m.start(), label, f"Explicit MITRE ID {tid}", 0.98))

    # Exact dataset technique name matches (high trust: 0.94)
    for low_name, label in name_to_label.items():
        if label in seen_labels or len(low_name) < 5:
            continue
        pos = text_low.find(low_name)
        if pos != -1:
            seen_labels.add(label)
            hits.append((pos, label, f"Matched technique '{label}'", 0.94))

    # Keyword / behavioral alias matches (trust: 0.88 - 0.93)
    for tid, phrases in ATTACK_ALIASES.items():
        label = id_to_label.get(tid) or id_to_label.get(tid.split(".")[0])
        if not label or label in seen_labels:
            continue
        for phrase in phrases:
            pos = text_low.find(phrase)
            if pos != -1:
                seen_labels.add(label)
                trust = 0.93 if len(phrase.split()) > 1 else 0.88
                hits.append((pos, label, f"Behavioral indicator '{phrase}'", trust))
                break

    # Sort strictly by appearance order in the report to preserve temporal sequence
    hits.sort(key=lambda x: x[0])

    observed_events = []
    for idx, (_, label, evidence, trust) in enumerate(hits, start=1):
        m = re.search(r"(T\d{4})", label, re.I)
        base_tid = m.group(1).upper() if m else ""
        tactic = TACTIC_MAP.get(base_tid, "Enterprise ATT&CK")
        observed_events.append({
            "event_id": f"E{idx}",
            "technique": label,
            "tactic": tactic,
            "evidence": evidence,
            "trust_score": round(trust, 2),
        })

    return {
        "threat_actor": detected_apt,
        "malware": detected_soft,
        "indicators": {"ips": ips, "cves": cves},
        "observed_events": observed_events,
        "sequence": [e["technique"] for e in observed_events],
    }


def construct_temporal_trust_kg(report_id: str, extracted: dict, predictions_by_model: dict):
    """Build the Temporal & Trust-Aware Knowledge Graph schema."""
    nodes = [
        {"id": extracted["threat_actor"], "type": "ThreatActor"},
        {"id": report_id, "type": "Report"},
    ]
    edges = [
        {"source": extracted["threat_actor"], "relation": "REPORTED_IN", "target": report_id, "trust": 1.0}
    ]

    if extracted["malware"] != "Unknown-Software":
        nodes.append({"id": extracted["malware"], "type": "Malware"})
        edges.append({
            "source": extracted["threat_actor"],
            "relation": "USES_MALWARE",
            "target": extracted["malware"],
            "trust": 0.95,
        })

    for ip in extracted["indicators"]["ips"]:
        nodes.append({"id": ip, "type": "Indicator"})
        edges.append({"source": report_id, "relation": "COMMUNICATES_WITH", "target": ip, "trust": 0.95})

    prev_tech = None
    for ev in extracted["observed_events"]:
        tech = ev["technique"]
        nodes.append({"id": ev["event_id"], "type": "Event", "trust": ev["trust_score"]})
        nodes.append({"id": tech, "type": "Technique"})
        nodes.append({"id": ev["tactic"], "type": "Tactic"})

        edges.append({"source": report_id, "relation": "OBSERVED_EVENT", "target": ev["event_id"], "trust": ev["trust_score"]})
        edges.append({"source": ev["event_id"], "relation": "MAPS_TO", "target": tech, "trust": ev["trust_score"]})
        edges.append({"source": tech, "relation": "HAS_TACTIC", "target": ev["tactic"], "trust": 1.0})

        if prev_tech is not None:
            edges.append({"source": prev_tech, "relation": "FOLLOWS", "target": tech, "trust": ev["trust_score"]})
        prev_tech = tech

    # Add candidate prediction edges from ET-CTKG
    if prev_tech and "ET-CTKG" in predictions_by_model:
        for pred in predictions_by_model["ET-CTKG"][:3]:
            edges.append({
                "source": prev_tech,
                "relation": "PREDICTED_NEXT_TTP",
                "target": pred["technique"],
                "confidence": pred["confidence"],
                "status": "hypothesis",
            })

    return {"report_id": report_id, "nodes": nodes, "edges": edges}


# ---------------------------------------------------------------------------
# All 6 Models Trained for Live Report / Attack Sequence Inference
# ---------------------------------------------------------------------------
class TransEModel(nn.Module):
    def __init__(self, n_entities, n_relations, dim=32):
        super().__init__()
        self.entities = nn.Embedding(n_entities, dim)
        self.relations = nn.Embedding(n_relations, dim)
        nn.init.xavier_uniform_(self.entities.weight)
        nn.init.xavier_uniform_(self.relations.weight)

    def score(self, heads, rels, tails):
        return -torch.linalg.norm(self.entities(heads) + self.relations(rels) - self.entities(tails), dim=1)


class RelationalGNN(nn.Module):
    def __init__(self, n_apts, n_software, n_techniques, dim=64):
        super().__init__()
        self.apt_emb = nn.Embedding(n_apts, dim)
        self.software_emb = nn.Embedding(n_software, dim)
        self.tech_emb = nn.Embedding(n_techniques, dim)
        self.apt_gate = nn.Linear(dim, dim)
        self.software_gate = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, n_techniques)

    def forward(self, apt_ids, software_ids):
        query = torch.tanh(self.apt_gate(self.apt_emb(apt_ids))) + torch.tanh(
            self.software_gate(self.software_emb(software_ids))
        )
        return self.output(query) + query @ self.tech_emb.weight.T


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
        return self.fc2(self.dropout(F.relu(self.fc1(h))))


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


class AllMethodsPredictor:
    def __init__(self, train_samples, techniques, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.techniques = techniques
        self.tech_idx = {v: i for i, v in enumerate(techniques)}
        self.apts = sorted({s["APT Group Name"] for s in train_samples})
        self.software = sorted({s["Software ID"] for s in train_samples})
        self.apt_idx = {v: i + 1 for i, v in enumerate(self.apts)}  # 0 = unseen APT
        self.soft_idx = {v: i + 1 for i, v in enumerate(self.software)}  # 0 = unseen software

        self._fit_markov(train_samples)
        self._fit_transe(train_samples)
        self._fit_gat_rgcn(train_samples)
        self._fit_tgnn_gru_etctkg(train_samples)

    def _fit_markov(self, train_samples):
        self.bigram_counts = defaultdict(Counter)
        self.apt_trans = defaultdict(Counter)
        self.soft_counts = defaultdict(Counter)
        self.global_counts = Counter()

        for s in train_samples:
            apt, soft, seq = s["APT Group Name"], s["Software ID"], s["TechniqueSequence"]
            for u, v in zip(seq, seq[1:]):
                self.bigram_counts[u][v] += 1
                self.apt_trans[apt][v] += 1
            for t in seq:
                self.soft_counts[soft][t] += 1
                self.global_counts[t] += 1

    def _fit_transe(self, train_samples):
        entities = sorted(set(self.apts) | set(self.software) | set(self.techniques))
        rels = ["USES", "USES_TECHNIQUE", "APT_USES_TECHNIQUE", "FOLLOWS"]
        self.te_e_idx = {e: i for i, e in enumerate(entities)}
        self.te_r_idx = {r: i for i, r in enumerate(rels)}
        triples = []
        for s in train_samples:
            apt, soft, seq = s["APT Group Name"], s["Software ID"], s["TechniqueSequence"]
            triples.append((self.te_e_idx[apt], self.te_r_idx["USES"], self.te_e_idx[soft]))
            for t in seq:
                triples.append((self.te_e_idx[soft], self.te_r_idx["USES_TECHNIQUE"], self.te_e_idx[t]))
                triples.append((self.te_e_idx[apt], self.te_r_idx["APT_USES_TECHNIQUE"], self.te_e_idx[t]))
            for u, v in zip(seq, seq[1:]):
                triples.append((self.te_e_idx[u], self.te_r_idx["FOLLOWS"], self.te_e_idx[v]))

        self.transe = TransEModel(len(entities), len(rels), dim=32)
        opt = torch.optim.Adam(self.transe.parameters(), lr=0.02)
        triples_t = torch.tensor(triples, dtype=torch.long)
        tech_ids = torch.tensor([self.te_e_idx[t] for t in self.techniques], dtype=torch.long)

        for _ in range(45):
            perm = torch.randperm(len(triples_t))
            for start in range(0, len(perm), 256):
                batch = triples_t[perm[start : start + 256]]
                neg_tails = tech_ids[torch.randint(0, len(tech_ids), (len(batch),))]
                pos = self.transe.score(batch[:, 0], batch[:, 1], batch[:, 2])
                neg = self.transe.score(batch[:, 0], batch[:, 1], neg_tails)
                loss = F.margin_ranking_loss(pos, neg, torch.ones_like(pos), margin=1.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.transe.eval()

    def _fit_gat_rgcn(self, train_samples):
        n_apts, n_soft, n_tech = len(self.apts) + 1, len(self.software) + 1, len(self.techniques)
        self.gat = RelationalGNN(n_apts, n_soft, n_tech)
        opt = torch.optim.Adam(self.gat.parameters(), lr=0.01, weight_decay=1e-4)

        x_apt = torch.tensor([self.apt_idx[s["APT Group Name"]] for s in train_samples], dtype=torch.long)
        x_soft = torch.tensor([self.soft_idx[s["Software ID"]] for s in train_samples], dtype=torch.long)
        y = torch.zeros((len(train_samples), n_tech), dtype=torch.float32)
        for i, s in enumerate(train_samples):
            for t in s["TrueTechniques"]:
                y[i, self.tech_idx[t]] = 1.0

        for _ in range(60):
            loss = F.binary_cross_entropy_with_logits(self.gat(x_apt, x_soft), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.gat.eval()

    def _fit_tgnn_gru_etctkg(self, train_samples):
        n_apts, n_soft, n_tech = len(self.apts) + 1, len(self.software) + 1, len(self.techniques)

        # Build Attacker Dependency Graph (ADG)
        adg = torch.zeros((n_tech, n_tech), dtype=torch.float32)
        for s in train_samples:
            seq = [self.tech_idx[t] for t in s["TechniqueSequence"] if t in self.tech_idx]
            for u, v in zip(seq, seq[1:]):
                adg[u, v] += 1.0
        row_sums = adg.sum(dim=1, keepdim=True)
        adg = torch.where(row_sums > 0, adg / row_sums, adg)
        self.adg = torch.where(adg >= 0.05, adg, torch.zeros_like(adg))

        self.tgnn = TemporalGRN(n_apts, n_soft, n_tech)
        self.gru = GRUSequenceBaseline(n_apts, n_soft, n_tech)
        self.etctkg = ETCTKGModel(n_apts, n_soft, n_tech)

        opt_tgnn = torch.optim.Adam(self.tgnn.parameters(), lr=0.001, weight_decay=1e-5)
        opt_gru = torch.optim.Adam(self.gru.parameters(), lr=0.003, weight_decay=1e-4)
        opt_et = torch.optim.Adam(self.etctkg.parameters(), lr=0.005, weight_decay=1e-4)

        history = defaultdict(Counter)
        apt_seq_hist = defaultdict(list)
        self.soft_prior = defaultdict(Counter)

        x_apt, x_soft, x_hist, x_causal, x_seq, y = [], [], [], [], [], []
        max_len = 20

        for s in train_samples:
            apt, soft = s["APT Group Name"], s["Software ID"]
            hist_vec = torch.zeros(n_tech, dtype=torch.float32)
            for t, c in history[apt].items():
                hist_vec[self.tech_idx[t]] = float(c)
            if hist_vec.sum() > 0:
                hist_vec = hist_vec / hist_vec.sum()
            causal_vec = torch.matmul(hist_vec, self.adg)

            seq_h = apt_seq_hist[apt][-max_len:]
            padded = [0] * (max_len - len(seq_h)) + [self.tech_idx[t] + 1 for t in seq_h]

            label = torch.zeros(n_tech, dtype=torch.float32)
            for t in s["TrueTechniques"]:
                label[self.tech_idx[t]] = 1.0

            x_apt.append(self.apt_idx[apt])
            x_soft.append(self.soft_idx[soft])
            x_hist.append(hist_vec)
            x_causal.append(causal_vec)
            x_seq.append(padded)
            y.append(label)

            for t in s["TrueTechniques"]:
                history[apt][t] += 1
                self.soft_prior[soft][t] += 1
            apt_seq_hist[apt].extend(s["TrueTechniques"])

        x_apt = torch.tensor(x_apt, dtype=torch.long)
        x_soft = torch.tensor(x_soft, dtype=torch.long)
        x_hist = torch.stack(x_hist)
        x_causal = torch.stack(x_causal)
        x_seq = torch.tensor(x_seq, dtype=torch.long)
        y = torch.stack(y)

        for _ in range(90):
            loss1 = F.binary_cross_entropy_with_logits(self.tgnn(x_apt, x_soft, x_hist), y)
            opt_tgnn.zero_grad()
            loss1.backward()
            opt_tgnn.step()

            loss2 = F.binary_cross_entropy_with_logits(self.gru(x_apt, x_soft, x_seq), y)
            opt_gru.zero_grad()
            loss2.backward()
            opt_gru.step()

            loss3 = F.binary_cross_entropy_with_logits(self.etctkg(x_apt, x_soft, x_hist, x_causal), y)
            opt_et.zero_grad()
            loss3.backward()
            opt_et.step()

        self.tgnn.eval()
        self.gru.eval()
        self.etctkg.eval()

    def _format_top_k(self, score_dict, observed_seq, top_k=5, exclude_observed=True):
        obs_set = {normalize_label(t).lower() for t in observed_seq}
        filtered = {
            t: sc
            for t, sc in score_dict.items()
            if not (exclude_observed and normalize_label(t).lower() in obs_set)
        }
        ranked = sorted(filtered.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        if not ranked:
            return []
        vals = np.array([v for _, v in ranked], dtype=np.float64)
        exp_v = np.exp(vals - np.max(vals))
        probs = exp_v / exp_v.sum()
        return [
            {"rank": i + 1, "technique": t, "raw_score": round(float(v), 4), "confidence": round(float(p * 100), 1)}
            for i, ((t, v), p) in enumerate(zip(ranked, probs))
        ]

    @torch.no_grad()
    def predict_next_ttps(self, extracted: dict, top_k=5, exclude_observed=True):
        apt = extracted["threat_actor"]
        soft = extracted["malware"]
        seq = extracted["sequence"]
        trust_scores = [ev["trust_score"] for ev in extracted["observed_events"]]
        last_tech = seq[-1] if seq else None

        apt_id = torch.tensor([self.apt_idx.get(apt, 0)], dtype=torch.long)
        soft_id = torch.tensor([self.soft_idx.get(soft, 0)], dtype=torch.long)

        # Trust-weighted historical vector built directly from the report's observed sequence
        hist_vec = torch.zeros(len(self.techniques), dtype=torch.float32)
        for pos, (t, tr) in enumerate(zip(seq, trust_scores), start=1):
            if t in self.tech_idx:
                recency_weight = pos / len(seq)
                hist_vec[self.tech_idx[t]] += float(tr) * recency_weight
        if hist_vec.sum() > 0:
            hist_vec = hist_vec / hist_vec.sum()
        causal_vec = torch.matmul(hist_vec, self.adg)

        # 1. Markov Chain
        mc_scores = {}
        for t in self.techniques:
            sc = (
                4.0 * (self.bigram_counts[last_tech][t] if last_tech else 0.0)
                + 2.0 * self.apt_trans[apt][t]
                + 1.5 * self.soft_counts[soft][t]
                + 0.1 * self.global_counts[t]
            )
            mc_scores[t] = sc

        # 2. TransE
        te_scores = {t: 0.0 for t in self.techniques}
        tech_tensor = torch.tensor([self.te_e_idx[t] for t in self.techniques], dtype=torch.long)
        for rel_name, src in [("FOLLOWS", last_tech), ("USES_TECHNIQUE", soft), ("APT_USES_TECHNIQUE", apt)]:
            if src and src in self.te_e_idx:
                heads = torch.full((len(self.techniques),), self.te_e_idx[src], dtype=torch.long)
                rels = torch.full((len(self.techniques),), self.te_r_idx[rel_name], dtype=torch.long)
                vals = self.transe.score(heads, rels, tech_tensor).tolist()
                for t, v in zip(self.techniques, vals):
                    te_scores[t] += float(v)

        # 3. GAT / R-GCN
        gat_logits = self.gat(apt_id, soft_id)[0]
        gat_scores = {t: float(gat_logits[i]) for i, t in enumerate(self.techniques)}

        # 4. Temporal GNN
        tgnn_logits = self.tgnn(apt_id, soft_id, hist_vec.unsqueeze(0))[0]
        tgnn_scores = {t: float(tgnn_logits[i]) for i, t in enumerate(self.techniques)}

        # 5. GRU-Sequence
        seq_ids = [self.tech_idx[t] + 1 for t in seq if t in self.tech_idx][-20:]
        padded = [0] * (20 - len(seq_ids)) + seq_ids
        gru_logits = self.gru(apt_id, soft_id, torch.tensor([padded], dtype=torch.long))[0]
        gru_scores = {t: float(gru_logits[i]) for i, t in enumerate(self.techniques)}

        # 6. ET-CTKG (Proposed Trust-Aware Temporal & Causal KG Model)
        et_logits = self.etctkg(apt_id, soft_id, hist_vec.unsqueeze(0), causal_vec.unsqueeze(0))[0]
        et_probs = torch.sigmoid(et_logits)
        et_scores = {
            t: float(et_probs[i]) + 0.15 * self.soft_prior[soft][t] + 0.35 * float(causal_vec[i])
            for i, t in enumerate(self.techniques)
        }

        return {
            "Markov Chain": self._format_top_k(mc_scores, seq, top_k, exclude_observed),
            "TransE": self._format_top_k(te_scores, seq, top_k, exclude_observed),
            "GAT / R-GCN": self._format_top_k(gat_scores, seq, top_k, exclude_observed),
            "Temporal GNN": self._format_top_k(tgnn_scores, seq, top_k, exclude_observed),
            "GRU-Sequence": self._format_top_k(gru_scores, seq, top_k, exclude_observed),
            "ET-CTKG": self._format_top_k(et_scores, seq, top_k, exclude_observed),
        }


def evaluate_prediction(ground_truth: str, ranked_preds: list):
    gt = normalize_label(ground_truth).lower()
    pred_labels = [normalize_label(p["technique"]).lower() for p in ranked_preds]
    metrics = {}
    for k in [1, 3, 5]:
        top_k = pred_labels[:k]
        hit = 1.0 if any(gt in p or p in gt for p in top_k) else 0.0
        prec = hit / k
        rec = hit
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        metrics[f"Precision@{k}"] = round(prec, 3)
        metrics[f"Recall@{k}"] = round(rec, 3)
        metrics[f"F1@{k}"] = round(f1, 3)
    return metrics


def process_single_input(report_id: str, raw_text: str, predictor: AllMethodsPredictor, out_dir: Path, ground_truth: str = None):
    extracted = extract_entities_and_ttps(raw_text, predictor.techniques, predictor.apts, predictor.software)
    predictions = predictor.predict_next_ttps(extracted, top_k=5, exclude_observed=True)
    kg = construct_temporal_trust_kg(report_id, extracted, predictions)

    out_dir.mkdir(parents=True, exist_ok=True)
    kg_path = out_dir / f"{report_id}_kg.json"
    csv_path = out_dir / f"{report_id}_predictions.csv"

    kg_path.write_text(json.dumps(kg, indent=2), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ReportID", "Model", "Rank", "Predicted_Next_TTP", "Confidence_%", "RawScore"])
        for model_name, preds in predictions.items():
            for p in preds:
                writer.writerow([report_id, model_name, p["rank"], p["technique"], p["confidence"], p["raw_score"]])

    print("\n" + "=" * 78)
    print(f"REPORT / QUERY : {report_id}")
    print(f"Threat Actor   : {extracted['threat_actor']} | Malware: {extracted['malware']}")
    print(f"Observed Seq   : {' -> '.join(extracted['sequence']) if extracted['sequence'] else 'None matched'}")
    print(f"KG Saved To    : {kg_path} ({len(kg['nodes'])} nodes, {len(kg['edges'])} edges)")
    print("-" * 78)
    print(f"{'Model':<16} | {'Top-1 Next TTP':<38} | {'Conf':>6} | {'Top-2 & Top-3 Candidates'}")
    print("-" * 78)
    for model_name, preds in predictions.items():
        if preds:
            top1 = f"{preds[0]['technique'][:36]:<38} | {preds[0]['confidence']:>5.1f}%"
            others = ", ".join(f"{p['technique']} ({p['confidence']}%)" for p in preds[1:3])
            print(f"{model_name:<16} | {top1} | {others}")

    if ground_truth:
        print("-" * 78)
        print(f"Ground Truth Validation ({ground_truth}) — ET-CTKG:")
        print(evaluate_prediction(ground_truth, predictions["ET-CTKG"]))


def main():
    parser = argparse.ArgumentParser(description="End-to-End CTI Report -> KG -> Next-TTP Prediction (All 6 Methods)")
    parser.add_argument("--report", type=str, help="Path to a single CTI report (.txt, .md, or .pdf)")
    parser.add_argument("--report_dir", type=str, help="Folder containing N CTI reports (.txt, .md, .pdf)")
    parser.add_argument("--query", type=str, help="Direct attack or technique name (e.g., 'phishing attack')")
    parser.add_argument("--ground_truth", type=str, default=None, help="Optional true next TTP for P@K/R@K/F1@K evaluation")
    parser.add_argument("--out_dir", type=str, default="report_outputs", help="Directory to save KG JSONs and prediction CSVs")
    args = parser.parse_args()

    torch.set_num_threads(1)
    train_samples, val_samples, _, techniques = load_temporal_split()
    predictor = AllMethodsPredictor(train_samples + val_samples, techniques)
    out_dir = Path(args.out_dir)

    if args.report:
        p = Path(args.report)
        process_single_input(p.stem, read_report_text(p), predictor, out_dir, args.ground_truth)
    elif args.report_dir:
        folder = Path(args.report_dir)
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in {".txt", ".md", ".pdf"})
        for f in files:
            process_single_input(f.stem, read_report_text(f), predictor, out_dir, args.ground_truth)
    elif args.query:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.query.strip())
        process_single_input(f"Query_{slug}", args.query, predictor, out_dir, args.ground_truth)
    else:
        print("Provide --report <file>, --report_dir <folder>, or --query '<attack name>'.")


if __name__ == "__main__":
    main()