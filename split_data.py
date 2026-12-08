import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

DATASET_PATH = Path("attackmitre (1).xlsx")
NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

def col_to_idx(ref):
    letters = "".join(ch for ch in ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + ord(ch.upper()) - 64
    return idx - 1

def read_xlsx_dicts(path=DATASET_PATH):
    with ZipFile(path) as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for item in root.findall("a:si", NS):
                shared.append("".join(t.text or "" for t in item.findall(".//a:t", NS)))
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_target = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        sheet = workbook.find("a:sheets/a:sheet", NS)
        rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = rel_target[rel_id]
        sheet_path = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
        sheet_root = ET.fromstring(zf.read(sheet_path))
        rows = []
        max_col = 0
        for row in sheet_root.findall(".//a:sheetData/a:row", NS):
            values = {}
            for cell in row.findall("a:c", NS):
                idx = col_to_idx(cell.attrib["r"])
                max_col = max(max_col, idx)
                value_node = cell.find("a:v", NS)
                if value_node is None:
                    value = ""
                elif cell.attrib.get("t") == "s":
                    value = shared[int(value_node.text)]
                else:
                    value = value_node.text or ""
                values[idx] = value
            rows.append([values.get(i, "") for i in range(max_col + 1)])
    header = rows[0]
    return [dict(zip(header, row)) for row in rows[1:]]

def normalize_label(value):
    return re.sub(r"\s+", " ", str(value).strip()) if value is not None else ""

def split_techniques(value):
    text = normalize_label(value)
    if not text or text.lower() == "nan":
        return []
    techniques, seen = [], set()
    for item in text.split(";"):
        t = item.strip()
        if t and t.lower() not in seen:
            techniques.append(t)
            seen.add(t.lower())
    return techniques

def load_temporal_split(path=DATASET_PATH):
    rows = read_xlsx_dicts(path)
    samples = []
    for row in rows:
        apt = normalize_label(row.get("APT Group Name"))
        software = normalize_label(row.get("Software ID"))
        techniques = split_techniques(row.get("Software Techniques"))
        ts = normalize_label(row.get("Timestamp") or row.get("Created") or row.get("Date") or "")
        if apt and software and techniques:
            samples.append({
                "SampleID": len(samples),
                "APT Group Name": apt,
                "Software ID": software,
                "TrueTechniques": techniques,
                "TechniqueSequence": techniques,
                "Timestamp": ts,
            })

    by_apt = defaultdict(list)
    for s in samples:
        by_apt[s["APT Group Name"]].append(s)

    train_samples, val_samples, test_samples = [], [], []
    for apt, group in by_apt.items():
        group.sort(key=lambda s: (s["Timestamp"], s["SampleID"]))
        n = len(group)
        if n == 1:
            train_samples.extend(group)
        elif n == 2:
            train_samples.append(group[0])
            test_samples.append(group[1])
        else:
            t_end = max(1, int(round(n * 0.70)))
            v_end = max(t_end + 1, int(round(n * 0.85))) if n >= 4 else t_end
            train_samples.extend(group[:t_end])
            val_samples.extend(group[t_end:v_end])
            test_samples.extend(group[v_end:])

    techniques = sorted({t for s in samples for t in s["TrueTechniques"]})
    return train_samples, val_samples, test_samples, techniques

if __name__ == "__main__":
    train, val, test, techs = load_temporal_split()
    print(f"Total: {len(train)+len(val)+len(test)} | Train: {len(train)} | Val: {len(val)} | Test: {len(test)} | Techniques: {len(techs)}")