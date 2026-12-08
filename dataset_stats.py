from split_data import load_temporal_split

def main():
    train, val, test, techniques = load_temporal_split()
    all_samples = train + val + test

    apts = sorted({s["APT Group Name"] for s in all_samples})
    software = sorted({s["Software ID"] for s in all_samples})
    total_tech_mentions = sum(len(s["TrueTechniques"]) for s in all_samples)
    avg_tech = total_tech_mentions / len(all_samples)

    apt_soft_edges = len({(s["APT Group Name"], s["Software ID"]) for s in all_samples})
    soft_tech_edges = len({(s["Software ID"], t) for s in all_samples for t in s["TrueTechniques"]})
    adg_edges = len({(u, v) for s in all_samples for u, v in zip(s["TechniqueSequence"], s["TechniqueSequence"][1:])})

    print("=== Dataset Statistics (Table I) ===")
    print(f"Total Campaign-Software Records : {len(all_samples)}")
    print(f"Train / Val / Test Split        : {len(train)} / {len(val)} / {len(test)} (70% / 15% / 15%)")
    print(f"Unique APT Groups               : {len(apts)}")
    print(f"Unique Software Tools           : {len(software)}")
    print(f"Unique ATT&CK Techniques        : {len(techniques)}")
    print(f"Total Technique Annotations     : {total_tech_mentions} (Avg: {avg_tech:.2f} per record)")
    print(f"APT -> Software Edges           : {apt_soft_edges}")
    print(f"Software -> Technique Edges     : {soft_tech_edges}")
    print(f"ADG Transition Edges (T -> T)   : {adg_edges}")

if __name__ == "__main__":
    main()