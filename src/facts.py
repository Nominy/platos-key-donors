"""Fact table from the LRE factual relations (Hernandez et al. 2023), with a fixed 3-shot prefix per relation.

Demonstrations come from train-split subjects with distinct answers; demo subjects are flagged and excluded
from every evaluation universe. Splits are by subject (hash), shared by every donor.
"""
import glob
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
N_SHOT = 3


def u01(s, salt=""):
    return int(hashlib.md5((salt + s).encode("utf8")).hexdigest()[:8], 16) / 2 ** 32


def split_of(subject, seed=0):
    u = u01(subject, "split" if seed == 0 else f"split{seed}")
    return "train" if u < 0.6 else "val" if u < 0.72 else "test"


def build():
    paths = sorted(glob.glob(os.path.join(DATA, "lre", "*.json")))
    if not paths:
        raise FileNotFoundError(f"no LRE relation JSON files in {os.path.join(DATA, 'lre')}")
    facts = []
    for path in paths:
        with open(path, encoding="utf8") as f:
            d = json.load(f)
        rel = os.path.basename(path)[:-5]
        tmpl = d["prompt_templates"][0]
        seen, rows = set(), []
        for s in d["samples"]:
            if (s["subject"], s["object"]) not in seen:
                seen.add((s["subject"], s["object"]))
                rows.append(s)
        demos, objs = [], set()
        for s in sorted(rows, key=lambda s: u01(s["subject"], "demo")):
            if split_of(s["subject"]) == "train" and s["object"] not in objs and len(demos) < N_SHOT:
                demos.append(s)
                objs.add(s["object"])
        prefix = "".join(f"{tmpl.format(s['subject'])} {s['object']}.\n" for s in demos)
        demo_subj = {s["subject"] for s in demos}
        for s in rows:
            facts.append({"id": len(facts), "relation": rel, "template": tmpl, "prefix": prefix,
                          "subject": s["subject"], "object": s["object"], "demo": s["subject"] in demo_subj})
    with open(os.path.join(DATA, "facts.jsonl"), "w", encoding="utf8") as f:
        for x in facts:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(facts), "facts,", len({x["subject"] for x in facts}), "unique subjects,",
          sum(x["demo"] for x in facts), "demo facts")


def load():
    with open(os.path.join(DATA, "facts.jsonl"), encoding="utf8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    build()
