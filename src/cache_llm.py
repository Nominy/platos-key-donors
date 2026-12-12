"""For each LLM: greedy recall on every fact and last-subject-token keys at every layer.

Resumable at (model, phase) granularity; writes runs/cache_llm/status.json.
"""
import argparse
import json
import os
import time

import numpy as np

from facts import DATA, ROOT, load
from lm import LM, MODELS, matches

RUN = os.path.join(ROOT, "runs", "cache_llm")
MODE = os.environ.get("PROMPT_MODE", "fewshot")  # fewshot (3 demonstrations) or zeroshot


def _write_json(path, value, *, ensure_ascii=True):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=ensure_ascii)
    os.replace(tmp, path)


def _write_keys(path, keys):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, keys)
    os.replace(tmp, path)


def status(**kw):
    os.makedirs(RUN, exist_ok=True)
    kw["heartbeat"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(os.path.join(RUN, "status.json"), kw)


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(RUN, "log.txt"), "a", encoding="utf8") as f:
        f.write(line + "\n")


def run(tag, facts):
    out = os.path.join(DATA, "llm" if MODE == "fewshot" else "llm_zs", tag)
    os.makedirs(out, exist_ok=True)
    rec_p, key_p, bare_p, subjects_p = (
        os.path.join(out, n) for n in ("recall.json", "keys.npy", "keys_bare.npy", "bare_subjects.json")
    )
    need_recall = not os.path.isfile(rec_p)
    need_keys = not os.path.isfile(key_p)
    need_bare = MODE == "fewshot" and not (os.path.isfile(bare_p) and os.path.isfile(subjects_p))
    if not (need_recall or need_keys or need_bare):
        log(f"{tag} already cached")
        return
    t = time.time()
    lm = LM(MODELS[tag])
    if need_recall:
        status(phase=f"{tag}:recall", done=0, total=len(facts))
        part_p = rec_p + ".partial"
        gens = []
        if os.path.isfile(part_p):
            with open(part_p, encoding="utf8") as f:
                gens = json.load(f)
        for i in range(len(gens), len(facts), 480):
            gens += lm.generate(facts[i:i + 480], bs=24)
            _write_json(part_p, gens)
            status(phase=f"{tag}:recall", done=len(gens), total=len(facts))
        ok = [matches(g, f["object"]) for g, f in zip(gens, facts)]
        _write_json(rec_p, {"gens": gens, "recall": ok})
        log(f"{tag} recall {sum(ok)}/{len(facts)} {time.time() - t:.0f}s")
    if need_keys:
        status(phase=f"{tag}:keys", done=0, total=len(facts))
        keys = lm.keys(facts)
        _write_keys(key_p, keys)
        log(f"{tag} keys {keys.shape} {time.time() - t:.0f}s")
        del keys
    if not need_bare:
        return
    # context-free keys: the subject after a neutral "Topic: " (no relation, no demonstrations; keeps the
    # subject off position 0, whose hidden state is the attention-sink outlier)
    subjects = sorted({f["subject"] for f in facts})
    status(phase=f"{tag}:bare_keys", done=0, total=len(subjects))
    bare = lm.keys([{"template": "Topic: {}", "subject": s} for s in subjects])
    _write_keys(bare_p, bare)
    _write_json(subjects_p, subjects, ensure_ascii=False)
    log(f"{tag} bare keys {bare.shape} {time.time() - t:.0f}s")


def main(tags):
    facts = load()
    if MODE == "zeroshot":
        for f in facts:
            f["prefix"] = ""
    for tag in tags:
        run(tag, facts)
    status(phase="completed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="*", metavar="MODEL", help=f"model tags (default: {', '.join(MODELS)})")
    args = ap.parse_args()
    if MODE not in ("fewshot", "zeroshot"):
        ap.error("PROMPT_MODE must be 'fewshot' or 'zeroshot'")
    for tag in args.models:
        if tag not in MODELS:
            ap.error(f"unknown model {tag!r}; choose from {', '.join(MODELS)}")
    main(args.models or MODELS)
