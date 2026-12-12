"""Count words in +-W word windows around exact, case-sensitive subject-string mentions in English Wikipedia
(wikimedia/wikipedia 20231101.en). One output per parquet shard (resumable). Status in runs/text_counts/.
"""
import argparse
import glob
import json
import os
import re
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from facts import DATA, ROOT, load

W = 10
CAP = 1000  # mentions per subject per shard
OUT = os.path.join(DATA, "text_counts")
RUN = os.path.join(ROOT, "runs", "text_counts")
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_A = None


def _shards(shards_dir):
    if shards_dir is None:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download("wikimedia/wikipedia", repo_type="dataset",
                                     revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa", local_files_only=True)
        shards_dir = os.path.join(snapshot, "20231101.en")
    paths = sorted(glob.glob(os.path.join(shards_dir, "*.parquet")))
    if not paths:
        raise FileNotFoundError(f"no Wikipedia parquet shards in {shards_dir}")
    return paths


def subjects():
    return sorted({f["subject"] for f in load()})


def init():
    global _A
    import ahocorasick
    _A = ahocorasick.Automaton()
    for i, s in enumerate(subjects()):
        _A.add_word(s, (i, len(s)))
    _A.make_automaton()


def shard(path):
    import pyarrow.parquet as pq
    name = os.path.basename(path).replace(".parquet", "")
    out = os.path.join(OUT, name + ".npz")
    if os.path.exists(out):
        return name, 0
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cnt, seen = Counter(), Counter()
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
        for text in batch.column(0).to_pylist():
            n = len(text)
            for end, (sid, ln) in _A.iter(text):
                st = end - ln + 1
                if (st > 0 and text[st - 1].isalnum()) or (end + 1 < n and text[end + 1].isalnum()):
                    continue
                if seen[sid] >= CAP:
                    continue
                seen[sid] += 1
                left = WORD.findall(text[max(0, st - 12 * W):st])[-W:]
                right = WORD.findall(text[end + 1:end + 1 + 12 * W])[:W]
                for w in left + right:
                    cnt[(sid, w.lower())] += 1
    keys = list(cnt)
    tmp = out + ".tmp.npz"
    np.savez(tmp, sid=np.array([k[0] for k in keys], dtype=np.int32), word=np.array([k[1] for k in keys]),
             count=np.array([cnt[k] for k in keys], dtype=np.int32),
             mentions=np.array([seen[i] for i in range(len(subjects()))], dtype=np.int32))
    os.replace(tmp, out)
    return name, time.time() - t0


def main(workers, shards):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RUN, exist_ok=True)
    done = 0
    total = len(shards)
    with Pool(workers, initializer=init) as pool:
        for name, dt in pool.imap_unordered(shard, shards):
            done += 1
            line = f"{time.strftime('%H:%M:%S')} {name} {dt:.0f}s ({done}/{total})"
            print(line, flush=True)
            open(os.path.join(RUN, "log.txt"), "a").write(line + "\n")
            json.dump({"phase": "counting", "done": done, "total": total,
                       "heartbeat": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(RUN, "status.json"), "w"))
    json.dump({"phase": "completed", "done": done, "total": total,
               "heartbeat": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(RUN, "status.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workers", nargs="?", default="4", help="worker count or 'smoke' for the first shard")
    ap.add_argument("--shards-dir", help="directory with the parquet shards; defaults to the pinned Hub snapshot")
    args = ap.parse_args()
    if args.workers != "smoke" and (not args.workers.isdecimal() or int(args.workers) < 1):
        ap.error("workers must be a positive integer or 'smoke'")
    shards = _shards(args.shards_dir)
    if args.workers == "smoke":
        init()
        print(shard(shards[0]))
    else:
        if len(shards) != 41:
            ap.error(f"expected all 41 Wikipedia parquet shards, found {len(shards)}")
        main(int(args.workers), shards)
