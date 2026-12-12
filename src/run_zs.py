"""Zero-shot condition: pick the model pair with the largest jointly recalled, donor-covered universe and run the
ladder in both directions (static donors: text PPMI-SVD, link graph, Wikidata)."""
import itertools
import subprocess
import sys
from pathlib import Path

from experiment import eval_sets

STATICS = ["text_ppmi", "wiki_links", "kb"]


def main():
    pairs = itertools.combinations(["qwen", "smol", "falcon"], 2)
    best, size = max(((p, len(eval_sets(STATICS, p, "zeroshot")[1])) for p in pairs), key=lambda x: x[1])
    print("zero-shot pair", best, "universe", size, flush=True)
    experiment = Path(__file__).with_name("experiment.py")
    for r, d in (best, best[::-1]):
        subprocess.run([sys.executable, str(experiment), "--recipient", r, "--donor", d, "--mode", "zeroshot",
                        "--tag", "zs", "--statics", *STATICS, "--no-ablations", "--no-bare"], check=True)


if __name__ == "__main__":
    main()
