# Reproduce the results

Run commands from the repository root. Examples use Bash. Use Python 3.12 (the original runs used 3.12.10), a virtual environment, and Git for the Transformers commit pin in `requirements.txt`.

```sh
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
# Only for inference: install the appropriate CUDA wheel before requirements.
# The original environment used this PyTorch 2.9.1 + CUDA 13.0 build:
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

For report generation alone, omit the CUDA-wheel step. Caching, transfer, dark-memory recovery, and training-size ablations use a BF16-capable CUDA GPU. `HF_HOME` or `HF_HUB_CACHE` can point to a shared or larger Hugging Face cache; no project-specific cache location is required.

## Build the paper from the saved runs (no GPU)

Follow the README to put the public benchmark data (including the recall flags), five donor NPZs, and ten runs under `data/`, `data/donors/`, and `runs/` respectively. Keep the directory layout from the downloads. Neither model weights nor hidden-state arrays are needed for this path. The aggregate script uses the recall flags and donor coverage to reconstruct each run's training-answer vocabulary, and uses the saved per-swap hits, dark-memory counts, probe hits and training-size results for the reported comparisons.

```sh
python src/report.py exp_qwen_main > runs/report_qwen.md
python src/report.py exp_smol_main > runs/report_smol.md
python src/aggregate.py
(cd paper && latexmk -pdf main.tex)
```

The reports are optional. `aggregate.py` writes `paper/tables/*.tex`, `paper/figures/*.pdf`, and `paper/summary.json`. The PDF build requires a TeX installation with `latexmk`, pdfLaTeX, BibTeX, and the packages imported by `paper/main.tex` (e.g. TeX Live or MiKTeX with those packages installed).

## Rebuild the input data and static donors (optional)

Skip this section when using the prebuilt data and donors from the README. Use the released inputs for exact comparisons: the live Wikidata endpoint changes, and dated Wikipedia dump files may age out of mirrors.

1. **Facts.** Use the 26 relation JSON files from the original [LRE `data/factual` directory](https://github.com/evandez/relations/tree/main/data/factual) under `data/lre/`. The public benchmark includes the original input copies. `python src/facts.py` produces `data/facts.jsonl` (9,675 ordered facts, 8,523 subjects) with deterministic three-shot prefixes and demonstration flags. Fact order must match the recall flags, key arrays and saved swap IDs.
2. **Entity links and hyperlink graph.** Place `enwiki-20261201-{page,redirect,page_props,linktarget,pagelinks}.sql.gz` (five separate files) in `data/dumps/`; the original source was the [English Wikipedia 2026-12-01 dump](https://dumps.wikimedia.org/enwiki/20261201/). Run `python src/wikigraph.py link` for `data/entities.json`, then `python src/wikigraph.py graph` for `data/wiki/*.npy`, then `python src/donors.py graph` for `data/donors/wiki_links.npz`.
3. **Wikidata.** Use the released `data/kb_triples.jsonl` for the paper snapshot. To query current truthy item-valued statements for the linked QIDs instead, run `python src/donors.py kb_fetch` with no existing triples file; this uses the [Wikidata Query Service](https://query.wikidata.org/sparql). Run `python src/donors.py kb kb_nobench` to build both donor variants.
4. **Text.** Fetch the 41 English Wikipedia Parquet shards from [`wikimedia/wikipedia`, `20231101.en`](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en). `text_counts.py` checks the pinned local Hub snapshot by default; `--shards-dir` can point directly at equivalent local shards.

   ```sh
   hf download wikimedia/wikipedia --repo-type dataset \
     --revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa --include '20231101.en/*.parquet'
   python src/text_counts.py 4
   python src/donors.py text
   ```

5. **GloVe.** Use the Hugging Face [GloVe 6B 300d packaging](https://huggingface.co/sentence-transformers/average_word_embeddings_glove.6B.300d/tree/e5e8fec6971be8960cfaa853a77a6ddc62a265d7/0_WordEmbeddings) used in the original run:

   ```sh
   hf download sentence-transformers/average_word_embeddings_glove.6B.300d \
     --revision e5e8fec6971be8960cfaa853a77a6ddc62a265d7 \
     0_WordEmbeddings/model.safetensors 0_WordEmbeddings/whitespacetokenizer_config.json
   python src/donors.py glove
   ```

All five resulting `data/donors/*.npz` files contain `subjects` and `X` arrays. Wikipedia raw preparation is a separate large download and processing job, not required to reproduce the experiment from the released donor NPZs.

## Regenerate key caches and rerun inference

Use a separate working copy without the downloaded run directories if you want to recompute results: `experiment.py` and `trainsize.py` resume existing work by reading their saved JSON. You can keep the downloaded recall flags. `cache_llm.py` uses them as-is, so it only computes the missing arrays. Do not mix caches from a different fact order or model revision.

```sh
PROMPT_MODE=fewshot python src/cache_llm.py qwen smol falcon
PROMPT_MODE=zeroshot python src/cache_llm.py qwen smol falcon
```

In PowerShell set `$env:PROMPT_MODE` before each command. The first call writes `data/llm/<model>/keys.npy`, `keys_bare.npy` and `bare_subjects.json`; the second writes `data/llm_zs/<model>/keys.npy`. If `recall.json` is missing, the script also generates it. The model weights/tokenizers are fetched to the normal Hub cache unless already present. The scripts use `Qwen/Qwen2.5-3B` (`3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`), `HuggingFaceTB/SmolLM3-3B-Base` (`d78a42f79198603e614095753484a04c10c2b940`), and `tiiuae/Falcon3-3B-Base` (`092c29e3114ff551bd06b93b85424cdb525d227c`). The nine float16 key arrays alone occupy about 12 GiB. You do not need a public key-array cache: the commands above regenerate all of them. Different hardware and numerical libraries can affect token generation and close validation choices; use the released run files for the exact paper numbers.

**Main three-shot pair.** The explicit sweep is the original grid, not the current CLI auto-grid. The command combines the original main sweep and subsequent control/ridge passes.

```sh
statics=(text_ppmi wiki_links kb kb_nobench glove)
for r in qwen smol; do
  python src/experiment.py --recipient "$r" --tag main --statics "${statics[@]}" \
    --layers 2,4,6,8,10,12,14,16,18,20,22,24 --donor-layers 4,8,12,16,20,24 \
    --ks 128,256,512 --pca 16,64,256,512 --ridge
  python src/dark.py --recipient "$r" --tag main
done
python src/probe.py exp_qwen_main exp_smol_main
```

**Falcon cross-check and extra split seeds.** These conditions use the CLI auto layer grids and default dimensions (`256,512`).

```sh
python src/experiment.py --recipient falcon --donor qwen --tag xfalcon \
  --statics "${statics[@]}" --ridge --no-ablations
python src/experiment.py --recipient qwen --donor falcon --tag xfalcon \
  --statics "${statics[@]}" --ridge --no-ablations
python src/dark.py --recipient falcon --tag xfalcon
python src/dark.py --recipient qwen --tag xfalcon
python src/probe.py exp_falcon_xfalcon exp_qwen_xfalcon
for seed in 1 2; do
  for r in qwen smol; do
    python src/experiment.py --recipient "$r" --seed "$seed" --tag "seed$seed" \
      --statics text_ppmi wiki_links kb --no-ablations --no-bare
  done
done
```

**Zero-shot and training-size ablations.** `run_zs.py` picks the largest jointly recalled, donor-covered pair from the three models (Qwen/Falcon in the paper) and runs both directions with the three main static donors. `trainsize.py` uses draw 0 and keeps subjects intact when targeting 250 or 700 training facts; the plotted full-size point comes from `results.json`. The archived Qwen main run contains an extra 250-fact draw not used in the paper.

```sh
python src/run_zs.py
python src/trainsize.py exp_qwen_main 250 700
python src/trainsize.py exp_smol_main 250 700
```

These are the ten `runs/exp_*` conditions (two main, two Falcon three-shot, four extra split seeds, two zero-shot). After inference, use the same reporting and PDF commands above.

## Refit the published maps

With the key arrays and saved results in place, run `python src/export_maps.py runs/exp_qwen_main` or pass all ten run directories. This fits each static donor at the dimension and layer selected on validation, checks the swap IDs, and writes `data/maps/<run>/<donor>.npz`. It replaces any existing maps for those runs. You can instead use the [published maps and NumPy example](https://huggingface.co/Nafty/platos-key-donors) without any key caches.
