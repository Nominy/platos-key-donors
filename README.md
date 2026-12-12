# Plato’s Key from Corpus Statistics

**Vladyslav Sapkovych** · [Blog post](https://nafty.is-a.dev/posts/platos-key/) · [Preprint (PDF)](paper/main.pdf) · [Vectors and fitted maps](https://huggingface.co/Nafty/platos-key-donors) · [Benchmark and results](https://huggingface.co/datasets/Nafty/platos-key-benchmark) · [Reproduction guide](REPRODUCE.md)

Qwen reads “The capital city of Italy is” and answers **Rome**. Replace the hidden state at *Italy* with a mapped Wikipedia vector for *Canada* and it answers **Ottawa**. Ask for the largest city instead, use the same vector, and it answers **Toronto**.

Does the vector have to come from another language model? I counted words around mentions of each subject in Wikipedia, compressed the counts to 512 dimensions, and fit a rotation and scale on 1,960 facts. Qwen’s weights stayed frozen. Every test subject was held out, and both models could already answer the unmodified questions.

| Donor for Qwen2.5-3B | All 921 swaps | Answer seen in fitting (753) | Answer unseen (168) |
| --- | ---: | ---: | ---: |
| Wikipedia word counts | 59.1% | 67.9% | 19.6% |
| SmolLM3-3B hidden states | 60.7% | 67.6% | 29.8% |

“Seen” means the same answer occurred for the same relation in the fitting set. The pooled scores hide a gap on new answers. The [paper](paper/main.pdf) also reports relation averages, paired uncertainty, swapped controls, alternative donors and zero-shot prompts.

## Check the result without a GPU

In a fresh checkout with `huggingface_hub` installed, run these commands from the repository root:

```sh
hf download Nafty/platos-key-benchmark --repo-type dataset --local-dir . \
  --include 'data/facts.jsonl' 'data/llm*/**/recall.json' 'runs/*/*.json'
hf download Nafty/platos-key-donors --local-dir . --include 'data/donors/*.npz'
```

```python
import json
from pathlib import Path

run = json.loads(Path('runs/exp_qwen_main/results.json').read_text())
for donor in ('text_ppmi', 'llm_donor'):
    hits = run['test'][donor]['hits']
    print(donor, sum(hits), '/', len(hits))  # 544 / 921 and 559 / 921
```

- To rebuild the tables and figures, install the [pinned dependencies](requirements.txt) and run `python src/aggregate.py`. [Full instructions](REPRODUCE.md) cover the model runs and the source data behind each donor.
- To make a replacement key, try the [NumPy example](https://huggingface.co/Nafty/platos-key-donors#map-canada-into-qwens-layer-10). The release contains five donor tables and 38 validation-selected static maps, not new language model checkpoints.
- For all benchmark inputs, including the original relations, entity links, triples and graph arrays, replace the dataset command’s include list with `--include 'data/*' 'runs/*'`. Use a separate working directory for fresh inference: the scripts resume saved results.

## Citation and sources

Vladyslav Sapkovych. *Plato’s Key from Corpus Statistics: Gradient-Free Entity Vectors Rotate into an LLM’s Factual Keys.* Preprint, December 2026. [Citation metadata](CITATION.cff).

This study builds on [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) and the [LRE factual relations](https://github.com/evandez/relations).

## License

The code and its documentation are available under the [MIT License](LICENSE). This grant does not cover the preprint, figures, datasets or model artifacts. See the [dataset card](https://huggingface.co/datasets/Nafty/platos-key-benchmark) and [model card](https://huggingface.co/Nafty/platos-key-donors) for sources and terms.

**Built with Qwen.** The Falcon experiment is built using artificial intelligence technology from the Technology Innovation Institute.
