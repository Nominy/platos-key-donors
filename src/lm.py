"""Frozen causal LM wrapper: prompt building, recall check, key extraction, hidden-state swap."""
import re
import time
import unicodedata

import numpy as np
import torch

MODELS = {"qwen": "Qwen/Qwen2.5-3B", "smol": "HuggingFaceTB/SmolLM3-3B-Base", "falcon": "tiiuae/Falcon3-3B-Base"}
MODEL_REVISIONS = {
    MODELS["qwen"]: "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
    MODELS["smol"]: "d78a42f79198603e614095753484a04c10c2b940",
    MODELS["falcon"]: "092c29e3114ff551bd06b93b85424cdb525d227c",
}


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def matches(gen, answer):
    g, a = norm(gen), norm(answer)
    return bool(a) and (g == a or g.startswith(a + " "))


class LM:
    def __init__(self, name, dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        revision = MODEL_REVISIONS.get(name)
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, device_map="cuda").eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.d = self.model.config.hidden_size

    def encode(self, fact):
        """Token ids of the prompt and index of the last subject token (in the query, after the prefix)."""
        tmpl, subj, prefix = fact["template"], fact["subject"], fact.get("prefix", "")
        i = len(prefix) + tmpl.index("{}")
        prompt = prefix + tmpl.format(subj)
        ids = self.tok(prompt, add_special_tokens=True)["input_ids"]
        pre = self.tok(prompt[:i + len(subj)], add_special_tokens=True)["input_ids"]
        if ids[:len(pre)] != pre:  # boundary merge: fall back to char offsets
            enc = self.tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
            end = i + len(subj)
            pos = max(k for k, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > a)
            return ids, pos
        return ids, len(pre) - 1

    def _batch(self, facts):
        enc = [self.encode(f) for f in facts]
        L = max(len(ids) for ids, _ in enc)
        pad = self.tok.pad_token_id
        input_ids = torch.full((len(enc), L), pad, dtype=torch.long)
        mask = torch.zeros((len(enc), L), dtype=torch.long)
        pos = []
        for b, (ids, p) in enumerate(enc):
            off = L - len(ids)
            input_ids[b, off:] = torch.tensor(ids)
            mask[b, off:] = 1
            pos.append(off + p)
        return input_ids.cuda(), mask.cuda(), torch.tensor(pos).cuda()

    def _retry(self, fn, facts, bs, **kw):
        """Run fn in chunks of bs; on CUDA OOM (other GPU tenants), free cache, wait, halve the chunk."""
        out = []
        i = 0
        while i < len(facts):
            try:
                out.append(fn(facts[i:i + bs], i, **kw))
                i += bs
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e) or bs == 1:
                    raise
                torch.cuda.empty_cache()
                time.sleep(10)
                bs = max(1, bs // 2)
        return out

    @torch.no_grad()
    def keys(self, facts, bs=32):
        """Hidden states at the last subject token for every layer: [N, n_layers+1, d] float16."""
        def run(chunk, i):
            ids, mask, pos = self._batch(chunk)
            hs = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            ar = torch.arange(len(pos), device=pos.device)
            return torch.stack([h[ar, pos] for h in hs], 1).float().cpu().numpy().astype(np.float16)
        return np.concatenate(self._retry(run, facts, bs))

    @torch.no_grad()
    def generate(self, facts, layer=None, vectors=None, bs=48, max_new=10):
        """Greedy continuations. If layer/vectors given, replace hidden state `layer` (output of
        decoder block layer-1) at the last subject token with vectors[i] during the prompt pass."""
        def run(chunk, i):
            ids, mask, pos = self._batch(chunk)
            handle = None
            if layer is not None:
                vec = torch.as_tensor(np.asarray(vectors[i:i + len(chunk)]), dtype=self.model.dtype, device="cuda")
                ar = torch.arange(len(chunk), device="cuda")

                def hook(mod, args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    if h.shape[1] > 1:  # prompt pass only
                        h[ar, pos] = vec
                    return output

                handle = self.layers[layer - 1].register_forward_hook(hook)
            try:
                g = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                                        pad_token_id=self.tok.pad_token_id)
            finally:
                if handle is not None:
                    handle.remove()
            return self.tok.batch_decode(g[:, ids.shape[1]:], skip_special_tokens=True)
        return [s for part in self._retry(run, facts, bs) for s in part]
