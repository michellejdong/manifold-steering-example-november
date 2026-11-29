"""Hugging Face backend: any open-weight causal LM (Qwen, DeepSeek distills, Mistral, Llama, Gemma...)."""
import copy
import numpy as np
import torch
from .backends import TaskData
from .concepts import CONCEPTS, build_prompts


def _decoder_layers(model):
    for path in ("model.layers", "transformer.h", "model.decoder.layers", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not locate decoder layers")


class HFBackend:
    def __init__(self, model_name, device=None, dtype=None, batch_size=16, log=print, model=None, tokenizer=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float32 if device == "cpu" else torch.float16
        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = model or AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(device).eval()
        self.device, self.name, self.bs, self.log = device, model_name, batch_size, log
        self.layers = _decoder_layers(self.model)
        self.n_layers = len(self.layers)
        self._cache_ok = None
        self._prefix = {}

    # ----------------------------- tasks -----------------------------------
    def _first_new_token(self, prompt, cont):
        a = self.tok(prompt, add_special_tokens=True)["input_ids"]
        b = self.tok(prompt + cont, add_special_tokens=True)["input_ids"]
        return b[len(a)] if len(b) > len(a) and b[: len(a)] == a else None

    def make_task(self, name):
        spec = CONCEPTS[name]
        items = build_prompts(spec)
        probe = items[0][0]
        sets = []
        for v in spec["values"]:
            ids = {self._first_new_token(probe, " " + v), self._first_new_token(probe, " " + v.capitalize()),
                   self._first_new_token(probe, " " + v.lower())}
            sets.append({i for i in ids if i is not None})
        main = [self._first_new_token(probe, " " + v) for v in spec["values"]]
        if None in main or len(set(main)) < len(main):
            self.log(f"[skip] {name}: answer values do not have distinct first tokens for this tokenizer")
            return None
        for i in range(len(sets)):                      # drop variant ids shared between classes
            others = set().union(*[s for j, s in enumerate(sets) if j != i])
            sets[i] = (sets[i] - others) | {main[i]}
        n_tpl = len(spec["templates"])
        cls = np.array([c for _, c, _ in items])
        held = np.array([t == n_tpl - 1 for _, _, t in items])
        used = sorted(set(cls.tolist()))                # a line task never yields its first values
        remap = {c: j for j, c in enumerate(used)}
        cls = np.array([remap[c] for c in cls])
        return TaskData(name, spec["label"], spec["geometry"], (len(used),), (spec["geometry"] == "circle",),
                        [spec["values"][c] for c in used], cls, held, prompts=[p for p, _, _ in items],
                        meta={"token_sets": [sorted(sets[c]) for c in used]})

    # ----------------------------- forward ---------------------------------
    def _probs(self, logits, task):
        p = torch.softmax(logits.float(), -1)
        pc = torch.stack([p[:, ids].sum(-1) for ids in task.meta["token_sets"]], -1)
        return torch.cat([pc, (1 - pc.sum(-1, keepdim=True)).clamp(min=0)], -1).cpu().numpy()

    @torch.no_grad()
    def collect(self, task, layer):
        """One pass over the prompts captures every layer; later calls are free."""
        if getattr(self, "_acts", None) is None or self._acts[0] != task.name:
            store, H, P = {}, [[] for _ in self.layers], []
            hooks = [self.layers[l].register_forward_hook(
                lambda mod, inp, out, l=l: store.__setitem__(l, (out[0] if isinstance(out, tuple) else out)[:, -1, :].detach()))
                for l in range(self.n_layers)]
            try:
                for i in range(0, len(task.prompts), self.bs):
                    enc = self.tok(task.prompts[i:i + self.bs], return_tensors="pt", padding=True).to(self.device)
                    logits = self.model(**enc).logits[:, -1, :]
                    for l in range(self.n_layers):
                        H[l].append(store[l].float().cpu().numpy())
                    P.append(self._probs(logits, task))
                    if i % (self.bs * 5) == 0:
                        self.log(f"  collect {task.name}: {i}/{len(task.prompts)}")
            finally:
                for h in hooks:
                    h.remove()
            self._acts = (task.name, [np.concatenate(h) for h in H], np.concatenate(P))
        return self._acts[1][layer], self._acts[2]

    def _cache_kw(self):
        import inspect
        params = inspect.signature(self.model.forward).parameters
        return "cache" if "cache" in params else "past_key_values"

    def _expand_cache(self, pkv, B):
        pkv = copy.deepcopy(pkv)
        if hasattr(pkv, "batch_repeat_interleave"):
            pkv.batch_repeat_interleave(B)
            return pkv
        return tuple(tuple(t.repeat_interleave(B, dim=0) for t in layer) for layer in pkv)

    @torch.no_grad()
    def _run_replaced(self, ids, layer, vecs, cached):
        """ids (1, L).  Replace the residual after block `layer` at the last token."""
        out_logits = []
        V = torch.tensor(vecs, device=self.device, dtype=next(self.model.parameters()).dtype)
        cur = {}

        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, -1, :] = cur["v"]
            return out

        kw = self._cache_kw()
        if cached:                                       # prefix is computed before the hook exists
            key = tuple(ids[0].tolist())
            if key not in self._prefix:
                out = self.model(ids[:, :-1], use_cache=True)
                pk = getattr(out, "cache", None)
                self._prefix = {key: pk if pk is not None else out.past_key_values}
        step = self.bs * (4 if cached else 1)
        handle = self.layers[layer].register_forward_hook(hook)
        try:
            for i in range(0, len(V), step):
                cur["v"] = V[i:i + step]
                B = len(cur["v"])
                if cached:
                    pkv = self._expand_cache(self._prefix[key], B)
                    mask = torch.ones(B, ids.shape[1], dtype=torch.long, device=self.device)
                    logits = self.model(input_ids=ids[:, -1:].expand(B, 1), attention_mask=mask,
                                        use_cache=True, **{kw: pkv}).logits[:, -1, :]
                else:
                    logits = self.model(input_ids=ids.expand(B, -1)).logits[:, -1, :]
                out_logits.append(logits)
        finally:
            handle.remove()
        return torch.cat(out_logits)

    @torch.no_grad()
    def steer(self, task, i, layer, vecs):
        ids = self.tok(task.prompts[i], return_tensors="pt")["input_ids"].to(self.device)
        if self._cache_ok is None:                       # one-time self-test of the fast path
            try:
                a = self._probs(self._run_replaced(ids, layer, vecs[:4], True), task)
                b = self._probs(self._run_replaced(ids, layer, vecs[:4], False), task)
                self._cache_ok = bool(np.abs(a - b).max() < 2e-3)
            except Exception as e:                       # noqa
                self.log(f"  prefix cache unavailable ({type(e).__name__}); using full forwards")
                self._cache_ok = False
            self.log(f"  prefix-cache fast path: {'on' if self._cache_ok else 'off'}")
        return self._probs(self._run_replaced(ids, layer, vecs, self._cache_ok), task)
