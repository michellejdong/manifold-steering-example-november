import sys, re, numpy as np, torch, time
import os; ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, AutoModelForCausalLM
from manifold_steering.concepts import CONCEPTS, build_prompts
from manifold_steering.hf_backend import HFBackend
from manifold_steering.experiment import run_task
words = set()
for name in ("weekdays", "letters"):
    for p, _, _ in build_prompts(CONCEPTS[name]):
        words |= set(re.findall(r"\w+|[^\w\s]", p))
    words |= set(CONCEPTS[name]["values"])
vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<eos>"] + sorted(words))}
tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
model = AutoModelForCausalLM.from_config(cfg)
be = HFBackend("tiny-random-qwen2", device="cpu", model=model, tokenizer=tok, batch_size=8)
for name in ("weekdays", "letters"):
    task = be.make_task(name)
    print(name, len(task.prompts), task.shape, task.meta["token_sets"][:3])
    t = time.time()
    res = run_task(be, task, layer=2, T=9, max_eval_per_class=1, log=print)
    print("ok", time.time() - t, {k: round(v["other_max"], 3) for k, v in res["metrics"].items()}, be._cache_ok)
