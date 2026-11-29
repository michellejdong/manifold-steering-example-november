"""usage: python train_toy.py STEPS [SEED] [--resume]   -> results/toy_s<SEED>.pt"""
import sys, os, torch
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
from manifold_steering.toy import train
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
os.makedirs("results", exist_ok=True)
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
seed = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else 0
train(f"results/toy_s{seed}.pt", steps=steps, seed=seed, resume="--resume" in sys.argv)
