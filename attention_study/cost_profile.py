"""Coût : paramètres, FLOPs (torch.utils.flop_counter : conv/matmul uniquement), latence, mémoire pic."""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention_study.models import BASE_VARIANTS, build_from_tag, count_params   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(BASE_VARIANTS))
    ap.add_argument("--stages", nargs="+", type=int, default=[4])
    ap.add_argument("--n-classes", type=int, default=17)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device(a.device)
    x = torch.randn(1, 3, 224, 224, device=dev)
    tags = []
    for v in a.variants:
        tags += [v] if BASE_VARIANTS[v].kind == "none" else [f"{v}_L{s}" for s in a.stages]
    rows = []
    for tag in tags:
        net = build_from_tag(tag, a.n_classes, pretrained=False).to(dev).eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(x)
        with torch.no_grad():
            for _ in range(5):
                net(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(a.reps):
                net(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / a.reps * 1e3
        att = count_params(net.attn)
        rows.append(dict(tag=tag, params_total=count_params(net)["trainable"], params_attention=att["trainable"],
                         attention_buffers=att["buffers"], gflops=round(fc.get_total_flops() / 1e9, 3),
                         latency_ms_bs1=round(ms, 2),
                         peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev.type == "cuda" else None))
        del net
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
