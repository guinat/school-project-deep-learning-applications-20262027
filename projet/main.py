"""Run from the repository root with uv run python -m projet.main."""

import json
from time import perf_counter

import torch
from threadpoolctl import threadpool_limits

from outils import tp_utils as tp
from projet import classification, detection, pumps


def main():
    if tp.MODE_TEST:
        raise RuntimeError("Unset TP_MODE_TEST to use real data and pretrained weights.")
    tp.fixer_graine(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with threadpool_limits(limits=1, user_api="blas"):
        for module in (classification, detection, pumps):
            start = perf_counter()
            results = module.run()
            path = tp.SORTIES / f"{module.__name__.split('.')[-1]}.json"
            path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"{path} ({perf_counter() - start:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
