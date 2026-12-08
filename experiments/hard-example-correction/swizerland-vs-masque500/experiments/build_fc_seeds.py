#!/usr/bin/env python3
"""Kaggle scripts for fc_uniform_lr2e5 with different base-head seeds.

Only the seed of the base-head training changes (init + batch order); the data split, the
encoder and the correction seeds (SEED + repeat) stay as in the earlier runs, so base seed 42
reproduces the earlier fc_uniform_lr2e5 run.  Modes: baseline, uniform_finetune (paired control),
fc_uniform_lr2e5.

    python build_fc_seeds.py --seeds 43 44 45 46 47 [--out build] [--repeats 5]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from build_experiments import build

TAIL = 'if __name__ == "__main__":\n    main_unfreeze()\n'

OVERRIDE = '''UNFREEZE_MODE_FAMILY = {{"fc_uniform_lr2e5": "fc"}}
UNFREEZE_RUN_MODES = ("baseline", "uniform_finetune", "fc_uniform_lr2e5")
UNFREEZE_REPEATS = {{"uniform_finetune": {repeats}, "fc_uniform_lr2e5": {repeats}}}
UNFREEZE_BUDGET_HOURS = 2.5

# Only the base head's seed changes: initialisation and batch order of train_base.
BASE_SEED = {seed}
_train_base_original = train_base


def train_base(train_bundle, validation_bundle, device):  # noqa: F811
    global SEED
    saved = SEED
    SEED = BASE_SEED
    try:
        set_seed(BASE_SEED)
        return _train_base_original(train_bundle, validation_bundle, device)
    finally:
        SEED = saved


print("base head seed:", BASE_SEED, "| data split / correction seeds:", SEED, "+ repeat")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "build")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = build("exp_unfreeze")
    assert source.count(TAIL) == 1
    for seed in args.seeds:
        text = source.replace(TAIL, OVERRIDE.format(seed=seed, repeats=args.repeats) + TAIL)
        compile(text, f"fc_seed{seed}", "exec")
        path = args.out / f"exp_fc_seed{seed}.py"
        path.write_text(text, encoding="utf-8", newline="\n")
        print(path.name, len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
