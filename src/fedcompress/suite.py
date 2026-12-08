from dataclasses import asdict
import itertools
import json
from pathlib import Path
from .config import Config
from .runner import run


def expand(path):
    spec = json.loads(Path(path).read_text())
    base = spec["base"]
    grid = spec["grid"]
    variants = spec["variants"]
    configs = []
    for combination in itertools.product(*grid.values()):
        fields = dict(zip(grid, combination))
        for partition in spec["partitions"]:
            for variant in variants:
                configs.append(Config(**(base | fields | partition | variant)))
    if len({c.identity() for c in configs}) != len(configs):
        raise ValueError("Experiment matrix contains duplicates")
    return configs


def suite(path, output, dry_run=False):
    configs = expand(path)
    print(f"Planned runs: {len(configs)}; total training rounds: {sum(c.rounds for c in configs)}", flush=True)
    if dry_run:
        for c in configs:
            print(c.identity(), c.dataset, c.partition, c.alpha, c.network, c.seed, c.variant)
        return
    for i,c in enumerate(configs, 1):
        p = Path(output)/c.identity()
        if (p/"summary.json").exists():
            print(f"[{i}/{len(configs)}] skip completed {p.name}", flush=True)
            continue
        print(f"[{i}/{len(configs)}] {c.variant} {c.dataset} {c.partition} {c.network} seed={c.seed}", flush=True)
        run(c, output)
