"""Atomic writes, deterministic worker init and the frozen-source code hash.

code_hash covers the shared library and tooling of this task (cli, data/*.py,
models, training, evaluation, runtime, scripts, tests) by relative path and
bytes; experiment subpackages stay outside the freeze, as before.
"""
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)



def code_hash():
    h = hashlib.sha256()
    paths = [ROOT / "cli.py"] if (ROOT / "cli.py").exists() else []
    for pkg in ("data", "models", "training", "evaluation", "runtime"):
        paths += [p for p in (ROOT / pkg).rglob("*.py")]
    paths += list((ROOT / "scripts").glob("*.py"))
    paths += list((ROOT / "tests").glob("*.py"))
    for path in sorted(set(paths)):
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def initialize_worker(threads):
    # PyTorch allows inter-op thread configuration only once per process.
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

