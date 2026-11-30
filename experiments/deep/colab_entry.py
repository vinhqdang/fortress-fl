#!/usr/bin/env python3
"""
Colab entry point for fl_unlearn_torch.py.

Installs the VOUCH verifier from GitHub, reads the harness arguments and runs
fl_unlearn_torch.main(). Arguments come from, in order of precedence:

  1. the DEEP_ARGS environment variable (shell-quoted, e.g.
     DEEP_ARGS="--dataset femnist --real-twins --seeds 0 1 2");
  2. a deep_args.json file next to this script, either a list of strings or
     an object {"args": [...]}.

If no arguments are given at all, the default is --real-twins.
If --out is not given, the CSV is written to the working directory as
deep_<dataset>.csv, and the reveal record to deep_<dataset>_reveal.json. The harness file fl_unlearn_torch.py must sit next to this
script, or in the working directory.
"""

import importlib.util
import json
import os
import shlex
import subprocess
import sys

VOUCH_REPO = ("git+https://github.com/vinhqdang/VOUCH-Verifiable-Online-"
              "Unlearning-Certification-via-Hypothesis-betting.git")


def _script_dir() -> str:
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:  # executed through an interactive session
        return os.getcwd()


def _search_dirs():
    out = []
    for d in (_script_dir(), os.getcwd(), "/content"):
        if d not in out and os.path.isdir(d):
            out.append(d)
    return out


def load_args():
    env = os.environ.get("DEEP_ARGS", "").strip()
    if env:
        return shlex.split(env)
    for d in _search_dirs():
        cfg = os.path.join(d, "deep_args.json")
        if os.path.exists(cfg):
            with open(cfg) as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = data.get("args", [])
            return [str(x) for x in data]
    return ["--real-twins"]


def _pip(*packages: str) -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])


def main() -> int:
    if os.environ.get("DEEP_SKIP_VOUCH_INSTALL") != "1":
        _pip(VOUCH_REPO)
    if importlib.util.find_spec("h5py") is None:
        _pip("h5py")
    importlib.invalidate_caches()  # make freshly installed packages importable

    for d in _search_dirs():
        if os.path.exists(os.path.join(d, "fl_unlearn_torch.py")) and d not in sys.path:
            sys.path.insert(0, d)
    import fl_unlearn_torch

    args = load_args()
    if "--out" not in args:
        ds = "cifar10"
        if "--dataset" in args:
            ds = args[args.index("--dataset") + 1]
        args += ["--out", os.path.join(os.getcwd(), f"deep_{ds}.csv")]
    print("DEEP_ARGS ->", " ".join(args), flush=True)
    return fl_unlearn_torch.main(args)


if __name__ == "__main__":
    sys.exit(main())
