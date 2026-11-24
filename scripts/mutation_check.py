"""Mutation checks for the critical guards.

Each mutant breaks one guard in a throwaway copy of ``src/`` and runs the test
suite against that copy. Every mutant must make at least one test fail; a
surviving mutant means that guard is not really tested.

Run from the repository root:  python scripts/mutation_check.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Mutant(NamedTuple):
    name: str
    path: str  # file to mutate, relative to the repository root
    old: str  # exact text that must occur once
    new: str  # replacement that breaks the guard


MUTANTS = [
    Mutant("tier 1 is never re-tiered", "src/heatnet/arbiter/retier.py",
           "if original_tier not in (2, 3):", "if original_tier not in (1, 2, 3):"),
    Mutant("tier 1 is never sent to the arbiter", "src/heatnet/arbiter/run.py",
           "        if tier not in (2, 3):\n            continue\n",
           "        if tier not in (1, 2, 3):\n            continue\n"),
    Mutant("provider errors become a safe default", "src/heatnet/arbiter/run.py",
           "    except Exception as exc:", "    except ZeroDivisionError as exc:"),
    Mutant("unparseable replies become a safe default", "src/heatnet/arbiter/parse.py",
           "    return dict(SAFE_DEFAULT)\n", '    return {**SAFE_DEFAULT, "channels_coherent": "yes"}\n'),
    Mutant("fallback verdicts are counted in the report", "src/heatnet/arbiter/run.py",
           '"fallback_verdicts": sum(is_fallback(r["verdict"]) for r in records),', '"fallback_verdicts": 0,'),
    Mutant("promotion needs confidence >= 2", "src/heatnet/arbiter/retier.py",
           "and conf >= 2:", "and conf >= 1:"),
    Mutant("2-of-3 channel agreement", "src/heatnet/pipeline.py",
           "agreed_mask = votes >= cfg.min_agreement", "agreed_mask = votes >= 1"),
    Mutant("gaps are deseasoned on an hourly grid", "src/heatnet/pipeline.py",
           'times = df["date"] if "date" in df.columns else None', "times = None"),
    Mutant("a forecast fold trains only on the past", "src/heatnet/forecast/backtest.py",
           "train = df.iloc[origin - cfg.train_hours + 1 : origin + 1]",
           "train = df.iloc[origin - cfg.train_hours + 1 : origin + 1 + h]"),
    Mutant("merge-gap boundary", "src/heatnet/intervals.py",
           "if s <= out[-1][1] + gap:", "if s <= out[-1][1] + gap + 1:"),
    Mutant("physics temp_diff check is strict", "src/heatnet/physics.py",
           "(td < cfg.temp_diff_tol)", "(td <= cfg.temp_diff_tol)"),
]


def run_mutant(mutant: Mutant) -> tuple[bool, str]:
    """Apply one mutant in a temp copy; return (killed, first failing test)."""
    tmp = tempfile.mkdtemp(prefix="mutant_")
    try:
        for folder in ("src", "tests", "data"):
            shutil.copytree(os.path.join(REPO, folder), os.path.join(tmp, folder))
        shutil.copy(os.path.join(REPO, ".env.example"), tmp)

        target = os.path.join(tmp, mutant.path)
        with open(target, encoding="utf-8") as fh:
            text = fh.read()
        if text.count(mutant.old) != 1:
            raise RuntimeError(f"anchor for {mutant.name!r} not found exactly once in {mutant.path}")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(text.replace(mutant.old, mutant.new))

        env = {**os.environ, "PYTHONPATH": os.path.join(tmp, "src")}
        which = subprocess.run([sys.executable, "-c", "import heatnet; print(heatnet.__file__)"],
                               env=env, cwd=tmp, capture_output=True, text=True)
        if not which.stdout.strip().startswith(tmp):
            raise RuntimeError(f"the mutated copy was not imported: {which.stdout.strip()}")

        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"],
                                env=env, cwd=tmp, capture_output=True, text=True)
        failing = next((line for line in result.stdout.splitlines() if line.startswith("FAILED")), "")
        return result.returncode != 0, failing
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    survivors = 0
    for mutant in MUTANTS:
        killed, failing = run_mutant(mutant)
        survivors += not killed
        print(f"{'KILLED  ' if killed else 'SURVIVED'} {mutant.name}  {failing[:110]}", flush=True)
    print(f"\n{len(MUTANTS) - survivors}/{len(MUTANTS)} mutants killed")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
