"""Mutation checks for the critical guards.

Each mutant breaks one guard in a throwaway copy of ``src/`` and runs the test
suite against that copy. A mutant counts as killed only when pytest exits with
code 1 and reports at least one failed test. A surviving mutant means that
guard is not really tested; anything else (a collection or import error, a
crash, a timeout) is an ERROR, because it proves nothing about the tests. The
script exits non-zero unless every mutant is killed.

Run from the repository root:  python scripts/mutation_check.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_SECONDS = 900  # per mutant; the whole suite takes well under a minute
FAILED_COUNT = re.compile(r"\b(\d+) failed\b")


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
    Mutant("each fold uses the model refitted at or before its origin", "src/heatnet/forecast/backtest.py",
           "model = fitted[fold - fold % cfg.refit_every][0]", "model = fitted[max(fitted)][0]"),
    Mutant("the forecaster trains on the cleaned target", "src/heatnet/forecast/direct.py",
           "        if target_override is not None:\n", "        if False:\n"),
    Mutant("a missing confidence defaults to low", "src/heatnet/arbiter/parse.py",
           'conf = math.floor(float(obj.get("confidence_real_anomaly", 1)))',
           'conf = math.floor(float(obj.get("confidence_real_anomaly", 2)))'),
    Mutant("the visual threshold is relative to the mean score", "src/heatnet/vit4ts/scoring.py",
           "threshold = scores.mean() + k * scores.std()", "threshold = k * scores.std()"),
    Mutant("mass imbalance is checked in both directions", "src/heatnet/physics.py",
           "flag |= finite & (np.abs(mb - med) > cfg.mass_balance_z * scaled_mad)",
           "flag |= finite & ((mb - med) > cfg.mass_balance_z * scaled_mad)"),
]


def check_anchors(mutants: list[Mutant] = MUTANTS) -> None:
    """Fail before running anything if an anchor is missing, repeated or a no-op."""
    for m in mutants:
        with open(os.path.join(REPO, m.path), encoding="utf-8") as fh:
            count = fh.read().count(m.old)
        if count != 1:
            raise RuntimeError(f"anchor for {m.name!r} occurs {count} times in {m.path}, expected exactly once")
        if m.old == m.new:
            raise RuntimeError(f"mutant {m.name!r} does not change anything")


def classify(returncode: int, stdout: str) -> str:
    """KILLED only for a clean test failure: exit code 1 and at least one failed test
    in pytest's final summary line. Exit code 0 is SURVIVED; anything else is ERROR."""
    if returncode == 0:
        return "SURVIVED"
    lines = stdout.strip().splitlines()
    match = FAILED_COUNT.search(lines[-1]) if lines else None
    if returncode == 1 and match and int(match.group(1)) >= 1:
        return "KILLED"
    return "ERROR"


def run_mutant(mutant: Mutant) -> tuple[str, str]:
    """Apply one mutant in a temp copy; return (status, detail)."""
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

        try:
            result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"],
                                    env=env, cwd=tmp, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return "ERROR", f"timed out after {TIMEOUT_SECONDS} s"
        status = classify(result.returncode, result.stdout)
        if status == "KILLED":
            detail = next((line for line in result.stdout.splitlines() if line.startswith("FAILED")), "")
        else:
            last = (result.stdout.strip() or result.stderr.strip() or "no output").splitlines()[-1]
            detail = f"exit code {result.returncode}: {last}"
        return status, detail
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    check_anchors()
    statuses = []
    for mutant in MUTANTS:
        status, detail = run_mutant(mutant)
        statuses.append(status)
        print(f"{status:8s} {mutant.name}  {detail[:110]}", flush=True)
    killed = statuses.count("KILLED")
    print(f"\n{killed}/{len(MUTANTS)} mutants killed, {statuses.count('SURVIVED')} survived, "
          f"{statuses.count('ERROR')} errors")
    return 0 if killed == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main())
