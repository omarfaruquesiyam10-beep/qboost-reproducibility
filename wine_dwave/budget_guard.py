#!/usr/bin/env python3
"""
D-Wave hybrid quota guard.

Hard-stops submissions before the monthly hybrid allowance crosses a cap, and
keeps a persistent ledger of real charged time so the estimate never drifts.

Status:   python budget_guard.py
Seed:     python budget_guard.py --seed 2573.4
Reset:    python budget_guard.py --reset            (start of a new quota month)
Set cap:  python budget_guard.py --allowance 3306.9 --cap 0.85

In a campaign:

    from budget_guard import guard, record, status

    guard(est_s=7.4)                       # raises BudgetExceeded if it would cross
    ss = sampler.sample_cqm(cqm, ...)
    record(ss)                             # books the real charge_time

Notes
-----
`charge_time` is what D-Wave bills; `run_time` and wall clock are not the same
thing and must not be used here. Units are microseconds in sampleset.info.
"""

import argparse
import json
import os
from pathlib import Path

LEDGER = Path(os.environ.get("DWAVE_LEDGER", Path.home() / ".dwave_budget.json"))

DEFAULTS = {
    "allowance_s": 3306.9,   # monthly hybrid allowance; VERIFY on the Leap page
    "cap_frac": 0.85,        # never exceed this fraction
    "spent_s": 0.0,
    "calls": 0,
    "est_calls": 0,          # calls booked from an estimate (no charge_time returned)
}


class BudgetExceeded(RuntimeError):
    pass


def _load():
    if LEDGER.exists():
        d = dict(DEFAULTS)
        d.update(json.loads(LEDGER.read_text()))
        return d
    return dict(DEFAULTS)


def _save(d):
    LEDGER.write_text(json.dumps(d, indent=2))


def remaining_s():
    d = _load()
    return d["allowance_s"] * d["cap_frac"] - d["spent_s"]


def guard(est_s=7.4):
    """Raise before submitting if this call would cross the cap."""
    d = _load()
    limit = d["allowance_s"] * d["cap_frac"]
    if d["spent_s"] + est_s > limit:
        raise BudgetExceeded(
            f"STOP: {d['spent_s']:.1f}s spent of {limit:.1f}s cap "
            f"({100*d['spent_s']/d['allowance_s']:.2f}% of allowance); "
            f"a {est_s:.1f}s call would cross it. "
            f"{d['calls']} calls booked so far."
        )
    return d["spent_s"]


def record(sampleset=None, charge_s=None, est_s=7.4):
    """Book the real charged time. Falls back to est_s if the field is absent."""
    d = _load()
    if charge_s is None:
        info = getattr(sampleset, "info", {}) or {}
        raw = info.get("charge_time", info.get("qpu_access_time"))
        if raw is None:
            charge_s, estimated = est_s, True
        else:
            charge_s, estimated = raw / 1e6, False   # microseconds -> seconds
    else:
        estimated = False
    d["spent_s"] += charge_s
    d["calls"] += 1
    d["est_calls"] += int(estimated)
    _save(d)
    return charge_s


def status():
    d = _load()
    limit = d["allowance_s"] * d["cap_frac"]
    left = limit - d["spent_s"]
    print(f"ledger        {LEDGER}")
    print(f"allowance     {d['allowance_s']:8.1f} s")
    print(f"cap ({d['cap_frac']:.0%})     {limit:8.1f} s")
    print(f"spent         {d['spent_s']:8.1f} s   "
          f"({100*d['spent_s']/d['allowance_s']:5.2f}% of allowance)")
    print(f"remaining     {left:8.1f} s")
    print(f"calls booked  {d['calls']:8d}" +
          (f"   ({d['est_calls']} estimated, no charge_time)" if d["est_calls"] else ""))
    for label, est in (("CQM/BQM @ M=128", 7.4),):
        print(f"  -> ~{int(max(left,0)//est):4d} more calls at {est:.1f} s ({label})")
    if left <= 0:
        print("\n  BUDGET EXHAUSTED for this quota period.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=float, help="set spent_s to this value")
    ap.add_argument("--reset", action="store_true", help="zero the ledger (new quota month)")
    ap.add_argument("--allowance", type=float, help="monthly allowance in seconds")
    ap.add_argument("--cap", type=float, help="cap fraction, e.g. 0.85")
    a = ap.parse_args()

    d = _load()
    if a.reset:
        d["spent_s"], d["calls"], d["est_calls"] = 0.0, 0, 0
    if a.seed is not None:
        d["spent_s"] = a.seed
    if a.allowance is not None:
        d["allowance_s"] = a.allowance
    if a.cap is not None:
        d["cap_frac"] = a.cap
    _save(d)
    status()
