#!/usr/bin/env python3
"""The NPU and CPU runs of one clip (results/bench/diff_npu.csv, diff_cpu.csv) through the
decision rules: eye-closed frames after the rules' median, frames where the two differ, alerts.
It replays them twice, with driver_state.py as of 1d42151 (9 Dec, before the head-pose gates of
4f12617 and 3386332) and with today's, both with calib_s=2 as in the benchmark.

    .venv/bin/python scripts/rule_diff.py > results/bench/rule_diff.log
"""
from __future__ import annotations

import csv
import importlib.util
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from replay import signals   # noqa: E402


def load(rev):
    if rev is None:
        path = os.path.join(HERE, "driver_state.py")
    else:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{rev}:scripts/driver_state.py"],
                             capture_output=True, text=True, check=True).stdout
        path = os.path.join(tempfile.mkdtemp(), "driver_state.py")
        open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(f"ds_{rev or 'now'}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                      # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def run(ds, backend):
    cfg = ds.Config()
    cfg.calib_s = 2.0
    fields = set(ds.Signals.__dataclass_fields__)
    m, closed, alerts = ds.DriverMonitor(cfg), [], []
    for row in csv.DictReader(open(os.path.join(ROOT, "results", "bench", f"diff_{backend}.csv"))):
        sig = signals(row)                            # today's fields, cut to the ones that version takes
        st = m.update(ds.Signals(**{k: v for k, v in vars(sig).items() if k in fields}))
        closed.append(int(st.eyes_closed))
        alerts += [(a, round(st.t, 2)) for a in st.alerts if not any(a == b for b, _ in alerts)]
    return closed, alerts


for rev, name in (("1d42151", "rules of 9 Dec (1d42151, before the head-pose gates)"), (None, "today's rules")):
    ds = load(rev)
    (cn, an), (cc, ac) = run(ds, "npu"), run(ds, "cpu")
    print(f"# {name}, calib_s=2")
    print(f"NPU: eyes_closed frames {sum(cn)}, alerts {an}")
    print(f"CPU: eyes_closed frames {sum(cc)}, alerts {ac}")
    print(f"eyes_closed {sum(a != b for a, b in zip(cn, cc))} of {len(cn)} frames differ")
