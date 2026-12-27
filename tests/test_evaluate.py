"""evaluate.py on hand-made labels and alerts."""
import csv, json, os, subprocess, sys

HERE = os.path.dirname(__file__)
SCRIPT = os.path.join(HERE, "..", "scripts", "evaluate.py")


def test_pass_late_miss_and_false(tmp_path):
    labels = tmp_path / "labels.csv"
    with open(labels, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "expect", "start_s", "back_s"])
        w.writerow(["ms1", "eyes_closed", "microsleep", "10.0", "12.5"])
        w.writerow(["ld1", "head_away", "long_distraction", "20.0", "25.0"])
        w.writerow(["ld2", "head_away", "long_distraction", "40.0", "45.0"])
        w.writerow(["ph1", "phone_ear", "phone", "60.0", "75.0"])
        w.writerow(["talk", "talk", "none", "80.0", "90.0"])
    events = tmp_path / "events.jsonl"
    evs = [("microsleep", 11.6), ("distraction", 23.5), ("unresponsive", 24.9),
           ("phone", 70.4), ("distraction", 85.0)]
    events.write_text("".join(json.dumps({"t": t, "kind": k, "level": 1}) + "\n" for k, t in evs))
    out = tmp_path / "eval.csv"
    subprocess.run([sys.executable, SCRIPT, str(labels), str(events), str(out)],
                       capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(open(out)))
    res = {(r["id"], r["alert"]): r["result"] for r in rows if r["id"]}
    assert res[("ms1", "microsleep")] == "pass"          # 1.6 s <= 1.5 + 0.2
    assert res[("ld1", "distraction")] == "late"         # 3.5 s > 3.0 + 0.2
    assert res[("ld2", "distraction")] == "miss"
    assert res[("ph1", "phone")] == "pass"               # 10.4 s within 10 +- 2
    falses = [r for r in rows if r["result"].startswith("false")]
    assert [r["fired_s"] for r in falses] == ["85.00"]   # unresponsive at 24.9 is an allowed escalation
