"""eval_dmd's label reading on a hand-made OpenLABEL file (DMD's layout, no DMD data)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from eval_dmd import load_actions, per_frame


def test_actions_to_frames(tmp_path):
    doc = {"openlabel": {"actions": {
        "0": {"name": "eyes_state/open", "type": "eyes_state/open",
              "frame_intervals": [{"frame_start": 0, "frame_end": 4}, {"frame_start": 8, "frame_end": 9}]},
        "1": {"name": "eyes_state/close", "type": "eyes_state/close",
              "frame_intervals": [{"frame_start": 5, "frame_end": 7}]},
        "2": {"name": "driver_actions/phonecall_right", "type": "driver_actions/phonecall_right",
              "frame_intervals": [{"frame_start": 2, "frame_end": 3}]}}}}
    p = tmp_path / "ann.json"
    p.write_text(json.dumps(doc))
    acts = load_actions([str(p)])
    eyes = per_frame(acts, "eyes_state", 11)
    assert eyes == ["open"] * 5 + ["close"] * 3 + ["open"] * 2 + [None]
    act = per_frame(acts, "driver_actions", 5)
    assert act == [None, None, "phonecall_right", "phonecall_right", None]
