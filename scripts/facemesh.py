"""Decode facemap_3dmm's 265 output values into 68 landmarks and head pose (numpy only).

IMSDK's `lite-3dmm` post-processor does this decode too, but it emits 53 points (every
other entry of a 106-index list, not the 68-point iBUG layout) and quantizes nothing
extra, so the app takes the raw tensor and decodes it here. Ported from the gaze guide
(github.com/SamuelAlexander/dragonwing-gaze-attention), which ported it from Qualcomm AI
Hub's torch implementation, under its license:
Copyright 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
SPDX-License-Identifier: BSD-3-Clause (LICENSES/BSD-3-Clause-Qualcomm-AI-Hub-Models.txt)

The basis arrays (meanFace, shapeBasis, blendShape) are AI Hub assets; fetch them with
scripts/fetch_3dmm_basis.py into models/3dmm/.
"""

from __future__ import annotations

import os

import numpy as np

VERTEX_NUM, ALPHA_ID_SIZE, ALPHA_EXP_SIZE = 68, 219, 39

# iBUG-68 indices. 36-41 is the subject's right eye (image left), 42-47 the left eye.
RIGHT_EYE = list(range(36, 42))
LEFT_EYE = list(range(42, 48))
# Inner lip contour: 60 and 64 are the mouth corners, 61-63 top, 65-67 bottom.
INNER_LIP_TOP, INNER_LIP_BOTTOM, MOUTH_CORNERS = (61, 62, 63), (67, 66, 65), (60, 64)


class FaceMesh:
    def __init__(self, basis_dir: str):
        self.mean = np.load(os.path.join(basis_dir, "meanFace.npy")).reshape(3 * VERTEX_NUM, 1)
        self.basis_id = np.load(os.path.join(basis_dir, "shapeBasis.npy")).reshape(
            3 * VERTEX_NUM, ALPHA_ID_SIZE)
        self.basis_exp = np.load(os.path.join(basis_dir, "blendShape.npy")).reshape(
            3 * VERTEX_NUM, ALPHA_EXP_SIZE)

    def decode(self, params, box, size: int = 128):
        """265 values + face box (x0, y0, x1, y1) in pixels of the frame the crop came from.

        Returns (landmarks (68, 2) in frame pixels, (pitch, yaw, roll) in radians).
        The box must be the region the model was actually fed, resized to size x size.
        """
        p = np.asarray(params, dtype=np.float32).reshape(-1)
        alpha_id = p[0:219] * 3.0
        alpha_exp = p[219:258] * 0.5 + 0.5
        pitch, yaw, roll = p[258] * np.pi / 2, p[259] * np.pi / 2, p[260] * np.pi / 2
        tx, ty, tz = p[261] * 60.0, p[262] * 60.0, 500.0
        f = p[263] * 150.0 + 450.0

        # p_matrix flips y and z: the face basis is y-up, the image y-down.
        p_matrix = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
        cr, sr = np.cos(-roll), np.sin(-roll)
        roll_m = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        yaw_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        cp, sp = np.cos(-pitch), np.sin(-pitch)
        pitch_m = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        r = yaw_m @ (pitch_m @ (p_matrix @ roll_m))

        shape = (self.mean + self.basis_id @ alpha_id.reshape(ALPHA_ID_SIZE, 1)
                 + self.basis_exp @ alpha_exp.reshape(ALPHA_EXP_SIZE, 1)).reshape(VERTEX_NUM, 3)
        verts = shape @ r.T
        verts[:, 0] += tx
        verts[:, 1] += ty
        verts[:, 2] += tz
        lmk = verts[:, 0:2] * f / tz

        x0, y0, x1, y1 = box
        sx, sy_ = (x1 - x0) / size, (y1 - y0) / size
        lmk[:, 0] = (lmk[:, 0] + size / 2.0) * sx + x0
        lmk[:, 1] = (lmk[:, 1] + size / 2.0) * sy_ + y0
        return lmk, np.array([pitch, yaw, roll], dtype=np.float32)


def mouth_open_ratio(lmk: np.ndarray) -> float:
    """Inner-lip opening divided by mouth width: about 0 closed, 0.5 or more in a yawn."""
    gap = np.mean([np.linalg.norm(lmk[a] - lmk[b]) for a, b in zip(INNER_LIP_TOP, INNER_LIP_BOTTOM)])
    width = np.linalg.norm(lmk[MOUTH_CORNERS[0]] - lmk[MOUTH_CORNERS[1]])
    return float(gap / width) if width > 1e-6 else 0.0
