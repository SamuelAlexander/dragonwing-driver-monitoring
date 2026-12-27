# A made-up driver looks down at a phone for 3.6 s, 6 s in all. Layout only: layout.sh phone.py OUT
# Take 2: the phone is low in front of him, over the wheel, its screen turned up to his face. His eyes aim at a point on the screen and move along its lines.
DUR = 6.0
WHO = "phone"; DOWN, UP = 1.45, 5.2                        # the head has arrived at the phone; it starts to come up again
exec(compile((SCENE.parent / "car.py").read_text(), "car.py", "exec"), globals())
events += [dict(name="head_down", who="driver", t=DOWN), dict(name="head_up", who="driver", t=UP)]
PW, PH = .074, .155                                       # the phone, in meters
AT, TILT, TURN = V((-.055, -.280, 1.000)), 28, -8         # where it is held; its top leans away from him; turned a little to his face


def step(t):
    k = mj(t, 1.0, DOWN) * (1 - mj(t, UP, UP + .45)); e = mj(t, .92, 1.22) * (1 - mj(t, UP - .04, UP + .25)); a = 2 * math.sin(1.3 * t); sway = common(t, a)       # e: the eyes go a little before the head
    blink = max([0] + [1 - abs(t - x) / .09 for x in (.5, 3.1, 5.5)])
    r = mj(t, .40, 1.15); p = V((-.10, -.24, .80)).lerp(AT, r) + sway + V((0, 0, .002 * math.sin(6 * t)))
    tip = Quaternion((0, 0, 1), math.radians(TURN)) @ Quaternion((1, 0, 0), math.radians(TILT)); ph.location = p; ph.rotation_quaternion = tip
    line = (t * 1.6) % 1; spot = p + tip @ V((.018 * (1 - 2 * min(line / .85, (1 - line) / .15)), .00425, .030 - .010 * (t - DOWN)))        # he reads: along a line, back, a little lower
    L = head(30 * k, .8 * math.sin(.9 * t) - 5 * k, -2 * k, min(1, max(.06 + .16 * e, blink)), (spot, e), 0, sway * 1.5)
    n = tip @ V((0, 1, 0)); hit = {}
    for s, (c, d, dn, lf) in L.items():                   # where each eye's line of sight meets the screen, in the phone's own frame
        c, d = V(c), V(d); u = (p + n * .00425 - c).dot(n) / d.dot(n); q = tip.inverted() @ (c + d * u - p)
        hit[s] = dict(x=round(q.x, 4), z=round(q.z, 4), facing=round(math.degrees(math.acos(max(-1, min(1, -d.dot(n))))), 1), eye_down=round(dn, 1), eye_left=round(lf, 1))
    for i, o in enumerate(lens): o.location = p + tip @ V((.022, -.006, .060 - .022 * i)); o.rotation_quaternion = tip @ Quaternion((1, 0, 0), math.pi / 2)
    hold = rim(38, a); hands = {"L": hold + V((.045, .125, -.055)), "R": p + tip @ V((-.092, -.020, -.066))}
    arms(sway, hands, {"L": hold - hands["L"] + V((0, 0, .03)), "R": tip @ V((.90, 0, .44))}, {"L": "pinch", "R": "flat"})
    X = (tip @ V((.90, 0, .44))).normalized(); Z = tip @ V((0, -1, 0)); fig.hand["R", "flat"].rotation_quaternion = Matrix((X, Z.cross(X), Z)).transposed().to_quaternion()      # palm on its back
    return dict(nod=round(30 * k, 2), phone=[round(v, 3) for v in p], gaze=hit)
