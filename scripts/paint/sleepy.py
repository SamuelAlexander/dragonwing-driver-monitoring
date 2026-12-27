# A made-up driver falls asleep for 2.7 s, 6 s in all. Layout only: layout.sh sleepy.py OUT
DUR = 6.0
WHO = "sleepy"; SHUT, OPEN = 2.2, 4.9                      # the lids have just closed; they snap open
exec(compile((SCENE.parent / "car.py").read_text(), "car.py", "exec"), globals())
events += [dict(name="eyes_closed", who="driver", t=SHUT), dict(name="eyes_open", who="driver", t=OPEN)]


def step(t):
    blink = max(0, 1 - abs(t - .75) / .09) + max(0, 1 - abs(t - 5.45) / .09)
    lidv = min(1, .10 + .45 * mj(t, 1.2, 1.7) * (1 - .5 * mj(t, 1.7, 1.9)) + .70 * mj(t, 1.95, SHUT)) * (1 - mj(t, OPEN - .12, OPEN + .04)); lidv = min(1, max(lidv, blink))
    wake = mj(t, OPEN - .15, OPEN + .15); a = 2 * math.sin(1.3 * t) * (1 - mj(t, 2, 2.6)) + 5 * mj(t, 2.6, 4.6) * (1 - wake)
    sway = common(t, a); slack = mj(t, 1.6, 3.4) * (1 - wake)
    head(2.5 * slack - 1.5 * wake * (1 - mj(t, 5.2, 5.8)), .8 * math.sin(.9 * t), 5 * slack, lidv, (3 * slack, 1.5 * math.sin(1.1 * t)), .8 * wake * (1 - mj(t, 5.3, 5.9)), sway * 1.5)
    hold = {"L": rim(38, a), "R": rim(142, a)}
    hands = {"L": hold["L"] + V((.045, .125, -.055)), "R": hold["R"] + V((-.045, .125, -.055))}
    arms(sway, hands, {s: hold[s] - hands[s] + V((0, 0, .03)) for s in "LR"}, {"L": "pinch", "R": "pinch"})
    return dict(lid=round(lidv, 3), nod=round(2.5 * slack, 2))
