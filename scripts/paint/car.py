"""The car and its driver as plain figures, for layout.py (synthetic-footage skill). sleepy.py and phone.py set WHO and DUR and run this.

The driver faces -y, the camera stands on the dashboard behind the wheel and looks at the face from a little below, like a production driver camera.
The head is a MakeHuman head (CC0) moved without a rig: nod, turn and tilt fade out down the neck; each eyelid closes on its own shape.
LOOK=skin gives the same scene with MakeHuman's skin: only for the free gate (the app needs a face), never for the video model.
"""
import importlib, os
import numpy as np
LOOK = os.environ.get("LOOK", "plain"); SKIN = LOOK == "skin"
PKG = "bl_ext.user_default.mpfb"
import addon_utils; addon_utils.enable(PKG, default_set=True)
HS = importlib.import_module(PKG + ".services.humanservice").HumanService
TS = importlib.import_module(PKG + ".services.targetservice").TargetService
UD = importlib.import_module(PKG + ".services.locationservice").LocationService.get_user_data()
TG = os.path.join(os.path.dirname(importlib.import_module(PKG).__file__), "data", "targets", "expression", "units", "caucasian")

W_ = dict(sleepy=dict(sex=0.0, age=.60, shirt=(.80, .45, .15), face=(.93, .62, .45), hair="ponytail01", brow="eyebrow001", skin="middleage_caucasian_female", hairc=(.16, .09, .06), build=.93),
          phone=dict(sex=1.0, age=.56, shirt=(.15, .35, .85), face=(.72, .48, .36), hair="short04", brow="eyebrow006", skin="young_asian_male", hairc=(.05, .05, .06), build=1.08))[WHO]
NECK = V((0, .03, 1.075)); HEAD = V((0, 0, 1.24))       # where the neck starts, about where the face is

# ---- the head
body = HS.create_human(scale=0.1, macro_detail_dict=dict(gender=W_["sex"], age=W_["age"], muscle=.5, weight=.5, proportions=.7, height=.5, cupsize=.5, firmness=.5, race=dict(asian=.5, caucasian=.4, african=.1)))
for m in list(body.modifiers): body.modifiers.remove(m)
lids = {s: TS.load_target(body, f"{TG}/eye-{n}-closure.target.gz", weight=0.0, name="lid" + s) for s, n in (("L", "left"), ("R", "right"))}
wide = [TS.load_target(body, f"{TG}/eye-{n}-opened-up.target.gz", weight=0.0, name="wide" + n) for n in ("left", "right")]


def shape(o):
    dg = bpy.context.evaluated_depsgraph_get(); dg.update(); e = o.evaluated_get(dg); me = e.to_mesh(); a = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", a); e.to_mesh_clear()
    a = a.reshape(-1, 3); mw = np.array(o.matrix_world); return a @ mw[:3, :3].T + mw[:3, 3]


rest = shape(body); lid = {}
for s in "LR":
    lids[s].value = 1; lid[s] = shape(body) - rest; lids[s].value = 0
for k in wide: k.value = 1
wid = shape(body) - rest
for k in wide: k.value = 0
grp = {g.name: g.index for g in body.vertex_groups}
def of(name): i = grp[name]; return np.array([any(g.group == i for g in v.groups) for v in body.data.vertices])
isb = of("body"); lash = of("helper-l-eyelashes-1") | of("helper-l-eyelashes-2") | of("helper-r-eyelashes-1") | of("helper-r-eyelashes-2")
jc = lambda n: rest[of(n)].mean(0)                       # noqa: E731
j_neck, j_head, eyeL, eyeR = jc("joint-neck"), jc("joint-head"), jc("joint-l-eye"), jc("joint-r-eye")
print("joints", j_neck, j_head, eyeL, eyeR)
if SKIN: HS.set_character_skin(f"{UD}/skins/{W_['skin']}/{W_['skin']}.mhmat", body)
parts = []


def part(name, src, co, keep, col, extra=None, material=None):
    """A copy of the faces whose corners are all kept. co: resting world places; extra: {lid name: shift}."""
    idx = np.nonzero(keep)[0]; new = -np.ones(len(keep), int); new[idx] = range(len(idx))
    fs = [p for p in src.data.polygons if all(keep[v] for v in p.vertices)]
    me = bpy.data.meshes.new(name); me.from_pydata(co[idx].tolist(), [], [[int(new[v]) for v in p.vertices] for p in fs]); me.materials.append(material or mat("m_" + name, col))
    if src.data.uv_layers.active:
        u0 = src.data.uv_layers.active.data; uv = me.uv_layers.new(); i = 0
        for p in fs:
            for l in p.loop_indices: uv.data[i].uv = u0[l].uv; i += 1
    for p in me.polygons: p.use_smooth = True
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); o["owner"] = "driver"; o.rotation_mode = "QUATERNION"
    if name == "face": m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 1
    parts.append(dict(o=o, co=co[idx], extra={k: v[idx] for k, v in (extra or {}).items()}, name=name)); return o


ids.setdefault("driver", len(ids) + 1); people.append("driver")
low = j_neck[2] - .035; near = np.abs(rest[:, 0]) < .085
part("face", body, rest, isb & (rest[:, 2] > low) & (near | (rest[:, 2] > j_neck[2] + .06)), W_["face"], dict(lid, wide=wid), body.material_slots[0].material if SKIN else None)
if WHO != "phone": part("lash", body, rest, lash, (.08, .05, .04), dict(lid, wide=wid))


def alpha(o, col):                                       # hair and brows: their picture only cuts the shape, the color is flat
    src = o.material_slots[0].material; tex = next((n for n in src.node_tree.nodes if n.type == "TEX_IMAGE" and n.image), None)
    m = mat("flat_" + o.name, col); n, l = m.node_tree.nodes, m.node_tree.links
    if tex: t = n.new("ShaderNodeTexImage"); t.image = tex.image; l.new(t.outputs["Alpha"], next(x for x in n if x.type == "BSDF_PRINCIPLED").inputs["Alpha"])
    return m


for typ, folder, name, col in (("Hair", "hair", W_["hair"], W_["hairc"]), ("Eyebrows", "eyebrows", W_["brow"], W_["hairc"])):
    o = HS.add_mhclo_asset(f"{UD}/{folder}/{name}/{name}.mhclo", body, asset_type=typ, subdiv_levels=0, set_up_rigging=False)
    part(typ.lower(), o, shape(o), np.ones(len(o.data.vertices), bool), col, material=alpha(o, col)); o.hide_render = True
body.hide_render = True
RE = .0118 * 1.05
for s, c in (("L", eyeL), ("R", eyeR)):                  # eyeballs: white, a dark iris, a black pupil
    for n, r, off, col in (("ball", RE, 0, (.95, .95, .93)), ("iris", .0059, .0104, (.22, .13, .07)), ("pupil", .0028, .0114, (.01, .01, .01))):
        o = add("uv_sphere", f"{n}{s}", col, "driver", radius=1, segments=32, ring_count=16)
        parts.append(dict(o=o, eye=np.array(c), r=r, off=off, name=n))

shift = np.array(NECK) - j_neck                          # the head goes onto the seated body


def head(nod, turn, tilt, lidv, gaze=(0, 0), wide_=0.0, move=(0, 0, 0)):
    """nod: degrees down; turn: degrees to the driver's left; tilt: to the left shoulder; lidv: 0 open, 1 shut; gaze: (down, left) in the head's own
    frame, or (point, share): each eye turns that share of the way to a point in the world. Returns {eye: (center, the way it looks)}."""
    R = np.array((Matrix.Rotation(math.radians(turn), 3, "Z") @ Matrix.Rotation(math.radians(nod), 3, "X") @ Matrix.Rotation(math.radians(tilt), 3, "Y")))
    piv = j_neck + (j_head - j_neck) * .45; mv = np.array(move)
    def bend(p):
        w = np.clip((p[:, 2:3] - (j_neck[2] - .01)) / (piv[2] + .035 - j_neck[2]), 0, 1); w = w * w * (3 - 2 * w)
        return p + w * ((p - piv) @ R.T + piv - p + mv) + shift
    looks = {}
    for q in parts:
        o = q["o"]
        if "eye" in q:
            c = bend(q["eye"][None])[0]; dn, lf = gaze
            if hasattr(dn, "__len__"): u = R.T @ (np.array(dn) - c); u /= np.linalg.norm(u); dn, lf = lf * math.degrees(math.asin(-u[2])), lf * math.degrees(math.atan2(u[0], -u[1]))
            G = R @ np.array(Matrix.Rotation(math.radians(lf), 3, "Z") @ Matrix.Rotation(math.radians(dn), 3, "X"))
            looks[o.name[-1]] = (c, G @ np.array([0, -1, 0]), dn, lf); d = G @ np.array([0, -1, 0]); o.location = c + d * q["off"]; r = q["r"]
            o.scale = (r, r * (.35 if q["name"] != "ball" else 1), r); o.rotation_quaternion = Matrix(G).to_quaternion(); continue
        p = q["co"].copy()
        for k, v in q["extra"].items(): p += v * (wide_ if k == "wide" else lidv)
        q["o"].data.vertices.foreach_set("co", bend(p).ravel()); q["o"].data.update()
    return looks


# ---- the body, the car
fig = Figure("driver", W_["shirt"], 1.70, W_["build"], legs=(.12, .12, .16), skin=W_["face"])
for o in (fig.head, fig.hair, fig.nose, fig.neck): o.hide_render = True
seat, trim, dark, sky = (.20, .20, .22), (.36, .35, .34), (.10, .10, .11), (.74, .80, .88)
b = add("cube", "seat back", seat, size=1, location=(0, .28, .83)); b.scale = (.50, .15, .72); bv = b.modifiers.new("b", "BEVEL"); bv.width = .05; bv.segments = 5
hr = add("cube", "head rest", seat, size=1, location=(0, .26, 1.29)); hr.scale = (.27, .10, .19); bv = hr.modifiers.new("b", "BEVEL"); bv.width = .04; bv.segments = 5
for x in (-.06, .06): add("cylinder", f"post{x}", (.55, .55, .56), radius=.007, depth=.12, location=(x, .27, 1.17))
b2 = add("cube", "passenger seat", seat, size=1, location=(-.78, .30, .86)); b2.scale = (.50, .15, .76); bv = b2.modifiers.new("b", "BEVEL"); bv.width = .05; bv.segments = 5
h2 = add("cube", "passenger head rest", seat, size=1, location=(-.78, .28, 1.33)); h2.scale = (.27, .10, .19); bv = h2.modifiers.new("b", "BEVEL"); bv.width = .04; bv.segments = 5
box("roof", (2.2, 3.2, .06), (-.38, .6, 1.62), (.66, .65, .62)); box("rear bench", (1.5, .2, .55), (-.38, 1.32, .98), seat)
box("rear deck", (1.7, .3, .05), (-.38, 1.62, 1.18), dark)
# the driver's side (+x): door, belt line, B pillar, two windows; the far side the same
for sx, n in ((.46, "near"), (-1.22, "far")):
    box(n + " door", (.06, 3.0, .75), (sx, .4, .72), trim); box(n + " roof rail", (.07, 3.0, .10), (sx, .4, 1.57), (.66, .65, .62))
    box(n + " B pillar", (.07, .13, .50), (sx, .42, 1.34), (.62, .61, .58)); box(n + " C pillar", (.07, .30, .50), (sx, 1.45, 1.34), (.62, .61, .58))
for x in (-1.12, .36): box(f"rear post {x}", (.14, .08, .5), (x, 1.80, 1.36), (.62, .61, .58))
# outside: sky, a green strip, posts that pass by
box("sky r", (.02, 14, 5), (4.5, 3, 2.4), sky); box("sky l", (.02, 14, 5), (-6, 3, 2.4), sky); box("sky b", (12, .02, 5), (-.4, 9, 2.4), sky)
for sx, x in (("r", 4.2), ("l", -5.7)): box("green " + sx, (.02, 14, 1.9), (x, 3, .7), (.33, .43, .27))
box("road", (12, 12, .02), (0, 4, .0), (.42, .42, .43)); box("green b", (12, .02, 1.5), (-.4, 8.8, .7), (.33, .43, .27))
trees = [(box(f"tree{i}", (.5, .5, 3.4), (0, 0, 1.4), (.25, .34, .20)), sx, i * 2.6 + (.9 if sx > 0 else 0)) for i, sx in enumerate([1, -1] * 4)]
# the belt, the wheel, the edge of the dashboard
WC, WN = V((0, -.40, .835)), V((0, 1, .42)).normalized()      # wheel center, the way its face looks (to the driver)
bpy.ops.mesh.primitive_torus_add(major_radius=.185, minor_radius=.0155, major_segments=96, minor_segments=20, location=WC); wh = bpy.context.object
wh.data.materials.append(mat("m_wheel", dark)); bpy.ops.object.shade_smooth(); wh["owner"] = ""; wh.rotation_mode = "QUATERNION"; wq = V((0, 0, 1)).rotation_difference(WN)
hub = add("uv_sphere", "hub", dark, radius=1, location=WC); hub.scale = (.075, .065, .03); hub.rotation_mode = "QUATERNION"
spokes = [add("cube", f"spoke{i}", dark, size=1) for i in range(3)]
box("dash", (1.9, .30, .10), (-.38, -.72, .80), dark)
col_ = add("torus", "collar", W_["shirt"], "driver", major_radius=.066, minor_radius=.017, location=NECK + V((0, -.004, -.004)))
from mathutils.bvhtree import BVHTree
BELT = 14; belt = [add("cube", f"belt{i}", (.13, .13, .15), "driver", size=1) for i in range(BELT)]
belt_at = []


def strap(o, a, b, w=.046, th=.005):
    d = b - a; o.location = (a + b) / 2; o.scale = (w, th, d.length * 1.12); z = d.normalized(); y = V((0, -1, .15)); y = (y - z * y.dot(z)).normalized(); x = y.cross(z)
    o.rotation_quaternion = Matrix((x, y, z)).transposed().to_quaternion()


def belt_on(sway):                                       # laid over the chest once, then moved with it
    if not belt_at:
        bpy.context.view_layer.update(); trees_ = [BVHTree.FromPolygons([o.matrix_world @ v.co for v in o.data.vertices], [p.vertices for p in o.data.polygons]) for o in (fig.torso, fig.limb["shoL"])]
        for i in range(BELT + 1):
            u = i / BELT; q = V((.165 - .34 * u, -1, 1.135 - .42 * u)); hit = [h[0].y for h in (b.ray_cast(q, V((0, 1, 0))) for b in trees_) if h[0]]
            belt_at.append(V((q.x, (min(hit) if hit else .08) - .006, q.z)) - sway)
        belt_at[0] += V((.03, .10, .03))
    for i, o in enumerate(belt): strap(o, belt_at[i] + sway, belt_at[i + 1] + sway)


rim = lambda deg, a=0: WC + wq @ V((math.cos(math.radians(deg + a)) * .185, math.sin(math.radians(deg + a)) * .185, 0))      # noqa: E731

camera((-.13, -.84, 1.10), (.0, .02, 1.165), 30)
light((0, -1.3, 1.9), 1.4, 45); light((1.6, -.2, 1.7), 1.2, 55); light((-1.8, -.2, 1.8), 1.4, 45); light((-.4, 1.2, 1.5), .8, 14)
if WHO == "phone":
    ph = add("cube", "phone", (.03, .03, .04), "phone", size=1); ph.scale = (.074, .0085, .155); bv = ph.modifiers.new("b", "BEVEL"); bv.width = .009; bv.segments = 4
    lens = [add("cylinder", f"lens{i}", (.25, .25, .27), "phone", radius=.0075, depth=.004) for i in range(2)]


def common(t, wheel):
    for o, side, y0 in trees: o.location = (3.0 if side > 0 else -4.6, (y0 + 7.5 * t) % 10.4 - .6, 1.4)        # the car moves on: things go back
    q = Quaternion(WN, math.radians(wheel)); wh.rotation_quaternion = q @ wq; hub.rotation_quaternion = q @ wq
    for i, o in enumerate(spokes):
        a = math.radians((180, 0, 270)[i]); d = (q @ wq) @ V((math.cos(a), math.sin(a), 0)); o.location = WC + d * .115; o.scale = (.12, .035, .012)
        z = q @ WN; o.rotation_quaternion = Matrix((d, z.cross(d), z)).transposed().to_quaternion()
    sway = .003 * math.sin(2.1 * t) + .0015 * math.sin(5.3 * t); return V((sway, 0, .0015 * math.sin(7 * t)))


def arms(sway, hands, hdir, grip):
    fig.pose(V((0, .13, 0)) + sway, -math.pi / 2, .575, hands, {"L": V((.15, -.55, .1)), "R": V((-.15, -.55, .1))}, .06, hdir=hdir, grip=grip)
    col_.location = NECK + V((0, -.004, -.004)) + sway; belt_on(sway)
