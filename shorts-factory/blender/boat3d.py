"""3D SCALE Short (11 Dec 2026): granite boulders are dropped one by one into a 2.6 m wooden rowboat on a calm lake.
How many until the water reaches the gunwale and the boat swamps?

Run headless:  blender -b -P blender/boat3d.py -- OUTDIR [FRAMES] [SAMPLES] [RENDER]
Env: BT_STILLS="1,300,600" renders only those output frames; BT_PROBE=1 prints framing and exits; BT_D1 / BT_D2 camera
distance at start / end; BT_D0 / BT_Q the drop schedule; BT_N boulders dropped (default answer + 3).
Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz, OUTDIR/sim.json, OUTDIR/timing.txt.

Physics: boulders are Bullet rigid bodies (31 kg granite spheres, 14 cm radius, 2700 kg/m3), held out of sight as
kinematic bodies and released one at a time, the gaps shrinking geometrically. The boat's hull and seats are passive
box colliders moved by the script. Each frame the script counts the boulders Bullet has left at rest inside the hull
and sums the load: boat mass plus those boulders. The boat's draft follows the Archimedes law,
draft = load / (rho_water x waterplane-length x beam x block coefficient), with a 0.35 s lag. The boat swamps on the
first frame the load passes the displacement at the gunwale (rho x L x B x Cb x freeboard depth minus nothing else).
Nothing is keyed to swamp at a chosen moment.
"""
import json
import math
import os
import random
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else "out/3d_boat")
FRAMES = int(argv[1]) if len(argv) > 1 else 765
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
STILLS = {int(v) for v in os.environ.get("BT_STILLS", "").split(",") if v}
FPS = 30
PRE = 45
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(1211)
G = 9.81
DT = 1.0 / FPS

# ------------------------------------------------------------------ physical numbers
RHO_W = 1000.0                   # lake water
RHO_ROCK = 2700.0               # granite
ROCK_R = 0.14
ROCK_KG = RHO_ROCK * 4 / 3 * math.pi * ROCK_R ** 3          # about 31 kg
BOAT_KG = 40.0
L_WL, BEAM, CB = 2.6, 1.0, 0.5   # waterplane length, beam, block coefficient of the hull
DEPTH = 0.42                     # keel to gunwale
DISP_SWAMP = RHO_W * L_WL * BEAM * CB * DEPTH                # kg of water displaced when the gunwale is awash
PAYLOAD = DISP_SWAMP - BOAT_KG
NEED = math.floor(PAYLOAD / ROCK_KG) + 1
N_ROCK = int(os.environ.get("BT_N", str(NEED + 3)))
KEEL_HW = 0.40                   # keel half width at mid-length
HW = 0.52                        # gunwale half width at mid-length
LEN = 1.6                        # half length of the hull
AW = RHO_W * L_WL * BEAM * CB    # kg per metre of draft
print("NEED", NEED, "DISP_SWAMP", round(DISP_SWAMP, 1), "ROCK_KG", round(ROCK_KG, 2), flush=True)

D0 = float(os.environ.get("BT_D0", "2.1"))
Q = float(os.environ.get("BT_Q", "0.93"))
T0 = float(os.environ.get("BT_T0", "0.2"))
SPAWN_Z = float(os.environ.get("BT_SPAWN", "2.5"))
SETTLE = 0.45
REL_T = []
t = T0
for k in range(N_ROCK):
    REL_T.append(t)
    t += D0 * Q ** k
REL_F = [PRE + int(round(x * FPS)) + 1 for x in REL_T]
print("RELEASES(s)", [round(x, 1) for x in REL_T], flush=True)

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        pass
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1080, 1920, 100
sc.render.fps = FPS
sc.frame_start, sc.frame_end = 1, PRE + FRAMES
try:
    sc.eevee.taa_render_samples = SAMPLES
except AttributeError:
    pass
for attr, val in (("use_raytracing", True), ("use_shadows", True)):
    try:
        setattr(sc.eevee, attr, val)
    except AttributeError:
        pass
sc.view_settings.view_transform = "AgX"
try:
    sc.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
sc.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("W")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.42, 0.62, 0.82, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0


def principled(name, color, rough, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    try:
        b.inputs["Coat Weight"].default_value = coat
    except KeyError:
        pass
    return m


def noisy(m, c0, c1, scale=6.0, stretch=None):
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 8.0
    if stretch:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = stretch
        nt.links.new(tc.outputs["Object"], mp.inputs[0])
        nt.links.new(mp.outputs[0], n.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def rigid(obj, kind="ACTIVE", shape="CONVEX_HULL", mass=1.0, fric=0.6, rest=0.1):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.rigidbody.object_add(type=kind)
    rb = obj.rigid_body
    rb.collision_shape = shape
    rb.mass = mass
    rb.friction = fric
    rb.restitution = rest
    rb.collision_margin = 0.002
    rb.use_deactivation = False
    obj.select_set(False)
    return rb


def box(name, size, loc, mat, bevel=0.01):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat:
        o.data.materials.append(mat)
    if bevel:
        bv = o.modifiers.new("bev", "BEVEL")
        bv.width, bv.segments = bevel, 3
    return o


bpy.ops.rigidbody.world_add()
rbw = sc.rigidbody_world
rbw.substeps_per_frame = 30
rbw.solver_iterations = 30
rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, PRE + FRAMES

WATER = principled("Lake", (0.03, 0.23, 0.33), 0.3)
BED = principled("Bed", (0.05, 0.1, 0.12), 0.9)
WOOD = noisy(principled("Varnish", (0.62, 0.38, 0.2), 0.42), (0.5, 0.3, 0.16), (0.74, 0.48, 0.27), 4.0,
             stretch=(0.5, 9.0, 9.0))
SEAT = noisy(principled("Seat", (0.86, 0.7, 0.46), 0.6), (0.78, 0.6, 0.36), (0.92, 0.78, 0.55), 3.0,
             stretch=(0.5, 12.0, 12.0))
GRANITE = noisy(principled("Granite", (0.36, 0.36, 0.38), 0.8), (0.22, 0.22, 0.24), (0.52, 0.5, 0.5), 8.0)

bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 0, 0))
lake = bpy.context.active_object
lake.name = "Lake"
lake.data.materials.append(WATER)
bed = box("Bed", (600, 600, 0.4), (0, 0, -4.2), None, bevel=0)
rigid(bed, "PASSIVE", "BOX", fric=0.6)
bed.hide_render = True


# ------------------------------------------------------------------ boat: visual hull plus kinematic colliders
def hw_at(x):
    a = abs(x) / LEN
    return HW * (1 - a ** 6) ** 0.5 if a < 1 else 0.0


def hull_mesh():
    bm = bmesh.new()
    T = 6
    xs = [-LEN + 2 * LEN * i / 26 for i in range(27)]
    rings = []
    for x in xs:
        w = hw_at(x)
        k = KEEL_HW * (w / HW if HW else 0.0)
        ring = []
        for j in range(T, -1, -1):                       # port side, gunwale down to keel
            tt = j / T
            ring.append(bm.verts.new((x, -(k + (w - k) * tt ** 0.6), DEPTH * tt)))
        for j in range(0, T + 1):                        # starboard side, keel up to gunwale
            tt = j / T
            ring.append(bm.verts.new((x, (k + (w - k) * tt ** 0.6), DEPTH * tt)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(len(r0) - 1):
            vs = [r0[j], r0[j + 1], r1[j + 1], r1[j]]
            uniq = []
            for v in vs:
                if v not in uniq:
                    uniq.append(v)
            if len(uniq) >= 3:
                try:
                    bm.faces.new(uniq)
                except ValueError:
                    pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("HullMesh")
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    return me


hull_me = hull_mesh()
hull = bpy.data.objects.new("Hull", hull_me)
sc.collection.objects.link(hull)
hull.data.materials.append(WOOD)
sm = hull.modifiers.new("Skin", "SOLIDIFY")
sm.thickness, sm.offset = 0.045, -1.0
hull.modifiers.new("Bev", "BEVEL").width = 0.012

BOAT_PARTS = []                                          # (object, x, y, z_local)
for name, size, loc in (
    ("Floor", (2 * LEN - 0.2, 2 * KEEL_HW + 0.02, 0.06), (0, 0, 0.03)),
    ("WallP", (2 * LEN - 0.2, 0.06, DEPTH), (0, HW + 0.03, DEPTH / 2)),
    ("WallN", (2 * LEN - 0.2, 0.06, DEPTH), (0, -(HW + 0.03), DEPTH / 2)),
    ("EndF", (0.06, 2 * HW, DEPTH), (LEN - 0.35, 0, DEPTH / 2)),
    ("EndS", (0.06, 2 * HW, DEPTH), (-(LEN - 0.35), 0, DEPTH / 2)),
    ("SeatF", (0.14, 2 * HW - 0.12, 0.035), (0.55, 0, 0.24)),
    ("SeatS", (0.14, 2 * HW - 0.12, 0.035), (-0.55, 0, 0.24)),
):
    o = box(name, size, (0, 0, 0), None, bevel=0)
    o.hide_render = True
    rb = rigid(o, "PASSIVE", "BOX", fric=0.6, rest=0.05)
    rb.kinematic = True
    rb.collision_margin = 0.004
    BOAT_PARTS.append((o, loc[0], loc[1], loc[2]))
seat_vis = [box("SeatVisF", (0.14, 2 * HW - 0.12, 0.035), (0.55, 0, 0.24), SEAT, bevel=0.006),
            box("SeatVisS", (0.14, 2 * HW - 0.12, 0.035), (-0.55, 0, 0.24), SEAT, bevel=0.006)]
for o in seat_vis:
    o.parent = hull
hull.location = (0, 0, 0)
DRAFT0 = BOAT_KG / AW
state = {"zb": -DRAFT0}


def place_boat(zb):
    hull.location = (0, 0, zb)
    for o, x, y, zl in BOAT_PARTS:
        o.location = (x, y, zb + zl)


place_boat(-DRAFT0)


# ------------------------------------------------------------------ boulders
def make_rock_mesh():
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=ROCK_R)
    for v in bm.verts:
        s = 1.0 + rnd.uniform(-0.1, 0.1)
        v.co = v.co * s
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("RockMesh")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(GRANITE)
    return me


ROCK_ME = make_rock_mesh()
rocks = []
PARK = lambda i: Vector((30 + 0.6 * i, 12.0, 0.2))           # noqa: E731
LANES = [(-0.3, -0.12), (0.3, 0.12), (0.3, -0.12), (-0.3, 0.12), (0.0, 0.0), (0.42, 0.0), (-0.42, 0.0), (0.0, 0.16),
         (0.0, -0.16), (0.2, 0.0)]
for i in range(N_ROCK):
    ob = bpy.data.objects.new(f"Rock{i}", ROCK_ME)
    sc.collection.objects.link(ob)
    ob.location = PARK(i)
    rb = rigid(ob, "ACTIVE", "CONVEX_HULL", mass=ROCK_KG, fric=0.6, rest=0.05)
    rb.angular_damping = 0.4
    rb.linear_damping = 0.03
    rocks.append(ob)

for i, ob in enumerate(rocks):
    rf = REL_F[i]
    ob.rigid_body.kinematic = True
    ob.keyframe_insert("rigid_body.kinematic", frame=1)
    ob.keyframe_insert("location", frame=1)
    lx, ly = LANES[i % len(LANES)]
    ob.location = Vector((lx + rnd.uniform(-0.03, 0.03), ly + rnd.uniform(-0.03, 0.03), SPAWN_Z + rnd.uniform(0, 0.2)))
    ob.rotation_euler = Euler((rnd.uniform(-0.5, 0.5), rnd.uniform(-0.5, 0.5), rnd.uniform(0, 6.28)))
    ob.keyframe_insert("location", frame=rf - 2)
    ob.keyframe_insert("rotation_euler", frame=rf - 2)
    ob.keyframe_insert("location", frame=rf - 1)
    ob.rigid_body.kinematic = False
    ob.keyframe_insert("rigid_body.kinematic", frame=rf)
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


# ------------------------------------------------------------------ lights and camera
def area(name, loc, energy, color, size, target=(0, 0, 0.6)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


sun = bpy.data.lights.new("Sun", "SUN")
sun.energy, sun.color = float(os.environ.get("BT_SUN", "3.2")), (1.0, 0.95, 0.86)
sun_ob = bpy.data.objects.new("Sun", sun)
sc.collection.objects.link(sun_ob)
sun_ob.rotation_euler = Euler((math.radians(52), 0, math.radians(35)))
KEYE = float(os.environ.get("BT_KEY", "260"))
area("Fill", (-4, -6, 2.5), KEYE * 0.4, (0.85, 0.92, 1.0), 6)
area("Rim", (3, 4, 4), KEYE * 0.5, (0.8, 0.9, 1.0), 3)
cd = bpy.data.cameras.new("Cam")
cd.lens = float(os.environ.get("BT_LENS", "35"))
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
YAW = math.radians(float(os.environ.get("BT_YAW", "32")))
CAM_DIR = Vector((math.sin(YAW), -math.cos(YAW), float(os.environ.get("BT_EL", "0.12")))).normalized()
for f, dist, tz in ((PRE + 1, float(os.environ.get("BT_D1", "6.8")), float(os.environ.get("BT_Z1", "0.55"))),
                    (PRE + FRAMES, float(os.environ.get("BT_D2", "6.2")), float(os.environ.get("BT_Z2", "0.5")))):
    target = Vector((0.0, 0, tz))
    cam.location = target + CAM_DIR * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
for fc in cam.animation_data.action.fcurves:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"

if os.environ.get("BT_PROBE"):
    from bpy_extras.object_utils import world_to_camera_view

    def px(p):
        v = world_to_camera_view(sc, cam, Vector(p))
        return v.x * 1080, (1 - v.y) * 1920

    for fr in (PRE + 1, PRE + FRAMES):
        sc.frame_set(fr)
        place_boat(-DRAFT0)
        bpy.context.view_layer.update()
        pts = [px((x, y, -DRAFT0 + z)) for x in (-LEN, LEN) for y in (-HW, HW) for z in (0, DEPTH)]
        top = [px((x, y, DEPTH + 1.2)) for x in (-0.3, 0.3) for y in (-0.2, 0.2)]
        ys = [p[1] for p in pts + top]
        xs = [p[0] for p in pts]
        print(f"PROBE f{fr - PRE} boat x {min(xs):.0f}-{max(xs):.0f} y {min(p[1] for p in pts):.0f}-"
              f"{max(p[1] for p in pts):.0f} | pile top y {min(p[1] for p in top):.0f} | "
              f"object height {(max(ys) - min(ys)) / 19.2:.1f}% of frame", flush=True)
    sys.exit(0)


# ------------------------------------------------------------------ simulate in order, record, render
NB = N_ROCK
bpos = np.zeros((FRAMES, NB, 3), np.float32)
draft_rec = np.zeros(FRAMES + PRE, np.float32)
load_rec = np.zeros(FRAMES + PRE, np.float32)
settled = np.zeros(FRAMES + PRE, np.int32)
zb_rec = np.zeros(FRAMES + PRE, np.float32)
times = []
t0 = time.time()
prevp = [np.array(ob.matrix_world.translation) for ob in rocks]
swamped, cross_s, cross_n = False, None, None
draft = DRAFT0
zb_prev = -DRAFT0
hull_v = 0.0


def in_hull(p, zb):
    return abs(p[0]) < LEN - 0.4 and abs(p[1]) < HW - 0.06 and zb + 0.04 < p[2] < zb + DEPTH + 0.25


for st in range(1, PRE + FRAMES + 1):
    if st > 1:
        n = 0
        for i, ob in enumerate(rocks):
            p = np.array(ob.matrix_world.translation)
            v = np.linalg.norm(p - prevp[i]) * FPS
            prevp[i] = p
            if v < SETTLE + abs(hull_v) and in_hull(p, zb_prev):
                n += 1
        load = BOAT_KG + n * ROCK_KG
        settled[st - 1], load_rec[st - 1] = n, load
        if not swamped and load > DISP_SWAMP:
            swamped, cross_s, cross_n = True, st, n
        target = load / AW
        draft += (target - draft) * min(1.0, DT / 0.35)       # lagged Archimedes response of the hull
    zb = -draft
    hull_v = (zb - zb_prev) * FPS
    zb_prev = zb
    place_boat(zb)
    draft_rec[st - 1], zb_rec[st - 1] = draft, zb
    sc.frame_set(st)
    f = st - PRE
    if f < 1:
        continue
    for i, ob in enumerate(rocks):
        bpos[f - 1, i] = ob.matrix_world.translation
    if RENDER and (not STILLS or f in STILLS):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 60 == 0:
        print(f"FRAME {f}/{FRAMES} settled {settled[st - 1]} load {load_rec[st - 1]:.0f} draft {draft * 1000:.0f}mm "
              f"{times[-1] if times else 0:.2f}s", flush=True)

spd = np.zeros((FRAMES, NB), np.float32)
spd[1:] = np.linalg.norm(np.diff(bpos, axis=0), axis=2) * FPS
max_v, ejected = 0.0, []
for i in range(NB):
    r0 = REL_F[i] - PRE
    if r0 >= FRAMES:
        continue
    v = float(spd[max(1, r0):, i].max()) if r0 < FRAMES - 1 else 0.0
    max_v = max(max_v, v)
    end = bpos[-1, i]
    if v > 15.0 or math.hypot(end[0], end[1]) > 4.0 or end[2] < -4.3:
        ejected.append(i)
print("GUARD max boulder speed", round(max_v, 2), "flung", ejected, flush=True)
if os.environ.get("BT_GUARD_STRICT", "1") == "1":
    assert not ejected, "physics guard failed"
cnt = settled[PRE:]
cross = (cross_s - PRE) if cross_s else None
answer = int(cross_n) if cross_s else None
np.savez_compressed(os.path.join(OUT, "sim.npz"), bpos=bpos, settled=cnt, load=load_rec[PRE:],
                    bend=draft_rec[PRE:], crate_z=zb_rec[PRE:])
res = dict(boulders_total=NB, boulder_kg=round(ROCK_KG, 2), boat_kg=BOAT_KG, length_m=2 * LEN, beam_m=2 * HW,
           depth_m=DEPTH, displacement_at_swamp_kg=round(DISP_SWAMP, 1),
           payload_kg=round(PAYLOAD, 1), by_formula=NEED, answer=answer,
           draft_at_swamp_mm=round(float(draft_rec[cross_s - 1]) * 1000, 1) if cross_s else None,
           cross_frame=cross, cross_seconds=round((cross - 1) / FPS, 3) if cross else None,
           land_frame=cross + 12 if cross else None,
           land_seconds=round((cross + 11) / FPS, 3) if cross else None,
           release_seconds=[round(x, 3) for x in REL_T],
           rule="boulders resting inside the hull (under 0.45 m/s) on the first frame boat mass plus their weight passes "
                "the water displaced at the gunwale (rho x length x beam x block coefficient x depth). Splashes are not counted",
           flung=len(ejected), max_boulder_speed_ms=round(max_v, 2),
           settled_by_second={str(k): int(cnt[min(FRAMES - 1, int(k * FPS))]) for k in range(0, 26, 2)})
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} boulders {NB} frames {FRAMES} pre {PRE} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "release_seconds"}))
print("DONE", open(os.path.join(OUT, "timing.txt")).read())
