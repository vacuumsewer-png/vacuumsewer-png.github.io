"""3D SCALE Short (17 Dec 2026): a chute pours basketballs at the upper half of a 60 kg refrigerator. The gate at the
bottom of the hopper rises slowly and also opens in surges (FR_PULSES) that build up, so the fridge rocks harder
each time. How many basketballs does it take to tip the fridge over?

Run headless:  blender -b -P blender/fridge3d.py -- OUTDIR [MAXFRAMES] [SAMPLES] [RENDER]
Env: FR_STILLS="1,300" renders only those frames, FR_TAIL frames kept after the tip (default 69),
FR_G0 / FR_G1 gate opening (m) at the start / end of FR_GT seconds, FR_LENS / FR_D1 / FR_D2 camera.
Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz, OUTDIR/sim.json, OUTDIR/timing.txt.

Physics: every ball is a Bullet rigid body with a real basketball's mass and size (620 g, 24.2 cm, restitution 0.8).
The fridge is one rigid box, 60 kg, 0.65 m deep, 0.75 m wide, 1.8 m tall, standing on a floor with friction 0.6.
Nothing pushes the balls: they roll down the chute under gravity. The only thing keyed is the hopper gate height.
The fridge "passes the point of no return" on the first frame its tilt exceeds atan(depth / height), where its center
of mass is over the bottom edge. The answer is the number of balls that had left the chute by that frame.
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
OUT = os.path.abspath(argv[0] if argv else "out/3d_fridge")
MAXF = int(argv[1]) if len(argv) > 1 else 1000
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
STILLS = {int(v) for v in os.environ.get("FR_STILLS", "").split(",") if v}
TAIL = int(os.environ.get("FR_TAIL", "69"))
FPS = 30
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(1712)

# ------------------------------------------------------------------ physical numbers
BALL_R, BALL_KG = 0.121, 0.62                 # size 7 basketball: 24.2 cm, 620 g
FR_D, FR_W, FR_H, FR_KG = 0.65, 0.75, 1.80, float(os.environ.get("FR_KG", "60"))
TIP_RAD = math.atan(FR_D / FR_H)                    # center of mass over the bottom edge
CH_HW = 0.375                                       # chute half width (inside)
LIP_X, LIP_Z = -FR_D / 2 - 0.26, float(os.environ.get("FR_LZ", "1.36"))               # chute lip (floor of the channel)
LOWER = [(3.0, 0.35), (9.0, 0.35), (16.0, 0.35), (24.0, 0.4), (32.0, 0.5), (38.0, 1.6)]  # bottom up (deg, m)
HOP_ANG, HOP_LEN, HOP_WALL = 38.0, float(os.environ.get("FR_HL", "5.5")), 3.6
PULSES = [tuple(float(v) for v in p.split(":")) for p in os.environ.get("FR_PULSES", "-1.5:0.30,8.5:0.28,13.0:0.30,17.5:0.32,22.0:0.40").split(",") if p]
PULSE_W = float(os.environ.get("FR_PW", "1.2"))
NBALL = int(os.environ.get("FR_N", "850"))
PRE = int(os.environ.get("FR_PRE", "75"))           # settle frames with the gate shut (not recorded)
G0, G1, GT = float(os.environ.get("FR_G0", "0.30")), float(os.environ.get("FR_G1", "0.55")), float(os.environ.get("FR_GT", "24"))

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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.03, 0.08, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.6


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


def noisy(m, c0, c1, scale=6.0, detail=8.0):
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def rigid(obj, kind="ACTIVE", shape="BOX", mass=1.0, fric=0.5, rest=0.1):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.rigidbody.object_add(type=kind)
    rb = obj.rigid_body
    rb.collision_shape = shape
    rb.mass = mass
    rb.friction = fric
    rb.restitution = rest
    rb.collision_margin = 0.001
    rb.use_deactivation = False
    obj.select_set(False)
    return rb


def box(name, size, loc, mat, bevel=0.0, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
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
rbw.substeps_per_frame = int(os.environ.get("FR_SUB", "8"))
rbw.solver_iterations = int(os.environ.get("FR_IT", "10"))

TEAL = principled("Fridge", (0.05, 0.5, 0.45), 0.22, coat=0.8)
CHROME = principled("Chrome", (0.8, 0.8, 0.82), 0.15, metal=1.0)
SEAM = principled("Seam", (0.01, 0.02, 0.02), 0.6)
FLOOR = noisy(principled("Floor", (0.35, 0.3, 0.27), 0.75), (0.28, 0.24, 0.21), (0.42, 0.37, 0.33), 4.0)
WALLM = noisy(principled("Wall", (0.05, 0.07, 0.16), 0.85), (0.04, 0.05, 0.12), (0.07, 0.1, 0.22), 2.5)
STEEL = principled("Chute", (0.12, 0.12, 0.14), 0.4, metal=0.7)
LEATHER = noisy(principled("Ball", (0.6, 0.15, 0.02), 0.6), (0.5, 0.11, 0.015), (0.68, 0.2, 0.03), 60.0)
STITCH = principled("Stitch", (0.02, 0.015, 0.01), 0.6)

fl = box("Floor", (40, 30, 0.2), (0, 4, -0.1), FLOOR)
rigid(fl, "PASSIVE", fric=0.6, rest=0.2)
box("BackWall", (40, 0.2, 12), (0, 3.2, 6), WALLM)

# fridge: body, door seam, freezer seam, handles (visual parts parented, one collision box)
fr = box("Fridge", (FR_D, FR_W, FR_H), (0, 0, FR_H / 2 + 0.002), TEAL, bevel=0.03)
for zz, hh in ((1.47, 0.32), (0.75, 0.6)):
    hd = box("Handle", (0.04, 0.035, hh), (FR_D / 2 - 0.1, -FR_W / 2 - 0.03, zz), CHROME, bevel=0.01)
    hd.parent = fr
    hd.matrix_parent_inverse = fr.matrix_world.inverted()
seam = box("DoorSeam", (FR_D + 0.006, 0.01, 0.012), (0, -FR_W / 2 - 0.002, 1.22), SEAM)
seam.parent = fr
seam.matrix_parent_inverse = fr.matrix_world.inverted()
frb = rigid(fr, "ACTIVE", "BOX", mass=FR_KG, fric=0.6, rest=0.1)
frb.angular_damping = 0.0
frb.linear_damping = 0.0


# chute: lower segments from the lip up, then the hopper section with tall walls
def channel(name, ang, ln, cx, cz, wall):
    a = math.radians(ang)
    nz = Vector((math.sin(a), 0, math.cos(a)))
    fl_ = box(f"{name}F", (ln + 0.03, 2 * CH_HW + 0.08, 0.04), (cx - 0.02 * nz.x, 0, cz - 0.02 * nz.z), STEEL,
              rot=(0, a, 0))
    rigid(fl_, "PASSIVE", fric=0.3, rest=0.3)
    for s in (-1, 1):
        c = Vector((cx, s * (CH_HW + 0.02), cz)) + nz * (wall / 2)
        w = box(f"{name}W{s}", (ln + 0.03, 0.04, wall), tuple(c), STEEL, rot=(0, a, 0))
        rigid(w, "PASSIVE", fric=0.2, rest=0.3)


x, z = LIP_X, LIP_Z
for i, (ang, ln) in enumerate(LOWER):
    a = math.radians(ang)
    x0, z0 = x - ln * math.cos(a), z + ln * math.sin(a)
    channel(f"C{i}", ang, ln, (x + x0) / 2, (z + z0) / 2, 0.34)
    x, z = x0, z0
GATE_X, GATE_Z = x, z
ha = math.radians(HOP_ANG)
UP = Vector((-math.cos(ha), 0, math.sin(ha)))          # up the hopper floor
NRM = Vector((math.sin(ha), 0, math.cos(ha)))          # normal to the hopper floor
hc = Vector((GATE_X, 0, GATE_Z)) + UP * (HOP_LEN / 2)
channel("Hop", HOP_ANG, HOP_LEN, hc.x, hc.z, HOP_WALL)
back = Vector((GATE_X, 0, GATE_Z)) + UP * (HOP_LEN + 0.02) + NRM * (HOP_WALL / 2)
bw = box("HopBack", (0.04, 2 * CH_HW + 0.08, HOP_WALL), tuple(back), STEEL, rot=(0, ha, 0))
rigid(bw, "PASSIVE", fric=0.2, rest=0.2)
# gate: a plate across the channel, perpendicular to the floor, slid up along the floor normal
GATE_LEN = HOP_WALL + 0.2
gate = box("Gate", (0.03, 2 * CH_HW + 0.02, GATE_LEN), (0, 0, 0), principled("GateM", (0.9, 0.75, 0.1), 0.4),
           rot=(0, ha, 0))
grb = rigid(gate, "PASSIVE", fric=0.2, rest=0.2)
grb.kinematic = True


def gate_open(t):
    """gate opening (m above the floor) at recorded time t (s); t < 0 is the shut settle"""
    if t < -1.6:
        return 0.0
    u = min(1.0, max(0.0, (t + 1.6) / GT))
    g = G0 + (G1 - G0) * u ** 1.6
    for tc, amp in PULSES:                          # short surges, each bigger: the fridge rocks harder each time
        x = (t - tc) / PULSE_W
        if 0.0 <= x <= 1.0:
            g += amp * math.sin(math.pi * x) ** 2
    return g


def gate_loc(op):
    c = Vector((GATE_X, 0, GATE_Z)) - UP * 0.018 + NRM * (op + GATE_LEN / 2)
    return c


# supports (visual only)
for xx in (LIP_X - 0.4, GATE_X + 0.2, GATE_X - 1.2):
    zz = LIP_Z if xx > LIP_X - 0.6 else (GATE_Z if xx > GATE_X else GATE_Z + 1.0)
    for s in (-1, 1):
        box("Leg", (0.05, 0.05, zz), (xx, s * (CH_HW + 0.06), zz / 2), STEEL)

# baseballs
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=BALL_R)
BME = bpy.data.meshes.new("BallMesh")
bm.to_mesh(BME)
bm.free()
for p in BME.polygons:
    p.use_smooth = True
BME.materials.append(LEATHER)
bpy.ops.mesh.primitive_torus_add(major_radius=BALL_R * 0.985, minor_radius=0.004, major_segments=24, minor_segments=4)
st_ob = bpy.context.active_object
ST_ME = st_ob.data
ST_ME.materials.append(STITCH)
bpy.data.objects.remove(st_ob)

D = 2 * BALL_R + 0.004
ACROSS = int((2 * CH_HW - 0.01) // D)
spots = []
layer = 0
while len(spots) < NBALL:
    off = (layer % 2) * D / 2
    w = BALL_R + 0.003 + layer * D * 0.9
    u = 0.12 + off
    while u < HOP_LEN - BALL_R - 0.03 and len(spots) < NBALL:
        for j in range(ACROSS - (layer % 2)):
            y = (-(ACROSS - 1) / 2 + j) * D + off
            pt = Vector((GATE_X, 0, GATE_Z)) + UP * u + NRM * w
            spots.append((pt.x, y, pt.z))
        u += D
    layer += 1
spots = spots[:NBALL]
print("BALLS", len(spots), "layers", layer, "top w", round(BALL_R + layer * D * 0.9, 2), flush=True)
balls = []
for i, p in enumerate(spots):
    ob = bpy.data.objects.new(f"B{i}", BME)
    sc.collection.objects.link(ob)
    ob.location = (p[0] + rnd.uniform(-0.002, 0.002), p[1], p[2])
    ob.rotation_euler = Euler((rnd.uniform(0, 6.28), rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)))
    for k_, rot_ in enumerate(((0.0, 0.0, 0.0), (1.5708, 0.0, 0.0))):  # two black seams (visual only)
        stc = bpy.data.objects.new(f"S{i}_{k_}", ST_ME)
        sc.collection.objects.link(stc)
        stc.parent = ob
        stc.rotation_euler = rot_
    balls.append(ob)
bpy.ops.object.select_all(action="DESELECT")
for ob in balls:
    ob.select_set(True)
bpy.context.view_layer.objects.active = balls[0]
bpy.ops.rigidbody.objects_add(type="ACTIVE")
for ob in balls:
    r = ob.rigid_body
    r.collision_shape = "SPHERE"
    r.mass = BALL_KG
    r.friction = 0.6
    r.restitution = 0.8
    r.collision_margin = 0.001
    r.use_deactivation = False
    r.angular_damping = 0.1
    r.linear_damping = 0.01
    ob.select_set(False)
print("BALLS READY", flush=True)


# ------------------------------------------------------------------ lights and camera
def area(name, loc, energy, color, size, target):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


sun = bpy.data.lights.new("Sun", "SUN")
sun.energy, sun.color = 1.3, (1.0, 0.93, 0.85)
sun_ob = bpy.data.objects.new("Sun", sun)
sc.collection.objects.link(sun_ob)
sun_ob.rotation_euler = Euler((math.radians(50), 0, math.radians(-35)))
area("Key", (-1.5, -3.5, 4.0), 420, (1.0, 0.95, 0.9), 3.0, (0, 0, 1.2))
area("Fill", (3.0, -2.5, 2.0), 140, (0.8, 0.9, 1.0), 2.5, (0, 0, 1.0))
cd = bpy.data.cameras.new("Cam")
cd.lens = float(os.environ.get("FR_LENS", "30"))
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cd.clip_start = 0.05
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
CAM_DIR = Vector((float(os.environ.get("FR_CX", "-0.35")), -1.0, float(os.environ.get("FR_CZ", "0.12")))).normalized()
D1, D2 = float(os.environ.get("FR_D1", "4.7")), float(os.environ.get("FR_D2", "4.0"))
TGT = Vector((float(os.environ.get("FR_TX", "-0.25")), 0.0, float(os.environ.get("FR_TZ", "1.2"))))


def place_cam(f, fmax, follow=0.0):
    """slow push-in, then after the tip a short follow to the right and back out so the fall stays in frame"""
    u = min(1.0, max(0.0, (f - 1) / max(1, fmax - 1)))
    u = u * u * (3 - 2 * u)
    k = follow * follow * (3 - 2 * follow)
    dist = D1 + (D2 - D1) * u + 1.1 * k
    tgt = TGT + Vector((0.95 * k, 0.0, -0.25 * k))
    cam.location = tgt + CAM_DIR * dist
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()


if os.environ.get("FR_PROBE"):
    from bpy_extras.object_utils import world_to_camera_view

    for f in (1, 700):
        place_cam(f, 700)
        bpy.context.view_layer.update()
        pts = [world_to_camera_view(sc, cam, Vector(v)) for v in ((0, -FR_W / 2, 0), (0, -FR_W / 2, FR_H),
                                                                   (GATE_X, 0, GATE_Z), (2.3, 0, 0.3))]
        print(f"PROBE f{f}: fridge y {(1 - pts[1].y) * 1920:.0f}-{(1 - pts[0].y) * 1920:.0f} = "
              f"{(pts[1].y - pts[0].y) * 100:.1f}% ; gate x,y {pts[2].x * 1080:.0f},{(1 - pts[2].y) * 1920:.0f} ; "
              f"fallen top x {pts[3].x * 1080:.0f}", flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ simulate in order, record, render
END = PRE + MAXF + 200
sc.frame_start, sc.frame_end = 1, END
rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, END
for st in range(1, END + 1):
    gate.location = gate_loc(gate_open((st - PRE - 1) / FPS))
    gate.keyframe_insert("location", frame=st)
start = np.array(spots, np.float64)
fpos, frot, bpos, left_n, tilt = [], [], [], [], []
times = []
t0 = time.time()
tip_f, end_f = None, None
st = 0
EST_END = int(os.environ.get("FR_EST_END", "760"))
while True:
    st += 1
    sc.frame_set(st)
    if st <= PRE:
        continue
    f = st - PRE
    mw = fr.matrix_world
    zax = mw.col[2].xyz
    ang = math.acos(max(-1.0, min(1.0, zax.z)))
    bp = np.array([o.matrix_world.translation for o in balls])
    crossed = (bp[:, 0] > LIP_X) if st == PRE + 1 else (crossed | (bp[:, 0] > LIP_X))   # ever crossed the lip
    n = int(crossed.sum())
    fpos.append(np.array(mw.translation))
    frot.append(np.array(mw.to_quaternion()))
    bpos.append(bp.astype(np.float32))
    left_n.append(n)
    tilt.append(ang)
    if tip_f is None:
        if ang > TIP_RAD:
            tip_f = f
            end_f = f + TAIL
            print("TIP frame", f, "t", round((f - 1) / FPS, 2), "balls", n, flush=True)
        elif f >= MAXF:
            end_f = f
            print("NO TIP within", MAXF, flush=True)
    place_cam(f, tip_f + 1 if tip_f else (end_f or EST_END), min(1.0, (f - tip_f) / 30.0) if tip_f else 0.0)
    if RENDER and (not STILLS or f in STILLS) and f >= int(os.environ.get("FR_RFROM", "1")):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 30 == 0:
        print(f"FRAME {f} t {(f - 1) / FPS:.1f} gate {gate_open((f - 1) / FPS):.2f} balls {n} tilt "
              f"{math.degrees(ang):.1f} fx {mw.translation.x:.3f} {time.time() - t0:.0f}s "
              f"{times[-1] if times else 0:.2f}s", flush=True)
    if end_f and f >= end_f:
        break

FR = len(fpos)
fpos = np.array(fpos, np.float32)
frot = np.array(frot, np.float32)
bpos = np.array(bpos, np.float32)
left_n = np.array(left_n, np.int32)
tilt = np.array(tilt, np.float32)
answer = int(left_n[tip_f - 1]) if tip_f else None
rate = np.diff(left_n, prepend=left_n[0]) * FPS
np.savez_compressed(os.path.join(OUT, "sim.npz"), fpos=fpos, frot=frot, bpos=bpos, left=left_n, tilt=tilt,
                    start=start.astype(np.float32), lip=np.array([LIP_X, LIP_Z], np.float32))
res = dict(balls_total=NBALL, ball_kg=BALL_KG, ball_d_cm=round(2 * BALL_R * 100, 2), fridge_kg=FR_KG,
           fridge_m=[FR_D, FR_W, FR_H], tip_deg=round(math.degrees(TIP_RAD), 2), pre_frames=PRE,
           gate=[G0, G1, GT], tip_frame=tip_f, tip_seconds=round((tip_f - 1) / FPS, 3) if tip_f else None,
           frames=FR, answer=answer, max_slide_m=round(float(np.abs(fpos[:, 0] - fpos[0, 0]).max()), 3),
           max_tilt_before_tip_deg=round(float(np.degrees(tilt[:tip_f - 1].max())), 2) if tip_f else None,
           rule="balls that had left the chute on the first frame the fridge tilts past atan(depth/height), where its "
                "center of mass is over the bottom edge",
           left_by_second={str(s): int(left_n[min(FR - 1, s * FPS)]) for s in range(0, 30, 2)},
           tilt_by_second={str(s): round(float(np.degrees(tilt[min(FR - 1, s * FPS)])), 2) for s in range(0, 30, 2)},
           max_tilt_each_second={str(s): round(float(np.degrees(tilt[s * FPS:(s + 1) * FPS].max())), 2) for s in range(0, FR // FPS)},
           pulses=PULSES)
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} balls {NBALL} frames {FR} pre {PRE} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("RESULT", json.dumps(res))
