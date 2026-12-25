"""3D CRUSH Short (13 Dec 2026): a 7.26 kg bowling ball rolls into a lane full of tennis balls, the rows getting
denser and denser. How many tennis balls does it take to stop it?

Run headless:  blender -b -P blender/bowling3d.py -- OUTDIR [MAXFRAMES] [SAMPLES] [RENDER]
Env: BW_TS Bullet time scale (slow motion), BW_STILLS="1,300" renders only those frames, BW_PROBE=1 prints framing and
exits, BW_TAIL frames kept after the stop (default 78), BW_LENS / BW_D1 / BW_D2 camera.
Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz, OUTDIR/sim.json, OUTDIR/timing.txt.

Physics: every ball is a Bullet rigid body with its real mass and size (bowling ball 7.26 kg, 21.8 cm; tennis ball
58 g, 6.7 cm, restitution 0.75). The bowling ball rolls down a ramp and along a flat lane; nothing pushes it after
the ramp. Tennis balls start asleep and wake when touched. The run is shown in slow motion (Bullet time scale BW_TS).
Each frame the script counts the tennis balls that have moved more than 3 cm from where they started. The answer is
that count on the first frame the bowling ball's real speed stays under 0.15 m/s for 0.2 s. Nothing is keyed to stop
at a chosen moment: the clip length is cut from the measured stop frame.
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
OUT = os.path.abspath(argv[0] if argv else "out/3d_bowling")
MAXF = int(argv[1]) if len(argv) > 1 else 900
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
STILLS = {int(v) for v in os.environ.get("BW_STILLS", "").split(",") if v}
TAIL = int(os.environ.get("BW_TAIL", "78"))
FPS = 30
TS = float(os.environ.get("BW_TS", "0.15"))
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(1312)

# ------------------------------------------------------------------ physical numbers
BB_R, BB_KG = 0.109, 7.26                 # 16 lb bowling ball, 8.5 in diameter
TB_R, TB_KG = 0.0335, 0.058               # ITF tennis ball, 6.7 cm, 58 g
LANE_HW = 0.53                            # a real lane is 1.05 m wide
WALL_H = 0.32
RAMP = [(32.0, 3.6), (20.0, 1.2), (10.0, 0.8), (3.0, 0.5)]   # (degrees, length m) from the top down
MOVED = 0.03
STOP_V = 0.15

# tennis ball field: sparse rows whose gaps shrink, then a packed block, then a two-layer block
X_FIELD = float(os.environ.get("BW_X0", "1.4"))
G0, GQ = float(os.environ.get("BW_G0", "1.1")), float(os.environ.get("BW_GQ", "0.84"))
PACK_ROWS = int(os.environ.get("BW_PACK", "12"))
STACK_ROWS = int(os.environ.get("BW_STACK", "22"))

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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.035, 0.03, 0.08, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0


def principled(name, color, rough, metal=0.0, coat=0.0, sheen=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    for key, val in (("Coat Weight", coat), ("Sheen Weight", sheen)):
        try:
            b.inputs[key].default_value = val
        except KeyError:
            pass
    return m


def noisy(m, c0, c1, scale=6.0, stretch=None, detail=8.0):
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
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


def rigid(obj, kind="ACTIVE", shape="CONVEX_HULL", mass=1.0, fric=0.5, rest=0.1):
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
rbw.substeps_per_frame = int(os.environ.get("BW_SUB", "20"))
rbw.solver_iterations = 25
rbw.time_scale = TS

MAPLE = noisy(principled("Maple", (0.78, 0.55, 0.3), 0.18, coat=0.6), (0.66, 0.43, 0.22), (0.86, 0.64, 0.38), 3.0,
              stretch=(0.25, 14.0, 14.0))
GUTTER = principled("Gutter", (0.08, 0.08, 0.1), 0.35, metal=0.6)
FLOOR = principled("Floor", (0.03, 0.03, 0.05), 0.7)
PURPLE = noisy(principled("Bowl", (0.3, 0.05, 0.45), 0.08, coat=1.0), (0.16, 0.02, 0.3), (0.55, 0.1, 0.62), 2.2,
               detail=12.0)
FELT = noisy(principled("Felt", (0.6, 0.85, 0.03), 0.95, sheen=0.25), (0.5, 0.78, 0.02), (0.7, 0.92, 0.08), 40.0)
HOLE = principled("Hole", (0.01, 0.0, 0.02), 0.6)

# floor far below / around so the background is not a void
fl = box("Floor", (60, 30, 0.2), (8, 0, -0.42), FLOOR)
LANE_X0, LANE_X1 = -0.2, 22.0
lane = box("Lane", (LANE_X1 - LANE_X0, 2 * LANE_HW, 0.2), ((LANE_X0 + LANE_X1) / 2, 0, -0.1), MAPLE, bevel=0.01)
rigid(lane, "PASSIVE", "BOX", fric=0.35, rest=0.3)
for s in (-1, 1):
    w = box(f"Wall{s}", (LANE_X1 - LANE_X0 + 6, 0.08, WALL_H + 0.2), ((LANE_X0 + LANE_X1) / 2 - 3, s * (LANE_HW + 0.04),
                                                                    (WALL_H - 0.2) / 2), GUTTER, bevel=0.01)
    rigid(w, "PASSIVE", "BOX", fric=0.2, rest=0.5)
endw = box("End", (0.1, 2 * LANE_HW + 0.2, WALL_H + 0.2), (LANE_X1, 0, (WALL_H - 0.2) / 2), GUTTER)
rigid(endw, "PASSIVE", "BOX", fric=0.3, rest=0.4)

# ramp: segments end to end, steep at the top, flat at the bottom, ending at the lane start
x, z = LANE_X0, 0.0
segs = []
for ang, ln in reversed(RAMP):
    a = math.radians(ang)
    x0, z0 = x - ln * math.cos(a), z + ln * math.sin(a)
    segs.append((ang, ln, (x + x0) / 2, (z + z0) / 2))
    x, z = x0, z0
RAMP_TOP = (x, z)
for i, (ang, ln, cx, cz) in enumerate(segs):
    a = math.radians(ang)
    nz = (math.sin(a), 0, math.cos(a))
    seg = box(f"Ramp{i}", (ln + 0.02, 2 * LANE_HW, 0.1), (cx - 0.05 * nz[0], 0, cz - 0.05 * nz[2]), MAPLE,
              rot=(0, a, 0))
    rigid(seg, "PASSIVE", "BOX", fric=0.6, rest=0.1)
print("RAMP TOP", [round(v, 2) for v in RAMP_TOP], flush=True)

# bowling ball (three finger holes as dark discs so its roll is visible)
bpy.ops.mesh.primitive_uv_sphere_add(radius=BB_R, segments=64, ring_count=32)
bb = bpy.context.active_object
bb.name = "Bowling"
bpy.ops.object.shade_smooth()
bb.data.materials.append(PURPLE)
for dx, dy in ((0.0, 0.03), (0.025, -0.02), (-0.025, -0.02)):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.011, depth=0.004)
    hole = bpy.context.active_object
    hole.data.materials.append(HOLE)
    d = Vector((dx, dy, BB_R)).normalized() * (BB_R - 0.0012)
    hole.location = d
    hole.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    hole.parent = bb
a0 = math.radians(RAMP[0][0])
bb.location = (RAMP_TOP[0] + 0.25 * math.cos(a0) + BB_R * math.sin(a0), 0.0,
               RAMP_TOP[1] - 0.25 * math.sin(a0) + BB_R * math.cos(a0) + 0.003)
bb.rotation_euler = (0.4, 0.0, 0.3)
rb = rigid(bb, "ACTIVE", "SPHERE", mass=BB_KG, fric=0.35, rest=0.2)
rb.angular_damping = 0.02
rb.linear_damping = 0.0

# tennis balls
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=TB_R)
TB_ME = bpy.data.meshes.new("TennisMesh")
bm.to_mesh(TB_ME)
bm.free()
for p in TB_ME.polygons:
    p.use_smooth = True
TB_ME.materials.append(FELT)

D = 2 * TB_R + 0.002
ACROSS = int((2 * LANE_HW - 0.004) // D)
ys = [(-(ACROSS - 1) / 2 + j) * D for j in range(ACROSS)]
spots = []
xr, g, k = X_FIELD, G0, 0
while g > D * 1.15:
    jit = 0.0 if k % 2 == 0 else D / 2
    for y in ys:
        if abs(y + jit) < LANE_HW - TB_R:
            spots.append((xr, y + jit, TB_R + 0.0005))
    xr += g
    g *= GQ
    k += 1
SPARSE_ROWS = k
for r in range(PACK_ROWS):
    for y in ys:
        spots.append((xr, y, TB_R + 0.0005))
    xr += D
for r in range(STACK_ROWS):
    for y in ys:
        spots.append((xr, y, TB_R + 0.0005))
    for y in ys[:-1]:
        spots.append((xr + D / 2, y + D / 2, TB_R + 0.0005 + D * 0.82))
    xr += D
FIELD_END = xr
NT = len(spots)
print("TENNIS", NT, "sparse rows", SPARSE_ROWS, "field end", round(FIELD_END, 2), flush=True)
balls = []
for i, p in enumerate(spots):
    ob = bpy.data.objects.new(f"T{i}", TB_ME)
    sc.collection.objects.link(ob)
    ob.location = p
    ob.rotation_euler = Euler((rnd.uniform(0, 6.28), rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)))
    r = rigid(ob, "ACTIVE", "SPHERE", mass=TB_KG, fric=0.6, rest=0.75)
    r.use_deactivation = True
    r.use_start_deactivated = True
    r.angular_damping = 0.15
    r.linear_damping = 0.02
    balls.append(ob)
start = np.array(spots, np.float64)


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
sun.energy, sun.color = float(os.environ.get("BW_SUN", "1.2")), (1.0, 0.95, 0.88)
sun_ob = bpy.data.objects.new("Sun", sun)
sc.collection.objects.link(sun_ob)
sun_ob.rotation_euler = Euler((math.radians(40), 0, math.radians(-60)))
KEYE = float(os.environ.get("BW_KEY", "260"))
for i, xx in enumerate(np.arange(-2.0, 22.0, 4.0)):
    area(f"Strip{i}", (float(xx), 0.0, 2.6), KEYE, (1.0, 0.93, 0.85), 1.6, (float(xx), 0, 0))
area("Rim", (4, 3, 1.5), KEYE * 0.6, (0.75, 0.6, 1.0), 4, (6, 0, 0))
cd = bpy.data.cameras.new("Cam")
cd.lens = float(os.environ.get("BW_LENS", "80"))
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cd.clip_start = 0.05
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
YAW = math.radians(float(os.environ.get("BW_YAW", "-28")))
EL = float(os.environ.get("BW_EL", "0.32"))
CAM_DIR = Vector((-math.cos(YAW), math.sin(YAW), EL)).normalized()       # from target back toward the camera
D1, D2 = float(os.environ.get("BW_D1", "1.9")), float(os.environ.get("BW_D2", "1.7"))
LEAD = float(os.environ.get("BW_LEAD", "0.12"))


def place_cam(tx, f, fmax, tz=BB_R):
    u = min(1.0, max(0.0, (f - 1) / max(1, fmax - 1)))
    dist = D1 + (D2 - D1) * u
    target = Vector((tx + LEAD, 0.0, tz + 0.05))
    cam.location = target + CAM_DIR * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


if os.environ.get("BW_PROBE"):
    from bpy_extras.object_utils import world_to_camera_view

    for tx in (0.5, 6.0):
        place_cam(tx, 1, 700)
        bpy.context.view_layer.update()
        pts = []
        for dz in (-BB_R, BB_R):
            v = world_to_camera_view(sc, cam, Vector((tx, 0, BB_R + dz)))
            pts.append((v.x * 1080, (1 - v.y) * 1920))
        print(f"PROBE tx {tx}: ball y {pts[1][1]:.0f}-{pts[0][1]:.0f} = {abs(pts[0][1] - pts[1][1]) / 19.2:.1f}% "
              f"of frame, x {pts[0][0]:.0f}", flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ simulate in order, record, render
sc.frame_start, sc.frame_end = 1, MAXF + 400
rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, MAXF + 400
PRE = None
lane_entry = None
bbpos, tbpos, moved_n, vreal = [], [], [], []
times = []
t0 = time.time()
prev = np.array(bb.matrix_world.translation)
cam_x = cam_z = None
RFROM = int(os.environ.get("BW_RFROM", "110"))
EST_END = int(os.environ.get("BW_EST_END", "770"))     # expected last recorded frame, only paces the camera push-in
stop_f, end_f, low_run = None, None, 0
st = 0
while True:
    st += 1
    sc.frame_set(st)
    p = np.array(bb.matrix_world.translation)
    v = float(np.linalg.norm(p - prev)) * FPS / TS          # real metres per second
    prev = p
    if PRE is None and p[0] > X_FIELD - 1.0:
        PRE = st - RFROM                                     # recorded frame index (1-based) one metre before the field
        print("LANE frame", PRE + 1, "sim step", st, "speed", round(v, 2), flush=True)
        if os.environ.get("BW_LANEONLY"):
            sys.exit(0)
    if st > 4000:
        raise RuntimeError("runaway")
    if st < RFROM:
        continue
    f = st - RFROM + 1                                       # every frame from RFROM on is recorded (and rendered);
    # the post script picks the first frame so the clip is 24-26 s with the reveal in the last 2-3 s
    tp = np.array([o.matrix_world.translation for o in balls])
    n = int((np.linalg.norm(tp - start, axis=1) > MOVED).sum())
    bbpos.append(p)
    tbpos.append(tp.astype(np.float32))
    moved_n.append(n)
    vreal.append(v)
    if stop_f is None and PRE is not None:
        low_run = low_run + 1 if v < STOP_V else 0
        if low_run >= 6:
            stop_f = f - 5
            end_f = stop_f + TAIL
            print("STOP frame", stop_f, "moved", moved_n[stop_f - 1], flush=True)
        elif f >= MAXF:
            end_f = f
            print("NO STOP within", MAXF, flush=True)
    fmax = end_f or EST_END
    a = min(1.0, 1.0 / (0.35 * FPS))
    cam_x = p[0] if cam_x is None else cam_x + (p[0] - cam_x) * a
    cam_z = p[2] if cam_z is None else cam_z + (p[2] - cam_z) * a
    place_cam(cam_x, f, fmax, cam_z)
    if RENDER and (not STILLS or f in STILLS):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 60 == 0:
        print(f"FRAME {f} x {p[0]:.2f} v {v:.2f} m/s moved {n} {times[-1] if times else 0:.2f}s", flush=True)
    if end_f and f >= end_f:
        break

FR = len(bbpos)
bbpos = np.array(bbpos, np.float32)
tbpos = np.array(tbpos, np.float32)
moved_n = np.array(moved_n, np.int32)
vreal = np.array(vreal, np.float32)
spd = np.zeros((FR, NT), np.float32)
spd[1:] = np.linalg.norm(np.diff(tbpos, axis=0), axis=2) * FPS / TS
flung = [i for i in range(NT) if spd[:, i].max() > 25.0 or tbpos[-1, i, 2] < -1.0]
print("GUARD max tennis speed", round(float(spd.max()), 2), "flung", len(flung), flush=True)
answer = int(moved_n[stop_f - 1]) if stop_f else None
np.savez_compressed(os.path.join(OUT, "sim.npz"), bbpos=bbpos, tbpos=tbpos, moved=moved_n, vreal=vreal,
                    start=start.astype(np.float32))
res = dict(tennis_total=NT, tennis_kg=TB_KG, tennis_d_cm=round(2 * TB_R * 100, 1), bowling_kg=BB_KG,
           bowling_d_cm=round(2 * BB_R * 100, 1), time_scale=TS, pre_frames=PRE,
           entry_speed_ms=round(float(vreal[0]), 2), max_speed_ms=round(float(vreal.max()), 2),
           sparse_rows=SPARSE_ROWS, field_start_m=X_FIELD, field_end_m=round(FIELD_END, 2),
           stop_frame=stop_f, stop_seconds=round((stop_f - 1) / FPS, 3) if stop_f else None,
           stop_x_m=round(float(bbpos[stop_f - 1, 0]), 2) if stop_f else None, frames=FR,
           answer=answer, flung=len(flung), max_tennis_speed_ms=round(float(spd.max()), 2),
           rule="tennis balls moved more than 3 cm from their start, counted on the first frame the bowling ball's real "
                "speed stays under 0.15 m/s for 0.2 s",
           moved_by_second={str(s): int(moved_n[min(FR - 1, s * FPS)]) for s in range(0, 26, 2)})
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} tennis {NT} frames {FR} pre {PRE} ts {TS} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("RESULT", json.dumps(res))
