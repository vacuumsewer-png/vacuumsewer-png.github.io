"""3D SCALE Short (2 Dec 2026): apples drop one by one onto a giant balance, faster and faster, against one bowling ball.
How many apples until the scale tips?

Run headless:  blender -b -P blender/applescale3d.py -- OUTDIR [FRAMES] [SAMPLES] [RENDER]
Env AS_STILLS="1,300,600" renders only those output frames (preview); AS_LAST / AS_D0 / AS_R tune the drop schedule.
Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz (apple, ball and beam state per frame), OUTDIR/sim.json, OUTDIR/timing.txt.

Physics: the beam is a free rigid body on a hinge constraint (limits +-LIM rad). Both pans are children of the
beam in a compound collision shape. The ball (7.26 kg, a 16 lb bowling ball) sits in a cradle on the left pan.
Apples (0.18 kg each) are held out of sight as kinematic bodies and let go one at a time (the gaps between drops
shrink geometrically). Nothing is scripted to tip: Bullet balances the torques.
Measured answer: the number of apples lying in the right pan on the first frame the beam swings past level and
stays there. A torque check (apple weight x arm vs ball weight x arm at that frame) is stored as well.
The first PRE frames are simulated but not rendered, so apples are already falling on output frame 1.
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
OUT = os.path.abspath(argv[0] if argv else "out/3d_applescale")
FRAMES = int(argv[1]) if len(argv) > 1 else 780
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
STILLS = {int(v) for v in os.environ.get("AS_STILLS", "").split(",") if v}
FPS = 30
PRE = 75                              # pre-roll frames (beam settles on the ball, not rendered)
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(1202)

# ------------------------------------------------------------------ geometry and schedule
PZ = 2.4                              # pivot height
ARM = 2.0                             # pan centre distance from the pivot
LIM = float(os.environ.get("AS_LIM", "0.13"))        # hinge limit, rad (7.4 deg)
BALL_R, BALL_KG = 0.5, 7.26           # a 16 lb bowling ball (drawn 4.6x life size)
APPLE_R, APPLE_KG = 0.17, 0.18
N_APPLES = int(os.environ.get("AS_N", "60"))
D0 = float(os.environ.get("AS_D0", "0.9"))            # first gap between drops, s
Q = float(os.environ.get("AS_R", "0.965"))            # each gap is Q times the one before (faster and faster)
T0 = -0.45                                            # first apple is already falling on frame 1
SPAWN_Z = float(os.environ.get("AS_SPAWN", "10.4"))   # drop height (just above the top of the frame)
TRAY_X = (1.0, 3.0)                   # right pan, beam-local x range
TRAY_Y = 0.8
TRAY_Z = (0.2, 1.4)                   # local z range counted as "in the pan"


def release_times():
    t, out = T0, []
    for k in range(N_APPLES):
        out.append(t)
        t += D0 * Q ** k
    return out


REL_T = release_times()
REL_F = [PRE + int(round(t * FPS)) + 1 for t in REL_T]          # simulation frames
print("RELEASES(s)", [round(t, 1) for t in REL_T[::6]], flush=True)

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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.03, 0.07, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0


def principled(name, color, rough, metal=0.0, coat=0.0, emit=None, emit_strength=0.0):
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
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = emit_strength
    return m


def mat_apple():
    m = principled("Apple", (0.75, 0.04, 0.03), 0.30, coat=0.6)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.0
    noise.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.55, 0.02, 0.025, 1)
    ramp.color_ramp.elements[1].color = (0.95, 0.12, 0.05, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def mat_floor():
    m = principled("Floor", (0.015, 0.03, 0.06), 0.25)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    lines = []
    for ax in ("X", "Y"):
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 0.8
        fr = nt.nodes.new("ShaderNodeMath"); fr.operation = "FRACT"
        lt = nt.nodes.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.03
        nt.links.new(sep.outputs[ax], mul.inputs[0]); nt.links.new(mul.outputs[0], fr.inputs[0])
        nt.links.new(fr.outputs[0], lt.inputs[0]); lines.append(lt)
    mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MAXIMUM"
    nt.links.new(lines[0].outputs[0], mx.inputs[0]); nt.links.new(lines[1].outputs[0], mx.inputs[1])
    s = nt.nodes.new("ShaderNodeMath"); s.operation = "MULTIPLY"; s.inputs[1].default_value = 1.1
    nt.links.new(mx.outputs[0], s.inputs[0])
    b.inputs["Emission Color"].default_value = (0.1, 0.8, 0.7, 1)
    nt.links.new(s.outputs[0], b.inputs["Emission Strength"])
    return m


def rigid(obj, kind="ACTIVE", shape="CONVEX_HULL", mass=1.0, fric=0.7, rest=0.05):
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


bpy.ops.rigidbody.world_add()
rbw = sc.rigidbody_world
rbw.substeps_per_frame = 20
rbw.solver_iterations = 40
rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, PRE + FRAMES

bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
floor = bpy.context.active_object
floor.data.materials.append(mat_floor())
rigid(floor, "PASSIVE", "BOX")

# ------------------------------------------------------------------ the balance
BRASS = principled("Brass", (0.92, 0.62, 0.2), 0.28, metal=1.0)
STEEL = principled("Steel", (0.6, 0.63, 0.68), 0.3, metal=1.0)
DARK = principled("Plinth", (0.05, 0.06, 0.09), 0.4, metal=0.5)
PIVOT = Vector((0, 0, PZ))


def box(name, size, loc, mat, parent=None, bevel=0.025, render=True):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bevel:
        bv = o.modifiers.new("bev", "BEVEL")
        bv.width, bv.segments = bevel, 3
    for p in o.data.polygons:
        p.use_smooth = False
    if parent:
        o.parent = parent
    o.hide_render = not render
    return o


# plinth + two posts either side of the beam (the beam swings between them)
plinth = box("Plinth", (3.0, 2.0, 0.25), (0, 0, 0.125), DARK)
rigid(plinth, "PASSIVE", "BOX")
posts = []
for sy in (-0.5, 0.5):
    p = box("Post", (0.5, 0.22, PZ + 0.45), (0, sy, (PZ + 0.45) / 2 + 0.25), STEEL)
    rigid(p, "PASSIVE", "BOX")
    posts.append(p)
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.12, depth=1.3, location=PIVOT, rotation=(math.pi / 2, 0, 0))
axle = bpy.context.active_object
axle.data.materials.append(BRASS)

# the beam: visible bar (compound parent) + invisible collision boxes for bar, floors and walls (children)
beam = box("Beam", (6.5, 0.3, 0.22), PIVOT, BRASS, bevel=0.03)
col = [("bar", (6.5, 0.3, 0.22), (0, 0, 0))]
H, T = 0.7, 0.1
for s in (-1, 1):
    cx = s * ARM
    col += [("floor", (2.0, 1.6, T), (cx, 0, 0.11 + T / 2)),
            ("outer", (T, 1.6, H), (s * (ARM + 1.0 - T / 2), 0, 0.11 + T + H / 2)),
            ("inner", (T, 1.6, H), (s * (ARM - 1.0 + T / 2), 0, 0.11 + T + H / 2)),
            ("front", (2.0, T, H), (cx, -0.8 + T / 2, 0.11 + T + H / 2)),
            ("back", (2.0, T, H), (cx, 0.8 - T / 2, 0.11 + T + H / 2))]
BALL_C = Vector((-ARM, 0, 0.11 + T + BALL_R - 0.03))
for s_, (nm, size, loc) in enumerate(col):
    o = box(f"c_{nm}{s_}", size, PIVOT + Vector(loc), BRASS if nm != "bar" else BRASS, parent=beam,
            render=(nm != "bar"), bevel=0.02 if nm != "bar" else 0)
    o.matrix_parent_inverse = beam.matrix_world.inverted()
    rigid(o, "PASSIVE", "BOX")
# cradle for the ball: two low chocks so it stays put while the pan tips
for sx in (-1, 1):
    o = box("chock", (0.16, 0.9, 0.3), PIVOT + Vector((-ARM + sx * 0.5, 0, 0.11 + T + 0.15)), BRASS, parent=beam, bevel=0.03)
    o.matrix_parent_inverse = beam.matrix_world.inverted()
    rigid(o, "PASSIVE", "BOX")
brb = rigid(beam, "ACTIVE", "COMPOUND", mass=40.0, fric=0.7, rest=0.0)
brb.angular_damping = 0.45
brb.linear_damping = 0.2

# hinge between the left post and the beam, axis along y
hinge = bpy.data.objects.new("Hinge", None)
sc.collection.objects.link(hinge)
hinge.location = PIVOT
hinge.rotation_euler = (math.pi / 2, 0, 0)
bpy.context.view_layer.objects.active = hinge
bpy.ops.rigidbody.constraint_add(type="HINGE")
hc = hinge.rigid_body_constraint
hc.object1, hc.object2 = posts[0], beam
hc.use_limit_ang_z = True
hc.limit_ang_z_lower, hc.limit_ang_z_upper = -LIM, LIM
hc.disable_collisions = True

# ------------------------------------------------------------------ the bowling ball
MINT = principled("Mint", (0.1, 0.92, 0.55), 0.1, coat=1.0)
HOLE = principled("Hole", (0.01, 0.02, 0.02), 0.5)
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=BALL_R, location=PIVOT + BALL_C)
ball = bpy.context.active_object
ball.name = "Ball"
bpy.ops.object.shade_smooth()
ball.data.materials.append(MINT)
rigid(ball, "ACTIVE", "SPHERE", mass=BALL_KG, fric=0.6, rest=0.0).angular_damping = 0.5
ball.rotation_euler = (math.radians(-35), 0, math.radians(20))      # finger holes face the camera
for hx, hz in ((-0.10, 0.12), (0.10, 0.12), (0.0, -0.13)):
    d = Vector((hx, 0.0, hz))
    d.y = -math.sqrt(max(0.0, 1.0 - d.x ** 2 - d.z ** 2))
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.042 if hz > 0 else 0.052, depth=0.12,
                                        location=(0, 0, 0))
    h = bpy.context.active_object
    h.data.materials.append(HOLE)
    h.parent = ball
    # ball's local frame is rotated; compute the hole axis in the ball's local space so it faces -y in the world
    inv = ball.rotation_euler.to_matrix().inverted()
    n_local = inv @ d.normalized()
    h.location = n_local * BALL_R
    h.rotation_euler = n_local.to_track_quat("Z", "Y").to_euler()

# ------------------------------------------------------------------ apples
APPLE_MESH = bpy.data.meshes.new("AppleMesh")
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=14, radius=APPLE_R)
for v in bm.verts:
    x, y, z = v.co
    rho = math.hypot(x, y) / APPLE_R
    z *= 0.9
    if z > 0:
        z -= 0.045 * math.exp(-(rho / 0.35) ** 2)
    else:
        z += 0.025 * math.exp(-(rho / 0.35) ** 2)
    v.co = Vector((x * (1.0 + 0.03 * math.sin(5 * math.atan2(y, x))), y, z))
for f in bm.faces:
    f.smooth = True
bm.to_mesh(APPLE_MESH)
bm.free()
APPLE_MAT = mat_apple()
STEM = principled("Stem", (0.22, 0.12, 0.05), 0.7)
apples = []
PARK = lambda i: Vector((40 + 1.2 * i, 8.0, 0.5))                 # noqa: E731
for i in range(N_APPLES):
    ob = bpy.data.objects.new(f"Apple{i}", APPLE_MESH)
    sc.collection.objects.link(ob)
    ob.data.materials.clear()
    ob.data.materials.append(APPLE_MAT)
    ob.location = PARK(i)
    rb = rigid(ob, "ACTIVE", "CONVEX_HULL", mass=APPLE_KG, fric=0.7, rest=0.05)
    rb.angular_damping = 0.6
    rb.linear_damping = 0.05
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.012, depth=0.1, location=(0, 0, 0))
    st = bpy.context.active_object
    st.data.materials.append(STEM)
    st.parent = ob
    st.location = (0.0, 0.0, APPLE_R * 0.9 - 0.035)
    st.rotation_euler = (0.2, 0.0, 0.0)
    apples.append(ob)

for i, ob in enumerate(apples):
    rf = REL_F[i]
    ob.rigid_body.kinematic = True
    ob.keyframe_insert("rigid_body.kinematic", frame=1)
    ob.keyframe_insert("location", frame=1)
    spawn = Vector((rnd.uniform(-0.55, 0.55) + ARM, rnd.uniform(-0.4, 0.4), SPAWN_Z))
    ob.location = spawn
    ob.rotation_euler = Euler((rnd.uniform(0, 6.28), rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)))
    ob.keyframe_insert("location", frame=rf - 1)
    ob.keyframe_insert("rotation_euler", frame=rf - 1)
    ob.rigid_body.kinematic = False
    ob.keyframe_insert("rigid_body.kinematic", frame=rf)
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"

# ------------------------------------------------------------------ lights and camera (slow push-in)
def area(name, loc, energy, color, size, target=(0, 0, 2.0)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


area("Key", (5, -9, 11), 2600, (1.0, 0.93, 0.85), 5)
area("Rim", (-7, 5, 7), 1800, (0.45, 0.75, 1.0), 4)
area("Fill", (0, -10, 2.5), 500, (1.0, 0.8, 0.8), 6)
cd = bpy.data.cameras.new("Cam")
cd.lens = 36
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
CAM_DIR = Vector((0.0, -1.0, 0.30)).normalized()
for f, dist, tz in ((PRE + 1, float(os.environ.get("AS_D1", "15.0")), 3.9), (PRE + FRAMES, float(os.environ.get("AS_D2", "13.6")), 3.7)):
    target = Vector((0, 0, tz))
    cam.location = target + CAM_DIR * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
for fc in cam.animation_data.action.fcurves:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"            # the push-in is already moving on frame 1

# ------------------------------------------------------------------ simulate in order, record, render
NA = N_APPLES
apos = np.zeros((FRAMES, NA, 3), np.float32)
bpos = np.zeros((FRAMES, 3), np.float32)
angle = np.zeros(FRAMES + PRE, np.float32)
times = []
t0 = time.time()
for s in range(1, PRE + FRAMES + 1):
    sc.frame_set(s)
    angle[s - 1] = beam.matrix_world.to_euler("XYZ").y
    f = s - PRE
    if f < 1:
        continue
    for i, ob in enumerate(apples):
        apos[f - 1, i] = ob.matrix_world.translation
    bpos[f - 1] = ball.matrix_world.translation
    if RENDER and (not STILLS or f in STILLS):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 60 == 0:
        print(f"FRAME {f}/{FRAMES} angle {angle[s - 1]:+.3f} {times[-1] if times else 0:.2f}s", flush=True)
ang = angle[PRE:]


def in_pan(p, th):
    """beam-local test: is the apple in the right pan?"""
    if p[0] > 20:
        return False
    d = p - np.array([0, 0, PZ])
    c, sn = math.cos(th), math.sin(th)
    lx = d[0] * c - d[2] * sn            # rotation about y by -th
    lz = d[0] * sn + d[2] * c
    return TRAY_X[0] < lx < TRAY_X[1] and abs(d[1]) < TRAY_Y and TRAY_Z[0] < lz < TRAY_Z[1]


in_count = np.array([sum(in_pan(apos[f, i], ang[f]) for i in range(NA)) for f in range(FRAMES)])
# tip = first frame the beam swings past level (+) and stays there for 10 frames
tip = None
for f in range(FRAMES - 10):
    if ang[f] > 0.0 and (ang[f:f + 10] > 0.0).all():
        tip = f + 1
        break
answer = int(in_count[tip - 1]) if tip else None
check = None
if tip:
    f = tip - 1
    ta = sum(APPLE_KG * (apos[f, i, 0]) for i in range(NA) if in_pan(apos[f, i], ang[f]))
    tb = BALL_KG * abs(bpos[f, 0])
    check = dict(apple_torque=round(float(ta), 3), ball_torque=round(float(tb), 3),
                 apple_mean_arm_m=round(float(ta / (APPLE_KG * answer)), 3), ball_arm_m=round(float(abs(bpos[f, 0])), 3))
np.savez_compressed(os.path.join(OUT, "sim.npz"), apos=apos, bpos=bpos, angle=ang, in_count=in_count)
res = dict(apples_total=NA, ball_kg=BALL_KG, apple_kg=APPLE_KG, mass_ratio=round(BALL_KG / APPLE_KG, 2),
           tip_frame=tip, tip_seconds=round((tip - 1) / FPS, 3) if tip else None, answer=answer, torque_check=check,
           release_seconds=[round(t, 3) for t in REL_T], limit_rad=LIM,
           rule="apples lying in the right pan on the first frame the beam swings past level and stays there",
           in_pan_by_second={str(k): int(in_count[min(FRAMES - 1, int(k * FPS))]) for k in range(0, 27, 2)})
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} apples {NA} frames {FRAMES} pre {PRE} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "release_seconds"}))
print("ANGLE@", {s_: round(float(ang[int(s_ * FPS)]), 3) for s_ in (0, 3, 6, 9, 12, 15, 18, 20, 21, 22, 23, 25) if int(s_ * FPS) < FRAMES})
print("DONE", open(os.path.join(OUT, "timing.txt")).read())
