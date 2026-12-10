"""3D SCALE Short (7 Dec 2026): 2-liter soda bottles drop into a steel tub that hangs off a loading dock on a rope.
The rope runs over a pulley to a 200 kg steel safe standing on the concrete dock. How many bottles until the safe slides?

Run headless:  blender -b -P blender/safedrag3d.py -- OUTDIR [FRAMES] [SAMPLES] [RENDER]
Env SD_STILLS="1,300,600" renders only those output frames (preview); SD_D0 / SD_R tune the drop schedule.
Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz, OUTDIR/sim.json, OUTDIR/timing.txt.

Physics: bottles (2.1 kg each: 2 L of soda plus the PET bottle) are Bullet rigid bodies, held out of sight as kinematic
bodies and let go one at a time, the gaps between drops shrinking geometrically. The tub is one kinematic collision mesh.
Each frame the script sums the weight of the bottles Bullet has left at rest in the tub (inside the wall, below the rim,
moving under 0.5 m/s) plus the 15 kg tub. The safe holds by static friction until that hanging weight beats
mu_s x 200 kg (mu_s = 0.6, steel plate on concrete measured 0.57-0.70 by Rabbat & Russell, ASCE 1985). Then it slides
under kinetic friction (mu_k = 0.45, our setting): a = g (W - mu_k M) / (M + W), until the tub lands on the floor.
Nothing is keyed to slide at a chosen moment. The pull of a falling bottle's impact is ignored (only resting weight counts).
Measured answer: the number of settled bottles in the tub on the first frame their weight (plus the tub) beats friction.
The first PRE frames are simulated but not rendered, so bottles are already falling on output frame 1.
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
OUT = os.path.abspath(argv[0] if argv else "out/3d_safedrag")
FRAMES = int(argv[1]) if len(argv) > 1 else 780
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
STILLS = {int(v) for v in os.environ.get("SD_STILLS", "").split(",") if v}
FPS = 30
PRE = 45
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(1207)
G = 9.81

# ------------------------------------------------------------------ physical numbers
SAFE_KG = 200.0
MU_S, MU_K = 0.6, 0.45
TUB_KG = 15.0
BOT_KG = 2.1
N_BOT = int(os.environ.get("SD_N", "64"))

# ------------------------------------------------------------------ geometry (metres, real size)
DOCK = 1.1                   # dock top height, edge at x = 0
SW, SD_, SH = 0.8, 0.75, 1.3   # safe width (x), depth (y), height
SX1 = float(os.environ.get("SD_SX1", "-1.0"))   # safe right face x at rest
PR = 0.14                      # pulley radius
PX, PZ = 0.45, DOCK + 0.45     # pulley axle
TX = PX + PR                   # tub axis x (rope hangs straight down from the pulley)
TR, TH, TT = 0.45, 0.45, 0.025 # tub inner-ish radius at the bottom, height, wall
TB0 = 0.45                    # tub bottom height at rest
BAIL = 0.34                    # bail apex above the rim
BR, BH = 0.054, 0.31           # bottle radius, height

D0 = float(os.environ.get("SD_D0", "0.80"))
Q = float(os.environ.get("SD_R", "0.972"))
T0 = -0.40
SPAWN_Z = float(os.environ.get("SD_SPAWN", "4.6"))


def release_times():
    t, out = T0, []
    for k in range(N_BOT):
        out.append(t)
        t += D0 * Q ** k
    return out


REL_T = release_times()
REL_F = [PRE + int(round(t * FPS)) + 1 for t in REL_T]
print("RELEASES(s)", [round(t, 1) for t in REL_T[::5]], flush=True)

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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.02, 0.06, 1)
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


def noisy(m, c0, c1, scale=6.0):
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 8.0
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color = (*c0, 1)
    r.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(n.outputs["Fac"], r.inputs[0])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    return m


def mat_bottle():
    """green PET lemon-lime soda bottle with a plain red label band (object z), no brand"""
    m = principled("Soda", (0.08, 0.62, 0.16), 0.1, coat=1.0)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -BH / 2
    mr.inputs["From Max"].default_value = BH / 2
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0.08, 0.62, 0.16, 1)
    e[1].position, e[1].color = 0.30, (0.9, 0.07, 0.05, 1)
    e3 = e.new(0.58)
    e3.color = (0.08, 0.62, 0.16, 1)
    nt.links.new(mr.outputs["Result"], ramp.inputs[0])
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


def box(name, size, loc, mat, bevel=0.02):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bevel:
        bv = o.modifiers.new("bev", "BEVEL")
        bv.width, bv.segments = bevel, 3
    return o


def lathe(name, prof, segs=32, smooth=True):
    """revolve a closed (r, z) profile about the z axis into a mesh"""
    bm = bmesh.new()
    rings = []
    for k in range(segs):
        a = 2 * math.pi * k / segs
        rings.append([bm.verts.new((r * math.cos(a), r * math.sin(a), z)) for r, z in prof])
    n = len(prof)
    for k in range(segs):
        r0, r1 = rings[k], rings[(k + 1) % segs]
        for j in range(n):
            j1 = (j + 1) % n
            vs = [r0[j], r1[j], r1[j1], r0[j1]]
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
    for f in bm.faces:
        f.smooth = smooth
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


bpy.ops.rigidbody.world_add()
rbw = sc.rigidbody_world
rbw.substeps_per_frame = 30
rbw.solver_iterations = 30
rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, PRE + FRAMES

CONC = noisy(principled("Concrete", (0.45, 0.45, 0.46), 0.85), (0.32, 0.32, 0.34), (0.55, 0.55, 0.56), 9.0)
GROUND = noisy(principled("Ground", (0.08, 0.07, 0.1), 0.6), (0.05, 0.045, 0.07), (0.12, 0.11, 0.15), 3.0)
STEEL = principled("Steel", (0.62, 0.64, 0.68), 0.3, metal=1.0)
GALV = noisy(principled("Galv", (0.7, 0.72, 0.74), 0.42, metal=0.55), (0.6, 0.62, 0.66), (0.86, 0.88, 0.9), 14.0)
COBALT = principled("Cobalt", (0.03, 0.14, 0.75), 0.4, metal=0.6, coat=0.3)
BRASS = principled("Brass", (0.95, 0.68, 0.22), 0.25, metal=1.0)
ROPE = noisy(principled("Rope", (0.85, 0.72, 0.45), 0.8), (0.7, 0.55, 0.3), (0.95, 0.85, 0.6), 60.0)
YELLOW = principled("Yellow", (1.0, 0.75, 0.0), 0.5)
DARKM = principled("Dark", (0.02, 0.02, 0.03), 0.5)

bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
floor = bpy.context.active_object
floor.data.materials.append(GROUND)
rigid(floor, "PASSIVE", "BOX", fric=0.6)

dock = box("Dock", (6.0, 4.0, DOCK), (-3.0, 0.5, DOCK / 2), CONC, bevel=0.02)
rigid(dock, "PASSIVE", "BOX")
# yellow safety edge along the dock lip
box("Lip", (0.12, 4.0, 0.012), (-0.06, 0.5, DOCK + 0.006), YELLOW, bevel=0)

# ------------------------------------------------------------------ the safe (moved by script, no rigid body)
safe = box("Safe", (SW, SD_, SH), (SX1 - SW / 2, 0, DOCK + SH / 2), COBALT, bevel=0.04)
parts = []
door = box("Door", (SW - 0.14, 0.03, SH - 0.16), (SX1 - SW / 2, -SD_ / 2 - 0.012, DOCK + SH / 2), COBALT, bevel=0.015)
parts.append(door)
bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.12, depth=0.05,
                                    location=(SX1 - SW / 2 + 0.08, -SD_ / 2 - 0.045, DOCK + SH * 0.62), rotation=(math.pi / 2, 0, 0))
dial = bpy.context.active_object
dial.data.materials.append(BRASS)
parts.append(dial)
for a in range(3):                                         # handle spokes
    ang_ = a * 2 * math.pi / 3 + 0.3
    c = Vector((SX1 - SW / 2 + 0.08, -SD_ / 2 - 0.07, DOCK + SH * 0.40))
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.016, depth=0.2,
                                        location=c + Vector((0.1 * math.cos(ang_), 0, 0.1 * math.sin(ang_))),
                                        rotation=(0, -ang_ + math.pi / 2, 0))
    sp = bpy.context.active_object
    sp.data.materials.append(BRASS)
    parts.append(sp)
for hz in (0.25, 0.75):                                     # hinges on the left edge
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.03, depth=0.16,
                                        location=(SX1 - SW + 0.05, -SD_ / 2 - 0.02, DOCK + SH * hz))
    hg = bpy.context.active_object
    hg.data.materials.append(STEEL)
    parts.append(hg)
HOOK_Z = PZ + PR
bpy.ops.mesh.primitive_torus_add(major_radius=0.05, minor_radius=0.014, location=(SX1 + 0.04, 0, HOOK_Z),
                                 rotation=(math.pi / 2, 0, 0))
eye = bpy.context.active_object
eye.data.materials.append(STEEL)
parts.append(eye)
for p_ in parts:
    p_.parent = safe
    p_.matrix_parent_inverse = safe.matrix_world.inverted()
SAFE_X0 = safe.location.x

# ------------------------------------------------------------------ pulley on a bracket at the dock edge
for sy in (-0.075, 0.075):
    box("Bracket", (PX + 0.25, 0.025, 0.08), ((PX - 0.25) / 2 + 0.06, sy, PZ - 0.02), STEEL, bevel=0.008)
    box("Leg", (0.08, 0.025, PZ - DOCK), (-0.1, sy, (PZ + DOCK) / 2), STEEL, bevel=0.008)
    box("Cheek", (0.2, 0.02, 0.2), (PX, sy, PZ), STEEL, bevel=0.01)
wheel_me = lathe("Wheel", [(0.02, -0.04), (PR + 0.02, -0.04), (PR - 0.01, 0.0), (PR + 0.02, 0.04), (0.02, 0.04)], segs=40)
wheel = bpy.data.objects.new("Wheel", wheel_me)
sc.collection.objects.link(wheel)
wheel.data.materials.append(BRASS)
wheel.location = (PX, 0, PZ)
wheel.rotation_euler = (math.pi / 2, 0, 0)
spokes = []
for a in range(4):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    sk = bpy.context.active_object
    sk.scale = (PR * 1.7, 0.02, 0.05)
    sk.rotation_euler = (0, 0, a * math.pi / 4)
    sk.data.materials.append(STEEL)
    sk.parent = wheel
    spokes.append(sk)

# ------------------------------------------------------------------ the tub (kinematic collision mesh, moved by script)
prof = [(0.0, 0.0), (TR, 0.0), (TR + 0.07, TH), (TR + 0.07 + 0.02, TH + 0.01), (TR + 0.07 + 0.02, TH + 0.03),
        (TR + 0.07 - TT, TH + 0.03), (TR - TT, TT), (0.0, TT)]
tub_me = lathe("Tub", prof, segs=40, smooth=True)
tub = bpy.data.objects.new("Tub", tub_me)
sc.collection.objects.link(tub)
tub.data.materials.append(GALV)
tub.location = (TX, 0, TB0)
# collision tub (hidden): same inner surface, wall and floor 3x thicker outward/downward, so the pile cannot push
# a bottle neck through the thin visible wall
CW = 0.075
prof_c = [(0.0, -CW + TT), (TR + CW - TT, -CW + TT), (TR + CW - TT + 0.07, TH + 0.03), (TR + 0.07 - TT, TH + 0.03),
          (TR - TT, TT), (0.0, TT)]
tubcol = bpy.data.objects.new("TubCol", lathe("TubCol", prof_c, segs=40, smooth=False))
sc.collection.objects.link(tubcol)
tubcol.location = (TX, 0, TB0)
tubcol.hide_render = True
trb = rigid(tubcol, "PASSIVE", "MESH", fric=0.6, rest=0.05)
trb.kinematic = True
trb.collision_margin = 0.004
RIM = TH + 0.03
# the pulley block (cheeks, wheel, bracket end) gets a hidden collider so a stray bottle bounces off it
pbox = box("PulleyCol", (0.36, 0.2, 0.36), (PX, 0, PZ), STEEL, bevel=0)
pbox.hide_render = True
rigid(pbox, "PASSIVE", "BOX", fric=0.5, rest=0.1)
# bail: two rods from the rim to the apex where the rope ties on
for sx in (-1, 1):
    a_ = Vector((sx * (TR + 0.09), 0, RIM))
    b_ = Vector((0, 0, RIM + BAIL))
    mid, d = (a_ + b_) / 2, b_ - a_
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.012, depth=d.length, location=Vector((TX, 0, TB0)) + mid)
    rod = bpy.context.active_object
    rod.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    rod.data.materials.append(STEEL)
    rod.parent = tub
    rod.matrix_parent_inverse = tub.matrix_world.inverted()


def rope_seg(name):
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.016, depth=1.0, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(ROPE)
    return o


rope_h, rope_h2, rope_v = rope_seg("RopeH"), rope_seg("RopeH2"), rope_seg("RopeV")


def seg_between(o, a, b):
    d = b - a
    o.location = (a + b) / 2
    o.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    o.scale = (1, 1, d.length)


def place_ropes(xs, s):
    """horizontal rope safe eye -> pulley top (sagging by its slack once the tub has landed and the safe coasts on),
    vertical pulley side -> bail apex. Total rope length is kept: slack = xs - s."""
    x0 = SX1 + 0.08 + xs
    span = PX - x0
    slack = max(0.0, xs - s)
    sag = math.sqrt(max(0.0, ((span + slack) / 2) ** 2 - (span / 2) ** 2))
    a, b = Vector((x0, 0, HOOK_Z)), Vector((PX, 0, HOOK_Z))
    m = Vector(((x0 + PX) / 2, 0, HOOK_Z - sag))
    seg_between(rope_h, a, m)
    seg_between(rope_h2, m, b)
    ztop = TB0 - s + RIM + BAIL
    rope_v.location = (TX, 0, (ztop + PZ) / 2)
    rope_v.rotation_euler = (0, 0, 0)
    rope_v.scale = (1, 1, PZ - ztop)


# ------------------------------------------------------------------ bottles
bot_prof = [(0.0, -BH / 2), (BR * 0.8, -BH / 2), (BR, -BH / 2 + 0.025), (BR, BH / 2 - 0.12), (BR * 0.9, BH / 2 - 0.09),
            (BR * 0.55, BH / 2 - 0.06), (0.017, BH / 2 - 0.04), (0.017, BH / 2 - 0.012), (0.0, BH / 2 - 0.012)]
BOT_ME = lathe("Bottle", bot_prof, segs=24)
BOT_MAT = mat_bottle()
CAP = principled("Cap", (0.05, 0.4, 0.1), 0.35)
bottles = []
PARK = lambda i: Vector((30 + 0.4 * i, 10.0, 0.2))           # noqa: E731
for i in range(N_BOT):
    ob = bpy.data.objects.new(f"Bot{i}", BOT_ME)
    sc.collection.objects.link(ob)
    ob.data.materials.append(BOT_MAT)
    ob.location = PARK(i)
    rb = rigid(ob, "ACTIVE", "CONVEX_HULL", mass=BOT_KG, fric=0.5, rest=0.15)
    rb.angular_damping = 0.4
    rb.linear_damping = 0.04
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.02, depth=0.025, location=(0, 0, 0))
    cp = bpy.context.active_object
    cp.data.materials.append(CAP)
    cp.parent = ob
    cp.location = (0, 0, BH / 2 - 0.0245)        # cap top flush with the hull top, so no part sticks out of the collider
    bottles.append(ob)

for i, ob in enumerate(bottles):
    rf = REL_F[i]
    ob.rigid_body.kinematic = True
    ob.keyframe_insert("rigid_body.kinematic", frame=1)
    ob.keyframe_insert("location", frame=1)
    # alternate sides so consecutive bottles never overlap at the spawn point (overlapping hulls get thrown out)
    side = 1 if i % 2 else -1
    # lanes at y = +-0.26, clear of the pulley block (|y| < 0.1) and the rope/bail plane (y = 0)
    ob.location = Vector((TX + side * 0.05 + rnd.uniform(-0.03, 0.03), -side * 0.26 + rnd.uniform(-0.03, 0.03),
                          SPAWN_Z + rnd.uniform(0, 0.15)))
    ob.rotation_euler = Euler((rnd.uniform(0, 6.28), rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)))
    # appear 2 frames early and hold still there, so Bullet hands over zero velocity
    ob.keyframe_insert("location", frame=rf - 2)
    ob.keyframe_insert("rotation_euler", frame=rf - 2)
    ob.keyframe_insert("location", frame=rf - 1)
    ob.rigid_body.kinematic = False
    ob.keyframe_insert("rigid_body.kinematic", frame=rf)
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


# ------------------------------------------------------------------ lights and camera
def area(name, loc, energy, color, size, target=(0, 0, 1.8)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


KEYE = float(os.environ.get("SD_KEY", "520"))
area("Key", (3, -6, 7), KEYE, (1.0, 0.94, 0.86), 4)
area("Rim", (-4, 4, 5), KEYE * 0.7, (0.6, 0.7, 1.0), 3)
area("Fill", (1, -7, 1.5), KEYE * 0.2, (1.0, 0.85, 0.9), 5)
cd = bpy.data.cameras.new("Cam")
cd.lens = float(os.environ.get("SD_LENS", "35"))
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
YAW = math.radians(float(os.environ.get("SD_YAW", "50")))
CAM_DIR = Vector((math.sin(YAW), -math.cos(YAW), float(os.environ.get("SD_EL", "0.62")))).normalized()
TGX = float(os.environ.get("SD_TX", "0.0"))
TGX2 = float(os.environ.get("SD_TX2", str(TGX)))
for f, dist, tz, tx in ((PRE + 1, float(os.environ.get("SD_D1", "5.4")), float(os.environ.get("SD_Z1", "1.35")), TGX),
                        (PRE + FRAMES, float(os.environ.get("SD_D2", "5.3")), float(os.environ.get("SD_Z2", "1.3")), TGX2)):
    target = Vector((tx, 0, tz))
    cam.location = target + CAM_DIR * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
for fc in cam.animation_data.action.fcurves:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"

if os.environ.get("SD_PROBE"):
    # framing check without simulating: pixel boxes of the safe and the tub at the start and at the end pose
    from bpy_extras.object_utils import world_to_camera_view
    Wm = TUB_KG + (math.floor((MU_S * SAFE_KG - TUB_KG) / BOT_KG) + 1) * BOT_KG
    a = G * (Wm - MU_K * SAFE_KG) / (SAFE_KG + Wm)
    drop = TB0 - 0.002
    coast = 2 * a * drop / (2 * MU_K * G)
    for fr, s, xs in ((PRE + 1, 0.0, 0.0), (PRE + int(FRAMES * 0.88), 0.0, 0.0), (PRE + FRAMES, drop, drop + coast)):
        safe.location.x = SAFE_X0 + xs
        tub.location.z = TB0 - s
        sc.frame_set(fr)
        bpy.context.view_layer.update()
        out = []
        for ob in (safe, tub):
            pts = [world_to_camera_view(sc, cam, ob.matrix_world @ v.co) for v in ob.data.vertices]
            xs_ = [p.x * 1080 for p in pts]
            ys_ = [(1 - p.y) * 1920 for p in pts]
            out.append(f"{ob.name} x {min(xs_):.0f}-{max(xs_):.0f} y {min(ys_):.0f}-{max(ys_):.0f}")
        sh = max((1 - p.y) * 1920 for p in [world_to_camera_view(sc, cam, safe.matrix_world @ Vector(c)) for c in safe.bound_box]) - \
            min((1 - p.y) * 1920 for p in [world_to_camera_view(sc, cam, safe.matrix_world @ Vector(c)) for c in safe.bound_box])
        print(f"PROBE f{fr - PRE} " + " | ".join(out) + f" | safe {sh / 19.2:.1f}% of height", flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ simulate in order, record, render
NB = N_BOT
bpos = np.zeros((FRAMES, NB, 3), np.float32)
slide = np.zeros(FRAMES + PRE, np.float32)
load = np.zeros(FRAMES + PRE, np.float32)
settled = np.zeros(FRAMES + PRE, np.int32)
times = []
t0 = time.time()
DT = 1.0 / FPS
SETTLE = 0.5
DROP = TB0 - 0.002                    # the tub stops when its bottom reaches the floor
s_, v_ = 0.0, 0.0
moving, cross_s, cross_n, land_s, stop_s = False, None, None, None, None
xs_, vs_ = 0.0, 0.0                   # safe displacement and speed (equal to the tub's until the rope goes slack)
safe_x = np.zeros(FRAMES + PRE, np.float32)
clips, pulley_hits = [], []
HULL_PTS = [Vector((0, 0, BH / 2 - 0.012))]
HULL_PTS += [Vector((0.02 * math.cos(k * math.pi / 4), 0.02 * math.sin(k * math.pi / 4), BH / 2 - 0.012)) for k in range(8)]
for zr, rr in ((-BH / 2, BR * 0.8), (-BH / 2 + 0.025, BR), (BH / 2 - 0.12, BR), (BH / 2 - 0.06, BR * 0.55)):
    HULL_PTS += [Vector((rr * math.cos(k * math.pi / 4), rr * math.sin(k * math.pi / 4), zr)) for k in range(8)]
prevp = [np.array(ob.matrix_world.translation) for ob in bottles]


def in_tub(p, s):
    d = math.hypot(p[0] - TX, p[1])
    zb = TB0 - s
    return p[0] < 20 and d < TR + 0.05 and zb + TT < p[2] < zb + RIM + 0.02


for st in range(1, PRE + FRAMES + 1):
    if st > 1:
        n = 0
        for i, ob in enumerate(bottles):
            p = np.array(ob.matrix_world.translation)
            v = np.linalg.norm(p - prevp[i]) * FPS
            prevp[i] = p
            if v < SETTLE + (v_ if moving else 0.0) and in_tub(p, s_):
                n += 1
        W = TUB_KG + n * BOT_KG
        settled[st - 1], load[st - 1] = n, W
        if not moving and W > MU_S * SAFE_KG:
            moving, cross_s, cross_n = True, st, n
        if moving and land_s is None:
            Wm = TUB_KG + (cross_n or n) * BOT_KG          # mass on the rope from the moment it lets go
            a = G * (Wm - MU_K * SAFE_KG) / (SAFE_KG + Wm)
            for k in range(10):
                if land_s is None:
                    v_ += a * DT / 10
                    s_ += v_ * DT / 10
                    xs_ = s_
                    if s_ >= DROP:                         # tub lands: rope goes slack, the safe coasts on
                        xs_ += DROP - s_
                        s_, vs_, land_s = DROP, v_, st
                elif stop_s is None:                       # rest of the landing frame: friction only
                    vs_ -= MU_K * G * DT / 10
                    if vs_ <= 0.0:
                        vs_, stop_s = 0.0, st
                    else:
                        xs_ += vs_ * DT / 10
        elif land_s is not None and stop_s is None:
            for _ in range(10):                            # rope slack: only kinetic friction acts on the safe
                vs_ -= MU_K * G * DT / 10
                if vs_ <= 0.0:
                    vs_, stop_s = 0.0, st
                    break
                xs_ += vs_ * DT / 10
    slide[st - 1] = s_
    safe_x[st - 1] = xs_
    safe.location.x = SAFE_X0 + xs_
    tub.location.z = TB0 - s_
    tubcol.location.z = TB0 - s_
    wheel.rotation_euler = (math.pi / 2, 0, -s_ / PR)
    place_ropes(xs_, s_)
    sc.frame_set(st)
    f = st - PRE
    if f < 1:
        continue
    zb_ = TB0 - s_
    for i, ob in enumerate(bottles):
        bpos[f - 1, i] = ob.matrix_world.translation
        if ob.matrix_world.translation.x > 20:
            continue
        # clipping guard: any hull sample point (neck tip, base rim, body rings) poking out through the tub's outer
        # wall (or its floor) while the bottle's centre is inside the tub
        pc = ob.matrix_world.translation
        if math.hypot(pc.x - TX, pc.y) < TR and 0.0 < pc.z - zb_ < TH + 0.03:
            for lp in HULL_PTS:
                q = ob.matrix_world @ lp
                h = q.z - zb_
                r = math.hypot(q.x - TX, q.y)
                if (0.0 < h < TH and r > TR + 0.07 * h / TH + 0.003) or (h < -0.003 and r < TR):
                    clips.append((f, i, round(r - (TR + 0.07 * max(0.0, h) / TH), 3), round(h, 3)))
                    break
        p = ob.matrix_world.translation
        if 0.25 < p.x < 0.65 and abs(p.y) < 0.2 and PZ - 0.2 < p.z < PZ + 0.2:
            pulley_hits.append((f, i))
    if RENDER and (not STILLS or f in STILLS):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 60 == 0:
        print(f"FRAME {f}/{FRAMES} settled {settled[st - 1]} load {load[st - 1]:.1f} slide {s_:.3f} "
              f"{times[-1] if times else 0:.2f}s", flush=True)

sl = slide[PRE:]
# guard: no solver blow-ups. After its release, no bottle may move faster than 15 m/s, and every released bottle
# must end within 3 m of the tub axis and above the floor.
spd = np.zeros((FRAMES, NB), np.float32)
spd[1:] = np.linalg.norm(np.diff(bpos, axis=0), axis=2) * FPS
max_v, ejected = 0.0, []
for i in range(NB):
    r0 = REL_F[i] - PRE                      # first output frame the bottle is free (1-based)
    if r0 >= FRAMES:
        continue
    v = float(spd[max(1, r0):, i].max()) if r0 < FRAMES - 1 else 0.0
    max_v = max(max_v, v)
    end = bpos[-1, i]
    if v > 15.0 or math.hypot(end[0] - TX, end[1]) > 3.0 or end[2] < -0.05:
        ejected.append(i)
print("GUARD max bottle speed", round(max_v, 2), "ejected", ejected, "wall clips", len(clips), clips[:8],
      "pulley hits", len(pulley_hits), pulley_hits[:8], flush=True)
if os.environ.get("SD_GUARD_STRICT", "1") == "1":
    assert not ejected and not clips and not pulley_hits, "physics guard failed"
cnt = settled[PRE:]
cross = (cross_s - PRE) if cross_s else None
land = (land_s - PRE) if land_s else None
answer = int(cross_n) if cross_s else None
need = math.floor((MU_S * SAFE_KG - TUB_KG) / BOT_KG) + 1
np.savez_compressed(os.path.join(OUT, "sim.npz"), bpos=bpos, slide=sl, settled=cnt, load=load[PRE:], safe_x=safe_x[PRE:])
res = dict(bottles_total=NB, safe_kg=SAFE_KG, mu_s=MU_S, mu_k=MU_K, tub_kg=TUB_KG, bottle_kg=BOT_KG,
           friction_kg=MU_S * SAFE_KG, by_formula=need, answer=answer,
           cross_frame=cross, cross_seconds=round((cross - 1) / FPS, 3) if cross else None,
           land_frame=land, land_seconds=round((land - 1) / FPS, 3) if land else None,
           release_seconds=[round(t, 3) for t in REL_T],
           rule="settled bottles (inside the tub wall, below the rim, under 0.5 m/s) on the first frame their weight plus "
                "the 15 kg tub beats static friction (0.6 x 200 kg). Impact pulls of falling bottles are not counted",
           safe_coast_m=round(float(safe_x[-1] - slide[-1]), 3), safe_slide_m=round(float(safe_x[-1]), 3),
           safe_stop_frame=(stop_s - PRE) if stop_s else None,
           safe_clearance_m=round(float(-0.19 - (SX1 + safe_x[-1])), 3),
           ejected=len(ejected), max_bottle_speed_ms=round(max_v, 2), wall_clips=len(clips),
           pulley_hits=len(pulley_hits),
           settled_by_second={str(k): int(cnt[min(FRAMES - 1, int(k * FPS))]) for k in range(0, 27, 2)})
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} bottles {NB} frames {FRAMES} pre {PRE} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "release_seconds"}))
print("DONE", open(os.path.join(OUT, "timing.txt")).read())
