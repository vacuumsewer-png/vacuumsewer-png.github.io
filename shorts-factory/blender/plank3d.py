"""3D SCALE Short (8 Dec 2026): 16 kg kettlebells drop into a wooden crate that sits on the middle of a plank
(two spruce scaffold boards side by side) spanning 3.6 m between two concrete piers. How many until the plank snaps?

Run headless:  blender -b -P blender/plank3d.py -- OUTDIR [FRAMES] [SAMPLES] [RENDER]
Final render env: PK_YAW=66 PK_EL=0.5 PK_D1=4.2 PK_D2=3.98 PK_Z1=1.5 PK_Z2=1.2 PK_T0=-0.65 PK_D0=1.39, frames 726.
Env PK_STILLS="1,300,600" renders only those output frames; PK_PROBE=1 prints framing and exits; PK_D0 / PK_R tune
the drop schedule. Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz, OUTDIR/sim.json, OUTDIR/timing.txt.

Physics: kettlebells are Bullet rigid bodies, held out of sight as kinematic bodies and let go one at a time, the gaps
between drops shrinking geometrically. The crate is five kinematic box colliders moved by the script. Each frame the
script sums the weight of the kettlebells Bullet has left at rest in the crate (inside the walls, moving under 0.5 m/s)
plus the 20 kg crate. That load sits on the middle of a simply supported beam (span 3.6 m, two 225 x 38 mm spruce
boards, E = 10 GPa, bending strength 40 MPa, density 450 kg/m3). The plank bends by the textbook point-load curve
(PL^3/48EI, plus its own weight) with a damped spring response, and snaps on the first frame the bending moment at the
middle (PL/4 + wL^2/8) passes the strength (sigma x I / c). Nothing is keyed to snap at a chosen moment.
The jolt of a landing kettlebell is ignored (only resting weight counts).
After the snap the two halves swing down about the pier edges (rigid rods under gravity) and the crate falls free
between them to the floor.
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
OUT = os.path.abspath(argv[0] if argv else "out/3d_plank")
FRAMES = int(argv[1]) if len(argv) > 1 else 760
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
STILLS = {int(v) for v in os.environ.get("PK_STILLS", "").split(",") if v}
FPS = 30
PRE = 45
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(1208)
G = 9.81

# ------------------------------------------------------------------ physical numbers
KB_KG = 16.0
CRATE_KG = 20.0
E_WOOD = 10e9
SIG = 40e6
RHO = 450.0
SPAN = 3.6
BW, BT = 0.225, 0.038           # one board: width, thickness
NBOARD = 2
I_TOT = NBOARD * BW * BT ** 3 / 12
M_BREAK = SIG * I_TOT / (BT / 2)
W_SELF = NBOARD * BW * BT * RHO * G          # N per metre
M_SELF = W_SELF * SPAN ** 2 / 8
NEED = math.floor(((M_BREAK - M_SELF) * 4 / SPAN / G - CRATE_KG) / KB_KG) + 1
N_KB = int(os.environ.get("PK_N", str(NEED + 3)))
EI = E_WOOD * I_TOT
D_SELF = 5 * W_SELF * SPAN ** 4 / (384 * EI)
K_BEAM = 48 * EI / SPAN ** 3                  # N/m at mid-span
print("NEED", NEED, "M_BREAK", round(M_BREAK), "D_SELF", round(D_SELF, 4), "K", round(K_BEAM), flush=True)

# ------------------------------------------------------------------ geometry (metres, real size)
PIER = 1.3                       # pier top height
PIER_W = 0.34
OVER = 0.22                      # board overhang past each support
HALF = SPAN / 2 + OVER           # board half length
CI = 0.86                        # crate inner width
CO = 0.96                        # crate outer width
CH = 0.58                        # crate height
CF = 0.03                        # crate floor thickness
KR = 0.105                       # kettlebell ball radius
BH = 0.09                        # bearer block under the crate middle: the load really is a point load
PX = SPAN / 2 + PIER_W / 2 - 0.02  # pier centre: the support is the inner top edge, so no board enters concrete

D0 = float(os.environ.get("PK_D0", "1.30"))
Q = float(os.environ.get("PK_R", "0.95"))
T0 = float(os.environ.get("PK_T0", "-0.55"))
SPAWN_Z = float(os.environ.get("PK_SPAWN", "4.4"))


def release_times():
    t, out = T0, []
    for k in range(N_KB):
        out.append(t)
        t += D0 * Q ** k
    return out


REL_T = release_times()
REL_F = [PRE + int(round(t * FPS)) + 1 for t in REL_T]
print("RELEASES(s)", [round(t, 1) for t in REL_T], flush=True)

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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.03, 0.05, 1)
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
    if stretch:                                    # wood grain: noise stretched along x
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = stretch
        nt.links.new(tc.outputs["Object"], mp.inputs[0])
        nt.links.new(mp.outputs[0], n.inputs["Vector"])
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color = (*c0, 1)
    r.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(n.outputs["Fac"], r.inputs[0])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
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
    if mat:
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

CONC = noisy(principled("Concrete", (0.45, 0.45, 0.46), 0.85), (0.34, 0.34, 0.36), (0.58, 0.58, 0.6), 9.0)
GROUND = noisy(principled("Ground", (0.08, 0.08, 0.1), 0.6), (0.05, 0.05, 0.07), (0.13, 0.13, 0.16), 3.0)
WOOD = noisy(principled("Spruce", (0.85, 0.66, 0.4), 0.6), (0.72, 0.52, 0.28), (0.95, 0.8, 0.55), 3.0,
             stretch=(0.6, 14.0, 14.0))
WOOD_END = principled("SpruceEnd", (0.98, 0.86, 0.62), 0.7)
TEAL = noisy(principled("Teal", (0.0, 0.36, 0.4), 0.55), (0.0, 0.28, 0.32), (0.02, 0.45, 0.5), 5.0,
             stretch=(1.0, 10.0, 10.0))
STEEL = principled("Steel", (0.62, 0.64, 0.68), 0.3, metal=1.0)
YELLOW = principled("KBYellow", (1.0, 0.72, 0.0), 0.38, coat=0.4)
HANDLE = principled("Handle", (0.55, 0.57, 0.6), 0.35, metal=1.0)
STRIPE = principled("Stripe", (1.0, 0.75, 0.0), 0.5)

bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
floor = bpy.context.active_object
floor.data.materials.append(GROUND)
rigid(floor, "PASSIVE", "BOX", fric=0.6)

for sx in (-1, 1):
    px = sx * PX
    pr = box("Pier", (PIER_W, 0.8, PIER), (px, 0, PIER / 2), CONC, bevel=0.015)
    rigid(pr, "PASSIVE", "BOX")
    box("Cap", (PIER_W + 0.02, 0.82, 0.02), (px, 0, PIER - 0.01), STEEL, bevel=0.004)
    box("Stripe", (PIER_W + 0.004, 0.804, 0.06), (px, 0, 0.12), STRIPE, bevel=0)

# ------------------------------------------------------------------ boards: four half-board meshes, vertices set by script
NX, NY = 44, 6
YB = [-(BW / 2 + 0.003), BW / 2 + 0.003]          # board centre lines (y)


def zig(j):
    return 0.045 if j % 2 == 0 else -0.03        # jagged break line, shared by both halves


def make_half(side, yc):
    """closed slab: top and bottom grids (NX+1) x (NY+1), side walls. Rest x positions kept in a list."""
    bm = bmesh.new()
    rest = []
    top, bot = [], []
    for i in range(NX + 1):
        rt, rb_ = [], []
        for j in range(NY + 1):
            y = yc - BW / 2 + BW * j / NY
            x_end = side * HALF
            x = x_end + (zig(j) - x_end) * i / NX
            rest.append((x, y))
            rt.append(bm.verts.new((x, y, PIER + BT)))
            rb_.append(bm.verts.new((x, y, PIER)))
        top.append(rt)
        bot.append(rb_)
    for i in range(NX):
        for j in range(NY):
            bm.faces.new((top[i][j], top[i + 1][j], top[i + 1][j + 1], top[i][j + 1]))
            bm.faces.new((bot[i][j + 1], bot[i + 1][j + 1], bot[i + 1][j], bot[i][j]))
    for i in range(NX):
        bm.faces.new((bot[i][0], bot[i + 1][0], top[i + 1][0], top[i][0]))
        bm.faces.new((top[i][NY], top[i + 1][NY], bot[i + 1][NY], bot[i][NY]))
    for i in (0, NX):
        for j in range(NY):
            f = bm.faces.new((bot[i][j], bot[i][j + 1], top[i][j + 1], top[i][j]))
            f.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Board")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(WOOD)
    me.materials.append(WOOD_END)
    ob = bpy.data.objects.new("Board", me)
    sc.collection.objects.link(ob)
    # vertex order in the mesh: for each (i, j) the top vertex then the bottom vertex
    return ob, np.array(rest, np.float64)


halves = []
for side in (-1, 1):
    for yc in YB:
        ob, rest = make_half(side, yc)
        halves.append((side, ob, rest))


def shape_point(u):
    """mid-span point-load deflection shape, 1 at mid-span; u = distance from the nearer support"""
    return u * (3 * SPAN ** 2 - 4 * u ** 2) / SPAN ** 3


def shape_self(u):
    """uniform-load deflection shape (own weight), 1 at mid-span"""
    return 16 * u * (SPAN ** 3 - 2 * SPAN * u ** 2 + u ** 3) / (5 * SPAN ** 4)


def deflect(x, q):
    """downward deflection (m) at x for a mid-span deflection q (q >= D_SELF); negative = up (overhangs)"""
    ax = abs(x)
    qp = max(0.0, q - D_SELF)
    if ax <= SPAN / 2:
        u = SPAN / 2 - ax
        return qp * shape_point(u) + D_SELF * shape_self(u)
    d = ax - SPAN / 2
    return -(qp * 3 / SPAN + D_SELF * 16 / (5 * SPAN)) * d


def set_boards(q=None, alpha=None):
    for side, ob, rest in halves:
        co = np.empty((len(rest) * 2, 3), np.float64)
        for k, (x, y) in enumerate(rest):
            if alpha is None:
                dz = -deflect(x, q)
                co[2 * k] = (x, y, PIER + BT + dz)
                co[2 * k + 1] = (x, y, PIER + dz)
            else:
                px = side * SPAN / 2
                rx = (x - px) * -side                       # >0 toward the break
                for m, rz in ((0, BT), (1, 0.0)):
                    nx_ = rx * math.cos(alpha) + rz * math.sin(alpha)
                    nz_ = -rx * math.sin(alpha) + rz * math.cos(alpha)
                    co[2 * k + m] = (px - side * nx_, y, PIER + nz_)
        ob.data.vertices.foreach_set("co", co.ravel())
        ob.data.update()


# ------------------------------------------------------------------ the crate (visible slats on an empty, five hidden colliders)
crate = bpy.data.objects.new("CrateRoot", None)
sc.collection.objects.link(crate)
vis = []
vis.append(box("CFloor", (CO, CO, CF), (0, 0, CF / 2), TEAL, bevel=0.006))
SL = 3
for k in range(SL):
    zc = CF + (CH - CF) * (k + 0.5) / SL
    hs = 0.045
    for sx in (-1, 1):
        vis.append(box("SlatX", (CO, 0.035, hs), (0, sx * (CO / 2 - 0.0175), zc), TEAL, bevel=0.006))
        vis.append(box("SlatY", (0.035, CO - 0.07, hs), (sx * (CO / 2 - 0.0175), 0, zc), TEAL, bevel=0.006))
for sx in (-1, 1):
    for sy in (-1, 1):
        vis.append(box("Post", (0.07, 0.07, CH), (sx * (CO / 2 - 0.035), sy * (CO / 2 - 0.035), CH / 2), TEAL, bevel=0.008))
vis.append(box("Bearer", (0.12, CO, BH), (0, 0, -BH / 2), STEEL, bevel=0.006))
for o in vis:
    o.parent = crate
cols = []
CW = 0.1
for name, size, off in (("ColF", (CO, CO, 0.1), (0, 0, CF - 0.05)),
                        ("ColXn", (CO + 2 * CW, CW, CH + 0.3), (0, -(CI / 2 + CW / 2), CH / 2 + 0.15)),
                        ("ColXp", (CO + 2 * CW, CW, CH + 0.3), (0, CI / 2 + CW / 2, CH / 2 + 0.15)),
                        ("ColYn", (CW, CI, CH + 0.3), (-(CI / 2 + CW / 2), 0, CH / 2 + 0.15)),
                        ("ColYp", (CW, CI, CH + 0.3), (CI / 2 + CW / 2, 0, CH / 2 + 0.15))):
    c = box(name, size, (0, 0, 0), None, bevel=0)
    c.hide_render = True
    rb = rigid(c, "PASSIVE", "BOX", fric=0.6, rest=0.05)
    rb.kinematic = True
    rb.collision_margin = 0.004
    cols.append((c, Vector(off)))


def place_crate(zb):
    crate.location = (0, 0, zb)
    for c, off in cols:
        c.location = Vector((0, 0, zb)) + off


# ------------------------------------------------------------------ kettlebells
def make_kb_mesh():
    zb = -0.09
    prof = [(0.0, zb), (math.sqrt(KR ** 2 - zb ** 2), zb)]
    a0 = math.asin(zb / KR)
    for k in range(1, 15):
        a = a0 + (math.pi / 2 - a0) * k / 14
        prof.append((KR * math.cos(a), KR * math.sin(a) * (0.94 if a > 1.2 else 1.0)))
    prof.append((0.0, KR * 0.94))
    body_me = lathe("KBBody", prof, segs=28)
    body_me.materials.append(YELLOW)
    body = bpy.data.objects.new("KB", body_me)
    sc.collection.objects.link(body)
    cu = bpy.data.curves.new("KBHandle", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", 0.021, 4, True
    sp = cu.splines.new("POLY")
    pts = [(-0.062, 0.06), (-0.068, 0.12), (-0.066, 0.152), (-0.05, 0.17), (-0.025, 0.176),
           (0.025, 0.176), (0.05, 0.17), (0.066, 0.152), (0.068, 0.12), (0.062, 0.06)]
    sp.points.add(len(pts) - 1)
    for p, (x, z) in zip(sp.points, pts):
        p.co = (x, 0.0, z, 1.0)
    hd = bpy.data.objects.new("KBHandle", cu)
    sc.collection.objects.link(hd)
    bpy.ops.object.select_all(action="DESELECT")
    hd.select_set(True)
    bpy.context.view_layer.objects.active = hd
    bpy.ops.object.convert(target="MESH")
    hd = bpy.context.active_object
    hd.data.materials.append(YELLOW)
    for p in hd.data.polygons:
        p.use_smooth = True
    bpy.ops.object.select_all(action="DESELECT")
    hd.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    me = body.data
    sc.collection.objects.unlink(body)
    return me


KB_ME = make_kb_mesh()
kbs = []
PARK = lambda i: Vector((30 + 0.5 * i, 10.0, 0.2))           # noqa: E731
LANES = [(-0.2, -0.2), (0.2, 0.2), (0.2, -0.2), (-0.2, 0.2), (0.0, 0.0), (0.22, 0.0), (-0.22, 0.0), (0.0, 0.22),
         (0.0, -0.22)]
for i in range(N_KB):
    ob = bpy.data.objects.new(f"KB{i}", KB_ME)
    sc.collection.objects.link(ob)
    ob.location = PARK(i)
    rb = rigid(ob, "ACTIVE", "CONVEX_HULL", mass=KB_KG, fric=0.5, rest=0.05)
    rb.angular_damping = 0.5
    rb.linear_damping = 0.04
    kbs.append(ob)

for i, ob in enumerate(kbs):
    rf = REL_F[i]
    ob.rigid_body.kinematic = True
    ob.keyframe_insert("rigid_body.kinematic", frame=1)
    ob.keyframe_insert("location", frame=1)
    lx, ly = LANES[i % len(LANES)]
    ob.location = Vector((lx + rnd.uniform(-0.04, 0.04), ly + rnd.uniform(-0.04, 0.04), SPAWN_Z + rnd.uniform(0, 0.2)))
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
def area(name, loc, energy, color, size, target=(0, 0, 1.4)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


KEYE = float(os.environ.get("PK_KEY", "560"))
area("Key", (3, -6, 7), KEYE, (1.0, 0.94, 0.86), 4)
area("Rim", (-4, 4, 5), KEYE * 0.7, (0.6, 0.75, 1.0), 3)
area("Fill", (-1, -7, 1.2), KEYE * 0.25, (1.0, 0.88, 0.85), 5)
cd = bpy.data.cameras.new("Cam")
cd.lens = float(os.environ.get("PK_LENS", "35"))
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
YAW = math.radians(float(os.environ.get("PK_YAW", "28")))
CAM_DIR = Vector((math.sin(YAW), -math.cos(YAW), float(os.environ.get("PK_EL", "0.22")))).normalized()
for f, dist, tz in ((PRE + 1, float(os.environ.get("PK_D1", "7.6")), float(os.environ.get("PK_Z1", "1.75"))),
                    (PRE + FRAMES, float(os.environ.get("PK_D2", "6.9")), float(os.environ.get("PK_Z2", "1.6")))):
    target = Vector((float(os.environ.get("PK_TX", "0.0")), 0, tz))
    cam.location = target + CAM_DIR * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
for fc in cam.animation_data.action.fcurves:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"

Q_BREAK = D_SELF + (M_BREAK - M_SELF) * 4 / SPAN / K_BEAM
set_boards(q=D_SELF)
place_crate(PIER + BT - D_SELF + BH)

if os.environ.get("PK_PROBE"):
    from bpy_extras.object_utils import world_to_camera_view

    def px(p):
        v = world_to_camera_view(sc, cam, Vector(p))
        return v.x * 1080, (1 - v.y) * 1920

    for fr, q in ((PRE + 1, D_SELF), (PRE + FRAMES, Q_BREAK)):
        sc.frame_set(fr)
        place_crate(PIER + BT - q + BH)
        bpy.context.view_layer.update()
        pts = [px((sx * CO / 2, sy * CO / 2, PIER + BT - q + BH + z)) for sx in (-1, 1) for sy in (-1, 1) for z in (0, CH)]
        ends = [px((sx * HALF, 0, PIER)) for sx in (-1, 1)]
        flo = [px((sx * SPAN / 2, sy * 0.4, 0)) for sx in (-1, 1) for sy in (-1, 1)]
        spawn = px((0, 0, SPAWN_Z - 0.1))
        allp = pts + ends + flo
        ys = [p[1] for p in allp]
        print(f"PROBE f{fr - PRE} crate x {min(p[0] for p in pts):.0f}-{max(p[0] for p in pts):.0f} "
              f"y {min(p[1] for p in pts):.0f}-{max(p[1] for p in pts):.0f} | board ends {ends[0][0]:.0f},{ends[0][1]:.0f} "
              f"{ends[1][0]:.0f},{ends[1][1]:.0f} | floor y max {max(p[1] for p in flo):.0f} | spawn y {spawn[1]:.0f} | "
              f"scene {(max(ys) - min(p[1] for p in pts)) / 19.2:.1f}% of height", flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ simulate in order, record, render
NB = N_KB
bpos = np.zeros((FRAMES, NB, 3), np.float32)
qs = np.zeros(FRAMES + PRE, np.float32)
load = np.zeros(FRAMES + PRE, np.float32)
settled = np.zeros(FRAMES + PRE, np.int32)
crate_z = np.zeros(FRAMES + PRE, np.float32)
alphas = np.zeros(FRAMES + PRE, np.float32)
times = []
t0 = time.time()
DT = 1.0 / FPS
SETTLE = 0.5
q_, qv_ = D_SELF, 0.0
broken, cross_s, cross_n, land_s = False, None, None, None
alpha_, om_ = 0.0, 0.0
cz_, cv_ = PIER + BT - D_SELF + BH, 0.0
ALPHA_MAX = math.asin((PIER - 0.004) / (SPAN / 2 + 0.05))
R1, R2 = SPAN / 2, OVER
ALPHA_ACC = 3 * G * (R1 ** 2 - R2 ** 2) / (2 * (R1 ** 3 + R2 ** 3))   # rigid half board about the pier, per cos(alpha)
prevp = [np.array(ob.matrix_world.translation) for ob in kbs]
bounced = False


def in_crate(p, zb):
    return abs(p[0]) < CI / 2 + 0.02 and abs(p[1]) < CI / 2 + 0.02 and zb + CF < p[2] < zb + CH + 0.25


for st in range(1, PRE + FRAMES + 1):
    if st > 1:
        n = 0
        for i, ob in enumerate(kbs):
            p = np.array(ob.matrix_world.translation)
            v = np.linalg.norm(p - prevp[i]) * FPS
            prevp[i] = p
            if v < SETTLE + abs(cv_) and in_crate(p, cz_):
                n += 1
        Wkg = CRATE_KG + n * KB_KG
        settled[st - 1], load[st - 1] = n, Wkg
        if not broken:
            m_mid = Wkg * G * SPAN / 4 + M_SELF
            if m_mid > M_BREAK:
                broken, cross_s, cross_n = True, st, n
                alpha_ = math.atan(q_ / (SPAN / 2))
                om_ = qv_ / (SPAN / 2)
                cv_ = min(0.0, -qv_)                 # the crate can never jump up at the snap
            else:
                q_target = D_SELF + Wkg * G / K_BEAM
                m_eff = Wkg + 0.49 * W_SELF * SPAN / G
                w0 = math.sqrt(K_BEAM / m_eff)
                for _ in range(10):                          # damped spring response of the mid-span
                    acc = w0 ** 2 * (q_target - q_) - 2 * 0.12 * w0 * qv_
                    qv_ += acc * DT / 10
                    q_ += qv_ * DT / 10
                cz_ = PIER + BT - q_ + BH
                cv_ = -qv_
        if broken:
            for _ in range(10):
                if alpha_ < ALPHA_MAX or om_ > 0:
                    om_ += ALPHA_ACC * math.cos(alpha_) * DT / 10
                    alpha_ += om_ * DT / 10
                    if alpha_ >= ALPHA_MAX:
                        alpha_ = ALPHA_MAX
                        if not bounced:
                            om_, bounced = -0.18 * om_, True
                            land_s = st
                        else:
                            om_ = 0.0
                cv_ -= G * DT / 10                           # free fall: the broken ends swing clear of the crate
                cz_ += cv_ * DT / 10
                if cz_ < BH:                                 # bearer block lands on the floor
                    cz_, cv_ = BH, 0.0
    qs[st - 1], crate_z[st - 1], alphas[st - 1] = q_, cz_, alpha_
    if broken:
        set_boards(alpha=alpha_)
    else:
        set_boards(q=q_)
    place_crate(cz_)
    sc.frame_set(st)
    f = st - PRE
    if f < 1:
        continue
    for i, ob in enumerate(kbs):
        bpos[f - 1, i] = ob.matrix_world.translation
    if RENDER and (not STILLS or f in STILLS):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 60 == 0:
        print(f"FRAME {f}/{FRAMES} settled {settled[st - 1]} load {load[st - 1]:.0f} bend {q_ * 1000:.0f}mm "
              f"alpha {alpha_:.2f} {times[-1] if times else 0:.2f}s", flush=True)

# guard: no solver blow-ups. After its release no kettlebell may move faster than 15 m/s, and every released one must
# end within 3 m of the crate and above the floor.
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
    if v > 15.0 or math.hypot(end[0], end[1]) > 3.0 or end[2] < -0.05:
        ejected.append(i)
print("GUARD max kettlebell speed", round(max_v, 2), "ejected", ejected, flush=True)
if os.environ.get("PK_GUARD_STRICT", "1") == "1":
    assert not ejected, "physics guard failed"
cnt = settled[PRE:]
cross = (cross_s - PRE) if cross_s else None
land = (land_s - PRE) if land_s else None
answer = int(cross_n) if cross_s else None
np.savez_compressed(os.path.join(OUT, "sim.npz"), bpos=bpos, settled=cnt, load=load[PRE:], bend=qs[PRE:],
                    crate_z=crate_z[PRE:], alpha=alphas[PRE:])
res = dict(kettlebells_total=NB, kettlebell_kg=KB_KG, crate_kg=CRATE_KG, span_m=SPAN, boards=NBOARD,
           board_mm=[int(BW * 1000), int(BT * 1000)], E_GPa=E_WOOD / 1e9, strength_MPa=SIG / 1e6, density=RHO,
           break_moment_Nm=round(M_BREAK, 1), self_moment_Nm=round(M_SELF, 1),
           break_load_kg=round((M_BREAK - M_SELF) * 4 / SPAN / G, 1), by_formula=NEED, answer=answer,
           bend_at_break_mm=round(float(qs[cross_s - 1]) * 1000, 1) if cross_s else None,
           cross_frame=cross, cross_seconds=round((cross - 1) / FPS, 3) if cross else None,
           land_frame=land, land_seconds=round((land - 1) / FPS, 3) if land else None,
           release_seconds=[round(t, 3) for t in REL_T],
           rule="settled kettlebells (inside the crate walls, under 0.5 m/s) on the first frame their weight plus the "
                "20 kg crate, at mid-span, makes the bending moment pass the boards' strength. Landing jolts are not counted",
           ejected=len(ejected), max_kb_speed_ms=round(max_v, 2),
           settled_by_second={str(k): int(cnt[min(FRAMES - 1, int(k * FPS))]) for k in range(0, 27, 2)})
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} kettlebells {NB} frames {FRAMES} pre {PRE} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "release_seconds"}))
print("DONE", open(os.path.join(OUT, "timing.txt")).read())
