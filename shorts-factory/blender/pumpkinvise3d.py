"""3D CRUSH Short (1 Dec 2026): a giant bench vise squeezes one pumpkin, closing faster and faster.

Run headless:  blender -b -P blender/pumpkinvise3d.py -- OUTDIR [FRAMES] [SAMPLES] [RENDER]
Env PV_STILLS="1,200,400" renders only those frames (preview); the physics still steps every frame.
Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz (piece positions per frame, jaw gap), OUTDIR/sim.json and
OUTDIR/timing.txt.

Physics: the pumpkin (2 m wide, ribbed, with a stem) is split into Voronoi cells with bmesh bisects;
every cell is an active rigid body that starts asleep. The two steel jaws are kinematic and close on an
accelerating schedule (gap = g0 - (g0 - g1) * u^1.5). The answer is measured, not chosen: a piece counts
as squeezed out when its centre ends outside the pumpkin's original footprint (more than R from its axis).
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
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else "out/3d_pumpkinvise")   # absolute: Blender resolves relative paths oddly
FRAMES = int(argv[1]) if len(argv) > 1 else 780
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
STILLS = {int(s) for s in os.environ.get("PV_STILLS", "").split(",") if s.strip()}
FPS = 30
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(1201)

# ------------------------------------------------------------------ geometry and schedule
R, HZ = 1.0, 0.64               # pumpkin radius (x, y) and half height, metres
ZC = HZ                         # centre height (sits on the floor)
PIECES = 72
JAW = (0.45, 2.4, 2.1)          # jaw plate thickness (x), width (y), height (z)
G0, G1 = 2.14, 0.34             # jaw gap at frame 1 and when fully closed
T_CLOSE = float(os.environ.get("PV_CLOSE", "18.5"))   # seconds until fully closed
P = 1.5                         # closing gets faster (escalation)


G_IN, T_IN = 3.5, 1.5           # jaws slide in fast from the frame edges (moving on frame 1), easing out


def gap(t):
    if t < T_IN:
        s = t / T_IN
        return G_IN - (G_IN - G0) * (1 - (1 - s) ** 2)
    u = min(1.0, max(0.0, (t - T_IN) / (T_CLOSE - T_IN)))
    return G0 - (G0 - G1) * u ** P


def shape(v):
    """unit-sphere point -> ribbed, squat pumpkin surface point (local, centre at origin)."""
    x, y, z = v
    phi = math.atan2(y, x)
    rho = math.hypot(x, y)
    rib = 1.0 - 0.075 * math.sin(5 * phi) ** 2 * rho
    zz = z * HZ
    if z > 0:
        zz -= 0.16 * math.exp(-(rho / 0.32) ** 2)        # dimple round the stem
    else:
        zz += 0.08 * math.exp(-(rho / 0.3) ** 2)
    return Vector((x * R * rib, y * R * rib, zz))


TOP_Z = ZC + HZ - 0.16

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
sc.frame_start, sc.frame_end = 1, FRAMES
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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.022, 0.06, 1)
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


def mat_skin():
    m = principled("Skin", (0.9, 0.3, 0.03), 0.42, coat=0.35)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.75, 0.2, 0.02, 1)
    ramp.color_ramp.elements[1].color = (1.0, 0.42, 0.05, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def mat_floor():
    m = principled("Floor", (0.03, 0.03, 0.05), 0.3)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    lines = []
    for ax in ("X", "Y"):
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 1.0
        fr = nt.nodes.new("ShaderNodeMath"); fr.operation = "FRACT"
        lt = nt.nodes.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.025
        nt.links.new(sep.outputs[ax], mul.inputs[0]); nt.links.new(mul.outputs[0], fr.inputs[0])
        nt.links.new(fr.outputs[0], lt.inputs[0]); lines.append(lt)
    mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MAXIMUM"
    nt.links.new(lines[0].outputs[0], mx.inputs[0]); nt.links.new(lines[1].outputs[0], mx.inputs[1])
    s = nt.nodes.new("ShaderNodeMath"); s.operation = "MULTIPLY"; s.inputs[1].default_value = 1.4
    nt.links.new(mx.outputs[0], s.inputs[0])
    b.inputs["Emission Color"].default_value = (0.4, 0.3, 1.0, 1)
    nt.links.new(s.outputs[0], b.inputs["Emission Strength"])
    return m


def rigid(obj, kind="ACTIVE", shape_="CONVEX_HULL", mass=1.0):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.rigidbody.object_add(type=kind)
    rb = obj.rigid_body
    rb.collision_shape = shape_
    rb.mass = mass
    rb.friction = 0.6
    rb.restitution = 0.08
    rb.collision_margin = 0.002
    obj.select_set(False)
    return rb


bpy.ops.rigidbody.world_add()
rbw = sc.rigidbody_world
rbw.substeps_per_frame = 12
rbw.solver_iterations = 20
rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, FRAMES

bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
floor = bpy.context.active_object
floor.data.materials.append(mat_floor())
rigid(floor, "PASSIVE", "BOX")

# ------------------------------------------------------------------ the pumpkin, fractured into Voronoi cells
SKIN, FLESH = mat_skin(), principled("Flesh", (1.0, 0.62, 0.16), 0.55, emit=(1.0, 0.5, 0.1), emit_strength=0.25)
base = bmesh.new()
bmesh.ops.create_icosphere(base, subdivisions=5, radius=1.0)
for v in base.verts:
    v.co = shape(v.co.normalized()) + Vector((0, 0, ZC))
seeds = []
while len(seeds) < PIECES:
    p = Vector((rnd.uniform(-R, R), rnd.uniform(-R, R), rnd.uniform(-HZ, HZ)))
    if (p.x ** 2 + p.y ** 2) / (R * 0.92) ** 2 + (p.z / (HZ * 0.9)) ** 2 < 1:
        seeds.append(p + Vector((0, 0, ZC)))
pieces, origin, volumes = [], [], []
CONTACTS, CELL_OF = {}, {}
t_fr = time.time()
for i, p in enumerate(seeds):
    bm = base.copy()
    for f in bm.faces:
        f.material_index = 0
    for q in sorted((q for j, q in enumerate(seeds) if j != i), key=lambda q: (q - p).length):
        mid, n = (p + q) / 2, (q - p).normalized()
        res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=mid, plane_no=n,
                                     clear_outer=True)
        edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
        if edges:
            new = bmesh.ops.edgeloop_fill(bm, edges=edges)
            for f in new.get("faces", []):
                f.material_index = 1
        if not bm.verts:
            break
    if len(bm.verts) < 4:
        bm.free()
        continue
    # which neighbour each cut face belongs to (the bisect plane it lies on) and the contact area
    contacts = {}
    for f in bm.faces:
        if f.material_index != 1:
            continue
        c = f.calc_center_median()
        best, bd = None, 1e9
        for j, q in enumerate(seeds):
            if j == i:
                continue
            d = abs((c - (p + q) / 2).dot((q - p).normalized()))
            if d < bd:
                best, bd = j, d
        if bd < 1e-3:
            contacts[best] = contacts.get(best, 0.0) + f.calc_area()
    CONTACTS[i] = contacts
    for f in bm.faces:
        f.smooth = f.material_index == 0
    for e in bm.edges:
        mats = {f.material_index for f in e.link_faces}
        e.smooth = len(mats) == 1
    vol = abs(bm.calc_volume())
    me = bpy.data.meshes.new(f"cell{i}")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(f"cell{i}", me)
    sc.collection.objects.link(ob)
    ob.data.materials.append(SKIN)
    ob.data.materials.append(FLESH)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="MEDIAN")
    ob.select_set(False)
    rb = rigid(ob, "ACTIVE", "CONVEX_HULL", mass=max(0.5, vol * 400.0))
    rb.use_deactivation = True
    rb.use_start_deactivated = True
    CELL_OF[i] = ob
    pieces.append(ob)
    origin.append(tuple(ob.location))
    volumes.append(vol)
base.free()
print("PIECES", len(pieces), f"fracture {time.time() - t_fr:.1f}s", flush=True)


def glue(a, b, threshold):
    e = bpy.data.objects.new(f"glue_{a.name}_{b.name}", None)
    sc.collection.objects.link(e)
    e.location = (a.location + b.location) / 2
    bpy.context.view_layer.objects.active = e
    bpy.ops.rigidbody.constraint_add(type="FIXED")
    c = e.rigid_body_constraint
    c.object1, c.object2 = a, b
    c.use_breaking = True
    c.breaking_threshold = threshold
    return c


# glue every pair of touching cells; strength grows with the shared cut area (a bigger crack needs more force)
BREAK = float(os.environ.get("PV_BREAK", "300"))       # tuned 1 Dec: holds ~9 s, then escalates, settles by 22.9 s
n_glue = 0
for i, cts in CONTACTS.items():
    for j, a in cts.items():
        if j > i and i in CELL_OF and j in CELL_OF:
            area_ij = (a + CONTACTS.get(j, {}).get(i, a)) / 2
            glue(CELL_OF[i], CELL_OF[j], BREAK * area_ij)
            n_glue += 1
print("GLUE", n_glue, "BREAK", BREAK, flush=True)

# stem (its own rigid body, asleep until the pumpkin moves under it)
bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.085, depth=0.42, location=(0.03, 0, TOP_Z + 0.2))
stem = bpy.context.active_object
stem.rotation_euler = (0.0, 0.22, 0.4)
stem.data.materials.append(principled("Stem", (0.22, 0.26, 0.07), 0.7))
rb = rigid(stem, "ACTIVE", "CONVEX_HULL", mass=3.0)
rb.use_deactivation = True
rb.use_start_deactivated = True
pieces.append(stem)
origin.append(tuple(stem.location))
volumes.append(math.pi * 0.085 ** 2 * 0.42)
top_cell = max(CELL_OF.values(), key=lambda o: o.location.z - 0.5 * math.hypot(o.location.x, o.location.y))
glue(stem, top_cell, BREAK * 0.05)
origin = np.array(origin)

# ------------------------------------------------------------------ the vise: two kinematic steel jaws + bed
STEEL = principled("Steel", (0.62, 0.64, 0.68), 0.28, metal=1.0)
DARK = principled("Cast", (0.09, 0.1, 0.13), 0.45, metal=0.6)
STRIPE = principled("Stripe", (1.0, 0.78, 0.08), 0.4)
jaws = []
for side in (-1, 1):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    j = bpy.context.active_object
    j.scale = JAW
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    j.data.materials.append(STEEL)
    bev = j.modifiers.new("bev", "BEVEL")
    bev.width, bev.segments = 0.03, 3
    rigid(j, "PASSIVE", "BOX")
    j.rigid_body.kinematic = True
    # yellow warning stripe across the jaw's outer face (no rigid body, parented)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    s = bpy.context.active_object
    s.scale = (0.02, JAW[1] * 1.002, 0.16)
    s.data.materials.append(STRIPE)
    s.parent = j
    s.location = (side * (JAW[0] / 2 + 0.005), 0, JAW[2] / 2 - 0.25)
    jaws.append((side, j))
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.0, -0.0))
bed = bpy.context.active_object
bed.scale = (7.5, 0.7, 0.16)
bed.location = (0, JAW[1] / 2 + 0.45, 0.08)
bed.data.materials.append(DARK)
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.12, depth=7.5, location=(0, JAW[1] / 2 + 0.45, 0.42))
screw = bpy.context.active_object
screw.rotation_euler = (0, math.pi / 2, 0)
screw.data.materials.append(STEEL)

GAPS = np.array([gap((f - 1) / FPS) for f in range(1, FRAMES + 1)])
for f in range(1, FRAMES + 1):
    g = GAPS[f - 1]
    for side, j in jaws:
        j.location = (side * (g / 2 + JAW[0] / 2), 0, JAW[2] / 2 + 0.01)
        j.keyframe_insert("location", frame=f)
for _, j in jaws:
    for fc in j.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"

# ------------------------------------------------------------------ lights and camera (slow push-in)
def area(name, loc, energy, color, size, target=(0, 0, 0.8)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


area("Key", (4.5, -5, 7), 1300, (1.0, 0.92, 0.82), 4)
area("Rim", (-5, 4.5, 4), 900, (0.45, 0.4, 1.0), 3)
area("Fill", (-1.5, -6, 1.6), 260, (0.7, 0.75, 1.0), 4)
cd = bpy.data.cameras.new("Cam")
cd.lens = 50
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
CAM_TARGET = Vector((0, -0.2, 1.25))
dirv = Vector((0.3, -1.0, 1.0)).normalized()
for f, dist in ((1, 8.2), (FRAMES, 7.2)):
    cam.location = CAM_TARGET + dirv * dist
    cam.rotation_euler = (CAM_TARGET - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
for fc in cam.animation_data.action.fcurves:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"            # the push-in is already moving on frame 1

# ------------------------------------------------------------------ simulate in order, record, render
pos = np.zeros((FRAMES, len(pieces), 3), np.float32)
times = []
t0 = time.time()
for f in range(1, FRAMES + 1):
    sc.frame_set(f)
    for i, ob in enumerate(pieces):
        pos[f - 1, i] = ob.matrix_world.translation
    if RENDER and (not STILLS or f in STILLS):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 50 == 0:
        print(f"FRAME {f}/{FRAMES} {times[-1] if times else 0:.2f}s", flush=True)

horiz = np.linalg.norm(pos[:, :, :2], axis=2)
out_by_frame = (horiz > R).sum(axis=1)
moved = np.linalg.norm(pos - origin[None], axis=2) > 0.02
first_move = [int(np.argmax(moved[:, i])) + 1 if moved[:, i].any() else 0 for i in range(len(pieces))]
contact_t = (G0 - 2 * R) / (G0 - G1)
res = dict(pieces=len(pieces), answer=int(out_by_frame[-1]), out_by_frame=[int(v) for v in out_by_frame],
           first_move_frame=first_move, gap_m=[round(float(g), 4) for g in GAPS],
           close_seconds=T_CLOSE, gap_start_m=G0, gap_end_m=G1, pumpkin_m=dict(width=2 * R, height=2 * HZ),
           rule="piece centre ends outside the pumpkin's original footprint (more than 1.0 m from its axis)",
           total_volume_m3=round(sum(volumes), 3))
np.savez_compressed(os.path.join(OUT, "sim.npz"), pos=pos, origin=origin, gaps=GAPS)
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} pieces {len(pieces)} frames {FRAMES} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("RESULT", json.dumps({k: v for k, v in res.items() if k not in ("out_by_frame", "gap_m", "first_move_frame")}))
print("OUT@", {s: int(out_by_frame[int(s * FPS) - 1]) for s in (3, 6, 9, 12, 15, 18, 20, 21, 22, 23, 25)})
print("DONE", open(os.path.join(OUT, "timing.txt")).read())
