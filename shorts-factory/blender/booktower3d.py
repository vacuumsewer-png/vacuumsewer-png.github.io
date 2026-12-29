"""3D SCALE Short (30 Nov 2026): giant books stacked one on another, each one sticking out 2.5 cm further.
How many books until the leaning tower falls?

Run headless:  blender -b -P blender/booktower3d.py -- OUTDIR [FRAMES] [SAMPLES] [RENDER]
Writes OUTDIR/f_0001.png ..., OUTDIR/sim.npz (book positions and tilt per frame), OUTDIR/sim.json
(release frames, collapse frame, books on the tower when it fell) and OUTDIR/timing.txt. RENDER=0 simulates only.

Physics: every book is an active rigid box. Each new book is lowered as a kinematic body to 3 mm above the
top of the stack, shifted OFFSET further along x than the book below, then let go (the 'Animated' flag is
keyed off) so Bullet decides whether the tower stands. Nothing is scripted to fall.
Measured answer: the number of books that had been let go when the tower started to fall (first frame any
released book tilts more than 8 degrees). Statics check: the stack tips at the bottom book once the centre of
mass of the books above it passes its edge, i.e. when n > WIDTH / OFFSET (here 19.5), so at 20 books.
"""
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else "out/3d_booktower")
FRAMES = int(argv[1]) if len(argv) > 1 else 750
SAMPLES = int(argv[2]) if len(argv) > 2 else 16
RENDER = int(argv[3]) if len(argv) > 3 else 1
FPS = 30
STILLS = {int(v) for v in os.environ.get("BT_STILLS", "").split(",") if v}   # preview: render only these frames
os.makedirs(OUT, exist_ok=True)

BOOK = (0.48, 0.34, 0.08)           # x (overhang direction), y (spine faces the camera), z thickness; metres
OFFSET = BOOK[0] / 19.5             # each book sticks out this much further than the one below (2.46 cm)
N_BOOKS = 22                        # enough spares; the sim decides how many are used before the fall
START_STACK = 7                     # already stacked (and settled) on frame 1
MASS = 2.4                          # kg, a big hardcover atlas
GAP = 0.003                         # released this far above the book below
DESCENT = 13                        # frames the new book takes to come down
HOLD = 2                            # frames it hangs still before it is let go
FIRST_RELEASE = 8
LAST_RELEASE = int(os.environ.get("BT_LAST", "626"))
STEPS = 12                          # books 8..20 (the 20th should be the one that tips it)


def release_frames():
    """Gaps shrink geometrically: the tower grows faster and faster toward the end."""
    q = 0.935
    gaps = np.array([q ** k for k in range(STEPS)])
    gaps *= (LAST_RELEASE - FIRST_RELEASE) / gaps.sum()
    fr = [FIRST_RELEASE]
    for g in gaps:
        fr.append(fr[-1] + g)
    return [int(round(v)) for v in fr]          # STEPS + 1 releases


REL = release_frames()
print("RELEASES", REL)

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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.06, 0.045, 0.04, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0


def mat_cover(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.42
    try:
        b.inputs["Coat Weight"].default_value = 0.35
    except KeyError:
        pass
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 140.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.18
    mix.inputs[6].default_value = (*color, 1)
    nt.links.new(noise.outputs["Fac"], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    return m


def mat_pages():
    m = bpy.data.materials.new("Pages")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.85
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 160.0
    wave.inputs["Distortion"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.62, 0.56, 0.44, 1)
    ramp.color_ramp.elements[1].color = (0.93, 0.89, 0.78, 1)
    nt.links.new(wave.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def mat_floor():
    m = bpy.data.materials.new("Floor")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.32
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")              # dark wood grain running along x
    mp.inputs["Scale"].default_value = (0.6, 9.0, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.022, 0.012, 0.008, 1)
    ramp.color_ramp.elements[1].color = (0.075, 0.04, 0.022, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def rigid(obj, kind="ACTIVE", shape="BOX", mass=1.0):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.rigidbody.object_add(type=kind)
    rb = obj.rigid_body
    rb.collision_shape = shape
    rb.mass = mass
    rb.friction = 0.8
    rb.restitution = 0.0
    rb.collision_margin = 0.001
    rb.use_deactivation = False
    rb.linear_damping = 0.04
    rb.angular_damping = 0.1
    obj.select_set(False)
    return rb


bpy.ops.rigidbody.world_add()
rbw = sc.rigidbody_world
rbw.substeps_per_frame = 20
rbw.solver_iterations = 40
rbw.point_cache.frame_start, rbw.point_cache.frame_end = 1, FRAMES

bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
floor = bpy.context.active_object
floor.data.materials.append(mat_floor())
rigid(floor, "PASSIVE", "BOX")

# ------------------------------------------------------------------ books
TEAL = mat_cover("Teal", (0.0, 0.20, 0.24))
CORAL = mat_cover("Coral", (0.75, 0.10, 0.045))
PAGES = mat_pages()


def book_mesh(name, cover):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(BOOK), verts=bm.verts)
    for f in bm.faces:
        n = f.normal
        # covers (top/bottom) and the spine (faces the camera, -y) are cloth; the other three sides are pages
        f.material_index = 0 if (abs(n.z) > 0.5 or n.y < -0.5) else 1
    bm.to_mesh(me)
    bm.free()
    me.materials.append(cover)
    me.materials.append(PAGES)
    return me


def rest_pos(i):
    return Vector((i * OFFSET - 0.20, 0.0, i * (BOOK[2] + 0.0005) + BOOK[2] / 2 + 0.0005))


books = []
for i in range(N_BOOKS):
    me = book_mesh(f"Book{i}", TEAL if i % 2 == 0 else CORAL)
    ob = bpy.data.objects.new(f"Book{i}", me)
    sc.collection.objects.link(ob)
    bev = ob.modifiers.new("bev", "BEVEL")
    bev.width, bev.segments = 0.008, 2
    ob.location = rest_pos(i) if i < START_STACK else Vector((40 + 2 * i, 0, BOOK[2]))
    rigid(ob, "ACTIVE", "BOX", MASS)
    books.append(ob)

# books START_STACK.. are lowered kinematically, then let go at their release frame
release_of = {}
for k, rf in enumerate(REL):
    i = START_STACK + k
    if i >= N_BOOKS:
        break
    ob = books[i]
    release_of[i] = rf
    top = rest_pos(i) + Vector((0, 0, GAP))
    start = top + Vector((0, 0, 1.25))
    f_start = rf - HOLD - DESCENT
    ob.rigid_body.kinematic = True
    ob.keyframe_insert("rigid_body.kinematic", frame=1)
    if f_start > 1:
        ob.location = Vector((40 + 2 * i, 0, BOOK[2]))
        ob.keyframe_insert("location", frame=f_start - 1)
    ob.location = start
    ob.keyframe_insert("location", frame=f_start)
    ob.location = top
    ob.keyframe_insert("location", frame=rf - HOLD)
    ob.keyframe_insert("location", frame=rf)
    ob.rigid_body.kinematic = False
    ob.keyframe_insert("rigid_body.kinematic", frame=rf + 1)
    for fc in ob.animation_data.action.fcurves:
        kps = list(fc.keyframe_points)
        for j, kp in enumerate(kps):
            if fc.data_path == "rigid_body.kinematic":
                kp.interpolation = "CONSTANT"
            elif j == 0 and f_start > 1:
                kp.interpolation = "CONSTANT"          # teleport from the parking spot
            elif kp.co[0] == f_start:
                kp.interpolation = "BEZIER"
                kp.easing = "EASE_OUT"
            else:
                kp.interpolation = "LINEAR"
        if fc.data_path == "location":
            for kp in kps:
                if kp.co[0] == f_start:
                    kp.interpolation = "QUAD"
                    kp.easing = "EASE_OUT"
# park unused spares
for i in range(START_STACK + len(REL), N_BOOKS):
    books[i].rigid_body.kinematic = True

# ------------------------------------------------------------------ lights and camera (slow push-in, rising)
def area(name, loc, energy, color, size, target=(0.05, 0, 0.7)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


area("Key", (2.2, -2.8, 3.4), 210, (1.0, 0.88, 0.74), 1.6)
area("Rim", (-2.5, 2.2, 2.4), 260, (0.35, 0.75, 1.0), 1.5)
area("Fill", (-1.5, -3.0, 1.0), 45, (0.7, 0.8, 1.0), 3.0)
cd = bpy.data.cameras.new("Cam")
cd.lens = 35
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
dirv = Vector((0.28, -0.94, 0.20)).normalized()
for f, dist, tx, tz in ((1, 2.4, 0.03, 0.72), (FRAMES, 2.2, 0.2, 0.98)):
    target = Vector((tx, 0.0, tz))
    cam.location = target + dirv * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)

# ------------------------------------------------------------------ simulate in order, record, render
pos = np.zeros((FRAMES, N_BOOKS, 3), np.float32)
tilt = np.zeros((FRAMES, N_BOOKS), np.float32)
times = []
t0 = time.time()
up = Vector((0, 0, 1))
for f in range(1, FRAMES + 1):
    sc.frame_set(f)
    for i, ob in enumerate(books):
        m = ob.matrix_world
        pos[f - 1, i] = m.translation
        z_axis = (m.to_3x3() @ up).normalized()
        tilt[f - 1, i] = math.degrees(math.acos(max(-1.0, min(1.0, abs(z_axis.z)))))
    if RENDER and (not STILLS or f in STILLS):
        sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 50 == 0:
        print(f"FRAME {f}/{FRAMES} {times[-1] if times else 0:.2f}s", flush=True)

released_by = np.zeros(FRAMES, int)
for f in range(1, FRAMES + 1):
    released_by[f - 1] = START_STACK + sum(1 for rf in release_of.values() if rf <= f)
collapse = None
for f in range(1, FRAMES + 1):
    n = released_by[f - 1]
    if tilt[f - 1, :n].max() > 8.0:
        collapse = f
        break
answer = int(released_by[collapse - 1]) if collapse else None
# the last book let go before the collapse
rel_sorted = sorted(release_of.values())
last_before = max([rf for rf in rel_sorted if collapse and rf <= collapse] or [0])
np.savez_compressed(os.path.join(OUT, "sim.npz"), pos=pos, tilt=tilt, released_by=released_by)
res = dict(books_total=N_BOOKS, start_stack=START_STACK, release_frames=rel_sorted, collapse_frame=collapse,
           collapse_seconds=round((collapse - 1) / FPS, 3) if collapse else None,
           last_release_before_collapse=last_before, answer=answer,
           statics_prediction=int(math.floor(BOOK[0] / OFFSET)) + 1,
           offset_m=round(OFFSET, 5), book_m=BOOK, book_kg=MASS,
           rule="books let go when any released book first tilts more than 8 degrees")
with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(res, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} books {N_BOOKS} frames {FRAMES} render {RENDER}\n")
    fh.write(f"total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s")
    fh.write("\n")
print("RESULT", json.dumps(res))
print("DONE", open(os.path.join(OUT, "timing.txt")).read())
