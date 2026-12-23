"""3D TRIES Short (23 Dec 2026): a crane lowers a 2,400 kg SUV onto cardboard moving boxes, two more boxes each try,
same crane every time. How many boxes before none of them crushes? Physics in blender/boxsuv_sim.py.

Run headless:  blender -b -P blender/boxsuv3d.py -- OUTDIR [SAMPLES]
Env: BX_STILLS="1,300" renders only those frames, BX_RES=50 renders at half size (probe), BX_LENS / BX_D1 / BX_D2 /
BX_TZ camera. Writes OUTDIR/f_0001.png ..., OUTDIR/sim.json, OUTDIR/frames.json, OUTDIR/timing.txt.
"""
import json
import math
import os
import random
import sys
import time

import bmesh
import bpy
from mathutils import Euler, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boxsuv_sim as S  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else "out/3d_boxsuv")
SAMPLES = int(argv[1]) if len(argv) > 1 else 16
STILLS = {int(v) for v in os.environ.get("BX_STILLS", "").split(",") if v}
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(2312)

t_sim = time.time()
FRAMES, META = S.timeline()
print("SIM", json.dumps(META["tries"]), "answer", META["answer"], "frames", len(FRAMES), f"{time.time() - t_sim:.1f}s",
      flush=True)

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        pass
sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
sc.render.resolution_percentage = int(os.environ.get("BX_RES", "100"))
sc.render.fps = S.FPS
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
world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.045, 0.06, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.5


def principled(name, color, rough, metal=0.0, coat=0.0, emit=0.0):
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
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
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


def box(name, size, loc, mat, bevel=0.0, rot=(0, 0, 0), parent=None, seg=3):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat:
        o.data.materials.append(mat)
    if bevel:
        bv = o.modifiers.new("bev", "BEVEL")
        bv.width, bv.segments = bevel, seg
    if parent:
        o.parent = parent
    return o


def cyl(name, r, depth, loc, mat, rot=(math.pi / 2, 0, 0), parent=None, verts=40):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, location=loc, rotation=rot, vertices=verts)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    for p in o.data.polygons:
        p.use_smooth = True
    if parent:
        o.parent = parent
    return o


BLUE = principled("SUVPaint", (0.02, 0.16, 0.75), 0.25, coat=1.0)
GLASS = principled("Glass", (0.01, 0.015, 0.025), 0.05, metal=0.3)
TRIM = principled("Trim", (0.03, 0.03, 0.035), 0.55)
RUBBER = principled("Rubber", (0.015, 0.015, 0.015), 0.8)
RIM = principled("Rim", (0.7, 0.7, 0.72), 0.25, metal=1.0)
HEAD = principled("Head", (1.0, 0.95, 0.85), 0.2, emit=3.0)
TAIL = principled("Tail", (0.8, 0.02, 0.02), 0.3, emit=1.5)
KRAFT = noisy(principled("Kraft", (0.55, 0.38, 0.2), 0.85), (0.47, 0.31, 0.15), (0.62, 0.44, 0.24), 14.0)
TAPE = principled("Tape", (0.78, 0.62, 0.38), 0.35)
FLOORM = noisy(principled("Floor", (0.42, 0.42, 0.43), 0.8), (0.33, 0.33, 0.34), (0.5, 0.5, 0.51), 3.0)
WALLM = noisy(principled("Wall", (0.16, 0.13, 0.2), 0.9), (0.12, 0.1, 0.16), (0.2, 0.17, 0.25), 2.0)
STRAP = principled("Strap", (0.95, 0.55, 0.02), 0.6)
STEEL = principled("Hook", (0.85, 0.7, 0.05), 0.35, metal=0.6)

box("Floor", (40, 30, 0.2), (0, 4, -0.1), FLOORM)
box("BackWall", (40, 0.2, 14), (0, 4.5, 7), WALLM)

# ------------------------------------------------------------------ the SUV (origin = underbody at the centre of mass)
car = bpy.data.objects.new("CarRoot", None)
sc.collection.objects.link(car)
cx = -S.CG_X
LB, WB = S.L_CAR, 1.9
box("Body", (LB, WB, 0.78), (cx, 0, 0.39), BLUE, bevel=0.14, parent=car)
box("Cabin", (2.75, 1.74, 0.62), (cx - 0.25, 0, 0.78 + 0.29), GLASS, bevel=0.16, parent=car)
box("Roof", (2.6, 1.7, 0.07), (cx - 0.3, 0, 1.40), BLUE, bevel=0.03, parent=car)
for xx in (-1.45, -0.15, 1.0):                                      # pillars
    for s in (-1, 1):
        box("Pillar", (0.12, 0.05, 0.6), (cx + xx, s * 0.86, 1.08), BLUE, parent=car)
box("Rack", (2.3, 0.05, 0.05), (cx - 0.3, 0.7, 1.47), TRIM, parent=car)
box("Rack2", (2.3, 0.05, 0.05), (cx - 0.3, -0.7, 1.47), TRIM, parent=car)
box("BumperF", (0.16, WB + 0.02, 0.22), (cx + LB / 2 - 0.02, 0, 0.16), TRIM, bevel=0.05, parent=car)
box("BumperR", (0.16, WB + 0.02, 0.22), (cx - LB / 2 + 0.02, 0, 0.16), TRIM, bevel=0.05, parent=car)
box("Grille", (0.04, 1.0, 0.2), (cx + LB / 2 + 0.005, 0, 0.5), TRIM, parent=car)
for s in (-1, 1):
    box("HeadL", (0.04, 0.32, 0.1), (cx + LB / 2 + 0.01, s * 0.7, 0.58), HEAD, parent=car)
    box("TailL", (0.04, 0.26, 0.14), (cx - LB / 2 - 0.01, s * 0.74, 0.6), TAIL, parent=car)
    box("Mirror", (0.12, 0.14, 0.09), (cx + 0.95, s * 1.02, 0.95), BLUE, bevel=0.03, parent=car)
WR = 0.36
for xx in (S.AX, -S.AX):
    for s in (-1, 1):
        y = s * 0.82
        cyl("Tyre", WR, 0.26, (xx - S.CG_X, y, 0.16), RUBBER, parent=car)
        cyl("Rim", 0.22, 0.27, (xx - S.CG_X, y, 0.16), RIM, parent=car)


# ------------------------------------------------------------------ boxes: one mesh each, shape keys bulge + crumple
def box_mesh(name):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=7, use_grid_fill=True)
    for v in bm.verts:
        v.co = Vector((v.co.x * S.BOX, v.co.y * S.BOX, (v.co.z + 0.5) * S.BOX))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


BOXES, TAPES = [], []
NMAX = max(META["tries"])
for i in range(NMAX):
    me = box_mesh(f"BoxMesh{i}")
    me.materials.append(KRAFT)
    ob = bpy.data.objects.new(f"Box{i}", me)
    sc.collection.objects.link(ob)
    ob.shape_key_add(name="Basis")
    kb = ob.shape_key_add(name="bulge")
    kc = ob.shape_key_add(name="crumple")
    ph = rnd.uniform(0, 6.28)
    h = S.BOX / 2
    for j, v in enumerate(me.vertices):
        p = v.co
        zn = p.z / S.BOX
        side = max(abs(p.x), abs(p.y)) > h - 1e-4
        if not side or zn < 1e-3 or zn > 1 - 1e-3:
            kb.data[j].co = p
        else:
            ax = 0 if abs(p.x) >= abs(p.y) else 1
            other = abs(p.y if ax == 0 else p.x) / h                 # 0 mid face .. 1 at the corner
            push = 0.045 * math.sin(math.pi * zn) * (1 - other ** 2)
            q = p.copy()
            if ax == 0:
                q.x += math.copysign(push, p.x)
            else:
                q.y += math.copysign(push, p.y)
            kb.data[j].co = q
        q = p.copy()
        if 1e-3 < zn < 1 - 1e-3:
            fold = 0.07 * abs(math.sin(2.5 * math.pi * zn + 0.3 * math.sin(p.x * 9 + ph))) + rnd.uniform(0, 0.012)
            r = Vector((p.x, p.y, 0))
            if r.length > 1e-6:
                q += r.normalized() * fold
            q.z += rnd.uniform(-0.01, 0.01)
        kc.data[j].co = q
    for p in me.polygons:
        p.use_smooth = False
    tp = box(f"Tape{i}", (0.09, S.BOX + 0.004, 0.004), (0, 0, S.BOX + 0.002), TAPE, parent=ob)
    tp.location = (0, 0, S.BOX + 0.002)
    BOXES.append(ob)
    TAPES.append(tp)

# ------------------------------------------------------------------ straps and hooks
STRAPS = []
for i, xx in enumerate((S.AX, -S.AX)):
    st = box(f"Strap{i}", (0.06, 0.012, 1.0), (0, 0, 0), STRAP)
    hk = box(f"HookB{i}", (0.16, 0.08, 0.22), (0, 0, 0), STEEL, bevel=0.03)
    STRAPS.append((xx, st, hk))
TOP_Z = 14.0


# ------------------------------------------------------------------ lights and camera
def area(name, loc, energy, color, size, target=(0, 0, 0.8)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, color, size
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


KEYE = float(os.environ.get("BX_KEY", "900"))
area("Key", (6, -6, 7), KEYE, (1.0, 0.94, 0.86), 5)
area("Rim", (-5, 3.5, 5), KEYE * 0.7, (0.65, 0.75, 1.0), 4)
area("Fill", (2, -8, 1.5), KEYE * 0.3, (1.0, 0.9, 0.85), 6)
cd = bpy.data.cameras.new("Cam")
cd.lens = float(os.environ.get("BX_LENS", "40"))
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 36
cam = bpy.data.objects.new("Cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
YAW = math.radians(float(os.environ.get("BX_YAW", "50")))
CAM_DIR = Vector((math.sin(YAW), -math.cos(YAW), float(os.environ.get("BX_EL", "0.30")))).normalized()
D1, D2 = float(os.environ.get("BX_D1", "11.5")), float(os.environ.get("BX_D2", "10.2"))
TZ = float(os.environ.get("BX_TZ", "2.2"))
NF = len(FRAMES)


def place_cam(f):
    u = (f - 1) / max(1, NF - 1)
    u = u * u * (3 - 2 * u)
    tgt = Vector((0.15, 0.0, TZ))
    cam.location = tgt + CAM_DIR * (D1 + (D2 - D1) * u)
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()


def apply_state(fr):
    car.location = (S.CG_X, 0.0, fr["zc"])
    car.rotation_euler = (0.0, fr["th"], 0.0)
    xs, tops, failed, loads = fr["xs"], fr["top"], fr["failed"], fr["load"]
    nb = len(xs) * 2
    for i, ob in enumerate(BOXES):
        vis = i < nb
        ob.hide_render = not vis
        TAPES[i].hide_render = not vis
        if not vis:
            continue
        r, s = divmod(i, 2)
        ob.location = (xs[r], (-1 if s else 1) * 0.42, 0.0)
        ob.rotation_euler = (0, 0, math.radians(((r * 7 + s * 3) % 5 - 2) * 0.8))
        top = tops[r]
        ob.scale = (1.0, 1.0, max(0.05, top / S.BOX))
        kb = ob.data.shape_keys.key_blocks
        if failed[r]:
            kb["bulge"].value = 0.0
            kb["crumple"].value = min(1.0, (S.BOX - top) / (S.BOX - S.H_MIN) * 1.3)
        else:
            kb["bulge"].value = min(1.0, (loads[r] / S.BCT) ** 2)
            kb["crumple"].value = 0.0
    # straps: from the roof rack up out of frame; once the hook lets go they fly up
    up = max(0.0, fr["rel_age"]) if fr["released"] else 0.0
    rise = 3.0 * up + 2.0 * up * up
    for xx, st, hk in STRAPS:
        xl = xx - S.CG_X
        zt = fr["zc"] - fr["th"] * xl + 1.5 + rise
        if fr["released"]:
            zt = max(zt, fr["zc"] - fr["th"] * xl + 1.5 + 0.02 + rise)
        ln = TOP_Z - zt
        st.scale = (1, 1, max(0.01, ln))
        st.location = (xx, 0.0, zt + ln / 2)
        hk.location = (xx, 0.0, zt + 0.11)


if os.environ.get("BX_PROBE"):
    from bpy_extras.object_utils import world_to_camera_view

    for f in (1, NF):
        apply_state(FRAMES[f - 1])
        place_cam(f)
        bpy.context.view_layer.update()

        def px(p):
            v = world_to_camera_view(sc, cam, Vector(p))
            return round(v.x * 1080), round((1 - v.y) * 1920)

        pts = [px((S.CG_X + sx * LB / 2 - S.CG_X, sy * WB / 2, z)) for sx in (-1, 1) for sy in (-1, 1)
               for z in (0.0, 1.95)]
        flo = [px((sx * 2.2, sy * 0.7, 0)) for sx in (-1, 1) for sy in (-1, 1)]
        print(f"PROBE f{f} car x {min(p[0] for p in pts)}-{max(p[0] for p in pts)} y {min(p[1] for p in pts)}-"
              f"{max(p[1] for p in pts)} | boxes floor y {min(p[1] for p in flo)}-{max(p[1] for p in flo)}", flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ render
sc.frame_start, sc.frame_end = 1, NF
times = []
t0 = time.time()
for f in range(1, NF + 1):
    apply_state(FRAMES[f - 1])
    place_cam(f)
    if STILLS and f not in STILLS:
        continue
    sc.render.filepath = os.path.join(OUT, f"f_{f:04d}.png")
    ts = time.time()
    bpy.ops.render.render(write_still=True)
    times.append(time.time() - ts)
    if f in (1, 2, 10) or f % 30 == 0:
        print(f"FRAME {f} seg {FRAMES[f - 1]['seg']} n {FRAMES[f - 1]['n']} {time.time() - t0:.0f}s {times[-1]:.2f}s",
              flush=True)

with open(os.path.join(OUT, "sim.json"), "w") as fh:
    json.dump(dict(META, segs=[list(s) for s in META["segs"]], fails={str(k): v for k, v in META["fails"].items()},
                   suv_kg=S.M, cg_ahead_m=S.CG_X, box_m=S.BOX, ect_kn_m=S.ECT / 1000, caliper_mm=S.CAL * 1000,
                   box_k_kn_m=S.K_B / 1000, residual=S.RES, hook_m_s=S.V_HOOK, release_frac=S.RELEASE,
                   strap_k_kn_m=S.K_S / 1000), fh)
with open(os.path.join(OUT, "frames.json"), "w") as fh:
    json.dump(FRAMES, fh)
with open(os.path.join(OUT, "timing.txt"), "w") as fh:
    fh.write(f"engine {sc.render.engine} samples {SAMPLES} frames {NF} total {time.time() - t0:.1f}s")
    if times:
        fh.write(f"  mean {sum(times) / len(times):.2f}s/frame  max {max(times):.2f}s  rendered {len(times)}")
    fh.write("\n")
print("DONE", json.dumps(META["tries"]), META["answer"], flush=True)
