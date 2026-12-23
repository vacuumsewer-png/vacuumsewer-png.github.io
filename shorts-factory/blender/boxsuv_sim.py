"""Physics for the BOX SUV 3D Short (23 Dec 2026, TRIES family): a crane lowers a 2,400 kg SUV onto rows of
cardboard moving boxes, two boxes per row (one under each side). Every try uses the same slow crane. How many boxes
does it take before none of them crushes?

Pure numpy, no Blender: `py blender/boxsuv_sim.py` prints the search and the tries.

Model (2D side view, the two boxes of a row share the row's load equally):
- The SUV is one rigid body with heave and pitch. Mass 2,400 kg, pitch inertia of a uniform 4.7 x 1.2 m block,
  centre of mass CG_X = 0.15 m ahead of mid-wheelbase (a 55 / 45 front-heavy axle split, typical for an SUV).
- Two lifting straps at the axles (x = +-1.4 m), each a 150 kN/m spring that only pulls. The crane hook drops at a
  constant 5 cm/s.
- Each box is a 45 cm single-wall moving box. Its top-load strength comes from the McKee formula,
  BCT = 5.87 x ECT x sqrt(caliper x perimeter) = 5.87 x 5.6 kN/m x sqrt(4 mm x 1.8 m) = 2,789 N (284 kg).
  Before it fails a box is a 232 kN/m spring (it gives about 12 mm at its limit). A box fails the first moment its
  spring force passes BCT, the jolt of the landing included. A failed box keeps only 20% of BCT while it folds,
  down to 10 cm, where the folded board packs solid.
- Tyres touch the floor 20 cm below the underbody (two 250 kN/m tyres per axle).
"""
import math

import numpy as np

G = 9.81
M = 2400.0
L_CAR, H_CAR = 4.7, 1.2
I_P = M * (L_CAR ** 2 + H_CAR ** 2) / 12.0
CG_X = 0.15
AX = 1.4                       # axle / strap x
K_S, C_S = 150e3, 4e3          # strap per side
K_T, C_T = 2 * 250e3, 9e3      # tyres per axle
TYRE_DROP = 0.20               # tyre bottom below the underbody
BOX = 0.45
ECT, CAL, PER = 5600.0, 0.004, 4 * BOX
BCT = 5.87 * ECT * math.sqrt(CAL * PER)
K_B = 232e3
C_B = 1.2e3
RES = 0.20
H_MIN = 0.10
K_DENSE = 10 * K_B
XR = 1.85                      # rows spread over the underbody from -XR to +XR
V_HOOK = 0.12
GAP0 = 0.25                    # underbody starts this far above the box tops
RELEASE = 0.15                 # the hook lets go once the straps carry under 15% of the weight
FPS, SUB = 30, 60


def rows_x(n_rows):
    return np.array([0.0]) if n_rows == 1 else np.linspace(-XR, XR, n_rows)


def simulate(n_boxes, seconds, stop_after_fail=None):
    """returns dict of per-frame arrays; n_boxes even (2 per row)"""
    nr = n_boxes // 2
    xs = rows_x(nr)
    dt = 1.0 / (FPS * SUB)
    # hanging equilibrium: strap forces from statics, stretch = F / k
    ff = M * G * (AX + CG_X) / (2 * AX)
    fr = M * G - ff
    u_f = BOX + GAP0                                    # front underbody just above the tops
    # the lower strap end of each side sits at u(+-AX); hook height defines strap rest length
    s_f, s_r = ff / K_S, fr / K_S
    th = 0.0
    # choose rest offsets so both straps are at their static stretch with the car level
    zc = u_f
    off_f = s_f                                          # hook - u(AX) - rest_f = s_f at t=0, hook0 = 0
    off_r = s_r
    hook = 0.0
    vz = om = 0.0
    top = np.full(nr, BOX)                               # current free top height of each row
    failed = np.zeros(nr, bool)
    fail_t = np.full(nr, np.nan)
    prev_d = np.zeros(nr)
    rec = dict(zc=[], th=[], top=[], failed=[], fload=[], strap=[], tyre=[], hook=[])
    tyre_t = None
    first_fail = None
    released, rel_t = False, None
    nsteps = int(seconds * FPS)
    for f in range(nsteps):
        for _ in range(SUB):
            t = (f * SUB + _) * dt
            hook = -V_HOOK * t
            u = lambda x: zc - th * (x - CG_X)          # noqa: E731
            fz, mom = -M * G, 0.0
            # straps (pull only)
            sf = 0.0
            for x, off in (() if released else ((AX, off_f), (-AX, off_r))):
                ux = u(x)
                vx = vz - om * (x - CG_X)
                # hook-to-attach distance is hook - u(x) + const, so the stretch is the static one plus the change
                stretch = max(0.0, off + hook - (ux - u_f))
                F = K_S * stretch - (C_S * vx if stretch > 0 else 0.0)
                F = max(0.0, F)
                sf += F
                fz += F
                mom -= F * (x - CG_X)
            if not released and t > GAP0 / V_HOOK and sf < RELEASE * M * G:
                released, rel_t = True, t
            # tyres
            for x in (AX, -AX):
                pen = -(u(x) - TYRE_DROP)
                if pen > 0:
                    vx = vz - om * (x - CG_X)
                    F = max(0.0, K_T * pen - C_T * vx)
                    fz += F
                    mom -= F * (x - CG_X)
                    if tyre_t is None:
                        tyre_t = t
            # boxes
            for i, x in enumerate(xs):
                ux = u(x)
                vx = vz - om * (x - CG_X)
                if not failed[i]:
                    d = BOX - ux
                    if d <= 0:
                        continue
                    Fel = 2 * K_B * d
                    if Fel > 2 * BCT:
                        failed[i] = True
                        fail_t[i] = t
                        if first_fail is None:
                            first_fail = t
                    F = max(0.0, Fel - 2 * C_B * vx)
                else:
                    top[i] = max(H_MIN, min(top[i], ux))
                    if ux >= top[i] + 1e-4:
                        continue
                    F = 2 * RES * BCT
                    if ux < H_MIN:
                        F += 2 * K_DENSE * (H_MIN - ux) - 2 * C_B * 5 * vx
                    F = max(0.0, F)
                fz += F
                mom -= F * (x - CG_X)
            vz += fz / M * dt
            om += mom / I_P * dt
            zc += vz * dt
            th += om * dt
        u = lambda x: zc - th * (x - CG_X)                # noqa: E731
        loads = np.array([0.0 if failed[i] else max(0.0, K_B * (BOX - u(x))) for i, x in enumerate(xs)])
        for i, x in enumerate(xs):
            if not failed[i]:
                top[i] = min(BOX, max(u(x), BOX - 0.03))
        rec["zc"].append(zc)
        rec["th"].append(th)
        rec["top"].append(top.copy())
        rec["failed"].append(failed.copy())
        rec["fload"].append(loads)
        rec["hook"].append(hook)
        rec["strap"].append(0.0 if released else sf)
        if stop_after_fail is not None and first_fail is not None and f / FPS > first_fail + stop_after_fail:
            break
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(xs=xs, first_fail=first_fail, tyre_t=tyre_t, fail_t=fail_t, n=n_boxes, rel_t=rel_t)
    return out


# ------------------------------------------------------------------ the video timeline
TOTAL_S = 24.5
REVEAL_LEN = 2.6
TAIL_S = 1.2              # a failed try stays on screen this long after the first box gives way
PRE_CONTACT_S = 0.85      # each failed try starts this long before the underbody meets the boxes


def search(max_boxes=16):
    """smallest even box count where no box fails, every try with the same crane"""
    res = {}
    for n in range(2, max_boxes + 1, 2):
        r = simulate(n, 9.0, stop_after_fail=TAIL_S + 0.1)
        res[n] = r
        if r["first_fail"] is None:
            return n, res
    return None, res


def timeline():
    answer, runs = search()
    assert answer, "no box count holds"
    tries = [n for n in sorted(runs) if n < answer] + [answer]
    contact = GAP0 / V_HOOK
    frames = []
    segs = []
    for n in tries[:-1]:
        r = runs[n]
        s0 = int(round((contact - PRE_CONTACT_S) * FPS))
        s1 = int(round((r["first_fail"] + TAIL_S) * FPS))
        segs.append((n, s0, s1))
    used = sum(s1 - s0 for _, s0, s1 in segs)
    total_f = int(round(TOTAL_S * FPS))
    left = total_f - used
    r = runs[answer]
    rel_f = int(r["rel_t"] * FPS)
    # the holding try: it must reach full load (release) and hold at least 2 s before the reveal
    hold_end = left - int(REVEAL_LEN * FPS)
    s1 = len(r["zc"])
    s0 = max(0, min(int(round((contact - PRE_CONTACT_S) * FPS)), s1 - left))
    assert s1 - s0 >= left, (s1, s0, left)
    assert rel_f - s0 + 60 <= hold_end, ("final try too short to hold", rel_f - s0, hold_end)
    segs.append((answer, s0, s0 + left))
    for k, (n, a, b) in enumerate(segs):
        rr = runs[n]
        for sf in range(a, b):
            frames.append(dict(seg=k, n=n, sf=sf, zc=float(rr["zc"][sf]), th=float(rr["th"][sf]),
                               top=rr["top"][sf].tolist(), failed=rr["failed"][sf].tolist(),
                               load=rr["fload"][sf].tolist(), strap=float(rr["strap"][sf]),
                               released=bool(rr["rel_t"] is not None and sf / FPS >= rr["rel_t"]),
                               rel_age=(sf / FPS - rr["rel_t"]) if rr["rel_t"] is not None else -1.0,
                               xs=rr["xs"].tolist()))
    meta = dict(answer=answer, tries=tries, segs=segs, total_frames=len(frames), reveal_frame=used + hold_end + 1,
                bct_n=round(BCT, 1), bct_kg=round(BCT / G, 1), naive=round(M * G / BCT, 2),
                fails={n: dict(first_fail_s=round(runs[n]["first_fail"], 3),
                               released_first=bool(runs[n]["rel_t"] is not None and runs[n]["rel_t"] < runs[n]["first_fail"]),
                               peak_kg=round(float(runs[n]["fload"].max()) / G, 1),
                               first_row_x=float(runs[n]["xs"][int(np.nanargmin(runs[n]["fail_t"]))]))
                       for n in tries[:-1]},
                hold_peak_kg=round(float(r["fload"][:s0 + left].max()) / G, 1),
                hold_release_s=round(r["rel_t"], 3))
    return frames, meta


if __name__ == "__main__":
    import json
    fr, meta = timeline()
    print(json.dumps(meta, indent=1))
