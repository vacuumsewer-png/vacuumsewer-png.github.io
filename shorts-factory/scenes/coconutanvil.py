"""COCONUT ANVIL (CRUSH family, episode 5): a cast-iron anvil on a chain drops onto one coconut, again and again,
each time from higher up, then one last drop from twice the highest regular height. Into how many pieces?

Changes from episodes 1-4 (press, dropping weight, wrecking ball, sledgehammer): a new impactor (a cast-iron anvil
hoisted on a chain and let go, so each hit is a free fall from a visible height), a new object (a brown hairy
coconut with white flesh that shows through every crack) and the 30 Nov CRUSH fixes: the piece count is hidden
("???") until the last drop and revealed in one jump, every drop starts visibly higher and is wound up more slowly,
a "LAST HIT" line appears before the final drop, and the physics line arrives together with the answer.

Load (same running-max model as claypot / bottlehammer): drop k falls from height h_k = p_k * HREG. Impact energy is
E = m g h, so the peak load of drop k is proportional to its height: P_k = fs * p_k (p_k grows from P0 to 1). The
last drop falls from SLAM_X * HREG (twice the highest regular drop: twice the energy, load SLAM_X * fs). A piece feels
the load weakened by its distance from the impact point (w = exp(-DECAY * dist)) and keeps the highest load so far
(a cracked shell does not heal): it breaks when that load * w passes its strength. Strength = max(1.10 * parent,
parent * sqrt(parent area / area) * flaw), so smaller pieces are stronger and need a bigger drop.
Cracks: straight "wedge" cracks that run down from the impact point (how a coconut splits) mixed with curved rings
around it. The count is the real simulation result (counted pieces); seeds are only filtered by the drama gates.

The fall itself is drawn with one constant screen gravity (G px/s^2), so a drop from twice the height takes
sqrt(2) times longer to land. The anvil and the heights are not to scale (story scale: 100 lb anvil, regular drops
1.2 ft to 6 ft, last drop 12 ft).
"""
import math
import random

import cairo
import numpy as np

from engine import audio as au
from engine import crush
from engine.crush import CREAM, GOLD, INK, CrushScene, clip, poly_ca
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, lerp, mix
from scenes import claypot
from scenes.claypot import circle_split, hits

WC_, HC_ = 560.0, 500.0
ASP = HC_ / WC_
GOLD_HOT = (1.0, 0.42, 0.18)

# story scale for the description and the why line (energy is proportional to height)
ANVIL_LB = 100.0
REG_MAX_FT = 6.0


# ====================================================================== coconut outline and cracks
def coconut_outline():
    pts = []
    for j in range(56):
        a = TAU * j / 56
        x = 0.5 + 0.495 * math.cos(a) * (1.0 - 0.07 * math.sin(a))      # a little narrower at the top (eyes end)
        y = 0.5 - 0.5 * math.sin(a)
        pts.append((x, min(y, 0.975)))
    return pts


def coco_split(p, rng, C):
    """A wedge crack (straight, running down from near the impact point) or a curved ring around it."""
    q = [(x, y * ASP) for x, y in p]
    cx, cy, A = poly_ca(q)
    xs, ys = [v[0] for v in q], [v[1] for v in q]
    ext = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    ix, iy = C.IMPACT[0], C.IMPACT[1] * ASP
    dist = math.hypot(cx - ix, cy - iy)
    un = lambda pts: [(x, y / ASP) for x, y in pts]
    for attempt in range(24):
        if rng.random() < C.P_RING and dist > 0.25 * ext:
            ccx, ccy = ix + rng.gauss(0, 0.03), iy + rng.gauss(0, 0.03)
            R = math.hypot(cx - ccx, cy - ccy) + rng.gauss(0, 0.13) * ext
            if R <= 0.02 * ext:
                continue
            r = circle_split(q, ccx, ccy, R)
            if r is None:
                continue
            a, b, arc = r
        else:
            phi = math.atan2(cy - iy, cx - ix) + rng.gauss(0, 0.20 + 0.05 * attempt)
            off = rng.uniform(-0.15, 0.15) * ext
            px, py = cx - math.sin(phi) * off, cy + math.cos(phi) * off
            nx, ny = -math.sin(phi), math.cos(phi)
            d = nx * px + ny * py
            a, ha = clip(q, nx, ny, d, True)
            b, _ = clip(q, nx, ny, d, False)
            if len(a) < 3 or len(b) < 3 or len(ha) != 2:
                continue
            arc = [ha[0], ha[1]]
        if min(poly_ca(a)[2], poly_ca(b)[2]) >= 0.18 * A:
            return un(a), un(b), un(arc)
    return None


def weight(C, cu, cv):
    return math.exp(-C.DECAY * math.hypot(cu - C.IMPACT[0], (cv - C.IMPACT[1]) * ASP))


def simulate(seed, C):
    rng = random.Random(seed * 1000003 + 17)
    K, fslam, fs = crush.force_params(seed, C)
    nodes = []

    def add(poly, tb, par, depth, seg=None, arc=None):
        cx, cy, A = poly_ca(poly)
        if par < 0:
            s = K
        else:
            pn = nodes[par]
            s = max(1.10 * pn["s"], pn["s"] * math.sqrt(pn["area"] / A) * math.exp(rng.gauss(0, C.SIGMA)))
        nodes.append(dict(poly=poly, cu=cx, cv=cy, area=A, s=s, w=weight(C, cx, cy), tb=tb, td=math.inf, par=par,
                          depth=depth, cut=seg, arc=arc))
        return len(nodes) - 1

    add(coconut_outline(), 0.0, -1, 0)
    i = 0
    while i < len(nodes) and len(nodes) < C.NMAX:
        nd = nodes[i]
        tbk = claypot.load_time(nd["s"] / nd["w"], C, fs, fslam)
        if math.isfinite(tbk):
            r = coco_split(nd["poly"], rng, C)
            if r is not None:
                a, b, arc = r
                tbk = max(tbk, nd["tb"] + (C.GEN_DELAY if nd["par"] >= 0 else 0.0))
                nd["td"] = tbk
                seg = (arc[0][0], arc[0][1], arc[-1][0], arc[-1][1])
                add(a, tbk, i, nd["depth"] + 1, seg, arc)
                add(b, tbk, i, nd["depth"] + 1, None)
        i += 1
    return dict(seed=seed, K=K, fslam=fslam, fs=fs, nodes=nodes)


def drama(sim, C):
    """Gates: a crack on the first drop, cracks on most drops (visible progress), a hidden count that jumps at least
    3x on the last drop, a final count in range and a cascade that ends quickly."""
    nodes = sim["nodes"]
    times = sorted(n["td"] for n in nodes if math.isfinite(n["td"]))
    if not times or len(nodes) >= C.NMAX:
        return dict(seed=sim["seed"], valid=False, score=-100.0, note="no cracks or too many pieces")
    TS = C.T_SLAM
    n_final = 1 + len(times)
    n_pre = 1 + sum(1 for t in times if t < TS)
    tk, _ = hits(C)
    per_hit = [sum(1 for t in times if tt <= t < tt + 0.6) for tt in tk]
    with_cracks = sum(1 for c in per_hit if c > 0)
    lo, hi = C.COUNT_RANGE
    gates = dict(
        first_drop_cracks=bool(times[0] <= C.T_FIRST_MAX),
        count_range=bool(lo <= n_final <= hi),
        cracks_on_most_drops=bool(with_cracks >= len(tk) - 2),
        visible_cracks_before=bool(n_pre >= 10),
        big_last_jump=bool(n_final >= 3 * n_pre),
        cascade_done=bool(times[-1] <= TS + C.CASCADE_MAX),
    )
    ok = all(gates.values())
    score = (100.0 if ok else 0.0) + 8.0 * sum(gates.values()) + 0.05 * min(n_final, hi) + 2.0 * with_cracks
    score -= 4.0 * max(0.0, times[-1] - TS - 0.45)
    return dict(seed=sim["seed"], score=round(float(score), 2), valid=bool(ok),
                gates={k: bool(v) for k, v in gates.items()},
                winner=str(n_final), answer=int(n_final), answer_pieces=int(n_final),
                pieces_before_last_drop=int(n_pre), cracks_per_drop=per_hit,
                first_crack_s=round(float(times[0]), 2), cascade_done_s=round(float(times[-1] - TS), 2),
                count_shown_before_reveal="??? (hidden)",
                shell_strength=sim["K"], regular_max_load=sim["fs"], last_drop_load=sim["fslam"],
                drop_heights_ft=[round(REG_MAX_FT * p, 2) for p in hits(C)[1]] + [round(REG_MAX_FT * C.SLAM_X, 1)],
                anvil_lb=ANVIL_LB,
                note="load of a drop is proportional to its height (E = m g h); count = pieces in the simulation")


# ====================================================================== the scene
class Scene(claypot.Scene):
    T_CONTACT = 0.55
    N_HITS = 9
    D0, D1 = 1.9, 2.5              # gaps between drops grow: each windup is slower and higher
    P0, PEXP = 0.20, 1.0
    SLAM_PAUSE = 4.1               # last regular drop -> the last drop (hoisted out of frame)
    D_PRE = 1.0
    RAMP, RAMP_S = 0.04, 0.08
    T_FIRST_MAX = 0.9
    CASCADE_MAX = 0.55
    WHY_DELAY = 0.0
    LOOP_FADE = 0.40
    # model
    K_RANGE = (16, 22)
    SLAM_RANGE = (30, 40)
    SLAM_X = 2.0
    DECAY = 0.8
    IMPACT = (0.5, 0.02)
    P_RING = 0.35
    COUNT_RANGE = (150, 320)
    NMAX = 900
    GEN_DELAY = 0.06
    SIGMA = 0.22
    # layout
    CX, YB, WC, HC = 470.0, 1380.0, WC_, HC_
    ANVIL = (140.0, 800.0)         # (the stump top here: where pieces can lie)
    FOCUS_Y = 960.0
    COUNTER_Y = 1625.0
    PUSH = 0.07
    HREG = 900.0                   # (model scale only)
    A_MIN, A_MAX = 85.0, 228.0     # on-screen drop heights (px): first and highest regular drop, kept below the
                                   # question text; the last drop is hoisted out of frame (A_SLAM)
    A_SLAM = 1800.0
    AS = 0.72                      # anvil drawing scale
    G = 5600.0                     # screen gravity, px/s^2
    HC_FLAT = 0.16                 # coconut height left under the anvil after the last drop
    # look
    COOL = (0.35, 0.80, 1.00)
    HOT = (1.00, 0.50, 0.18)
    EDGE_LIGHT = (1.00, 0.98, 0.92)
    EDGE_DARK = (0.10, 0.05, 0.02)
    CHIP_COL = (0.97, 0.96, 0.90)
    STRESS_COL = (1.00, 0.85, 0.55)
    QUESTION = ("ONE COCONUT.", "HOW MANY PIECES?")
    ROOT = 39
    EQ = ((50, -9.0), (120, -4.5), (300, -1.0), (900, 0.0), (3000, 1.5), (8000, 0.5), (16000, -5.0))
    CEILING_DB = -6.0
    LAST_HIT_T = 18.35

    @classmethod
    def run_sim(cls, seed):
        return simulate(seed, cls)

    def why_lines(self):
        return ("IMPACT ENERGY = m x g x h",
                f"{REG_MAX_FT * self.SLAM_X:g} FT DROP = {self.SLAM_X:g}x THE {REG_MAX_FT:g} FT DROP")

    def __init__(self, seed):
        CrushScene.__init__(self, seed)
        C = type(self)
        self.stats = drama(dict(seed=seed, K=self.K, fs=self.fs, fslam=self.fslam, nodes=self.nodes), C)
        w = np.array([n["w"] for n in self.nodes])
        self.sa = self.sa / w
        self.stress = []
        for i, n in enumerate(self.nodes):
            if n["area"] >= 0.010:
                ts = self.t_force(0.86 * n["s"] / n["w"])
                if n["tb"] + 0.12 < ts < min(n["td"] - 0.08, self.T_SLAM):
                    self.stress.append((ts, i))
        tk, pk, _ = self._sched()                          # every drop shakes the picture, bigger drops more
        ft = np.arange(self.nframes) / self.FPS
        for tt, p in zip(tk[:-1], pk[:-1]):
            m = ft >= tt
            self.energy[m] += 0.9 * p * np.exp(-(ft[m] - tt) / 0.12)

    # ---------------------------------------------------------------- drops
    def _sched(self):
        if not hasattr(self, "_tk"):
            tk, pk = hits(type(self))
            self._tk = tk + [self.T_SLAM]
            self._pk = pk + [self.SLAM_X]
            self._hk = [self.A_MIN + (self.A_MAX - self.A_MIN) * (p - self.P0) / (1 - self.P0) for p in pk] + [self.A_SLAM]
        return self._tk, self._pk, self._hk

    def anvil_a(self, t):
        """Height (px) of the anvil's base above the coconut top, and its fall speed (px/s)."""
        tk, pk, hk = self._sched()
        if t >= tk[-1]:
            d = t - tk[-1]
            return 24.0 * math.exp(-d / 0.09) * abs(math.sin(d * 34.0)), 0.0
        j = next(k for k, tt in enumerate(tk) if tt > t)
        h = hk[j]
        tr = tk[j] - math.sqrt(2 * h / self.G)
        if t >= tr:
            u = t - tr
            return h - 0.5 * self.G * u * u, self.G * u
        t_prev = tk[j - 1] if j > 0 else tk[0] - self.D_PRE
        b = t - t_prev
        bounce = 0.0
        if j > 0 and b < 0.28:
            bounce = (14.0 + 34.0 * min(1.2, pk[j - 1])) * math.sin(math.pi * b / 0.28)
        hs, he = t_prev + 0.28, tr - 0.20
        if j == len(tk) - 1:                               # the last hoist: yanked straight out of frame
            he = hs + 0.7
        x = ease_in_out(clamp((t - hs) / max(0.05, he - hs)))
        return h * x + bounce, 0.0

    def geom(self, t):
        F = self.force(t)
        pp = min(1.0, F / self.fs)
        if t < self.T_SLAM:
            jolt = self.pulse(t)
            return F, pp, 1.0 - 0.035 * jolt, 1.0 + 0.025 * jolt, 0.0
        d = t - self.T_SLAM
        sl = ease_in(clamp(d / 0.10), 2)
        hc = (1.0 - sl) + self.HC_FLAT * sl
        return F, pp, hc, 1.0 + 0.10 * sl, sl

    def phys(self, xc, i, tau, spread):
        """After the last drop: pieces burst out sideways from under the anvil, hop, land on the stump, slide off."""
        cu, cv = self.cuv[i]
        sm = 0.5 + 0.5 * math.sin(7.0 * cu + 2.0) * math.cos(5.0 * cv + 1.0)
        s = (xc - self.CX) / (self.WC / 2)
        if abs(s) < 0.08:
            s = 0.08 if crush.hash1(i, 1.3) > 0.5 else -0.08
        sg = 1.0 if s > 0 else -1.0
        v = sg * (220.0 + 720.0 * min(1.0, abs(s)) ** 0.7 * (0.45 + 0.55 * sm))
        k, g = 2.0, 2600.0
        h = (1.0 - cv) * self.HC * self.HC_FLAT
        rr = 0.30 * math.sqrt(self.area[i] * self.WC * self.HC)
        floor = max(0.0, h - rr * 0.5)
        vy = 380.0 + 620.0 * (1.0 - cv) * sm + 160.0 * crush.hash1(i, 2.2)
        dy = min(floor, -vy * tau + 0.5 * g * tau * tau)
        tland = (vy + math.sqrt(vy * vy + 2 * g * floor)) / g
        dx = v * (1 - math.exp(-k * tau)) / k
        rot = (2 * sm - 1) * 7.0 * min(tau, tland)
        edge = (self.ANVIL[1] if sg > 0 else self.ANVIL[0]) - xc
        if tau > tland and abs(dx) > abs(edge) and edge * sg > 0:
            q = edge * k / v
            te = -math.log(max(1e-6, 1 - q)) / k if q < 1 else math.inf
            if math.isfinite(te):
                dy += 0.5 * g * (tau - max(te, tland)) ** 2
                rot += sg * 2.6 * (tau - max(te, tland))
        elif edge * sg <= 0:
            dy += 0.5 * g * tau * tau
        return dx, dy, rot

    # ---------------------------------------------------------------- look
    def make_background(self):
        H, W = self.H, self.W
        yy = np.arange(H, dtype=np.float32)
        stops = ((0, (0.030, 0.025, 0.040)), (500, (0.060, 0.050, 0.070)), (1100, (0.110, 0.080, 0.075)),
                 (1330, (0.050, 0.038, 0.040)), (1920, (0.015, 0.012, 0.016)))
        col = np.stack([np.interp(yy, [a for a, _ in stops], [b[c] for _, b in stops]) for c in range(3)], axis=1)
        buf = np.zeros((H, W, 4), np.uint8)
        buf[..., :3] = (np.clip(col[:, None, ::-1], 0, 1) * 255).astype(np.uint8)
        buf[..., 3] = 255
        rng = np.random.default_rng(23)
        buf[..., :3] = np.clip(buf[..., :3].astype(np.int16) + rng.integers(-2, 3, (H, W, 1)), 0, 255).astype(np.uint8)
        surf = cairo.ImageSurface.create_for_data(memoryview(buf), cairo.FORMAT_RGB24, W, H, W * 4)
        ctx = cairo.Context(surf)
        ctx.set_source_rgba(1.0, 0.85, 0.65, 0.035)          # faint plank wall of a shed
        ctx.set_line_width(4)
        for x in range(-10, W, 105):
            ctx.move_to(x, 360)
            ctx.line_to(x, 1330)
        ctx.stroke()
        return surf, buf

    def make_texture(self):
        """Dehusked coconut: round shading, brown fibre streaks along the meridians, hair strands, three eyes."""
        w, h = int(self.WC), int(self.HC)
        u = (np.arange(w) + 0.5)[None, :] / w
        v = (np.arange(h) + 0.5)[:, None] / h
        nx = (u - 0.5) / 0.5
        ny = (v - 0.5) / 0.5
        nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
        L = np.array([-0.50, -0.62, 0.60])
        L = L / np.linalg.norm(L)
        diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
        Hh = L + np.array([0, 0, 1.0])
        Hh = Hh / np.linalg.norm(Hh)
        spec = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1) ** 26
        rng = np.random.default_rng(31)
        streak = rng.normal(0, 1, (h + 40, w)).astype(np.float32)
        cs = np.cumsum(streak, axis=0)
        streak = (cs[30:30 + h] - cs[:h]) / 30.0 * 2.2
        base = np.array([0.43, 0.25, 0.12])
        img = base[None, None, :] * (0.30 + 0.85 * diff)[..., None] * (1.0 + 0.22 * streak)[..., None]
        img *= (0.50 + 0.50 * nz ** 0.5)[..., None]
        img += (0.38 * spec)[..., None] * np.array([1.0, 0.92, 0.80])
        img = np.clip(img, 0, 1)
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        st = surf.get_stride()
        a = np.ndarray((h, st // 4, 4), np.uint8, surf.get_data())
        a[:, :w, :3] = (img[..., ::-1] * 255).astype(np.uint8)
        a[:, :w, 3] = 255
        surf.mark_dirty()
        ctx = cairo.Context(surf)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        r2 = np.random.default_rng(7)
        for q in range(1400):                                   # hair strands, roughly along the meridians
            x0, y0 = r2.uniform(0, w), r2.uniform(0, h)
            ex, ey = (x0 / w - 0.5) / 0.5, (y0 / h - 0.5) / 0.5
            if ex * ex + ey * ey > 1.02:
                continue
            ang = math.pi / 2 - 0.9 * ex * ey + r2.normal(0, 0.35)
            ln = r2.uniform(8, 34)
            dx, dy = math.cos(ang) * ln, math.sin(ang) * ln
            ctx.move_to(x0, y0)
            ctx.curve_to(x0 + dx * 0.3 + r2.normal(0, 3), y0 + dy * 0.3, x0 + dx * 0.7, y0 + dy * 0.7 + r2.normal(0, 3),
                         x0 + dx, y0 + dy)
            lit = 0.5 + 0.5 * (-0.5 * ex - 0.6 * ey)
            if r2.random() < 0.5:
                ctx.set_source_rgba(0.78, 0.58, 0.36, 0.18 + 0.30 * lit)
            else:
                ctx.set_source_rgba(0.12, 0.06, 0.02, 0.35)
            ctx.set_line_width(r2.uniform(0.8, 2.2))
            ctx.stroke()
        ctx.set_source_rgba(0.85, 0.66, 0.42, 0.22)            # one of the three ridges
        ctx.set_line_width(7)
        ctx.move_to(0.50 * w, 0.02 * h)
        ctx.curve_to(0.74 * w, 0.25 * h, 0.76 * w, 0.75 * h, 0.52 * w, 0.99 * h)
        ctx.stroke()
        for ex, ey, rr in ((0.40, 0.085, 13), (0.47, 0.055, 12), (0.455, 0.125, 12)):   # the three eyes
            g = cairo.RadialGradient(ex * w - 2, ey * h - 2, 1, ex * w, ey * h, rr)
            g.add_color_stop_rgba(0, 0.05, 0.02, 0.01, 1)
            g.add_color_stop_rgba(0.8, 0.10, 0.05, 0.02, 0.9)
            g.add_color_stop_rgba(1, 0.10, 0.05, 0.02, 0)
            ctx.set_source(g)
            ctx.arc(ex * w, ey * h, rr, 0, TAU)
            ctx.fill()
        surf.flush()
        return surf

    def make_flesh(self):
        """The inside: bright white coconut meat with soft shading and a wet sheen."""
        w, h = int(self.WC), int(self.HC)
        u = (np.arange(w) + 0.5)[None, :] / w
        v = (np.arange(h) + 0.5)[:, None] / h
        nx, ny = (u - 0.5) / 0.5, (v - 0.5) / 0.5
        nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
        diff = np.clip(-0.45 * nx - 0.55 * ny + 0.70 * nz, 0, 1)
        rng = np.random.default_rng(41)
        fib = rng.normal(0, 1, (h, w)) * 0.025
        img = np.array([0.97, 0.95, 0.89])[None, None, :] * (0.72 + 0.30 * diff + fib)[..., None]
        img += (0.25 * np.clip(diff, 0, 1) ** 18)[..., None]
        img = np.clip(img, 0, 1)
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        st = surf.get_stride()
        a = np.ndarray((h, st // 4, 4), np.uint8, surf.get_data())
        a[:, :w, :3] = (img[..., ::-1] * 255).astype(np.uint8)
        a[:, :w, 3] = 255
        surf.mark_dirty()
        return surf

    def _resources(self):
        res = super()._resources()
        if "flesh" not in res:
            res["q2"] = crush.text_block(res["font"], self.QUESTION, (92, 92), (CREAM, GOLD), height=400, y0=240)
            res["q"] = cairo.ImageSurface(cairo.FORMAT_ARGB32, 4, 4)
            res["flesh"] = self.make_flesh()
            res["outline"] = np.array(coconut_outline())
        return res

    def make_rig(self):
        """A thick wooden chopping stump: bark sides, a pale end grain top with growth rings."""
        W, H, YB, CX = self.W, self.H, self.YB, self.CX
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        a0, a1 = self.ANVIL
        rx, top_ry, bot = (a1 - a0) / 2, 34.0, YB + 175.0
        ctx.new_path()
        ctx.move_to(a0, YB)
        ctx.line_to(a0 + 8, bot)
        ctx.curve_to(a0 + 120, bot + 30, a1 - 120, bot + 30, a1 - 8, bot)
        ctx.line_to(a1, YB)
        ctx.close_path()
        g = cairo.LinearGradient(a0, 0, a1, 0)
        g.add_color_stop_rgb(0, 0.14, 0.08, 0.04)
        g.add_color_stop_rgb(0.3, 0.36, 0.22, 0.11)
        g.add_color_stop_rgb(0.7, 0.24, 0.14, 0.07)
        g.add_color_stop_rgb(1, 0.08, 0.05, 0.03)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.save()
        ctx.clip_preserve()
        rng = np.random.default_rng(12)
        for _ in range(60):                                         # bark furrows
            x = rng.uniform(a0, a1)
            ctx.move_to(x, YB)
            ctx.curve_to(x + rng.uniform(-8, 8), YB + 60, x + rng.uniform(-8, 8), YB + 120, x + rng.uniform(-6, 6), bot + 20)
            ctx.set_source_rgba(0.05, 0.03, 0.01, rng.uniform(0.3, 0.7))
            ctx.set_line_width(rng.uniform(2, 6))
            ctx.stroke()
        ctx.restore()
        ctx.set_source_rgba(0.02, 0.01, 0.0, 0.95)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.save()                                                  # end grain top
        ctx.translate(CX, YB)
        ctx.scale(1.0, top_ry / rx)
        g = cairo.RadialGradient(-rx * 0.2, 0, 10, 0, 0, rx)
        g.add_color_stop_rgb(0, 0.86, 0.68, 0.44)
        g.add_color_stop_rgb(0.8, 0.70, 0.52, 0.30)
        g.add_color_stop_rgb(1, 0.46, 0.30, 0.15)
        ctx.arc(0, 0, rx, 0, TAU)
        ctx.set_source(g)
        ctx.fill()
        for r in np.arange(30, rx, 26):
            ctx.arc(0, 0, r, 0, TAU)
            ctx.set_source_rgba(0.42, 0.26, 0.12, 0.35)
            ctx.set_line_width(4)
            ctx.stroke()
        ctx.arc(0, 0, rx, 0, TAU)
        ctx.set_source_rgba(0.02, 0.01, 0.0, 0.95)
        ctx.set_line_width(6 * rx / top_ry * 0.3)
        ctx.stroke()
        ctx.restore()
        surf.flush()
        return surf, []

    def _shadow(self, ctx, hc, spread):
        """Contact shadow of the coconut plus the anvil's shadow on the stump: wide and faint when high, dark and
        tight as it falls (the classic falling-anvil cue)."""
        t = self._t_now
        w = self.WC * spread * 0.55
        ctx.save()
        ctx.translate(self.CX, self.YB + 4)
        ctx.scale(1.0, 0.09)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, w)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.6)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, w, 0, TAU)
        ctx.fill()
        ctx.restore()
        a, _ = self.anvil_a(t)
        r = 230.0 + 0.30 * a
        al = 0.62 * math.exp(-a / 650.0)
        ctx.save()
        ctx.translate(self.CX - 20, self.YB + 2)
        ctx.scale(1.0, 0.085)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, r)
        g.add_color_stop_rgba(0, 0, 0, 0, al)
        g.add_color_stop_rgba(0.6, 0, 0, 0, al * 0.6)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, r, 0, TAU)
        ctx.fill()
        ctx.restore()

    def draw(self, ctx, f, res):
        t = f / self.FPS
        self._t_now = t
        super().draw(ctx, f, res)
        tk, _, _ = self._sched()
        hs = tk[-2] + 0.28                                   # the last hoist starts: the question steps aside
        r = t - self.t_rev
        wa = ease_out(clamp(r / 0.25)) if r >= 0 else 0.0
        qa = (1.0 - clamp((t - hs) / 0.12)) if t < self.T_SLAM else 0.0
        qa = max(0.0, qa * (1.0 - wa))
        if qa > 0.0:
            ctx.set_source_surface(res["q2"], 0, self.HEAD_Y)
            ctx.paint_with_alpha(qa)
        # LAST HIT: in the question's place, only while the anvil is fully above the frame
        a, _ = self.anvil_a(t)
        F_, pp, hc, spread, sl = self.geom(t)
        k = clamp(t / self.T_SLAM)
        zoom = 1.0 + self.PUSH * k ** 1.4
        yb_s = self.FOCUS_Y + ((self.YB - self.HC * hc - a) - self.FOCUS_Y) * zoom
        if hs < t < self.T_SLAM:
            al = clamp((-yb_s - 40.0) / 360.0)
            if al > 0.0:
                u = t - hs
                beat = max(0.0, math.sin(TAU * (1.6 * u + 0.35 * u * u))) ** 6
                sc = (0.75 + 0.25 * ease_out_back(clamp(u / 0.6))) * (1.0 + 0.06 * beat)
                ctx.save()
                ctx.translate(self.CX, 330)
                ctx.scale(sc, sc)
                res["font"].draw(ctx, "LAST HIT", 0, 0, 150, mix(GOLD, GOLD_HOT, beat), anchor="c", alpha=al,
                                 stroke=INK, stroke_w=18, shadow=8)
                ctx.restore()

    def _draw_anvil(self, ctx, x, yb, alpha=1.0, heat=0.0):
        """Cast-iron anvil, base (feet) down at (x, yb): horn to the left, polished face on top."""
        ctx.save()
        ctx.translate(x, yb)
        ctx.scale(self.AS, self.AS)
        ctx.new_path()
        ctx.move_to(-175, 0)
        ctx.line_to(-78, 0)
        ctx.curve_to(-60, -34, 60, -34, 78, 0)
        ctx.line_to(175, 0)
        ctx.line_to(160, -40)
        ctx.line_to(98, -62)
        ctx.line_to(88, -128)
        ctx.line_to(168, -150)
        ctx.line_to(196, -162)
        ctx.line_to(196, -238)
        ctx.line_to(-150, -238)
        ctx.curve_to(-215, -236, -275, -226, -318, -204)
        ctx.curve_to(-268, -184, -210, -170, -150, -166)
        ctx.line_to(-88, -150)
        ctx.line_to(-98, -62)
        ctx.line_to(-160, -40)
        ctx.close_path()
        g = cairo.LinearGradient(-180, 0, 200, -240)
        g.add_color_stop_rgba(0, 0.10, 0.11, 0.12, alpha)
        g.add_color_stop_rgba(0.45, 0.30, 0.32, 0.35, alpha)
        g.add_color_stop_rgba(0.7, 0.20, 0.21, 0.24, alpha)
        g.add_color_stop_rgba(1, 0.12, 0.13, 0.15, alpha)
        ctx.set_source(g)
        ctx.fill_preserve()
        g = cairo.LinearGradient(0, -240, 0, 0)                      # top light, dark underside
        g.add_color_stop_rgba(0, 1, 1, 1, 0.10 * alpha)
        g.add_color_stop_rgba(0.35, 1, 1, 1, 0.0)
        g.add_color_stop_rgba(1, 0, 0, 0, 0.30 * alpha)
        ctx.set_source(g)
        ctx.fill_preserve()
        if heat > 0.01:
            ctx.set_source_rgba(1.0, 0.45, 0.15, 0.25 * heat * alpha)
            ctx.fill_preserve()
        ctx.set_source_rgba(0.01, 0.01, 0.02, 0.95 * alpha)
        ctx.set_line_width(6)
        ctx.stroke()
        ctx.rectangle(-150, -238, 346, 12)                           # polished face
        g = cairo.LinearGradient(-150, 0, 196, 0)
        g.add_color_stop_rgba(0, 0.55, 0.58, 0.62, alpha)
        g.add_color_stop_rgba(0.3, 0.95, 0.97, 1.0, alpha)
        g.add_color_stop_rgba(1, 0.50, 0.53, 0.58, alpha)
        ctx.set_source(g)
        ctx.fill()
        ctx.set_source_rgba(0.02, 0.02, 0.03, 0.9 * alpha)           # hardy hole and pritchel hole
        ctx.rectangle(140, -236, 20, 10)
        ctx.fill()
        ctx.arc(110, -231, 5, 0, TAU)
        ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.35 * alpha)                    # rim light along the horn and waist
        ctx.set_line_width(3)
        ctx.move_to(-300, -208)
        ctx.curve_to(-260, -224, -200, -232, -150, -232)
        ctx.move_to(92, -70)
        ctx.line_to(84, -126)
        ctx.stroke()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, -40, -205, 70, (1, 1, 1), 0.22 * alpha)
        ctx.restore()
        # shackle on top for the chain
        ctx.set_source_rgba(0.62, 0.65, 0.70, alpha)
        ctx.set_line_width(12)
        ctx.arc(0, -256, 22, math.pi * 0.95, math.pi * 2.05)
        ctx.stroke()
        ctx.set_source_rgba(0.05, 0.05, 0.06, alpha)
        ctx.set_line_width(3)
        ctx.arc(0, -256, 28, math.pi * 0.95, math.pi * 2.05)
        ctx.stroke()
        ctx.restore()

    def _draw_chain(self, ctx, x, ytop, ybot, phase):
        """Chain from the anvil's shackle straight up out of frame; `phase` moves the links (paying out / in)."""
        step = 26.0
        y = ybot - (phase % (2 * step))
        j = 0
        ctx.set_line_width(7)
        while y > ytop:
            if j % 2 == 0:
                ctx.save()
                ctx.translate(x, y)
                ctx.scale(1.0, 1.0)
                rr = 15
                ctx.new_path()
                ctx.arc(0, -rr, 9, math.pi, 0)
                ctx.line_to(9, rr - 4)
                ctx.arc(0, rr - 4, 9, 0, math.pi)
                ctx.close_path()
                ctx.set_source_rgb(0.08, 0.08, 0.09)
                ctx.set_line_width(11)
                ctx.stroke_preserve()
                ctx.set_source_rgb(0.62, 0.64, 0.68)
                ctx.set_line_width(6)
                ctx.stroke()
                ctx.restore()
            else:
                ctx.rectangle(x - 4, y - 18, 8, 32)
                ctx.set_source_rgb(0.08, 0.08, 0.09)
                ctx.fill()
                ctx.rectangle(x - 2, y - 16, 3, 28)
                ctx.set_source_rgb(0.80, 0.82, 0.86)
                ctx.fill()
            y -= step
            j += 1

    def _press(self, ctx, t, hc, pp, heat):
        a, vel = self.anvil_a(t)
        ytop = self.YB - self.HC * hc                                 # coconut top (contact line)
        sway = 7.0 * math.sin(2.3 * t + 0.4) * clamp(a / 260.0)
        x = self.CX + sway
        yb = ytop - a
        tk, pk, hk = self._sched()
        if vel > 600:                                                 # speed lines and ghosts while falling
            sp = vel / self.FPS
            ctx.save()
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            for q in range(7):
                lx = x - 160 + 320 * crush.hash1(q, 2.1)
                ln = min(700.0, 0.16 * vel) * (0.6 + 0.4 * crush.hash1(q, 3.7))
                y0 = yb - 180 - 30 * crush.hash1(q, 5.3)
                ctx.move_to(lx, y0)
                ctx.line_to(lx, y0 - ln)
                ctx.set_source_rgba(1, 1, 1, min(0.35, vel / 9000.0))
                ctx.set_line_width(5)
                ctx.stroke()
            ctx.restore()
            if sp > 14:
                for j in (3, 2, 1):
                    self._draw_anvil(ctx, x, yb - sp * 0.4 * j, min(0.30, 0.008 * sp) / j)
        self._draw_chain(ctx, x, -60.0, yb - 270 * self.AS, -a * 0.7)
        d = t - self.T_SLAM
        self._draw_anvil(ctx, x, yb, 1.0, heat * (0.4 if d < 0 else 0.8 * math.exp(-max(0.0, d) / 1.2)))
        for tt, p in zip(tk, pk):                                    # impact flash + dust + flesh specks
            aa = t - tt
            if 0 <= aa < 0.45:
                k = min(2.0, p)
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, self.CX, ytop, 80 + 150 * k, (1.0, 0.95, 0.85), 0.55 * k * math.exp(-aa / 0.08))
                ctx.restore()
                for side in (-1, 1):                                  # dust puffs out from under the anvil
                    for q in range(3):
                        h1 = crush.hash1(q + 3 * side, tt)
                        px = self.CX + side * (130 + 260 * k * ease_out(aa / 0.45) * (0.6 + 0.4 * h1))
                        py = ytop + 10 - 60 * aa * (0.5 + h1)
                        rr = 25 + 70 * k * aa / 0.45
                        g = cairo.RadialGradient(px, py, 0, px, py, rr)
                        g.add_color_stop_rgba(0, 0.85, 0.75, 0.60, 0.35 * (1 - aa / 0.45))
                        g.add_color_stop_rgba(1, 0.85, 0.75, 0.60, 0)
                        ctx.set_source(g)
                        ctx.arc(px, py, rr, 0, TAU)
                        ctx.fill()

    def _pieces(self, ctx, f, t, F, hc, spread, tex, heat):
        """As the engine's piece renderer, plus: white flesh shows through the cracks before the last drop, and
        after it many pieces tumble over and show their white inside."""
        res = self._res
        WC, HC, CX, YB = self.WC, self.HC, self.CX, self.YB
        ex, ey = WC * spread, HC * hc
        d = t - self.T_SLAM
        if self.times and self.times[0] <= t and d < 0.10:            # flesh under the shell
            fa = 1.0 - clamp(d / 0.10) if d > 0 else 1.0
            P = res["outline"]
            ctx.save()
            ctx.new_path()
            ym = YB - ey * 0.5
            for j, (u, v) in enumerate(P):
                x, y = CX + (u - 0.5) * ex * 0.975, ym + (v - 0.5) * ey * 0.975
                if j:
                    ctx.line_to(x, y)
                else:
                    ctx.move_to(x, y)
            ctx.close_path()
            ctx.clip()
            ctx.translate(CX - ex / 2, YB - ey)
            ctx.scale(ex / WC, ey / HC)
            ctx.set_source_surface(res["flesh"], 0, 0)
            ctx.paint_with_alpha(fa)
            ctx.restore()
        live = np.nonzero((self.tb <= t) & (self.td > t))[0]
        order = live[np.argsort(self.sa[live])]
        el, ed = self.EDGE_LIGHT, self.EDGE_DARK
        unsq = clamp(d / 0.18) if d > 0 else 0.0
        for i in order:
            r = min(1.0, F / self.sa[i])
            age = t - self.tb[i]
            c0, c1 = self.cuv[i]
            s = self.shr[i]
            bx, by = CX + (c0 - 0.5) * ex, YB - (1.0 - c1) * ey
            ox = oy = rot = 0.0
            if age < 0.45 and self.kdir[i].any():
                kk = 9.0 * math.exp(-age / 0.10)
                ox += self.kdir[i][0] * kk
                oy += self.kdir[i][1] * kk * 0.7
            sv = 2.4 * r ** 5
            if sv > 0.05:
                ox += (crush.hash1(i, f * 0.31) - 0.5) * 2 * sv
                oy += (crush.hash1(i, f * 0.57 + 3) - 0.5) * 2 * sv
            if d > 0:
                dx, dy, rot = self.phys(bx, i, d, spread)
                ox += dx
                oy += dy
            px, py = bx + ox, by + oy
            if py > self.H + 120 or px < -200 or px > self.W + 200:
                continue
            P = self.pts[i]
            sy = lerp(ey, HC * 0.85, unsq)
            flip = clamp((d - 0.05) / 0.22) if (d > 0 and crush.hash1(i, 5.5) > 0.42) else 0.0
            ctx.save()
            ctx.translate(px, py)
            if rot:
                ctx.rotate(rot)
            ctx.scale(s * ex / WC, s * sy / HC)
            ctx.translate(-c0 * WC, -c1 * HC)
            ctx.new_path()
            ctx.move_to(P[0, 0] * WC, P[0, 1] * HC)
            for j in range(1, len(P)):
                ctx.line_to(P[j, 0] * WC, P[j, 1] * HC)
            ctx.close_path()
            ctx.set_source_surface(tex, 0, 0)
            ctx.fill_preserve()
            if flip > 0:
                ctx.set_source_surface(res["flesh"], 0, 0)
                ctx.save()
                ctx.clip_preserve()
                ctx.paint_with_alpha(flip)
                ctx.restore()
            ctx.restore()
            x0, y0, x1, y1 = ctx.path_extents()
            hsh = crush.hash1(i, 3.3)
            g = cairo.LinearGradient(x0, y0, x1, y1) if hsh > 0.5 else cairo.LinearGradient(x1, y0, x0, y1)
            g.add_color_stop_rgba(0, 1, 1, 1, 0.05 + 0.16 * crush.hash1(i, 8.1))
            g.add_color_stop_rgba(1, ed[0], ed[1], ed[2], 0.06 + 0.16 * crush.hash1(i, 2.9))
            ctx.set_source(g)
            ctx.fill_preserve()
            hot = 0.40 * r ** 24
            if hot > 0.02:
                sc = self.STRESS_COL
                ctx.set_source_rgba(sc[0], sc[1], sc[2], hot)
                ctx.fill_preserve()
            ctx.set_source_rgba(ed[0], ed[1], ed[2], 0.85)
            ctx.set_line_width(3.4)
            ctx.stroke_preserve()
            if flip > 0:                                              # the shell rim around a flipped piece
                ctx.set_source_rgba(0.36, 0.20, 0.08, flip)
                ctx.set_line_width(6.0)
                ctx.stroke_preserve()
            if self.nodes[i]["par"] >= 0:                             # white flesh line along every crack edge
                ctx.set_source_rgba(el[0], el[1], el[2], 0.70 + 0.3 * hot)
                ctx.set_line_width(1.8)
            else:
                ctx.set_source_rgba(0.75, 0.55, 0.35, 0.5)
                ctx.set_line_width(1.2)
            ctx.stroke()
            if self.area[i] > 0.006 and (x1 - x0) > 14 and (y1 - y0) > 10:
                gx, gy = x0 + 0.30 * (x1 - x0), y0 + 0.28 * (y1 - y0)
                rr = 0.16 * min(x1 - x0, y1 - y0)
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, gx, gy, rr, (1.0, 0.95, 0.85), 0.45)
                ctx.restore()
        for tb, seg, i in self.cuts:                                  # crack flashes (white: the flesh)
            age = t - tb
            if 0 <= age < 0.40 and tb < self.T_SLAM + 0.05:
                a = math.exp(-age / 0.11)
                ctx.new_path()
                for j, (u, v) in enumerate(self.crack_pts(i, seg)):
                    x, y = self.tx(u, v, hc, spread)
                    if j:
                        ctx.line_to(x, y)
                    else:
                        ctx.move_to(x, y)
                ctx.set_source_rgba(1.0, 0.92, 0.75, 0.50 * a)
                ctx.set_line_width(12)
                ctx.stroke_preserve()
                ctx.set_source_rgba(1.0, 1.0, 1.0, 0.95 * a)
                ctx.set_line_width(4)
                ctx.stroke()

    def _counter(self, ctx, font, t, f, E):
        """The count stays hidden ("???") until the last drop's cascade ends, then jumps to the full count."""
        r = t - self.t_rev
        HX, y = self.CX, self.COUNTER_Y
        k = clamp(t / self.T_SLAM)
        if r < 0:
            txt = "???"
            pop = 1.0
            tk, pk, _ = self._sched()
            for tt, p in zip(tk, pk):
                aa = t - tt
                if 0 <= aa < 0.35:
                    pop += 0.16 * min(1.5, p) * math.exp(-aa / 0.08)
            ph = 0.55 * t + 0.055 * t * t                              # throb: about 0.6 Hz at the start, 3 Hz at the end
            pop += (0.02 + 0.06 * k) * max(0.0, math.sin(TAU * ph)) ** 4
            col = mix(CREAM, (1.0, 0.62, 0.30), ease_out(k, 2))
        else:
            txt = str(self.n_final)
            pop = 1.0 + 0.20 * ease_out_back(clamp(r / 0.3))
            col = GOLD
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, HX, y - 55, 400, (1.0, 0.75, 0.25), 0.38 * (0.6 + 0.4 * math.exp(-r / 0.3)))
            ctx.restore()
        sz = 150.0
        lab = "PIECES"
        w1 = font.width(txt, sz, 1.0)
        w2 = font.width(lab, 64.0, 1.0)
        x0 = HX - (w1 + 24 + w2) / 2
        ctx.save()
        ctx.translate(HX, y - 55)
        ctx.scale(pop, pop)
        ctx.translate(-HX, -(y - 55))
        font.draw(ctx, txt, x0 + w1, y, sz, col, anchor="r", stroke=INK, stroke_w=16, shadow=7, tracking=1.0)
        font.draw(ctx, lab, x0 + w1 + 24, y, 64, CREAM if r < 0 else GOLD, anchor="l", stroke=INK, stroke_w=10,
                  shadow=4)
        ctx.restore()

    # ---------------------------------------------------------------- sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 5151)
        sr = au.SR
        TS = self.T_SLAM
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, TS, root=self.ROOT, seed=self.seed % 97 + 11, gain=0.50)
        tk, pk, hk = self._sched()
        tsec = np.arange(n) / sr
        duck = np.ones(n)

        def dip_at(tt, depth, pre=0.25, post=0.10):
            a0 = tt - pre
            m = (tsec >= a0) & (tsec < tt + post)
            x = tsec[m]
            dip = np.where(x < tt, np.clip((x - a0) / (0.5 * pre), 0, 1), np.clip(1 - (x - tt) / post, 0, 1))
            duck[m] = np.minimum(duck[m], 1.0 - depth * dip)

        for tt in tk:                                            # the bed dips under each falling anvil
            dip_at(tt, 0.75)
        # the hidden count throbs faster and faster: a low thump on every throb peak (same phase as the picture)
        throbs = []
        for q in range(200):
            ph = q + 0.25
            tq = (-0.55 + math.sqrt(0.55 ** 2 + 4 * 0.055 * ph)) / (2 * 0.055)
            if tq > TS - 0.4:
                break
            if tq > 11.0 and all(abs(tq - x) > 0.18 for x in tk):
                throbs.append(tq)
        # the last hoist: a ratchet clank every step, the steps coming faster
        clanks, q = [], tk[-2] + 0.45
        while q < tk[-1] - math.sqrt(2 * hk[-1] / self.G) - 0.25:
            clanks.append(q)
            q += 0.42 - 0.20 * clamp((q - tk[-2]) / 3.0)
        for tq in throbs + clanks:
            dip_at(tq, 0.55, pre=0.08, post=0.06)
        bed[:n] *= duck[:, None]
        for j, tq in enumerate(throbs):
            kq = clamp((tq - 11.0) / (TS - 11.0))
            au.place(fx, au.kick(0.20), tq, 0.30 + 0.25 * kq)
            au.place(fx, au.marimba(au.hz(self.ROOT + 24 + (j % 2) * 7), 0.18), tq, 0.07 + 0.06 * kq)
        for j, tq in enumerate(clanks):
            kq = j / max(1, len(clanks) - 1)
            au.place(fx, au.bell(600 * 2 ** (0.6 * kq), 0.22), tq, 0.16 + 0.10 * kq, 0.2)
            au.place(fx, au.tick(2400 + 1200 * kq, 0.05), tq, 0.30)
            au.place(fx, au.boom(rng, 0.18, 170.0, 90.0), tq, 0.20)
        N = len(tk)
        for k, (tt, p, h) in enumerate(zip(tk, pk, hk)):
            last = k == N - 1
            kk = k / max(1, N - 2)
            tf = math.sqrt(2 * h / self.G)
            wl = tf + 0.05                                       # whistle of the fall: longer from higher up
            wn = au.swept_noise(rng, wl, 500 + 400 * kk, 2400 + 2500 * min(1.0, kk))
            env = np.linspace(0, 1, len(wn)) ** 2.0
            au.place(fx, wn * env / max(1e-9, np.abs(wn).max()), tt - wl, (0.10 + 0.10 * min(p, 1)) if not last else 0.30, 0.0)
            # chain rattle while it is hoisted: denser and higher for later drops
            t_prev = tk[k - 1] + 0.3 if k else 0.0
            t_rel = tt - tf - 0.2
            q = t_prev
            while q < t_rel:
                au.place(fx, au.tick(1900 + 1500 * kk + 400 * rng.random(), 0.03), q, 0.05 + 0.04 * kk,
                         float(rng.uniform(-0.3, 0.3)))
                q += 0.16 - 0.07 * min(1.0, kk)
            au.place(fx, au.tick(3200, 0.05), t_rel + 0.18, 0.18)          # the release catch
            if last:
                continue
            g = 0.22 + 0.32 * p
            au.place(fx, au.boom(rng, 0.32, 150.0 + 50 * kk, 70.0), tt, 0.55 * g)        # thud
            au.place(fx, au.marimba(330 * 2 ** (kk * 0.6), 0.25), tt + 0.002, 0.10 + 0.10 * p, 0.0)  # hollow clonk
            au.place(fx, au.bell(420 * 2 ** (kk * 0.5), 0.35), tt + 0.001, 0.05 + 0.05 * p, 0.3)    # iron ring
            nc = int(0.07 * sr)
            au.place(fx, au.noise(rng, 0.07, 700, 6000)[:nc] * np.exp(-np.arange(nc) / sr / 0.018), tt, 0.25 + 0.40 * p)
        slots = {}                                                # shell cracks: woody snaps
        for nd in self.nodes:
            if math.isfinite(nd["td"]):
                slots.setdefault(round(nd["td"], 2), []).append(nd)
        for te, group in sorted(slots.items()):
            te = min(te, self.dur - 0.3)
            m = len(group)
            k = clamp((te - self.T_CONTACT) / (TS - self.T_CONTACT))
            for q, nd in enumerate(group[:7]):
                tq = te + 0.011 * q
                nc = int(0.05 * sr)
                cl = (au.noise(rng, 0.05, 1200, 8000)[:nc] * np.minimum(1.0, np.arange(nc) / (0.0006 * sr))
                      * np.exp(-np.arange(nc) / sr / 0.010))
                pan = clamp((nd["cu"] - 0.5) * 1.6, -0.8, 0.8)
                gn = ((0.40 + 0.35 * k) if te < TS else 0.40) / (1.0 + 0.35 * (m - 1)) ** 0.5
                au.place(fx, cl, tq, 0.65 * gn, pan)
                fb = 900.0 * max(0.03, nd["area"]) ** -0.25
                au.place(fx, au.marimba(min(4000.0, fb), 0.15), tq + 0.002, 0.10 * gn, pan)
        for ts, i in self.stress:
            au.place(fx, au.tick(2600 + 900 * crush.hash1(i, 2.0), 0.04), ts, 0.07,
                     clamp(crush.hash1(i, 3.0) * 1.6 - 0.8, -0.7, 0.7))
        au.place(fx, au.boom(rng, 1.5, 90.0, 30.0), TS, 0.95)          # the last drop
        nr = np.arange(int(1.6 * sr)) / sr
        au.place(fx, au.noise(rng, 1.6, 40, 600) * np.exp(-nr / 0.6) * np.minimum(1.0, nr / 0.01), TS, 0.8)
        ns = np.arange(int(0.6 * sr)) / sr                             # the crunch
        au.place(fx, au.noise(rng, 0.6, 900, 9000) * np.exp(-ns / 0.16) * np.minimum(1.0, ns / 0.003), TS + 0.005, 0.55)
        nw = np.arange(int(0.9 * sr)) / sr                             # the splash of coconut water
        sp = au.noise(rng, 0.9, 300, 2600) * np.exp(-nw / 0.30) * np.minimum(1.0, nw / 0.02) * (1 + 0.6 * np.sin(TAU * 9 * nw))
        au.place(fx, sp, TS + 0.03, 0.35)
        for q in range(36):                                             # pieces clattering on the stump
            tq = TS + 0.15 + 1.3 * crush.hash1(q, 3.0) ** 1.3
            au.place(fx, au.marimba(500 + 1500 * crush.hash1(q, 4.0), 0.12), tq, 0.07,
                     clamp(crush.hash1(q, 5.0) * 1.6 - 0.8, -0.8, 0.8))
            au.place(fx, au.tick(2500 + 2500 * crush.hash1(q, 6.0), 0.03), tq, 0.05)
        for j, m_ in enumerate((self.ROOT + 36, self.ROOT + 43, self.ROOT + 48)):
            au.place(fx, au.bell(au.hz(m_), 1.4), self.t_rev + 0.01 * j, 0.17)
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_), 0.4), self.T_TOTAL - 0.62 + 0.13 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.12) + bed
        out_ = mix_[:n].copy()
        out_[:tail] += mix_[n:]
        out_ = au.eq(out_, self.EQ)
        out_[:int(0.04 * sr)] *= np.linspace(0, 1, int(0.04 * sr))[:, None]
        out_[-int(0.25 * sr):] *= np.linspace(1, 0, int(0.25 * sr))[:, None]
        pk_ = np.abs(out_).max()
        return np.tanh(out_ * (self.DRIVE / max(1e-9, pk_)))

    # ---------------------------------------------------------------- metadata
    def metadata(self):
        hs = [REG_MAX_FT * p for p in hits(type(self))[1]]
        title = "An Anvil Fell on One Coconut… Into How Many Pieces? \U0001F965"
        assert str(self.n_final) not in title
        return dict(
            title=title,
            description=(
                "Over or under 300 pieces? Call it before the last drop \U0001F447\n"
                "A cast-iron anvil on a chain is hoisted above one coconut and let go, again and again. Every drop "
                f"starts higher than the one before, from about {hs[0]:.1f} ft up to {hs[-1]:.0f} ft, and the last "
                f"one falls from {REG_MAX_FT * self.SLAM_X:.0f} ft. The piece count stays hidden until the end.\n"
                "The physics: impact energy = mass x g x height, so twice the height is twice the energy. "
                f"Assumptions: a {ANVIL_LB:.0f} lb (45 kg) anvil, so the last drop lands with about "
                f"{0.4536 * ANVIL_LB * 9.81 * REG_MAX_FT * self.SLAM_X * 0.3048:,.0f} J. In this toy fracture model "
                "a piece breaks when the hardest drop so far beats its strength, pieces far from the impact feel "
                "less of it, and smaller pieces are stronger, so each new crack needs a higher drop. The coconut "
                "splits in straight wedges from the top and in curved rings around the impact. The final number "
                "is the real piece count of the simulation. The anvil, the coconut and the heights are not drawn "
                "to scale.\n"
                "Made by Predixel: coded 2D physics, rendered frame by frame. No footage, samples or stock media.\n"
                "#physics #simulation #satisfying"),
            tags=["anvil", "coconut", "anvil drop", "how many pieces", "crush", "smash", "impact energy",
                  "potential energy", "physics", "physics simulation", "simulation", "satisfying", "made with code",
                  "oddly satisfying"],
            pinned_comment="Over or under 300 pieces? \U0001F447 Exact number gets a ✅",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon anvil and a coconut, "
                                              "generated by a toy fracture model; not realistic footage of people, "
                                              "places or events.",
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            answer=int(self.n_final),
            drama=self.stats,
        )


Scene.T_SLAM = claypot._t_slam(Scene)
Scene.T_TOTAL = round(Scene.T_SLAM + 2.0, 1)


def score_seed(seed):
    return drama(simulate(seed, Scene), Scene)
