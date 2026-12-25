"""BOTTLE HAMMER (CRUSH family, episode 4): a big steel sledgehammer swings down onto one thick green glass bottle,
again and again, each swing from a little higher, then one huge overhead smash. Into how many pieces?

Changes from episodes 1-3 (icecrush: press, chocolatecrush: dropping weight, claypot: wrecking ball): a new impactor
(a sledgehammer on a long handle, swung down in an arc from the upper right), a new object (an upright green glass
bottle with a neck and round shoulders, translucent) and a new crack rule for glass: STAR cracks (straight radial cracks
that run through the impact point) mixed with CONCHOIDAL rings (curved cracks that ring the impact point).

Load (same schedule as claypot): the hammer hits at times t_k with peak load P_k = fs * p_k, where p_k is the swing
strength of hit k relative to the hardest regular swing (p_k grows from P0 to 1 and the swings come faster); the last
hit is the overhead smash (SLAM_X * fs). A piece feels the load weakened by its distance from the impact point
(w = exp(-DECAY * dist)) and keeps the highest load so far (glass does not heal): it breaks when that load * w passes
its strength. Strength = max(1.10 * parent, parent * sqrt(parent area / area) * flaw), so smaller shards are stronger.
The count is the real simulation result; seeds are only filtered by the drama gates.

On screen: one question line and one counter. The answer flashes once after the smash cascade, the why line follows,
and the hammer swings back into its frame-0 position for the loop.
"""
import math
import random

import cairo
import numpy as np

from engine import audio as au
from engine import crush
from engine.crush import clip, poly_ca
from engine.gfx import TAU, clamp, ease_out, glow, rounded_rect
from scenes import claypot
from scenes.claypot import circle_split, hits, load_at, load_time

WC_, HC_ = 380.0, 840.0
ASP = HC_ / WC_              # unit v is this much taller than unit u on screen


# ====================================================================== bottle outline and glass cracks
def half_width(v):
    """Half-width of the bottle (unit u) at height v (0 = top of the lip, 1 = base)."""
    v = np.asarray(v, float)
    sh = np.clip((v - 0.22) / 0.20, 0, 1)                       # shoulder: quarter ellipse
    shw = 0.13 + 0.355 * np.sqrt(np.clip(1 - (1 - sh) ** 2, 0, 1))
    hw = np.where(v < 0.05, 0.15, np.where(v < 0.22, 0.13, np.where(v < 0.42, shw, 0.485)))
    return hw


def bottle_outline():
    pts = [(0.35, 0.0), (0.65, 0.0), (0.65, 0.045), (0.63, 0.055), (0.63, 0.22)]
    for j in range(1, 13):                                       # right shoulder
        s = j / 12
        pts.append((0.63 + 0.355 * math.sin(s * math.pi / 2), 0.22 + 0.20 * (1 - math.cos(s * math.pi / 2))))
    pts.append((0.985, 0.95))
    for j in range(1, 6):                                        # rounded base corner
        a = math.pi / 2 * j / 5
        pts.append((0.935 + 0.05 * math.cos(a), 0.95 + 0.05 * math.sin(a)))
    pts.append((0.065, 1.0))
    for j in range(1, 6):
        a = math.pi / 2 + math.pi / 2 * j / 5
        pts.append((0.065 + 0.05 * math.cos(a), 0.95 + 0.05 * math.sin(a)))
    pts.append((0.015, 0.42))
    for j in range(1, 12):                                       # left shoulder
        s = 1 - j / 12
        pts.append((0.37 - 0.355 * math.sin(s * math.pi / 2), 0.22 + 0.20 * (1 - math.cos(s * math.pi / 2))))
    pts += [(0.37, 0.22), (0.37, 0.055), (0.35, 0.045)]
    return pts


def glass_split(p, rng, C):
    """A star crack (straight, through the impact point) or a conchoidal ring around it."""
    q = [(x, y * ASP) for x, y in p]
    cx, cy, A = poly_ca(q)
    xs, ys = [v[0] for v in q], [v[1] for v in q]
    ext = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    ix, iy = C.IMPACT[0], C.IMPACT[1] * ASP
    dist = math.hypot(cx - ix, cy - iy)
    un = lambda pts: [(x, y / ASP) for x, y in pts]
    for attempt in range(24):
        if rng.random() < C.P_RING and dist > 0.25 * ext:
            ccx, ccy = ix + rng.gauss(0, 0.02), iy + rng.gauss(0, 0.03)
            R = math.hypot(cx - ccx, cy - ccy) + rng.gauss(0, 0.13) * ext
            if R <= 0.02 * ext:
                continue
            r = circle_split(q, ccx, ccy, R)
            if r is None:
                continue
            a, b, arc = r
        else:
            # radial (star) crack: a line from (near) the impact point through (near) the piece's centroid
            phi = math.atan2(cy - iy, cx - ix) + rng.gauss(0, 0.22 + 0.05 * attempt)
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

    add(bottle_outline(), 0.0, -1, 0)
    i = 0
    while i < len(nodes) and len(nodes) < C.NMAX:
        nd = nodes[i]
        tbk = load_time(nd["s"] / nd["w"], C, fs, fslam)
        if math.isfinite(tbk):
            r = glass_split(nd["poly"], rng, C)
            if r is not None:
                a, b, arc = r
                tbk = max(tbk, nd["tb"] + (C.GEN_DELAY if nd["par"] >= 0 else 0.0))
                nd["td"] = tbk
                seg = (arc[0][0], arc[0][1], arc[-1][0], arc[-1][1])
                add(a, tbk, i, nd["depth"] + 1, seg, arc)
                add(b, tbk, i, nd["depth"] + 1, None)
        i += 1
    return dict(seed=seed, K=K, fslam=fslam, fs=fs, nodes=nodes)


# ====================================================================== the scene
class Scene(claypot.Scene):
    T_CONTACT = 0.2
    N_HITS = 26
    D0, D1 = 1.05, 0.55
    P0, PEXP = 0.16, 1.0
    SLAM_PAUSE = 1.9
    D_PRE = 1.2
    U_PEAK = 0.55
    RAMP, RAMP_S = 0.04, 0.08
    T_FIRST_MAX = 1.6
    LIVELY_T, LIVELY_MIN = 2.5, 3
    CASCADE_MAX = 0.65
    WHY_DELAY = 0.45
    # model
    K_RANGE = (10, 14)
    SLAM_RANGE = (28, 38)
    SLAM_X = 1.7
    DECAY = 0.85
    IMPACT = (0.87, 0.29)
    P_RING = 0.45
    COUNT_RANGE = (180, 520)
    NMAX = 900
    # layout
    CX, YB, WC, HC = 470.0, 1360.0, WC_, HC_
    ANVIL = (90.0, 900.0)
    FOCUS_Y = 860.0
    COUNTER_Y = 1600.0
    PUSH = 0.08
    A0 = math.radians(-135.0)      # handle direction (pivot -> head) at the strike
    LH = 480.0                     # pivot -> head centre
    HL, HW = 230.0, 120.0          # head length (along the swing) and depth (along the handle)
    AMIN, AMAX, ASMASH = 26.0, 50.0, 88.0     # backswing angles (deg): first hit, hardest regular hit, smash
    # look
    COOL = (0.30, 0.85, 1.00)
    HOT = (1.00, 0.50, 0.18)
    EDGE_LIGHT = (0.82, 1.00, 0.86)
    EDGE_DARK = (0.01, 0.10, 0.04)
    CHIP_COL = (0.55, 0.95, 0.60)
    STRESS_COL = (0.80, 1.00, 0.88)
    QUESTION = ("INTO HOW MANY PIECES?",)
    ROOT = 38
    EQ = ((50, -9.0), (120, -4.5), (300, -1.0), (900, 0.0), (3000, 1.5), (8000, 0.5), (16000, -5.0))
    CEILING_DB = -6.0

    @classmethod
    def run_sim(cls, seed):
        return simulate(seed, cls)

    def why_lines(self):
        return ("GLASS CRACKS RUN AT 1.5 KM/S",)

    # ---------------------------------------------------------------- swing
    def _sched(self):
        if not hasattr(self, "_tk"):
            tk, pk = hits(type(self))
            self._tk = tk + [self.T_SLAM]
            self._pk = pk + [self.SLAM_X]
            ak = [self.AMIN + (self.AMAX - self.AMIN) * (p - self.P0) / (1 - self.P0) for p in pk] + [self.ASMASH]
            self._ak = [math.radians(a) for a in ak]
        return self._tk, self._pk, self._ak

    def ipt(self):
        return self.CX + (self.IMPACT[0] - 0.5) * self.WC, self.YB - (1 - self.IMPACT[1]) * self.HC

    @property
    def PIV(self):
        ix, iy = self.ipt()
        mx, my = math.sin(self.A0), -math.cos(self.A0)            # head motion at the strike
        hx, hy = ix - mx * (self.HL / 2 + 4), iy - my * (self.HL / 2 + 4)
        return hx - self.LH * math.cos(self.A0), hy - self.LH * math.sin(self.A0)

    def head(self, t):
        a = self.A0 - self.theta(t)
        px, py = self.PIV
        return px + self.LH * math.cos(a), py + self.LH * math.sin(a), a

    def phys(self, xc, i, tau, spread):
        """After the smash: shards are knocked left and down (hardest near the impact), land, slide, fall off."""
        cu, cv = self.cuv[i]
        near = weight(type(self), cu, cv)
        sm = 0.5 + 0.5 * math.sin(7.0 * cu + 2.0) * math.cos(5.0 * cv + 1.0)
        s = (xc - self.CX) / (self.WC / 2)
        v = -(80.0 + 560.0 * near * (0.55 + 0.45 * sm)) + 120.0 * s
        k, g = 2.2, 2600.0
        h = (1.0 - cv) * self.HC
        rr = 0.35 * math.sqrt(self.area[i] * self.WC * self.HC)
        floor = max(0.0, h - rr)
        vy = 200.0 + 420.0 * near * sm
        dy = min(floor, -vy * tau + 0.5 * g * tau * tau)
        tland = (vy + math.sqrt(vy * vy + 2 * g * floor)) / g
        dx = v * (1 - math.exp(-k * tau)) / k
        rot = (2 * sm - 1) * 6.0 * min(tau, tland)
        edge = self.ANVIL[0] - xc
        if tau > tland and dx < edge:
            te = -math.log(max(1e-6, 1 - edge * k / v)) / k if edge * k > v else math.inf
            if math.isfinite(te):
                dy += 0.5 * g * (tau - max(te, tland)) ** 2
                rot -= 2.6 * (tau - max(te, tland))
        return dx, dy, rot

    # ---------------------------------------------------------------- look
    def make_background(self):
        H, W = self.H, self.W
        yy = np.arange(H, dtype=np.float32)
        stops = ((0, (0.020, 0.032, 0.040)), (500, (0.035, 0.070, 0.075)), (1100, (0.060, 0.115, 0.110)),
                 (1360, (0.030, 0.050, 0.050)), (1920, (0.010, 0.016, 0.018)))
        col = np.stack([np.interp(yy, [a for a, _ in stops], [b[c] for _, b in stops]) for c in range(3)], axis=1)
        buf = np.zeros((H, W, 4), np.uint8)
        buf[..., :3] = (np.clip(col[:, None, ::-1], 0, 1) * 255).astype(np.uint8)
        buf[..., 3] = 255
        rng = np.random.default_rng(17)
        buf[..., :3] = np.clip(buf[..., :3].astype(np.int16) + rng.integers(-2, 3, (H, W, 1)), 0, 255).astype(np.uint8)
        surf = cairo.ImageSurface.create_for_data(memoryview(buf), cairo.FORMAT_RGB24, W, H, W * 4)
        ctx = cairo.Context(surf)
        ctx.set_source_rgba(0.6, 1.0, 0.85, 0.035)            # faint tiles on the back wall
        ctx.set_line_width(3)
        for y in range(400, 1360, 120):
            ctx.move_to(0, y)
            ctx.line_to(W, y)
        for x in range(30, W, 120):
            ctx.move_to(x, 400)
            ctx.line_to(x, 1360)
        ctx.stroke()
        return surf, buf

    def make_texture(self):
        """Thick green bottle glass: thicker (darker, more opaque) at the edges, specular stripes, lit lip, heavy base."""
        w, h = int(self.WC), int(self.HC)
        u = (np.arange(w) + 0.5)[None, :] / w
        v = (np.arange(h) + 0.5)[:, None] / h
        hw = half_width(v)
        s = np.clip((u - 0.5) / hw, -1.2, 1.2)
        e = np.clip(np.abs(s), 0, 1) ** 3
        base = np.array([0.10, 0.50, 0.20])
        deep = np.array([0.02, 0.20, 0.06])
        body = base[None, None, :] * (1 - e[..., None]) + deep[None, None, :] * e[..., None]
        light = 0.75 + 0.45 * np.clip(1 - np.abs(s + 0.15), 0, 1)
        img = body * light[..., None]
        spec = (0.85 * np.exp(-((s + 0.55) / 0.07) ** 2) + 0.25 * np.exp(-((s + 0.45) / 0.22) ** 2)
                + 0.35 * np.exp(-((s - 0.80) / 0.05) ** 2))
        img = img + spec[..., None] * np.array([0.92, 1.0, 0.94])
        lip = np.exp(-((v - 0.025) / 0.012) ** 2) + 0.6 * np.exp(-((v - 0.05) / 0.006) ** 2)
        img = img + (0.35 * lip)[..., None] * np.array([0.8, 1.0, 0.85])
        bot = np.clip((v - 0.93) / 0.07, 0, 1)
        img = img * (1 - 0.45 * bot)[..., None] + (0.25 * np.exp(-((v - 0.965) / 0.01) ** 2))[..., None] * np.array([0.6, 1.0, 0.7])
        rng = np.random.default_rng(9)
        img = img * (1.0 + 0.02 * rng.normal(0, 1, (h, w)))[..., None]
        bub = rng.random((h, w)) < 0.0012                                    # tiny seeds (bubbles) in the glass
        img = np.where(bub[..., None], img + 0.25, img)
        img = np.clip(img, 0, 1)
        alpha = np.clip(0.70 + 0.28 * e + 0.5 * spec, 0, 1)
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        st = surf.get_stride()
        a = np.ndarray((h, st // 4, 4), np.uint8, surf.get_data())
        a[:, :w, :3] = (img[..., ::-1] * alpha[..., None] * 255).astype(np.uint8)
        a[:, :w, 3] = (alpha * 255).astype(np.uint8)
        surf.mark_dirty()
        return surf

    def make_rig(self):
        """A wooden workbench top on a dark steel base."""
        W, H, YB = self.W, self.H, self.YB
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        a0, a1 = self.ANVIL
        rounded_rect(ctx, a0 + 60, YB + 64, a1 - a0 - 120, 40, 6)
        g = cairo.LinearGradient(0, YB + 64, 0, YB + 104)
        g.add_color_stop_rgb(0, 0.20, 0.22, 0.24)
        g.add_color_stop_rgb(1, 0.08, 0.09, 0.10)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.01, 0.02, 0.02, 0.9)
        ctx.set_line_width(4)
        ctx.stroke()
        rounded_rect(ctx, a0, YB, a1 - a0, 70, 8)
        g = cairo.LinearGradient(0, YB, 0, YB + 70)
        g.add_color_stop_rgb(0, 0.62, 0.40, 0.22)
        g.add_color_stop_rgb(0.15, 0.52, 0.32, 0.17)
        g.add_color_stop_rgb(1, 0.28, 0.16, 0.08)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.save()
        ctx.clip_preserve()
        rng = np.random.default_rng(4)
        for _ in range(26):                                          # wood grain
            y = rng.uniform(YB + 4, YB + 66)
            ctx.move_to(a0, y)
            ctx.curve_to(a0 + 250, y + rng.uniform(-4, 4), a1 - 250, y + rng.uniform(-4, 4), a1, y + rng.uniform(-3, 3))
            ctx.set_source_rgba(0.18, 0.09, 0.03, rng.uniform(0.15, 0.4))
            ctx.set_line_width(rng.uniform(1.0, 2.5))
            ctx.stroke()
        ctx.restore()
        ctx.set_source_rgba(0.03, 0.02, 0.01, 0.9)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.set_source_rgba(1.0, 0.90, 0.75, 0.55)
        ctx.rectangle(a0 + 6, YB + 1, a1 - a0 - 12, 3)
        ctx.fill()
        surf.flush()
        return surf, []

    def _shadow(self, ctx, hc, spread):
        """Soft shadow plus the green caustic the bottle throws on the bench."""
        super()._shadow(ctx, hc, spread)
        ctx.save()
        ctx.translate(self.CX - 40, self.YB + 6)
        ctx.scale(1.0, 0.07)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, 170)
        g.add_color_stop_rgba(0, 0.45, 1.0, 0.55, 0.55)
        g.add_color_stop_rgba(1, 0.2, 0.8, 0.3, 0.0)
        ctx.set_source(g)
        ctx.arc(0, 0, 170, 0, TAU)
        ctx.fill()
        ctx.restore()

    def _draw_hammer(self, ctx, hx, hy, a, alpha=1.0):
        dx, dy = math.cos(a), math.sin(a)                         # handle direction (pivot -> head)
        tx, ty = -dy, dx                                          # along the head
        px, py = self.PIV
        # handle: from inside the head, through the pivot, on off-screen (the swinger is out of frame)
        ex, ey = px - dx * 700, py - dy * 700
        sx, sy = hx - dx * 10, hy - dy * 10
        ctx.save()
        ctx.translate(sx, sy)
        ctx.rotate(math.atan2(ey - sy, ex - sx))
        Lh = math.hypot(ex - sx, ey - sy)
        ctx.new_path()
        ctx.move_to(0, -17)
        ctx.line_to(Lh, -21)
        ctx.line_to(Lh, 21)
        ctx.line_to(0, 17)
        ctx.close_path()
        g = cairo.LinearGradient(0, -20, 0, 20)
        g.add_color_stop_rgba(0, 0.55, 0.42, 0.06, alpha)
        g.add_color_stop_rgba(0.3, 1.00, 0.86, 0.30, alpha)
        g.add_color_stop_rgba(1, 0.42, 0.30, 0.04, alpha)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.03, 0.03, 0.02, 0.9 * alpha)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.rectangle(470, -22, Lh - 470, 44)                     # rubber grip
        g = cairo.LinearGradient(0, -22, 0, 22)
        g.add_color_stop_rgba(0, 0.05, 0.05, 0.06, alpha)
        g.add_color_stop_rgba(0.3, 0.30, 0.31, 0.34, alpha)
        g.add_color_stop_rgba(1, 0.03, 0.03, 0.04, alpha)
        ctx.set_source(g)
        ctx.fill()
        ctx.restore()
        # head: steel block, long axis along the swing, with bevelled striking faces
        ctx.save()
        ctx.translate(hx, hy)
        ctx.rotate(math.atan2(ty, tx))
        L2, W2 = self.HL / 2, self.HW / 2
        ctx.new_path()
        ctx.move_to(-L2 + 14, -W2)
        ctx.line_to(L2 - 14, -W2)
        ctx.line_to(L2, -W2 + 14)
        ctx.line_to(L2, W2 - 14)
        ctx.line_to(L2 - 14, W2)
        ctx.line_to(-L2 + 14, W2)
        ctx.line_to(-L2, W2 - 14)
        ctx.line_to(-L2, -W2 + 14)
        ctx.close_path()
        g = cairo.LinearGradient(0, -W2, 0, W2)
        g.add_color_stop_rgba(0, 0.30, 0.32, 0.36, alpha)
        g.add_color_stop_rgba(0.22, 0.88, 0.90, 0.94, alpha)
        g.add_color_stop_rgba(0.45, 0.52, 0.55, 0.60, alpha)
        g.add_color_stop_rgba(1, 0.12, 0.13, 0.15, alpha)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.01, 0.01, 0.02, 0.95 * alpha)
        ctx.set_line_width(5)
        ctx.stroke()
        for sg in (-1, 1):                                         # polished striking faces
            ctx.rectangle(sg * L2 - (14 if sg > 0 else 0), -W2 + 14, 14, 2 * W2 - 28)
            ctx.set_source_rgba(0.95, 0.97, 1.0, 0.55 * alpha)
            ctx.fill()
        ctx.rectangle(-L2 + 20, -W2 + 10, 2 * L2 - 40, 5)          # top highlight
        ctx.set_source_rgba(1, 1, 1, 0.5 * alpha)
        ctx.fill()
        ctx.restore()

    def _press(self, ctx, t, hc, pp, heat):
        dt = 1.0 / self.FPS
        hx, hy, a = self.head(t)
        hx0, hy0, _ = self.head(t - dt)
        sp = math.hypot(hx - hx0, hy - hy0)
        if sp > 8:                                               # motion ghosts when fast
            for j in (3, 2, 1):
                gx, gy, ga = self.head(t - dt * 0.33 * j)
                self._draw_hammer(ctx, gx, gy, ga, min(0.35, 0.012 * sp) / j)
        self._draw_hammer(ctx, hx, hy, a)
        tk, pk, _ = self._sched()                                # impact flash + glass glitter at the strike
        x0, y0 = self.ipt()
        for tt, p in zip(tk, pk):
            aa = t - tt
            if 0 <= aa < 0.35:
                k = min(1.6, p)
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, x0, y0, 60 + 130 * k, (0.80, 1.0, 0.85), 0.60 * k * math.exp(-aa / 0.08))
                ctx.restore()
                for q in range(int(5 + 10 * k)):
                    h1, h2 = crush.hash1(q, tt), crush.hash1(q + 9, tt)
                    ang = -math.pi / 2 + math.pi * (h1 - 0.5) * 1.8
                    r = (30 + 170 * k * h2) * ease_out(aa / 0.35)
                    gx, gy = x0 + math.cos(ang) * r, y0 + math.sin(ang) * r + 120 * aa * aa
                    ctx.new_path()
                    ctx.move_to(gx - 5 - 4 * h2, gy)
                    ctx.line_to(gx, gy - 7 - 5 * h2)
                    ctx.line_to(gx + 5 + 4 * h2, gy)
                    ctx.line_to(gx, gy + 7 + 5 * h2)
                    ctx.close_path()
                    ctx.set_source_rgba(0.85, 1.0, 0.88, 0.8 * (1 - aa / 0.35))
                    ctx.fill()

    # ---------------------------------------------------------------- sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 4242)
        sr = au.SR
        TS = self.T_SLAM
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, TS, root=self.ROOT, seed=self.seed % 97 + 9, gain=0.50)
        tk, pk, ak = self._sched()
        tsec = np.arange(n) / sr
        duck = np.ones(n)
        for tt in tk:                                            # the bed dips under each incoming swing
            a0 = tt - 0.22
            m = (tsec >= a0) & (tsec < tt + 0.10)
            x = tsec[m]
            dip = np.where(x < tt, np.clip((x - a0) / 0.10, 0, 1), np.clip(1 - (x - tt) / 0.10, 0, 1))
            duck[m] = np.minimum(duck[m], 1.0 - 0.45 * dip)
        bed[:n] *= duck[:, None]
        N = len(tk)
        for k, (tt, p) in enumerate(zip(tk, pk)):
            smash = k == N - 1
            kk = k / max(1, N - 2)
            tp = tk[k - 1] if k else -1.0
            wl = min(0.45, 0.5 * (tt - tp), tt - 0.01) if not smash else 0.8   # whoosh of the swing
            wn = au.noise(rng, wl, 250 + 450 * kk, 1600 + 2600 * kk)
            env = np.linspace(0, 1, len(wn)) ** 2.4
            au.place(fx, wn * env, tt - wl, (0.10 + 0.12 * min(p, 1)) if not smash else 0.32, 0.5)
            if smash:
                continue
            g = 0.22 + 0.30 * p
            au.place(fx, au.boom(rng, 0.30, 180.0 + 40 * kk, 80.0), tt, 0.50 * g)          # thud
            au.place(fx, au.bell(1900 * 2 ** (kk * 0.5), 0.35), tt + 0.002, 0.07 + 0.08 * p, 0.2)   # glass ring
            au.place(fx, au.bell(520 * 2 ** (kk * 0.7), 0.30), tt + 0.001, 0.05 + 0.06 * p, 0.3)   # steel clank
            nc = int(0.06 * sr)
            au.place(fx, au.noise(rng, 0.06, 1500, 9000)[:nc] * np.exp(-np.arange(nc) / sr / 0.014), tt,
                     0.20 + 0.40 * p)
        slots = {}                                                # glass cracks: sharp tick + high tink
        for nd in self.nodes:
            if math.isfinite(nd["td"]):
                slots.setdefault(round(nd["td"], 2), []).append(nd)
        for te, group in sorted(slots.items()):
            te = min(te, self.dur - 0.3)
            m = len(group)
            k = clamp((te - self.T_CONTACT) / (TS - self.T_CONTACT))
            for q, nd in enumerate(group[:7]):
                tq = te + 0.010 * q
                fb = 2200.0 * max(0.03, nd["area"]) ** -0.25
                nc = int(0.04 * sr)
                cl = (au.noise(rng, 0.04, 3000, 14000)[:nc] * np.minimum(1.0, np.arange(nc) / (0.0005 * sr))
                      * np.exp(-np.arange(nc) / sr / 0.008))
                pan = clamp((nd["cu"] - 0.5) * 1.6, -0.8, 0.8)
                gn = ((0.40 + 0.30 * k) if te < TS else 0.40) / (1.0 + 0.35 * (m - 1)) ** 0.5
                au.place(fx, cl, tq, 0.65 * gn, pan)
                au.place(fx, au.bell(min(9000.0, fb * (1 + 0.2 * crush.hash1(q, te))), 0.25), tq + 0.002, 0.10 * gn, pan)
        for ts, i in self.stress:
            au.place(fx, au.tick(3200 + 900 * crush.hash1(i, 2.0), 0.04), ts, 0.07,
                     clamp(crush.hash1(i, 3.0) * 1.6 - 0.8, -0.7, 0.7))
        au.place(fx, au.boom(rng, 1.4, 95.0, 34.0), TS, 0.85)          # the smash
        nr = np.arange(int(1.6 * sr)) / sr
        au.place(fx, au.noise(rng, 1.6, 40, 600) * np.exp(-nr / 0.6) * np.minimum(1.0, nr / 0.01), TS, 0.8)
        ns = np.arange(int(1.1 * sr)) / sr                             # the shatter: bright glass burst
        au.place(fx, au.noise(rng, 1.1, 2500, 15000) * np.exp(-ns / 0.30) * np.minimum(1.0, ns / 0.003), TS + 0.01, 0.50)
        for q in range(40):                                             # shards tinkling down on the bench
            tq = TS + 0.15 + 1.4 * crush.hash1(q, 3.0) ** 1.3
            au.place(fx, au.bell(2400 + 4200 * crush.hash1(q, 4.0), 0.30), tq, 0.06,
                     clamp(crush.hash1(q, 5.0) * 1.4 - 0.9, -0.8, 0.8))
            au.place(fx, au.tick(3500 + 2500 * crush.hash1(q, 6.0), 0.03), tq, 0.06)
        for j, m_ in enumerate((self.ROOT + 36, self.ROOT + 43, self.ROOT + 48)):
            au.place(fx, au.bell(au.hz(m_), 1.6), self.t_rev + 0.01 * j, 0.16)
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
        return dict(
            title="The Hammer Hit One Glass Bottle… Into How Many Pieces? \U0001F528",
            description=(
                "Comment your number \U0001F447\n"
                "A steel sledgehammer swings down onto one thick green glass bottle again and again. Every swing "
                "starts a little higher and comes a little faster, so every hit lands harder. The last swing comes "
                "from high overhead.\n"
                "A piece breaks when the hardest hit so far beats its strength, and pieces far from the impact feel "
                "less of it. Glass cracks in straight star lines that run through the impact point and in curved "
                "(conchoidal) rings around it. Smaller shards are stronger, so each new crack needs a harder hit.\n"
                "The counter shows the real count from the simulation the whole time.\n"
                "Made by Predixel: coded 2D physics, rendered frame by frame. No footage, samples or stock media.\n"
                "#simulation #satisfying #physics"),
            tags=["simulation", "sledgehammer", "hammer", "glass bottle", "glass", "how many pieces", "shatter",
                  "satisfying", "physics", "crush", "made with code", "oddly satisfying"],
            pinned_comment="Comment your number \U0001F447 How many pieces did the hammer smash the bottle into?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a hammer and a glass bottle, "
                                              "generated by a toy fracture model; not realistic footage of people, "
                                              "places or events.",
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            answer=int(self.n_final),
            drama=self.stats,
        )


Scene.T_SLAM = claypot._t_slam(Scene)
Scene.T_TOTAL = round(Scene.T_SLAM + 3.0, 1)


def score_seed(seed):
    return claypot.drama(simulate(seed, Scene), Scene)
