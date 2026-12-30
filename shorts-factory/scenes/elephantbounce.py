"""ELEPHANT BOUNCE (TRIES family, energy pumping): which trampoline bounce gets the elephant's trunk up to the apple?

Side view of an in-ground trampoline cut open so the dip shows. Elephants cannot jump, so the mat does it for her. She bends
her legs on every landing and straightens them at the lowest point, which adds energy. The mat eats part of it, and the
rusty springs snap when they are pulled too hard, so one bounce comes out lower than the one before.

Physics (constants stated here and in the description, the video plays in real time):
  * elephant 4,000 kg, vertical motion only, trunk tip reaches 4.9 m above her feet, apple 28 ft (8.53 m) above the mat;
  * 36 springs, 30 kN per meter each, pre-stretched 0.15 m, pulling on a 2.6 m strip of mat between the rim and her feet, so the
    upward force is (springs left) x (tension) x sin(slope of the mat). The mat itself does not stretch and has no mass;
  * legs bend 0.24 m in 0.16 s after touchdown and straighten in 0.18 s from the lowest point on;
  * the mat gives back 86.4% of the force on the way up;
  * 15 rusty springs snap at tensions between 11.7 and 23.1 kN (drawn from one fixed random list), the 21 good ones never do.
Air drag is left out. Flying springs, the ear flapping and the leaves are drawn, not solved. Deterministic, the seed changes nothing.
"""
import math
import random

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G, FT = 9.81, 0.3048
M, NS, NR = 4000.0, 36, 15
K, D, ETA, L, PRE, DROP = 30e3, 0.24, 0.864, 2.6, 0.15, 0.35
RUST = (11700.0, 23112.0)
LIST = 1257
REACH, APPLE = 4.9, 28 * FT
HZ, SUB = 240, 100
FOOT, RIM = 1.6, 4.2                         # radius under her feet, radius of the rim
TILT = 0.13                                  # flattening of the circles seen from slightly above
S0, AX, GYS = 96.0, 440.0, 1400.0
TIPR = 0.205
TIPX = 2.2                                   # raised trunk tip, right of her center

SKIN = (hex_rgb("#C3CCDD"), hex_rgb("#8E9BB8"), hex_rgb("#5A6685"))
PINK, RED = hex_rgb("#F0A6B4"), hex_rgb("#E23B37")
RUSTY, STEEL = hex_rgb("#FF8A2B"), hex_rgb("#DDE6F2")
LEAF = (hex_rgb("#8FD14F"), hex_rgb("#4FA145"), hex_rgb("#2C6E3B"))
BARK = (hex_rgb("#A9744A"), hex_rgb("#6B4228"))


def strengths():
    r = random.Random(LIST)
    return sorted(r.uniform(*RUST) for _ in range(NR))


def simulate(t_end=26.0):
    st = strengths()
    dt = 1 / HZ / SUB
    y, v, alive, s, con, up = DROP, 0.0, NS, 0.0, False, False
    rows, apex, snaps, lands, peak = [], [], [], [], 0.0
    for i in range(int(t_end * HZ * SUB)):
        t = i * dt
        x = -(y + s * D)
        if i % SUB == 0:
            rows.append((t, y + s * D, s, v))
        f = 0.0
        if x > 0:
            if not con:
                con, up = True, False
                lands.append(t)
            up = up or v >= 0
            c = math.hypot(L, x)
            ten = K * (c - L + PRE)
            peak = max(peak, ten)
            while NS - alive < NR and ten > st[NS - alive]:
                snaps.append((t, len(lands), st[NS - alive]))
                alive -= 1
            f = alive * ten * x / c * (ETA if up else 1.0)
            s = max(0.0, s - dt / 0.18) if up else min(1.0, s + dt / 0.16)
        else:
            con = False
            s = max(0.0, s - dt / 0.18)
        v0 = v
        v += (f / M - G) * dt
        y += v * dt
        if x <= 0 and v0 > 0 >= v:
            apex.append((t, y + s * D))
    return np.array(rows), apex, snaps, lands, peak


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=11)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgb(o, *c)
    return g


def ell(ctx, x, y, rx, ry, rot=0.0):
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    ctx.scale(rx, ry)
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def fill(ctx, c, a=1.0):
    ctx.set_source_rgba(*c, a)
    ctx.fill()


def inked(ctx, c, w=0.06):
    if isinstance(c, cairo.Pattern):
        ctx.set_source(c)
    else:
        ctx.set_source_rgb(*c)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def stroke(ctx, pts, w, c, a=1.0):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.set_source_rgba(*c, a)
    ctx.set_line_width(w)
    ctx.stroke()


class Scene(ScaleScene):
    QUESTION = ("WHICH BOUNCE", "GETS THE APPLE?")
    WHY = ("PUSH AT THE BOTTOM,", "FLY HIGHER")
    ROOT = 45
    CEILING_DB = -3.8
    XFADE = (0.30, 0.05)
    EQ = ((50, -13.0), (120, -8.0), (250, -3.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        self.rows, self.apex, self.snaps, self.lands, self.peak = simulate()
        r = self.rows
        hit = np.nonzero(r[:, 1] + REACH >= APPLE)[0][0]
        self.T_REV = float(r[hit, 0])
        n = sum(1 for q in self.lands if q < self.T_REV)
        self.tops = [h for q, h in self.apex if q < self.T_REV] + [next(h for q, h in self.apex if q >= self.T_REV)]
        assert n == len(self.tops) == 11, (n, self.tops)
        assert sum(1 for q in self.snaps if q[0] < self.T_REV) == NR, len(self.snaps)
        self.T_TOTAL = 24.1
        super().__init__(seed, n)
        self.lows = []
        for i in range(n + 1):
            m = (r[:, 0] >= self.lands[i]) & (r[:, 0] < (self.lands[i + 1] if i + 1 < len(self.lands) else 99))
            self.lows.append(float(r[m][np.argmin(r[m][:, 1]), 0]))
        rnd = random.Random(8)                                       # which places on the rim hold the rusty springs
        self.rusty = rnd.sample(range(NS), NR)
        self.fly = [(rnd.uniform(-1.5, 1.5), rnd.uniform(6, 10), rnd.uniform(-14, 14)) for _ in range(NR)]
        miss = [round((APPLE - REACH - h) / FT, 2) for h in self.tops]
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner="bounce 11", answer=n, reveal_s=round(self.T_REV, 2),
            top_of_feet_ft=[round(h / FT, 2) for h in self.tops], trunk_short_of_apple_ft=miss,
            deepest_dip_ft=round(-float(r[r[:, 0] < self.T_REV, 1].min()) / FT, 2),
            landings_s=[round(q, 2) for q in self.lands[:n + 1]],
            springs_snapped_on_bounce=[q[1] for q in self.snaps], snap_times_s=[round(q[0], 2) for q in self.snaps],
            peak_spring_tension_kN=round(self.peak / 1000, 1),
            note="answer = number of the bounce on which the raised trunk tip first reaches 28 ft above the mat")

    # ------------------------------------------------------------ state
    def state(self, t):
        r = self.rows
        return [float(np.interp(t, r[:, 0], r[:, c])) for c in (1, 2, 3)]

    def bounce(self, t):
        return max(1, min(self.answer, sum(1 for q in self.lands if q <= t)))

    def dip(self, t, feet):
        """Depth of the mat center: her feet while she is on it, a drawn wobble after she leaves."""
        if feet < 0:
            return -feet
        lows = [q for q in self.lows if q < t]
        if not lows:
            return 0.0
        i = np.searchsorted(self.rows[:, 0], lows[-1])
        j = i + int(np.argmax(self.rows[i:, 1] >= 0))
        q = t - self.rows[j, 0]
        return 0.30 * math.exp(-q / 0.16) * -math.sin(q * 32)

    def raised(self, t):
        """How far the trunk is up: fully up around the top of every bounce."""
        d = t - self.T_REV
        if d > 0:
            return 1 - 0.62 * ease_in_out(clamp((d - 0.10) / 0.5))
        out = 0.0
        for q, h in self.apex:
            half = math.sqrt(2 * h / G)
            out = max(out, 1 - ramp(abs(t - q), 0.42 * half, 0.95 * half))
        return ease_in_out(out)

    def trunk(self, u, low=0.0):
        """Center line of the trunk. The round tip and its outline add TIPR, so the drawn top is exactly REACH when it is up."""
        a = ((1.95, 2.5), (2.85, 2.35), (2.25, 1.0), (3.0, 1.05))
        c = ((1.95, 2.5), (2.70, 2.05), (3.35, 2.20), (2.95, 2.95))      # curled up while she is down in the mat
        a = [(lerp(m[0], n[0], low), lerp(m[1], n[1], low)) for m, n in zip(a, c)]
        b = ((1.95, 2.5), (3.05, 2.35), (2.55, 3.8), (TIPX, REACH - TIPR))
        p = [(lerp(m[0], n[0], u), lerp(m[1], n[1], u)) for m, n in zip(a, b)]
        out = []
        for q in range(25):
            s = q / 24
            w = ((1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s * s * (1 - s), s ** 3)
            out.append((sum(c * k[0] for c, k in zip(w, p)), sum(c * k[1] for c, k in zip(w, p))))
        return out

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        font = res["font"]
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        feet, crouch, v = self.state(t)
        x = self.dip(t, feet)
        s = S0 * (1 + 0.05 * (1 - ease_out(clamp(t / 0.9), 2)) + 0.015 * k)
        shake = sum(3.0 * h * math.exp(-(t - q) / 0.12) for q, h in zip(self.lands[1:], self.tops) if 0 <= t - q < 1)
        ox, oy = AX + shake * math.sin(t * 61), GYS + shake * math.cos(t * 47) + 5 * feet
        self.draw_back(ctx, t, k, ox, oy)
        ctx.save()
        ctx.translate(ox, oy)
        ctx.scale(s, -s)                                            # world meters, y up, 0 = the mat at rest
        self.draw_pit(ctx, k)
        self.draw_mat(ctx, t, x, back=True)
        self.draw_tree(ctx, t, d, k)
        self.draw_mark(ctx, t)
        self.draw_elephant(ctx, t, feet, crouch, v, d)
        self.draw_mat(ctx, t, x, back=False)
        self.draw_mouse(ctx, t)
        self.draw_flying(ctx, t, d)
        ctx.restore()
        if 0 <= d < 0.8:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, ox + TIPX * s, oy - APPLE * s, 700, (1.0, 0.95, 0.7), 0.55 * math.exp(-d / 0.14))
            ctx.restore()
        self.draw_text(ctx, font, t, d)

    def draw_back(self, ctx, t, k, ox, oy):
        mid = lambda a, b, c: mix(hex_rgb(a), hex_rgb(b), 2 * k) if k < 0.5 else mix(hex_rgb(b), hex_rgb(c), 2 * k - 1)
        ctx.set_source(lin(0, 0, 0, oy, ((0, mid("#2B2F6B", "#3E6FB8", "#1E9BE0")), (0.55, mid("#8A5C9E", "#8FB6DC", "#7FD6F5")),
                                        (1, mid("#FFB27A", "#FFE0A8", "#F2FBE0")))))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        sx, sy = 170, 1200 - 560 * k                                 # sunrise
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, sx, sy, 460, (1.0, 0.8, 0.45), 0.5)
        ctx.restore()
        ell(ctx, sx, sy, 62, 62)
        fill(ctx, hex_rgb("#FFF3C0"))
        for q in range(5):
            x = (q * 331 + 16 * t) % 1400 - 160
            y = 640 + (q * 197) % 430
            for dx, r in ((-58, 28), (-16, 44), (36, 36), (76, 22)):
                ell(ctx, x + dx, y, r * 1.2, r * 0.75)
                fill(ctx, mix(hex_rgb("#FFC9A8"), (1, 1, 1), k), 0.55)
        for m, (c0, c1, y0, am) in enumerate((("#6C5B93", "#8CC9A0", 210, 50), ("#4C5A7E", "#5FB06A", 110, 36))):
            ctx.move_to(-20, H)
            for x in range(-20, W + 41, 20):
                ctx.line_to(x, oy - y0 + am * math.sin(x / 150 + m * 2) + 0.4 * am * math.sin(x / 57 + m))
            ctx.line_to(W + 20, H)
            ctx.close_path()
            fill(ctx, mix(hex_rgb(c0), hex_rgb(c1), k))
        for q in range(16):                                         # picket fence
            x = ox - 470 + 72 * q
            poly(ctx, ((x, oy), (x, oy - 78), (x + 20, oy - 98), (x + 40, oy - 78), (x + 40, oy)))
            inked(ctx, mix(hex_rgb("#D9C2DA"), (1, 1, 1), k), 4)
        for y in (30, 62):
            ctx.rectangle(-10, oy - y, W + 20, 11)
            fill(ctx, mix(hex_rgb("#C4A9CC"), hex_rgb("#E9EEF5"), k))

    def draw_pit(self, ctx, k):
        g = mix(hex_rgb("#5C8A55"), hex_rgb("#79CC55"), k)
        ctx.rectangle(-6, -7, 14, 7)
        ctx.set_source(lin(0, 0, 0, -5.4, ((0, hex_rgb("#8A5E3C")), (1, hex_rgb("#3A2519")))))
        ctx.fill()
        for q in range(46):                                          # stones in the soil
            h1, h2 = (q * 0.618034) % 1, (q * 0.754877) % 1
            ell(ctx, -5 + 12 * h1, -0.7 - 4.6 * h2, 0.07 + 0.09 * h2, 0.05 + 0.05 * h1)
            fill(ctx, hex_rgb("#D9B48A"), 0.25)
        ctx.rectangle(-6, -0.30, 14, 0.42)
        inked(ctx, g, 0.05)
        poly(ctx, ((-RIM, 0.12), (RIM, 0.12), (RIM - 0.05, -2.45), (RIM - 0.5, -2.8), (-RIM + 0.5, -2.8), (-RIM + 0.05, -2.45)))
        inked(ctx, lin(0, 0, 0, -2.8, ((0, hex_rgb("#4A3245")), (1, hex_rgb("#1F1622")))), 0.07)

    def draw_mat(self, ctx, t, x, back):
        c = math.hypot(L, x)
        s = c - L
        f = (0.45 + s) / (0.45 + c)                                  # the spring takes this share of the strip
        gone = {self.rusty[m]: q[0] for m, q in enumerate(self.snaps[:NR]) if q[0] <= t}
        idx = [i for i in range(NS) if (math.sin(TAU * (i + 0.5) / NS) > 0) == back]
        idx.sort(key=lambda i: math.cos(TAU * (i + 0.5) / NS))
        pt = lambda a, r, y: (r * math.cos(a), r * TILT * math.sin(a) + y)
        outer, inner, ends = [pt(math.pi, lerp(RIM, FOOT, f), -x * f)], [], []
        for i in idx:
            a = TAU * (i + 0.5) / NS
            sag = 0.10 if i in gone else 0.0
            e = pt(a, lerp(RIM, FOOT, f) - 1.6 * sag, -x * f - 0.4 * sag)
            outer.append(e)
            ends.append((i, pt(a, RIM, 0.0), e))
        outer.append(pt(0, lerp(RIM, FOOT, f), -x * f))
        for q in range(25):
            a = (1 if back else -1) * math.pi * q / 24
            inner.append(pt(a, FOOT, -x))
        navy = hex_rgb("#1D2547")
        poly(ctx, outer + inner)
        ctx.set_source_rgba(*(mix(navy, (1, 1, 1), 0.10) if back else navy), 1.0 if back else 0.72)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.04)
        ctx.stroke()
        if back:
            ell(ctx, 0, -x, FOOT, FOOT * TILT)
            fill(ctx, mix(navy, (1, 1, 1), 0.16))
        for i, p, e in ends:                                    # woven lines on the mat
            q = pt(TAU * (i + 0.5) / NS, FOOT, -x)
            stroke(ctx, (e, q), 0.022, (0.75, 0.82, 1.0), 0.35)
        n = 6
        for i, p, e in ends:
            col = RUSTY if i in self.rusty else STEEL
            if i in gone:                                            # half of the coil hangs from the rim
                u = t - gone[i]
                sw = 0.5 * math.exp(-u / 0.5) * math.sin(u * 17)
                e = (p[0] + 0.32 * math.sin(sw), p[1] - 0.32 * math.cos(sw))
            dx, dy = e[0] - p[0], e[1] - p[1]
            ln = max(1e-6, math.hypot(dx, dy))
            nx, ny = -dy / ln * 0.10, dx / ln * 0.10
            z = [p] + [(p[0] + dx * (m + 0.5) / n + nx * (-1) ** m, p[1] + dy * (m + 0.5) / n + ny * (-1) ** m) for m in range(n)] + [e]
            stroke(ctx, z, 0.13, INK)
            stroke(ctx, z, 0.075, col)
        a0, a1 = (0, math.pi) if back else (math.pi, TAU)
        for w, col in ((0.30, INK), (0.19, RED), (0.06, hex_rgb("#FF8A7A"))):
            ctx.save()
            ctx.scale(1, TILT)
            ctx.new_sub_path()
            ctx.arc(0, 0, RIM + 0.08, a0, a1)
            ctx.restore()
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w)
            ctx.stroke()

    def draw_tree(self, ctx, t, d, k):
        near = sum(math.exp(-abs(t - q) / 0.25) * math.sin((t - q) * 24) * (0.03 if h < 3.0 else 0.09)
                   for q, h in zip([a[0] for a in self.apex], self.tops[:-1]) if t >= q and h > 2.3)
        kick = 0.30 * math.exp(-d / 0.35) * math.sin(d * 20) if d > 0 else 0.0
        by = APPLE + 1.08
        tip = lambda x: by + 0.12 * math.sin(x) + (5.4 - x) * 0.09 * (kick + 0.10 * math.sin(t * 1.4))
        for w, c in ((0.98, INK), (0.86, BARK[1]), (0.30, BARK[0])):
            if w > 0.5:                                              # roots
                for x, y in ((5.35, -0.02), (6.75, -0.02)):
                    stroke(ctx, ((6.05, 0.75), (x, y)), w - 0.55, c)
            stroke(ctx, ((6.05, 0.25), (5.95, 4.0), (6.15, 8.0), (6.0, 11.5), (6.1, 16.0)), w, c)
        xs = [6.0 - 0.235 * q for q in range(20)]
        for w, c in ((0.42, INK), (0.30, BARK[1]), (0.10, BARK[0])):
            stroke(ctx, [(x, tip(x)) for x in xs], w, c)
        for q in range(20):                                          # leaves
            h1, h2 = (q * 0.618034) % 1, (q * 0.754877) % 1
            x = 2.9 + 3.7 * h1 if q < 14 else 1.55 + 0.8 * h1
            y = tip(x) + (0.15 + 0.75 * h2) * (1 if q < 14 else 0.35)
            ell(ctx, x, y, 0.42 if q < 14 else 0.24, 0.30 if q < 14 else 0.15, 0.5 * math.sin(q + t * 1.7))
            inked(ctx, LEAF[q % 3], 0.05)
        if d <= 0:
            sw = 0.05 * math.sin(t * 2.1) + near
            ctx.save()
            ctx.translate(TIPX, tip(TIPX))
            ctx.rotate(sw)
            stroke(ctx, ((0, 0), (0, APPLE + 0.72 - tip(TIPX))), 0.07, BARK[1])
            self.draw_apple(ctx, 0, APPLE + 0.40 - tip(TIPX))
            ctx.restore()
        # a bird watches from the branch
        jump = 0.0
        for q in self.lands[1:]:
            if 0 <= t - q < 0.4:
                jump = 0.28 * math.sin(math.pi * (t - q) / 0.4)
        bx, yy = 4.35, tip(4.35) + 0.38 + jump
        wing = 0.5 * math.sin(t * 40) if jump > 0.02 or d > 0 else 0.0
        poly(ctx, ((bx + 0.25, yy), (bx + 0.72, yy + 0.02), (bx + 0.68, yy - 0.18)))
        inked(ctx, hex_rgb("#D99A12"), 0.04)
        ell(ctx, bx, yy, 0.36, 0.27)
        inked(ctx, hex_rgb("#FFD23F"), 0.05)
        ell(ctx, bx + 0.06, yy + 0.05 + 0.2 * abs(wing), 0.2, 0.12, wing)
        inked(ctx, hex_rgb("#F2A922"), 0.04)
        poly(ctx, ((bx - 0.32, yy + 0.10), (bx - 0.60, yy + 0.0), (bx - 0.32, yy - 0.06)))
        inked(ctx, hex_rgb("#FF7A2F"), 0.04)
        ell(ctx, bx - 0.17, yy + 0.10, 0.055, 0.06)
        fill(ctx, INK)

    def draw_apple(self, ctx, x, y):
        ctx.save()
        ctx.translate(x, y)
        for dx in (-0.15, 0.15):
            ell(ctx, dx, 0, 0.29, 0.38)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.13)
        ctx.stroke()
        for dx in (-0.15, 0.15):
            ell(ctx, dx, 0, 0.29, 0.38)
        fill(ctx, RED)
        ell(ctx, 0.12, -0.05, 0.26, 0.28)
        fill(ctx, hex_rgb("#B81F2B"), 0.35)
        ell(ctx, -0.22, 0.13, 0.08, 0.13, -0.3)
        fill(ctx, (1, 0.85, 0.8), 0.9)
        stroke(ctx, ((0, 0.30), (0.04, 0.52)), 0.07, BARK[1])
        ell(ctx, 0.2, 0.47, 0.18, 0.08, 0.4)
        inked(ctx, LEAF[0], 0.04)
        ctx.restore()

    def draw_elephant(self, ctx, t, feet, crouch, v, d):
        air = feet > 0.02
        low = ease_in_out(clamp(-feet / 0.9))
        b = -D * crouch                                              # her back drops as the legs bend
        fl = clamp(-v / 9, -1, 1)                                    # ears and tail lag behind the motion
        ctx.save()
        ctx.translate(0, feet)
        tuck = 0.10 * math.sin(t * 9) if air else 0.0
        for i, (x, c) in enumerate(((-1.05, SKIN[2]), (0.95, SKIN[2]), (-1.45, SKIN[1]), (0.50, SKIN[1]))):
            sw = (tuck if i % 2 else -tuck)
            spread = 0.20 * crouch * (1 if x > 0 else -1)
            for w, col in ((0.74, INK), (0.62, c)):
                stroke(ctx, ((x, 1.55 + b), (x + spread + 0.5 * sw, 0.85 + 0.5 * b), (x + sw, 0.36)), w, col)
            ctx.rectangle(x + sw - 0.335, 0.0, 0.67, 0.24)
            inked(ctx, c, 0.055)
            for q in (-0.2, 0.0, 0.2):
                ell(ctx, x + sw + q, 0.08, 0.075, 0.07)
                fill(ctx, CREAM)
        ctx.translate(0, b)
        hang = lerp(1.55 + 1.1 * fl, 2.55 + 0.35 * fl, low)
        tail = ((-1.95, 2.35), (-2.35, lerp(2.1 + 0.5 * fl, 2.45, low)), (-2.5, hang))
        stroke(ctx, tail, 0.17, INK)
        stroke(ctx, tail, 0.09, SKIN[1])
        ell(ctx, *tail[-1], 0.13, 0.17)
        fill(ctx, INK)
        ell(ctx, -0.35, 2.02, 1.72 + 0.05 * crouch, 1.08)
        inked(ctx, lin(0, 3.1, 0, 0.95, ((0, SKIN[0]), (0.55, SKIN[1]), (1, SKIN[2]))), 0.075)
        # head
        ell(ctx, 1.35, 2.62, 0.82, 0.80)
        inked(ctx, lin(0, 3.4, 0, 1.8, ((0, SKIN[0]), (1, SKIN[1]))), 0.075)
        if d > 0.55 or (d <= 0 and air and v > 0):                   # open mouth
            ell(ctx, 1.62, 1.98, 0.24, 0.17, -0.3)
            inked(ctx, hex_rgb("#A8324A"), 0.05)
        poly(ctx, ((1.62, 2.14), (1.82, 2.10), (2.32, 1.92), (2.42, 2.12), (2.25, 2.05), (1.80, 2.32)))
        inked(ctx, CREAM, 0.05)
        # trunk (the tip height above her feet is REACH when it is fully up, legs straight)
        u = self.raised(t)
        pts = self.trunk(u, low)
        for grow, col in ((0.055, INK), (0.0, SKIN[1])):
            for q, (x, y) in enumerate(pts):
                ell(ctx, x, y, lerp(0.36, 0.15, q / 24) + grow, lerp(0.36, 0.15, q / 24) + grow)
            fill(ctx, col)
        for q in range(4, 24, 3):
            (x0, y0), (x1, y1) = pts[q - 1], pts[q + 1]
            ln = max(1e-6, math.hypot(x1 - x0, y1 - y0))
            nx, ny = -(y1 - y0) / ln, (x1 - x0) / ln
            r = 0.8 * lerp(0.36, 0.15, q / 24)
            x, y = pts[q]
            stroke(ctx, ((x - nx * r, y - ny * r), (x + nx * r, y + ny * r)), 0.035, SKIN[2])
        if d > 0:
            self.draw_apple(ctx, pts[-1][0], pts[-1][1] + (0.40 + TIPR) * (1 if u > 0.7 else lerp(0.2, 1, u / 0.7)))
        # eye
        look = clamp(self.raised(t) * 1.2)
        ell(ctx, 1.66, 2.86, 0.17, 0.20)
        inked(ctx, (1, 1, 1), 0.045)
        ell(ctx, 1.70, 2.84 + 0.08 * look - (0.08 if not air else 0), 0.085, 0.10)
        fill(ctx, INK)
        if crouch > 0.3 and d < 0:                                   # effort
            stroke(ctx, ((1.44, 3.06), (1.84, 3.16)), 0.09, INK)
        ctx.save()                                                   # ear
        ctx.translate(1.12, 3.05)
        ctx.rotate(-0.12 - 0.75 * fl)
        ctx.move_to(0.12, 0.10)
        ctx.curve_to(-0.75, 0.45, -1.30, -0.10, -1.02, -0.80)
        ctx.curve_to(-0.85, -1.30, -0.45, -1.25, -0.28, -0.98)
        ctx.curve_to(-0.10, -0.80, 0.18, -0.55, 0.12, 0.10)
        ctx.close_path()
        inked(ctx, SKIN[0], 0.07)
        ctx.scale(0.66, 0.66)
        ctx.translate(-0.24, -0.16)
        ctx.move_to(0.12, 0.10)
        ctx.curve_to(-0.75, 0.45, -1.30, -0.10, -1.02, -0.80)
        ctx.curve_to(-0.85, -1.30, -0.45, -1.25, -0.28, -0.98)
        ctx.curve_to(-0.10, -0.80, 0.18, -0.55, 0.12, 0.10)
        fill(ctx, PINK, 0.85)
        ctx.restore()
        ctx.restore()

    def draw_mark(self, ctx, t):
        """A dashed line stays where the trunk tip got to on the bounce before."""
        for i, (q, h) in enumerate(self.apex[:self.answer - 1]):
            a = ramp(t, q + 0.45, q + 0.6) * (1 - ramp(t, self.apex[i + 1][0] + 0.25, self.apex[i + 1][0] + 0.45))
            if a <= 0:
                continue
            for w, c in ((0.13, INK), (0.07, CREAM)):
                for m in range(5):
                    x = TIPX - 0.88 + 0.40 * m
                    stroke(ctx, ((x, h + REACH), (x + 0.16, h + REACH)), w, c, a)

    def draw_mouse(self, ctx, t):
        """A mouse next to the rim is thrown up a little by every landing."""
        h = 0.0
        for q, top in zip(self.lands[1:], self.tops):
            vv = 1.2 + 0.7 * top
            u = t - q
            if 0 <= u < 2 * vv / G:
                h = vv * u - 0.5 * G * u * u
        ctx.save()
        ctx.translate(4.72, 0.12 + h)
        stroke(ctx, ((0.2, 0.12), (0.42, 0.10), (0.5, 0.3 + 0.1 * math.sin(t * 6))), 0.05, PINK)
        ell(ctx, 0, 0.22, 0.22, 0.24)
        inked(ctx, hex_rgb("#B9805A"), 0.045)
        for dx in (-0.2, 0.14):
            ell(ctx, dx, 0.70, 0.13, 0.13)
            inked(ctx, PINK, 0.045)
        ell(ctx, -0.04, 0.54, 0.20, 0.18)
        inked(ctx, hex_rgb("#C99069"), 0.045)
        for dx in (-0.12, 0.02):
            ell(ctx, dx, 0.57, 0.035, 0.045)
            fill(ctx, INK)
        ell(ctx, -0.23, 0.50, 0.04, 0.035)
        fill(ctx, INK)
        ctx.restore()

    def draw_flying(self, ctx, t, d):
        for m, q in enumerate(self.snaps[:NR]):
            u = t - q[0]
            if not 0 <= u < 1.5:
                continue
            a = TAU * (self.rusty[m] + 0.5) / NS
            vx, vy, sp = self.fly[m]
            vx += 2.2 * math.cos(a)
            x0, y0 = (RIM - 0.4) * math.cos(a), RIM * TILT * math.sin(a) - 0.1
            if u < 0.16:                                             # snap star
                for j in range(8):
                    b = j * TAU / 8
                    r0, r1 = 0.15 + 2.5 * u, 0.35 + 4.5 * u
                    stroke(ctx, ((x0 + r0 * math.cos(b), y0 + r0 * math.sin(b)), (x0 + r1 * math.cos(b), y0 + r1 * math.sin(b))),
                           0.08, GOLD, 1 - u / 0.16)
            ctx.save()
            ctx.translate(x0 + vx * u, y0 + vy * u - 0.5 * G * u * u)
            ctx.rotate(sp * u)
            z = [(-0.32 + 0.08 * j, 0.10 * (-1) ** j) for j in range(9)]
            stroke(ctx, z, 0.13, INK)
            stroke(ctx, z, 0.07, RUSTY)
            ctx.restore()
        if d > 0:
            for m in range(46):                                      # leaves shaken loose
                h1, h2 = (m * 0.618034) % 1, (m * 0.754877) % 1
                x = TIPX - 1.0 + 4.2 * h1 + 0.35 * math.sin(d * 5 + m)
                h3 = (m * 0.569840) % 1
                e = max(0.0, d - 0.55 * h3)                          # they let go one after another
                y = APPLE + 0.7 + 1.1 * h2 - (0.9 + 3.4 * h3 * h2 + 0.8 * h2) * e - (0.3 + 1.0 * h1) * e * e
                ell(ctx, x, y, 0.15, 0.075, m + 4 * d)
                fill(ctx, (LEAF[0], LEAF[1], GOLD)[m % 3])

    # ------------------------------------------------------------ text
    def draw_text(self, ctx, font, t, d):
        tail = 1.0 - ramp(t, self.T_TOTAL - 0.48, self.T_TOTAL - 0.33)
        x = 74.0
        aq = 1.0 - ramp(d, 0.0, 0.07) if d > 0 else 1.0
        lines, a, sc = self.QUESTION, aq, 1.0
        if d > 0.06:
            lines, a = self.WHY, ramp(d, 0.06, 0.14) * tail
            sc = 1.08 - 0.08 * ease_out(clamp(d / 0.2), 2)
        for m, line in enumerate(lines):
            z = min(100.0, 100.0 * 850 / font.width(line, 100)) * (0.92 if m and d <= 0.06 else 1.0) * sc
            font.draw(ctx, line, x, 262 + 108 * m, z, (CREAM, GOLD)[m], alpha=a, stroke=INK, stroke_w=14, shadow=7)
        ta = tail if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = self.bounce(t)
        q = t - self.lands[n - 1]
        pop = 1 + (0.16 * math.exp(-q / 0.12) if q >= 0 else 0)
        col = mix((1, 1, 1), GOLD, n / 11)
        if d >= 0:
            pop, col = 1.0 + 0.10 * ease_out_back(clamp(d / 0.3)), GOLD
        ctx.save()
        ctx.translate(x, 492)
        ctx.scale(pop, pop)
        font.draw(ctx, f"BOUNCE {n}", 0, 0, 108, col, alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 9)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx, bed, hits = (np.zeros((n + tail, 2)) for _ in range(3))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=37, gain=0.5)
        env = lambda x, d: x * np.exp(-np.arange(len(x)) / sr / d)
        marks = []
        r = self.rows
        for i, q in enumerate(self.lands):
            if q > self.dur:
                break
            top = self.tops[i - 1] if i else 0.3
            lv = 0.55 + 0.11 * top
            marks.append(q)
            au.place(hits, au.boom(rng, 0.45, 170, 62), q, 0.62 * lv)
            au.place(hits, env(au.noise(rng, 0.16, 500, 3200), 0.04), q, 0.35 * lv)
            low = self.lows[i] if i < len(self.lows) else q + 0.3
            au.place(fx, au.glide(300, 120, max(0.12, low - q), harm=0.8), q, 0.16 * lv)      # mat stretching
            up = 0.45 + 0.05 * top                                   # boing
            tt = np.arange(int(up * sr)) / sr
            f = (150 + 28 * top) * 2 ** (1.5 * tt / up) * (1 + 0.06 * np.sin(TAU * 17 * tt))
            ph = TAU * np.cumsum(f) / sr
            au.place(hits, (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph)) * np.minimum(1, tt / 0.01) * np.exp(-tt / 0.2),
                     low, 0.42 * lv)
            if i < len(self.apex) and self.apex[i][0] < self.dur and i < 11:   # air
                a = self.apex[i][0]
                au.place(fx, au.swept_noise(rng, max(0.3, a - low), 400, 1500 + 500 * top), low + 0.1, 0.14 + 0.03 * top, 0.1)
                if i < 10:                                           # a small disappointed toot when the trunk falls short
                    au.place(fx, au.glide(520 + 25 * i, 390 + 20 * i, 0.18, harm=0.9), a, 0.08 + 0.006 * i, 0.3)
        for m, (q, _, _) in enumerate(self.snaps[:NR]):              # a spring lets go
            pan = 0.7 * math.cos(TAU * (self.rusty[m] + 0.5) / NS)
            au.place(hits, env(au.noise(rng, 0.10, 2000, 9000), 0.02), q, 0.5, pan)
            au.place(hits, au.pluck(au.hz(76 + (m * 5) % 14), 0.8), q, 0.34, pan)
            au.place(fx, au.glide(900 + 60 * m, 2100 + 60 * m, 0.35, decay=0.12, harm=0.5), q + 0.02, 0.14, pan)
        T = self.T_REV
        marks.append(T)
        au.place(hits, env(au.noise(rng, 0.10, 1500, 8000), 0.025), T, 0.5, 0.2)
        for j, (f0, f1, q) in enumerate(((330, 660, 0.05), (440, 880, 0.30))):     # trumpet
            tt = np.arange(int(0.34 * sr)) / sr
            ph = TAU * np.cumsum(f0 * (f1 / f0) ** np.minimum(1, tt / 0.12) * (1 + 0.02 * np.sin(TAU * 26 * tt))) / sr
            au.place(fx, sum(np.sin(h * ph) / h for h in range(1, 8)) * np.minimum(1, tt / 0.02) * np.minimum(1, (0.34 - tt) / 0.06),
                     T + q, 0.17, 0.2)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.22, 0.2 * (j - 2))
        duck = np.ones(n + tail)
        for m in marks:
            i0, i1, i2 = int((m - 0.08) * sr), int(m * sr), int((m + 0.22) * sr)
            if i0 > 0:
                duck[i0:i1] = np.minimum(duck[i0:i1], np.linspace(1, 0.4, i1 - i0))
                duck[i1:i2] = np.minimum(duck[i1:i2], np.linspace(0.4, 1, i2 - i1))
        out_ = (au.reverb(fx, rng, decay=0.9, wet=0.12) + 1.5 * bed) * duck[:, None] + au.reverb(hits, rng, decay=0.6, wet=0.08)
        out = out_[:n].copy()
        out[:tail] += out_[n:]
        out = au.eq(out, self.EQ)
        out *= np.interp(np.arange(n) / sr, (0, 0.6 * T, 0.9 * T), (1.35, 1.2, 1.0))[:, None]
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (2.6 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Elephants Can't Jump, So I Gave One a Rusty Trampoline \U0001F418"
        desc = (
            "Which bounce gets the apple? Comment your number \U0001F447\n"
            "Elephants never get all four feet off the ground on their own, not even when they run. So the trampoline does the "
            "lifting here. She bends her legs as she lands and stands up again at the lowest point, where the mat pushes back "
            "hardest, and that push is what makes the next bounce higher.\n"
            "I made the springs a mix of good and rusty on purpose, because a perfect trampoline was boring. The orange ones "
            "snap when they are pulled too hard, and a snapped spring takes its energy with it, so watch for the bounce that comes out lower than the one before.\n"
            "Numbers used: a 4,000 kg (8,800 lb) elephant, an apple 28 ft above the mat, a trunk tip that reaches 16 ft above her "
            "feet and 36 springs of 30 kN per meter, 15 of them rusty. The mat gives back 86% of its push on the way up. "
            "She moves straight up and down, air drag is left out, and her leg push is far stronger than a real elephant could "
            "manage. The flapping ears and flying springs are drawn for show.\n"
            "The bounce equations, the elephant and every boing were made from scratch by Predixel: no footage, samples or stock "
            "media. Please do not try this with your own elephant.\n"
            "#elephant #trampoline #physics")
        pinned = "Did you see the bounce that came out lower than the one before? Which number was it? \U0001F440"
        for txt in (title, desc, pinned):
            assert ";" not in txt
            assert "eleven" not in txt.lower() and "11" not in txt
        return dict(
            title=title, description=desc,
            tags=["elephant", "trampoline", "elephants can't jump", "which bounce", "springs", "physics", "physics simulation",
                  "prediction", "satisfying", "made with code", "simulation"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon simulation, nothing realistic.",
            answer=self.answer, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                f"elephant {M:.0f} kg, vertical motion, starts {DROP} m above the mat, trunk tip {REACH} m above her feet, apple 28 ft",
                f"{NS} springs of {K / 1000:.0f} kN/m, pre-stretch {PRE} m, massless mat strip {L} m from rim to feet, no stretch in the mat",
                f"legs bend {D} m in 0.16 s from touchdown and straighten in 0.18 s from the lowest point",
                f"mat returns {100 * ETA:.1f}% of the force on the way up, no air drag",
                f"{NR} rusty springs with snap tensions from one fixed random list between {RUST[0]:.0f} and {RUST[1]:.0f} N",
                "leg power is not realistic for a real elephant, stated in the description",
            ])
