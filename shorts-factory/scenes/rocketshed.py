"""ROCKET SHED (SCALE family, thrust against weight): how many toy rockets lift a garden shed?

A wooden garden shed (empty, door shut, nobody near it) stands on two cinder blocks on a lawn. Small toy model rockets are
strapped under its floor pointing down and are lit in growing batches. It is already shuddering on frame 0. As the thrust
grows the shed rattles, creaks, one side lifts off its block and slams back down, then the other side, harder each time.
Only when the total thrust beats the weight of the shed and of every rocket strapped to it does it lift off (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * lift-off when the total thrust is at least the total weight: n x T >= (M_shed + n x m_rocket) x g,
    so n = M_shed g / (T - m_rocket g);
  * each toy rocket flies on a standard C class motor: average thrust T = 4.8 N (8.8 N s of impulse over about 1.8 s,
    published C6 motor data), and a small model rocket with its motor weighs m_rocket = 50 g (lifting itself takes
    0.49 N of its thrust, leaving 4.31 N);
  * wooden garden shed 8 x 6 ft (2.4 x 1.8 m), M_shed = 180 kg (397 lb), g = 9.81 m/s2: weight 1,765.8 N;
  * rockets = 1,765.8 / (4.8 - 0.4905) = 409.7 -> ANSWER = 410.
Ideal case: every rocket gives its average thrust at the same moment with its nozzle pointing straight down
(so it pushes straight up), a burnt-out rocket is
swapped for a fresh one at once (a C motor burns for under 2 s), straps and wiring weigh nothing, and the exhaust pushing
off the ground adds nothing. The rockets on screen are thinned (1:1 up to 10, then log-scaled), the counter shows every
rocket burning at that moment. The tilts and slams before lift-off are for show, not part of the math. Deterministic,
the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G = 9.81
M_SHED = 180.0
THRUST = 4.8
M_ROCKET = 0.050
NET = THRUST - M_ROCKET * G
EXACT = M_SHED * G / NET
ANSWER = int(math.ceil(EXACT))
SHED_LB = M_SHED / 0.45359237
assert ANSWER == 410 and round(SHED_LB) == 397

T_REVEAL = 23.0
T_TOTAL = 24.0

S = 225.0                       # px per metre
CX = 455.0                      # shed front center on screen
GY = 1480.0                     # ground line (front)
BLOCK_H = 0.42                  # cinder block height, m
HX = 475.0
OX, OY = 0.45, -0.30            # oblique offset for the 1.8 m depth, metres on screen
ONE_TO_ONE = 10
ROWS, COLS = 4, 11
RL = 0.30                       # rocket length hanging under the floor, m
LURCHES = (-0.05, 1.9, 3.8, 5.4, 6.9, 8.4, 9.8, 11.1, 12.3, 13.4, 14.4, 15.4, 16.3, 17.2, 18.0, 18.8, 19.5, 20.2,
           20.9, 21.6, 22.25)
WOOD_HI, WOOD, WOOD_LO = hex_rgb("#E9B777"), hex_rgb("#C48447"), hex_rgb("#7A4A22")
ROOF_HI, ROOF, ROOF_LO = hex_rgb("#6F8F6A"), hex_rgb("#4A6646"), hex_rgb("#263824")
TRIM = hex_rgb("#F4EEDF")
BODY = (hex_rgb("#E8413A"), hex_rgb("#2F7BE0"), hex_rgb("#F2C230"), hex_rgb("#F6F6F6"), hex_rgb("#33B36B"))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (m - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgb(o, *c)
    return g


def rad(x, y, r, stops, fx=0.0, fy=0.0):
    g = cairo.RadialGradient(x + fx, y + fy, 0, x, y, r)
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


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def lift_shape(u):
    """0..1 tilt: rises, wobbles at the top, slams back (u = 0.70), small bounce after."""
    if u <= 0 or u >= 1.45:
        return 0.0
    if u < 0.25:
        return ease_out(u / 0.25, 2)
    if u < 0.55:
        return 1.0 - 0.12 * math.sin((u - 0.25) * 42.0) ** 2
    if u < 0.70:
        return 1.0 - ease_in((u - 0.55) / 0.15, 2)
    return 0.10 * math.exp(-(u - 0.70) / 0.12) * abs(math.sin((u - 0.70) * 30.0))


class Scene(ScaleScene):
    QUESTION = ("HOW MANY ROCKETS LIFT THE SHED?",)
    UNIT = ("ROCKET", "ROCKETS")
    WHY = ("THRUST MUST BEAT THE SHED AND THE ROCKETS",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 43
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        rng = np.random.default_rng(7)
        slots = []
        for r in range(ROWS):
            for j in range(COLS):
                x = -0.86 + 1.72 * j / (COLS - 1) + (0.086 if r % 2 else 0.0)
                if x > 0.9:
                    continue
                slots.append(dict(x=x, r=r, col=int(rng.integers(0, 5)), ph=TAU * rng.random(),
                                  key=abs(x) * 0.8 + 0.35 * r + 0.3 * rng.random()))
        order = sorted(range(len(slots)), key=lambda i: slots[i]["key"])
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for q, i in enumerate(order[prev:n]):
                slots[i]["ta"] = te + 0.03 * q
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.f = [0.30 + 0.62 * (i / (len(LURCHES) - 1)) ** 0.9 for i in range(len(LURCHES))]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        reac = []
        for i, t0 in enumerate(LURCHES):
            if 5.0 <= t0 <= 15.0:
                tt = np.linspace(t0, t0 + 1.2, 90)
                side = -1.0 if i % 2 else 1.0
                lx = -1.2 if side > 0 else 1.2                         # the corner that lifts
                pts = [self.to_scr(t, lx, -2.0) for t in tt]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                reac.append(round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1))
        self.reactions = reac
        self.stats = self.base_drama(
            shed_kg=M_SHED, shed_lb=round(SHED_LB, 1), shed_weight_N=round(M_SHED * G, 1), rocket_thrust_N=THRUST,
            rocket_kg=M_ROCKET, rocket_net_N=round(NET, 4), exact_rockets=round(EXACT, 2),
            pack_before_reveal_pct=round(100 * pre[-1] / EXACT, 1), rockets_drawn_max=self.m,
            tilts_s=list(LURCHES), tilt_fraction=[round(v, 2) for v in self.f], shed_reaction_px_5_to_15s=reac,
            note="answer = ceil(M_shed g / (T - m_rocket g)); rockets thinned on screen, counter exact")

    # ------------------------------------------------------------ motion
    def tilt(self, t):
        """(tilt angle, +: left side up, slam time since the last slam or -1, surge index)"""
        if t >= self.T_REV:
            return 0.0, -1.0, len(LURCHES) - 1
        a, slam, idx = 0.0, -1.0, 0
        for i, t0 in enumerate(LURCHES):
            if t0 < t:
                nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
                sp = max(1.0, 1.45 / max(0.5, nxt - t0))
                u = (t - t0) * sp
                side = -1.0 if i % 2 else 1.0
                a = side * 0.115 * self.f[i] * lift_shape(u)
                slam = (u - 0.70) / sp if u >= 0.70 else -1.0
                idx = i
        return a, slam, idx

    def pose(self, t):
        """tilt angle (rad), pivot local x, lift (m), jitter (px dx, dy)"""
        k = self.progress(t)
        d = t - self.T_REV
        amp = 1.2 + 4.5 * k * k
        if d < 0:
            a, slam, idx = self.tilt(t)
            if slam >= 0:
                amp += (4.0 + 8.0 * (idx + 1) / len(LURCHES)) * math.exp(-slam / 0.15)
            lift = 0.0
        else:
            a = 0.03 * math.sin(d * 9.0) * math.exp(-d / 0.5)
            lift = 0.36 * ease_in_out(clamp(d / 0.6)) + 0.04 * ease_out(clamp(d / 0.15), 2)
            amp = 6.0 * math.exp(-d / 0.4) + 2.0
        jx = amp * math.sin(t * 57.0) * 0.6
        jy = amp * math.cos(t * 43.0) * 0.5
        piv = 1.2 if a > 0 else -1.2
        return a, piv, lift, jx, jy

    def to_scr(self, t, lx, ly):
        a, piv, lift, jx, jy = self.pose(t)
        fy = GY - BLOCK_H * S
        px, py = CX + piv * S, fy
        dx, dy = (lx - piv) * S, ly * S
        c, s = math.cos(a), math.sin(a)
        return px + dx * c - dy * s + jx, py + dx * s + dy * c - lift * S + jy

    def shed_xform(self, ctx, t):
        a, piv, lift, jx, jy = self.pose(t)
        fy = GY - BLOCK_H * S
        ctx.translate(CX + piv * S + jx, fy - lift * S + jy)
        ctx.rotate(a)
        ctx.translate(-piv * S, 0)
        ctx.scale(S, S)

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        zoom = (1.0 + 0.10 * (1.0 - ease_out(clamp(t / 5.0), 2)) + 0.07 * k ** 2
                + 0.05 * (1 - ease_out(clamp(t / 0.6), 2)))
        if d > 0:
            zoom *= 1.0 + 0.08 * ease_in_out(clamp(d / 0.9))     # push in on the lift-off
        shake = 1.0 * k * k + (10.0 * math.exp(-d / 0.3) if d > 0 else 0.0)
        cx, cy = 470.0, 1480.0 - (880.0 * ease_in_out(clamp(d / 0.6)) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_sky(ctx, t, k)
        self.draw_yard(ctx, t, k)
        self.draw_glow_ground(ctx, t, k, d)
        self.draw_liftoff_ground(ctx, t, d)
        self.draw_blocks(ctx, back=True)
        self.draw_shed(ctx, t, k, d)
        self.draw_blocks(ctx, back=False)
        self.draw_smoke(ctx, t, k, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, HX, 1100, 900, (1.0, 0.92, 0.7), 0.35 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k):
        ctx.set_source(lin(0, 0, 0, GY - 160, ((0, mix(hex_rgb("#2F6FC9"), hex_rgb("#1E1A4A"), k)),
                                               (0.6, mix(hex_rgb("#86BDF0"), hex_rgb("#8A3F7E"), k)),
                                               (1, mix(hex_rgb("#E2F1FF"), hex_rgb("#FF9A5C"), k)))))
        ctx.rectangle(-300, -300, W + 600, GY + 300)
        ctx.fill()
        for i in range(30):                                                # stars come out as it gets late
            h1 = (i * 0.618034) % 1.0
            h2 = (i * 0.754877) % 1.0
            a = clamp((k - 0.45) * 2.0) * (0.5 + 0.5 * math.sin(t * 3 + i))
            if a > 0.02:
                ell(ctx, 40 + 1000 * h1, 560 + 420 * h2, 2.5, 2.5)
                ctx.set_source_rgba(1, 1, 0.9, 0.8 * a)
                ctx.fill()
        for i in range(5):                                                 # clouds drifting
            h1 = (i * 0.618034) % 1.0
            x = (h1 * 1500 + 10 * t * (0.6 + 0.4 * h1)) % 1500 - 220
            y = 620 + 320 * ((i * 0.381966 + 0.2) % 1.0)
            for ox, rr in ((-0.8, 0.7), (0.0, 1.0), (0.85, 0.75)):
                ell(ctx, x + ox * 110, y, rr * 110, rr * 40)
                ctx.set_source_rgba(1, 1, 1, 0.2 * (1 - 0.6 * k))
                ctx.fill()
        # wooden fence and a tree behind the yard
        fy = GY - 170
        ctx.move_to(-300, fy + 60)
        for xi in range(-300, W + 320, 30):
            ctx.line_to(xi, fy - 260 - 70 * (0.5 + 0.5 * math.sin(xi / 170.0 + 2.0)))
        ctx.line_to(W + 320, fy + 60)
        ctx.close_path()
        ctx.set_source_rgb(*mix(hex_rgb("#5E9A55"), hex_rgb("#2E3A40"), k))
        ctx.fill()
        for i in range(-3, 24):
            x = i * 52
            poly(ctx, ((x, fy + 60), (x, fy - 40), (x + 21, fy - 58), (x + 42, fy - 40), (x + 42, fy + 60)))
            ctx.set_source(lin(x, 0, x + 42, 0, ((0, mix(hex_rgb("#D9B07A"), hex_rgb("#6E5A58"), k)),
                                                 (1, mix(hex_rgb("#A87C4A"), hex_rgb("#4A3A40"), k)))))
            ctx.fill_preserve()
            ink(ctx, 2.5)

    def draw_yard(self, ctx, t, k):
        ctx.set_source(lin(0, GY - 110, 0, H + 200, ((0, mix(hex_rgb("#7CC260"), hex_rgb("#3E5A3A"), k)),
                                                     (1, mix(hex_rgb("#2F7A2A"), hex_rgb("#1A2A1E"), k)))))
        ctx.rectangle(-300, GY - 110, W + 600, H + 400)
        ctx.fill()
        for j in range(80):                                                # grass tufts
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            x, y = -80 + 1260 * h1, GY - 90 + 560 * h2
            for q in (-1, 0, 1):
                ctx.move_to(x + 4 * q, y)
                ctx.line_to(x + 8 * q + 2 * math.sin(t * 2 + j), y - 12 - 6 * h2)
            ctx.set_source_rgba(0.1, 0.3, 0.1, 0.45)
            ctx.set_line_width(2.5)
            ctx.stroke()
        # stepping stones toward the shed
        for j, (x, y, r) in enumerate(((330, GY + 140, 46), (260, GY + 250, 52), (190, GY + 380, 58))):
            ell(ctx, x, y, r, r * 0.38)
            ctx.set_source(lin(0, y - r * 0.38, 0, y + r * 0.38, ((0, hex_rgb("#D8D4CC")), (1, hex_rgb("#8E8A82")))))
            ctx.fill_preserve()
            ink(ctx, 2.5)

    def draw_glow_ground(self, ctx, t, k, d):
        """Scorched patch and the flame glow on the lawn under the shed."""
        a, piv, lift, jx, jy = self.pose(t)
        ell(ctx, CX + 0.25 * S, GY - 0.15 * S, 1.45 * S, 0.30 * S)
        ctx.set_source_rgba(0.12, 0.08, 0.05, 0.25 + 0.45 * k)
        ctx.fill()
        n = self.count(t)
        g = 0.15 + 0.55 * math.log(max(1, n)) / math.log(ANSWER)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, CX + 0.2 * S, GY - 0.1 * S, (0.8 + 0.9 * k) * S, (1.0, 0.6, 0.25), g * (0.85 + 0.15 * math.sin(t * 31)))
        ctx.restore()

    def draw_blocks(self, ctx, back):
        for x in (-1.05, 1.05):
            ox, oy = (OX * 0.75, OY * 0.75) if back else (0.0, 0.0)
            x0, y0 = CX + (x - 0.17 + ox) * S, GY + oy * S
            w, h = 0.34 * S, BLOCK_H * S
            sx, sy = 0.12 * S, -0.08 * S                                   # block top/side in the same oblique
            poly(ctx, ((x0 + w, y0), (x0 + w, y0 - h), (x0 + w + sx, y0 - h + sy), (x0 + w + sx, y0 + sy)))
            ctx.set_source_rgb(*hex_rgb("#7E8088") if not back else hex_rgb("#55575E"))
            ctx.fill_preserve()
            ink(ctx, 3)
            poly(ctx, ((x0, y0 - h), (x0 + sx, y0 - h + sy), (x0 + w + sx, y0 - h + sy), (x0 + w, y0 - h)))
            ctx.set_source_rgb(*hex_rgb("#C4C6CC") if not back else hex_rgb("#7A7C84"))
            ctx.fill_preserve()
            ink(ctx, 3)
            ctx.rectangle(x0, y0 - h, w, h)
            ctx.set_source(lin(x0, 0, x0 + w, 0, ((0, hex_rgb("#9A9CA4")), (0.4, hex_rgb("#B8BAC2")),
                                                   (1, hex_rgb("#80828A")))) if not back else
                           lin(x0, 0, x0 + w, 0, ((0, hex_rgb("#5A5C64")), (1, hex_rgb("#45474E")))))
            ctx.fill_preserve()
            ink(ctx, 3.5)
            for cx_ in (0.27, 0.73):                                       # the two holes of a cinder block
                ctx.rectangle(x0 + w * cx_ - w * 0.15, y0 - h * 0.72, w * 0.30, h * 0.44)
                ctx.set_source_rgba(0, 0, 0, 0.35)
                ctx.fill()

    # ------------------------------------------------------------ the shed (local metres, y down, origin front floor bottom center)
    def draw_shed(self, ctx, t, k, d):
        ctx.save()
        self.shed_xform(ctx, t)
        lw = 4.0 / S
        # rockets and flames under the floor: back rows first
        for r in reversed(range(ROWS)):
            self.draw_rocket_row(ctx, t, k, d, r)
        # floor slab: front edge and side
        poly(ctx, ((1.27, 0.0), (1.27, -0.12), (1.27 + OX, -0.12 + OY), (1.27 + OX, OY)))
        ctx.set_source_rgb(*WOOD_LO)
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.rectangle(-1.27, -0.12, 2.54, 0.12)
        ctx.set_source(lin(0, -0.12, 0, 0, ((0, WOOD), (1, WOOD_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # side wall
        poly(ctx, ((1.2, -0.12), (1.2, -2.0), (1.2 + OX, -2.0 + OY), (1.2 + OX, -0.12 + OY)))
        ctx.set_source(lin(1.2, 0, 1.2 + OX, 0, ((0, mix(WOOD, WOOD_LO, 0.55)), (1, mix(WOOD_LO, INK, 0.2)))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for q in range(1, 9):
            yy = -0.12 - 1.88 * q / 9
            ctx.move_to(1.2, yy)
            ctx.line_to(1.2 + OX, yy + OY)
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.set_line_width(lw * 0.5)
        ctx.stroke()
        # front wall (vertical planks) and gable
        poly(ctx, ((-1.2, -0.12), (-1.2, -2.0), (0.0, -2.62), (1.2, -2.0), (1.2, -0.12)))
        ctx.set_source(lin(-1.2, 0, 1.2, 0, ((0, WOOD_HI), (0.45, WOOD), (1, mix(WOOD, WOOD_LO, 0.4)))))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        for q in range(1, 12):
            xx = -1.2 + 2.4 * q / 12
            ctx.move_to(xx, -0.12)
            ctx.line_to(xx, -2.7)
        ctx.set_source_rgba(*WOOD_LO, 0.55)
        ctx.set_line_width(lw * 0.6)
        ctx.stroke()
        for q in range(14):                                                # wood grain flecks
            h1 = (q * 0.618034) % 1.0
            h2 = (q * 0.754877) % 1.0
            ell(ctx, -1.1 + 2.2 * h1, -0.3 - 1.9 * h2, 0.05, 0.012)
            ctx.set_source_rgba(*WOOD_LO, 0.35)
            ctx.fill()
        ctx.restore()
        poly(ctx, ((-1.2, -0.12), (-1.2, -2.0), (0.0, -2.62), (1.2, -2.0), (1.2, -0.12)))
        ink(ctx, lw)
        # door: rattles in its frame
        a, piv, lift, jx, jy = self.pose(t)
        rat = 0.008 * math.sin(t * 71.0) * (0.3 + k)
        ctx.rectangle(-0.47, -1.85, 0.94, 1.73)
        ctx.set_source_rgb(*mix(WOOD_LO, INK, 0.45))
        ctx.fill()
        ctx.save()
        ctx.translate(rat, 0)
        ctx.rectangle(-0.44, -1.82, 0.88, 1.70)
        ctx.set_source(lin(-0.44, 0, 0.44, 0, ((0, hex_rgb("#5E9AD6")), (0.5, hex_rgb("#3E7CC0")),
                                               (1, hex_rgb("#245A94")))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.9)
        poly(ctx, ((-0.40, -0.30), (0.40, -1.55), (0.40, -1.40), (-0.40, -0.15)))   # Z brace
        ctx.set_source_rgba(1, 1, 1, 0.22)
        ctx.fill()
        for yy in (-1.55, -0.30):
            ctx.rectangle(-0.40, yy - 0.06, 0.80, 0.12)
            ctx.set_source_rgba(1, 1, 1, 0.18)
            ctx.fill()
        ell(ctx, 0.30, -0.95, 0.04, 0.04)
        ctx.set_source_rgb(*hex_rgb("#F2D27A"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.6)
        ctx.restore()
        # little window with flower box
        ctx.rectangle(-1.05, -1.62, 0.42, 0.42)
        ctx.set_source(lin(-1.05, -1.62, -0.63, -1.2, ((0, hex_rgb("#E8F6FF")), (0.5, hex_rgb("#8EC2EE")),
                                                       (1, hex_rgb("#3A5F94")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*TRIM)
        ctx.set_line_width(0.05)
        ctx.stroke()
        ctx.move_to(-0.84, -1.62)
        ctx.line_to(-0.84, -1.2)
        ctx.move_to(-1.05, -1.41)
        ctx.line_to(-0.63, -1.41)
        ctx.set_source_rgb(*TRIM)
        ctx.set_line_width(0.03)
        ctx.stroke()
        ctx.rectangle(-1.09, -1.20, 0.50, 0.10)
        ctx.set_source_rgb(*hex_rgb("#8E5A2E"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.7)
        for q, col in enumerate(("#FF6FA0", "#FFD23D", "#FF6FA0", "#FFFFFF")):
            ell(ctx, -1.03 + 0.13 * q, -1.24, 0.04, 0.04)
            ctx.set_source_rgb(*hex_rgb(col))
            ctx.fill()
        # roof: left slope, then right slope (receding), then the front fascia boards
        o = (OX, OY)
        L, P, Rr = (-1.38, -1.93), (0.0, -2.74), (1.38, -1.93)
        poly(ctx, (L, P, (P[0] + o[0], P[1] + o[1]), (L[0] + o[0], L[1] + o[1])))
        ctx.set_source(lin(0, P[1] + o[1], 0, L[1], ((0, ROOF_HI), (1, ROOF))))
        ctx.fill_preserve()
        ink(ctx, lw)
        poly(ctx, (P, Rr, (Rr[0] + o[0], Rr[1] + o[1]), (P[0] + o[0], P[1] + o[1])))
        ctx.set_source(lin(0, P[1], 0, Rr[1] + o[1], ((0, ROOF), (1, ROOF_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for q in range(1, 5):                                              # shingle rows on the right slope
            u = q / 5
            a0 = (lerp(P[0], Rr[0], u), lerp(P[1], Rr[1], u))
            ctx.move_to(*a0)
            ctx.line_to(a0[0] + o[0], a0[1] + o[1])
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.set_line_width(lw * 0.6)
        ctx.stroke()
        for (ax_, ay_), (bx_, by_) in ((L, P), (P, Rr)):
            ctx.move_to(ax_, ay_)
            ctx.line_to(bx_, by_)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.13)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*TRIM)
            ctx.set_line_width(0.08)
            ctx.stroke()
        ctx.restore()

    def draw_rocket_row(self, ctx, t, k, d, r):
        ox, oy = 0.075 * r, -0.03 * r
        dark = 0.12 * r
        n = self.count(t)
        for sl in self.slots:
            if sl["r"] != r or t < sl["ta"]:
                continue
            age = t - sl["ta"]
            x = sl["x"] + ox
            top = 0.02 + oy
            bot = top + RL
            pop = ease_out_back(clamp(age / 0.2)) if sl["ta"] > 0 else 1.0
            # flame first (it is behind the rocket body's fins visually only at the nozzle)
            fl = (0.10 + 0.07 * k + 0.05 * math.sin(t * 40 + sl["ph"]) ** 2) * pop
            if d > 0:
                fl *= 1.0 + 1.2 * ease_out(clamp(d / 0.4), 2)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, x, bot + fl * 0.5, 0.10 + 0.6 * fl, (1.0, 0.55, 0.2), 0.35 - 0.05 * r)
            ctx.restore()
            ctx.move_to(x - 0.033, bot)
            ctx.curve_to(x - 0.045, bot + fl * 0.5, x - 0.012, bot + fl * 0.85, x, bot + fl)
            ctx.curve_to(x + 0.012, bot + fl * 0.85, x + 0.045, bot + fl * 0.5, x + 0.033, bot)
            ctx.close_path()
            ctx.set_source(lin(0, bot, 0, bot + fl, ((0, (1, 1, 0.9)), (0.35, (1.0, 0.85, 0.3)), (1, (1.0, 0.35, 0.1)))))
            ctx.fill()
            # body
            col = mix(BODY[sl["col"]], INK, dark)
            ctx.rectangle(x - 0.006, top - 0.03, 0.012, 0.03)                # strap bracket up to the floor
            ctx.set_source_rgb(*mix(hex_rgb("#2B2B30"), INK, dark))
            ctx.fill()
            ctx.save()
            ctx.translate(x, top)
            ctx.scale(1.5, 1.5 * pop)                                     # drawn 1.5x: L is the length in these units
            L = RL / 1.5
            ctx.rectangle(-0.024, 0.03, 0.048, L - 0.05)
            ctx.set_source(lin(-0.024, 0, 0.024, 0, ((0, mix(col, (1, 1, 1), 0.45)), (0.4, col), (1, mix(col, INK, 0.4)))))
            ctx.fill_preserve()
            ink(ctx, 2.2 / S)
            poly(ctx, ((-0.024, 0.03), (0.0, -0.01), (0.024, 0.03)))     # nose cone strapped to the floor
            ctx.set_source_rgb(*mix(hex_rgb("#F4F4F4"), INK, dark))
            ctx.fill_preserve()
            ink(ctx, 2.0 / S)
            ctx.rectangle(-0.024, 0.075, 0.048, 0.025)                    # strap band
            ctx.set_source_rgb(*mix(hex_rgb("#2B2B30"), INK, dark))
            ctx.fill()
            for sx in (-1, 1):                                             # fins at the nozzle end
                poly(ctx, ((sx * 0.024, L - 0.08), (sx * 0.058, L - 0.002), (sx * 0.024, L - 0.02)))
                ctx.set_source_rgb(*mix(hex_rgb("#F4F4F4") if sl["col"] != 3 else hex_rgb("#E8413A"), INK, dark))
                ctx.fill_preserve()
                ink(ctx, 2.0 / S)
            ctx.rectangle(-0.014, L - 0.02, 0.028, 0.02)                  # nozzle
            ctx.set_source_rgb(*hex_rgb("#3A3A40"))
            ctx.fill()
            ctx.restore()

    def draw_liftoff_ground(self, ctx, t, d):
        """At lift-off: the shed's shadow stays on the lawn and fades as the gap opens, and a dust ring blows out."""
        if d <= 0:
            return
        a, piv, lift, jx, jy = self.pose(t)
        ell(ctx, CX + 0.22 * S, GY - 0.12 * S, (1.35 - 0.15 * lift) * S, (0.22 - 0.04 * lift) * S)
        ctx.set_source_rgba(0, 0, 0, 0.45 * (1.0 - 0.5 * clamp(lift / 0.45)))
        ctx.fill()
        u = clamp(d / 0.85)
        for q, (w_, al) in enumerate(((0.30, 0.35), (0.16, 0.55))):
            ell(ctx, CX + 0.22 * S, GY - 0.10 * S, (1.3 + 1.6 * ease_out(u, 2)) * S, (0.25 + 0.30 * ease_out(u, 2)) * S)
            ctx.set_source_rgba(0.86, 0.80, 0.70, al * (1.0 - u))
            ctx.set_line_width(w_ * S * (1.0 - 0.5 * u))
            ctx.stroke()

    def draw_smoke(self, ctx, t, k, d):
        """Smoke billowing out to both sides from under the shed, thicker as more rockets burn."""
        n = self.count(t)
        dens = math.log(max(1, n)) / math.log(ANSWER)
        npuff = int(8 + 46 * dens) + (20 if d > 0 else 0)
        for j in range(npuff):
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            life = 1.6 + 0.8 * h2
            u = ((t + h1 * life) / life) % 1.0
            side = -1 if j % 2 else 1
            x = CX + 0.2 * S + side * (0.5 + 2.0 * u * (0.6 + 0.6 * h1)) * S
            y = GY - 0.05 * S - (0.25 + 1.2 * u * u * (0.5 + h2)) * S
            if d > 0:
                y += 0.0
            rr = (0.12 + 0.45 * u) * S * (0.6 + 0.5 * h2)
            a = (0.55 * (1 - u) * min(1.0, u * 6)) * (0.5 + 0.5 * dens)
            ctx.set_source(rad(x, y, rr, ((0, mix((0.95, 0.94, 0.92), (0.6, 0.55, 0.6), k)),
                                         (1, mix((0.8, 0.8, 0.8), (0.4, 0.36, 0.42), k))), -0.3 * rr, -0.3 * rr))
            ctx.save()
            ell(ctx, x, y, rr, rr * 0.8)
            ctx.clip()
            ctx.paint_with_alpha(a)
            ctx.restore()

    # ------------------------------------------------------------ text
    QY = 262.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 820.0, 84.0)
            font.draw(ctx, self.QUESTION[0], HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=13,
                      shadow=7)
        if d > 0.0:                                                        # end card: a banner slides in from the left
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sz = self._fit(font, self.WHY, 760.0, 66.0)
            w = font.width(self.WHY[0], sz) + 64
            hh = font.cap_height * sz + 44
            x = HX - (1.0 - ease_out_back(clamp(d / 0.28))) * 700.0
            ctx.save()
            ctx.translate(x, self.QY - font.cap_height * sz / 2)
            rounded_rect(ctx, -w / 2, -hh / 2 + 6, w, hh, hh / 2)
            ctx.set_source_rgba(0, 0, 0, 0.35 * a)
            ctx.fill()
            rounded_rect(ctx, -w / 2, -hh / 2, w, hh, hh / 2)
            ctx.set_source_rgba(0.06, 0.09, 0.22, 0.92 * a)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.45, 0.9, 1.0, a)
            ctx.set_line_width(5)
            ctx.stroke()
            font.draw(ctx, self.WHY[0], 0, font.cap_height * sz / 2, sz, hex_rgb("#8EF0FF"), anchor="c", alpha=a)
            ctx.restore()

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.05 + 0.07 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, hex_rgb("#FFC23D"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(HX, 415)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 130, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 58, 44, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 5)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        hits = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=31, gain=0.45)
        # the rocket roar: louder and brighter as more rockets burn
        tt = np.arange(n) / sr
        cnt = np.array([self.count_f(x) for x in np.arange(0, self.dur, 0.01)])
        env = np.interp(tt, np.arange(len(cnt)) * 0.01, np.log(np.maximum(1.0, cnt)) / math.log(ANSWER))
        roar = au.noise(rng, self.dur, 300, 2600) * (0.12 + 0.88 * env) * (1.0 + 0.15 * np.sin(TAU * 13.0 * tt))
        roar *= tt < T_REVEAL - 0.35
        fx[:n, 0] += 0.20 * roar
        fx[:n, 1] += 0.20 * roar
        for i, te in enumerate(self.ev_t[:-1]):                        # each batch lights with a whoosh
            k = self.progress(te)
            if te > T_REVEAL - 0.4:
                continue
            wh = au.swept_noise(rng, 0.28, 700, 4500) * np.minimum(1, np.arange(int(0.28 * sr)) / (0.02 * sr))
            wh *= np.exp(-np.arange(len(wh)) / sr / 0.12)
            au.place(hits, wh, te, 0.10 + 0.14 * k, rng.uniform(-0.5, 0.5))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.2), te,
                         0.07 + 0.06 * k, 0.1)
        duck = np.ones(n + tail)
        duck2 = np.ones(n + tail)
        for i, t0 in enumerate(LURCHES):                                # creak as a side lifts, slam back down
            k = (i + 1) / len(LURCHES)
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.45 / max(0.5, nxt - t0))
            ts = max(0.0, t0)
            au.place(fx, au.glide(140 + 30 * k, 230 + 80 * k, 0.40, decay=0.3, harm=0.95), ts + 0.04, 0.08 + 0.12 * k,
                     -0.3 if i % 2 else 0.3)
            au.place(fx, au.glide(420, 300, 0.25, decay=0.15, harm=0.8), ts + 0.20 / sp, 0.04 + 0.06 * k, 0.0)
            tc = t0 + 0.70 / sp
            au.place(hits, au.boom(rng, 0.45, 150.0, 60.0), tc, 0.25 + 0.40 * k, 0.3 if i % 2 else -0.3)
            knock = au.noise(rng, 0.12, 300, 2500) * np.exp(-np.arange(int(0.12 * sr)) / sr / 0.03)
            au.place(hits, knock, tc, 0.20 + 0.25 * k, 0.0)
            au.place(hits, au.marimba(au.hz(self.ROOT - 5), 0.3), tc, 0.10 + 0.1 * k, 0.0)
            i0, i1 = int((tc - 0.16) * sr), int(tc * sr)
            if i0 > 0:
                for dd in (duck, duck2):
                    dd[i0:i1] = np.minimum(dd[i0:i1], 0.03 + 0.97 * np.cos(np.linspace(0, np.pi / 2, i1 - i0)) ** 1)
                duck[i1:i1 + int(0.3 * sr)] = np.minimum(duck[i1:i1 + int(0.3 * sr)],
                                                         np.linspace(0.03, 1.0, int(0.3 * sr)))
            j0, j1 = int((ts - 0.14) * sr), int(ts * sr)                 # a short hush, then the wood cracks
            if j0 > 0 and i:
                for dd in (duck, duck2):
                    dd[j0:j1] = np.minimum(dd[j0:j1], 0.04 + 0.96 * np.cos(np.linspace(0, np.pi / 2, j1 - j0)))
                duck[j1:j1 + int(0.2 * sr)] = np.minimum(duck[j1:j1 + int(0.2 * sr)],
                                                         np.linspace(0.04, 1.0, int(0.2 * sr)))
                crack = au.noise(rng, 0.08, 1200, 6000) * np.exp(-np.arange(int(0.08 * sr)) / sr / 0.015)
                au.place(hits, crack, ts, 0.30 + 0.25 * k, 0.3 if i % 2 else -0.3)
        T = T_REVEAL
        swell = au.swept_noise(rng, 1.2, 250, 3500) * np.minimum(1, np.arange(int(1.2 * sr)) / (0.05 * sr))
        swell *= np.exp(-np.arange(len(swell)) / sr / 0.6)
        au.place(fx, swell, T, 0.45)
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.0), T + 0.04 * j, 0.17, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.3), self.T_TOTAL - 0.5 + 0.1 * j, 0.09)
        mix_ = ((au.reverb(fx, rng, decay=1.0, wet=0.12) + bed) * duck[:, None]
                + au.reverb(hits, rng, decay=0.6, wet=0.08) * duck2[:, None])
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Guess How Many Toy Rockets It Takes to Lift a Shed"
        assert len(title) <= 60
        desc = (
            "Over or under 300 rockets? Comment your number \U0001F447\n"
            "Small toy model rockets are strapped under an empty wooden garden shed, nozzles pointing down, and lit "
            "in bigger and bigger batches. The shed lifts off only when the total thrust beats the total weight, and "
            "the rockets have to lift themselves too. Rockets needed = shed weight / (thrust per rocket - weight per "
            "rocket). Model: an 8 by 6 ft (2.4 x 1.8 m) wooden shed of 180 kg (397 lb), g = 9.81 m/s2, so it weighs "
            "about 1,766 N. Each rocket flies on a standard C class motor with an average thrust of 4.8 N (1.08 lbf), "
            "8.8 N s of impulse over about 1.8 seconds, and a small model rocket with its motor weighs 50 g, which "
            "uses up 0.49 N of its own thrust and leaves 4.31 N for the shed. Ideal case: every rocket gives its "
            "average thrust at the same moment with its nozzle pointing straight down, so it pushes straight up, "
            "burnt out rockets are swapped for fresh "
            "ones instantly (a C motor burns for under 2 seconds), the straps weigh nothing and the blast bouncing "
            "off the ground adds nothing. The counter shows how many rockets are burning at that moment. The tilts "
            "and slams before lift-off are for show, not part of the math. At exactly that many rockets the shed "
            "would barely creep up, so the lift at the end is sped up for show. The picture shows a sample of the "
            "rockets, the counter has every one. Cartoon only, nobody is in or near the shed. Do not try this.\n"
            "New How Many? every day. Tomorrow: TOMORROW_PLACEHOLDER\n"
            "Coded simulation, no footage, samples or stock media.")
        pinned = "More or fewer than 300 rockets? Drop your guess \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt
        return dict(
            title=title, description=desc,
            tags=["rockets", "model rockets", "garden shed", "how many rockets", "thrust", "physics",
                  "rocket science", "physics simulation", "prediction", "made with code", "simulation",
                  "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of a garden shed and toy rockets, nothing "
                                              "realistic that could be mistaken for a real event.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "lift-off when n T >= (M_shed + n m_rocket) g, so n = M_shed g / (T - m_rocket g)",
                "C class motor average thrust T = 4.8 N (8.8 N s over about 1.8 s, published C6 motor data)",
                "toy model rocket with its motor m_rocket = 50 g: net 4.8 - 0.4905 = 4.3095 N each",
                "wooden garden shed 8 x 6 ft, 180 kg (397 lb), g = 9.81 m/s2: weight 1,765.8 N",
                f"rockets = 1,765.8 / 4.3095 = {EXACT:.1f}, rounded up",
                "all rockets at average thrust at once, nozzles pointing straight down so each pushes straight up, "
                "burnt out ones swapped instantly, "
                "straps weigh nothing, no ground effect",
                "the tilts and slams before lift-off are for show, not part of the math",
                "at exactly the answer the net force is tiny, the lift at the reveal is sped up for show",
            ],
        )
