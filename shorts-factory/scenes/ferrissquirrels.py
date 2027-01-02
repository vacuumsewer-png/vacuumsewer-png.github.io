"""FERRIS SQUIRRELS (SCALE family, torque against a seized brake): how many squirrels turn a stuck Ferris wheel?

A giant fairground Ferris wheel (30 m across, 16 gondolas, nobody on it) has stopped with its drum brake partly seized.
Squirrels stream across the fairground, climb the right-hand support leg, run out along a spoke and pile into the
gondolas on the right side, one gondola at a time. It is already straining on frame 0: the wheel creaks, a gondola sways,
squirrels stream in. Every surge creaks the wheel a few degrees forward, the brake catches with a shower of sparks and
it rocks back, the gondolas swing. Only when the squirrels' torque about the hub beats the brake's holding torque plus
the wheel's own out-of-balance does it roll (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * the wheel turns when the squirrels' torque about the hub is at least the brake's static holding torque plus the
    out-of-balance torque of the wheel: sum(n_i x m x g x R x cos(angle_i)) >= T_brake + T_imbalance;
  * a gondola hangs from a pin on the rim, so its load acts straight down through the pin: its lever arm is the
    horizontal distance from the hub to the pin, R x cos(angle);
  * wheel diameter 30 m (R = 15 m), 16 gondolas 22.5 degrees apart, the other gondolas empty and balanced;
  * squirrel m = 0.5 kg (a large gray squirrel), g = 9.81 m/s2: 4.905 N each, 73.6 N m at the 3 o'clock gondola;
  * each gondola takes squirrels up to its 480 kg load rating (six 80 kg riders): 960 squirrels per gondola;
  * squirrels fill the right side outward from 3 o'clock: 0, +22.5, -22.5, +45, -45, +67.5, -67.5 degrees, so each
    later gondola sits closer to the top or bottom and adds less torque (full gondola: 70.6, 65.3, 65.3, 49.9, 49.9,
    27.0, 27.0 kN m);
  * partly seized drum brake holding torque T_brake = 300 kN m (model value);
  * out-of-balance: a 300 kg sandbag test load left in the 9 o'clock gondola, 300 x 9.81 x 15 = 44.1 kN m against;
  * torque needed 344,145 N m: six full gondolas give 328,060 N m, the last 16,085 N m comes from the 7th gondola at
    28.16 N m per squirrel = 571.3 -> 572, ANSWER = 6 x 960 + 572 = 6,332.
Ideal case: the squirrels sit still in the gondolas, the brake's static torque already includes the bearing friction,
the wheel itself is balanced apart from the sandbags, and the squirrels on the leg and the spoke count for nothing. The
squirrels in the gondolas and on the leg are thinned on screen, the counter shows every squirrel in the gondolas. The
creaks, rock-backs and swings before the answer are for show, not part of the math. At exactly the answer the wheel
would only just start to creep, so the roll at the end is sped up for show. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G = 9.81
R_M = 15.0
N_GOND = 16
STEP = 360.0 / N_GOND
M_SQ = 0.5
W_SQ = M_SQ * G
LOAD = 480.0
CAP = int(LOAD / M_SQ)
T_BRAKE = 300_000.0
M_BAG = 300.0
T_IMB = M_BAG * G * R_M
T_NEED = T_BRAKE + T_IMB
FILL_ORDER = (0, 1, 15, 2, 14, 3, 13)                 # gondola index, angle = index x 22.5 deg (3 o'clock = 0)
BAG_GOND = 8                                          # 9 o'clock
ARMS = [R_M * math.cos(math.radians(i * STEP)) for i in FILL_ORDER]


def torque_of(n):
    """Torque (N m) of n squirrels filling the gondolas in FILL_ORDER, CAP per gondola."""
    tq, left = 0.0, n
    for a in ARMS:
        k = min(CAP, left)
        tq += k * W_SQ * a
        left -= k
        if left <= 0:
            break
    return tq


def solve():
    n, rem = 0, T_NEED
    for a in ARMS:
        full = CAP * W_SQ * a
        if full < rem:
            rem -= full
            n += CAP
        else:
            return n + int(math.ceil(rem / (W_SQ * a))), rem / (W_SQ * a)
    raise ValueError("not enough gondolas")


ANSWER, LAST_EXACT = solve()
assert ANSWER == 6332 and CAP == 960
assert torque_of(ANSWER) >= T_NEED > torque_of(ANSWER - 1)

T_REVEAL = 22.8
T_TOTAL = 24.0

CX, CY = 475.0, 1015.0              # hub on screen
RP = 368.0                          # rim radius on screen (15 m)
GY = 1508.0                         # ground line
HX = 475.0
BACK = (16.0, -12.0)                # oblique offset of the back rim
LURCHES = (-0.05, 1.9, 3.8, 5.4, 6.9, 8.4, 9.8, 11.1, 12.3, 13.4, 14.4, 15.4, 16.3, 17.2, 18.0, 18.8, 19.6, 20.4,
           21.5)
NEAR = len(LURCHES) - 1             # the last surge is the near-turn that slips back
BOLTS = (6, 10, 14, 17)             # surges that pop a bolt off the brake drum
PHI_END = 45.0                      # degrees rolled by the end (two gondola steps, so the loop lines up)
GCOL = ((hex_rgb("#E8413A"), hex_rgb("#FF8A7A")), (hex_rgb("#F2B630"), hex_rgb("#FFE08A")))
FUR, FUR_HI, FUR_LO = hex_rgb("#C7682E"), hex_rgb("#F0A060"), hex_rgb("#7E3A16")
STEEL_HI, STEEL, STEEL_LO = hex_rgb("#F4F6FA"), hex_rgb("#C9CED8"), hex_rgb("#7D8594")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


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


def hsh(i, k=0.618034):
    return (i * k + 0.137) % 1.0


def lurch_shape(u):
    """Creak forward, shudder against the brake, the brake catches (u = 0.52) and it rocks back past rest."""
    if u <= 0 or u >= 1.6:
        return 0.0
    if u < 0.28:
        return ease_out(u / 0.28, 2)
    if u < 0.52:
        return 1.0 - 0.10 * math.sin((u - 0.28) * 40.0) ** 2
    if u < 0.66:
        return 1.0 - 1.35 * ease_in((u - 0.52) / 0.14, 2)
    return -0.35 * math.exp(-(u - 0.66) / 0.15) * math.cos((u - 0.66) * 22.0)


def squirrel(ctx, x, y, s, ang=0.0, face=1.0, ph=0.0, dark=0.0):
    """Side-view squirrel, feet at (x, y), s = body length in px, facing +x when face = 1."""
    fur, hi, lo = mix(FUR, INK, dark), mix(FUR_HI, INK, dark), mix(FUR_LO, INK, dark)
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(ang)
    ctx.scale(face * s, s)
    lw = 1.0 / s
    wag = 0.08 * math.sin(ph * 2.0)
    ctx.move_to(-0.22, -0.30)                                           # bushy tail, curled up over the back
    ctx.curve_to(-0.78, -0.28, -0.86 + wag, -0.95, -0.38 + wag, -1.02)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(0.36)
    ctx.stroke_preserve()
    ctx.set_source_rgb(*fur)
    ctx.set_line_width(0.27)
    ctx.stroke_preserve()
    ctx.set_source_rgba(*hi, 0.8)
    ctx.set_line_width(0.09)
    ctx.stroke()
    st = 0.07 * math.sin(ph * 3.0)
    for lx in (-0.16 + st, 0.18 - st):                                  # legs
        ell(ctx, lx, -0.06, 0.07, 0.07)
        ctx.set_source_rgb(*lo)
        ctx.fill_preserve()
        ink(ctx, 2.0 * lw)
    ell(ctx, 0.0, -0.28, 0.32, 0.19, -0.25)                             # body
    ctx.set_source(lin(0, -0.47, 0, -0.09, ((0, hi), (0.5, fur), (1, lo))))
    ctx.fill_preserve()
    ink(ctx, 2.4 * lw)
    ell(ctx, 0.10, -0.22, 0.13, 0.08, -0.25)                            # cream belly
    ctx.set_source_rgba(1.0, 0.93, 0.80, 0.85 * (1 - dark))
    ctx.fill()
    ell(ctx, 0.34, -0.50, 0.16, 0.14)                                   # head
    ctx.set_source(rad(0.34, -0.50, 0.17, ((0, hi), (1, fur)), -0.05, -0.05))
    ctx.fill_preserve()
    ink(ctx, 2.2 * lw)
    poly(ctx, ((0.26, -0.60), (0.24, -0.76), (0.35, -0.63)))            # ear
    ctx.set_source_rgb(*fur)
    ctx.fill_preserve()
    ink(ctx, 1.8 * lw)
    ell(ctx, 0.39, -0.53, 0.035, 0.035)                                 # eye
    ctx.set_source_rgb(*INK)
    ctx.fill()
    ell(ctx, 0.50, -0.48, 0.03, 0.025)                                  # nose
    ctx.fill()
    ctx.restore()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY SQUIRRELS TURN THE WHEEL?",)
    UNIT = ("SQUIRREL", "SQUIRRELS")
    WHY = ("WEIGHT FAR FROM THE HUB", "BEAT THE BRAKE AND THE SANDBAG")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 46
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        self.f = [0.0 + 1.0 * (i / (len(LURCHES) - 2)) ** 0.9 for i in range(len(LURCHES))]
        self.amp = [2.5 + 6.5 * min(1.0, v) for v in self.f]
        self.amp[NEAR] = 14.0
        # gondola swing: one damped pendulum driven by the wheel's angular acceleration (scaled per gondola later)
        dt = 1.0 / 240.0
        ts = np.arange(0.0, T_TOTAL + 0.5, dt)
        ph = np.array([self.phi_base(x) for x in ts])
        acc = np.gradient(np.gradient(ph, dt), dt)
        w0, z = TAU / 1.5, 0.10
        p, v, out = 0.0, 0.0, np.zeros(len(ts))
        for i in range(len(ts)):
            a = -w0 * w0 * p - 2 * z * w0 * v - acc[i]
            v += a * dt
            p += v * dt
            out[i] = p
        pre = np.abs(out[ts < T_REVEAL]).max()
        self.sw_t, self.sw = ts, out * (0.22 / max(1e-9, pre))
        pre_c = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        reac = []
        for i, t0 in enumerate(LURCHES):
            if 5.0 <= t0 <= 15.0:
                reac.append(round(math.radians(self.amp[i]) * RP, 1))
        self.stats = self.base_drama(
            wheel_diameter_m=2 * R_M, squirrel_kg=M_SQ, gondola_capacity=CAP, brake_torque_Nm=T_BRAKE,
            imbalance_torque_Nm=round(T_IMB, 1), torque_needed_Nm=round(T_NEED, 1),
            full_gondola_torque_Nm=[round(CAP * W_SQ * a, 1) for a in ARMS], last_gondola_exact=round(LAST_EXACT, 2),
            torque_before_reveal_pct=round(100 * torque_of(pre_c[-1]) / T_NEED, 1),
            surges_s=list(LURCHES), surge_deg=[round(v, 2) for v in self.amp], rim_reaction_px_5_to_15s=reac,
            note="answer = fewest squirrels whose torque sum(m g R cos(angle)) beats brake + imbalance, counter exact")

    # ------------------------------------------------------------ motion
    def lurch(self, t):
        """(angle in degrees, time since the brake caught or -1, surge index)"""
        a, catch, idx = 0.0, -1.0, 0
        for i, t0 in enumerate(LURCHES):
            if t0 < t:
                nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
                sp = max(1.0, 1.6 / max(0.5, nxt - t0))
                if i == NEAR:
                    sp = 1.6 / (self.T_REV - 0.15 - t0)
                u = (t - t0) * sp
                a = self.amp[i] * lurch_shape(u)
                catch = (u - 0.52) / sp if u >= 0.52 else -1.0
                idx = i
        return a, catch, idx

    def phi_base(self, t):
        if t < self.T_REV:
            return math.radians(self.lurch(t)[0])
        d = t - self.T_REV
        return math.radians(PHI_END / (self.T_TOTAL - 0.05 - self.T_REV) ** 1.6 * d ** 1.6)

    def phi(self, t):
        k = self.progress(t)
        jit = math.radians(0.12 + 0.35 * k) * math.sin(t * 47.0) * (1.0 if t < self.T_REV else 0.3)
        return self.phi_base(t) + jit

    def swing(self, t):
        return float(np.interp(t, self.sw_t, self.sw))

    def fills(self, t):
        """per fill slot: squirrels in that gondola"""
        n, out = self.count(t), []
        for _ in FILL_ORDER:
            k = min(CAP, n)
            out.append(k)
            n -= k
        return out

    def target(self, t):
        fl = self.fills(t)
        for j, v in enumerate(fl):
            if v < CAP:
                return j
        return len(FILL_ORDER) - 1

    def pivot(self, i, phi):
        th = math.radians(i * STEP) - phi
        return CX + RP * math.cos(th), CY - RP * math.sin(th), th

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        zoom = (1.0 + 0.05 * (1.0 - ease_out(clamp(t / 5.0), 2)) + 0.06 * k ** 2
                + 0.03 * (1 - ease_out(clamp(t / 0.6), 2)))
        if d > 0:
            zoom *= 1.0 + 0.05 * ease_in_out(clamp(d / 0.9))
        _, catch, idx = self.lurch(t) if d < 0 else (0, -1, 0)
        shake = 1.2 * k * k
        if catch >= 0:
            shake += (2.0 + 6.0 * self.f[idx]) * math.exp(-catch / 0.12)
        if d > 0:
            shake += 9.0 * math.exp(-d / 0.3)
        fx, fy = CX, CY + 60
        ctx.save()
        ctx.translate(fx + shake * math.sin(t * 53.0), fy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-fx, -fy)
        phi = self.phi(t)
        self.draw_sky(ctx, t, k)
        self.draw_fair(ctx, t, k)
        self.draw_ground(ctx, t, k)
        self.draw_legs(ctx, back=True, k=k)
        self.draw_wheel(ctx, t, k, d, phi, back=True)
        self.draw_wheel(ctx, t, k, d, phi, back=False)
        self.draw_legs(ctx, back=False, k=k)
        self.draw_gondolas(ctx, t, k, d, phi)
        self.draw_hub(ctx, t, k, d, phi)
        self.draw_stream(ctx, t, k, d, phi)
        self.draw_sparks(ctx, t, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, CX, CY, 900, (1.0, 0.92, 0.7), 0.35 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k):
        ctx.set_source(lin(0, 0, 0, GY - 100, ((0, mix(hex_rgb("#3A78CF"), hex_rgb("#151640"), k)),
                                               (0.6, mix(hex_rgb("#8FC3F0"), hex_rgb("#7A3C7E"), k)),
                                               (1, mix(hex_rgb("#F0F6FF"), hex_rgb("#FF9A5C"), k)))))
        ctx.rectangle(-300, -300, W + 600, GY + 300)
        ctx.fill()
        for i in range(34):                                                # stars come out as it gets late
            a = clamp((k - 0.4) * 2.0) * (0.5 + 0.5 * math.sin(t * 3 + i))
            if a > 0.02:
                ell(ctx, 30 + 1020 * hsh(i), 560 + 380 * hsh(i, 0.754877), 2.5, 2.5)
                ctx.set_source_rgba(1, 1, 0.9, 0.8 * a)
                ctx.fill()
        for i in range(5):                                                 # clouds drifting
            h1 = hsh(i)
            x = (h1 * 1500 + 10 * t * (0.6 + 0.4 * h1)) % 1500 - 220
            y = 640 + 360 * hsh(i, 0.381966)
            for ox, rr in ((-0.8, 0.7), (0.0, 1.0), (0.85, 0.75)):
                ell(ctx, x + ox * 110, y, rr * 110, rr * 40)
                ctx.set_source_rgba(1, 1, 1, 0.2 * (1 - 0.6 * k))
                ctx.fill()

    def draw_fair(self, ctx, t, k):
        """Fairground skyline behind: striped tents and strings of lights that come on as it gets dark."""
        base = GY - 40
        for j, (x, w, h, c1, c2) in enumerate(((-40, 260, 190, "#D94A4A", "#F6E6C8"), (830, 300, 230, "#3E7FD0",
                                                                                       "#F6E6C8"),
                                               (190, 180, 130, "#7A58C8", "#F6E6C8"))):
            col1, col2 = mix(hex_rgb(c1), hex_rgb("#2A2440"), 0.35 + 0.35 * k), mix(hex_rgb(c2), hex_rgb("#2A2440"),
                                                                                      0.35 + 0.35 * k)
            ctx.save()
            poly(ctx, ((x, base), (x, base - h * 0.55), (x + w / 2, base - h), (x + w, base - h * 0.55), (x + w, base)))
            ctx.clip_preserve()
            ctx.set_source_rgb(*col2)
            ctx.fill()
            for q in range(8):
                if q % 2 == 0:
                    poly(ctx, ((x + w / 2, base - h), (x + w * q / 8, base + 10), (x + w * (q + 1) / 8, base + 10)))
                    ctx.set_source_rgb(*col1)
                    ctx.fill()
            ctx.restore()
            poly(ctx, ((x, base), (x, base - h * 0.55), (x + w / 2, base - h), (x + w, base - h * 0.55), (x + w, base)))
            ink(ctx, 3)
            ctx.move_to(x + w / 2, base - h)
            ctx.line_to(x + w / 2, base - h - 34)
            ink(ctx, 3)
            poly(ctx, ((x + w / 2, base - h - 34), (x + w / 2 + 30, base - h - 26), (x + w / 2, base - h - 18)))
            ctx.set_source_rgb(*mix(hex_rgb("#FFD23D"), hex_rgb("#5A4A40"), 0.3 * k))
            ctx.fill()
        lit = clamp(0.15 + 1.0 * k)
        for j in range(26):                                                # string of bulbs across the fair
            x = -20 + 46 * j
            y = GY - 300 + 40 * math.sin(j * 0.55) ** 2
            on = (hsh(j) < lit) and (math.sin(t * 6 + j * 1.3) > -0.6)
            ell(ctx, x, y, 6, 6)
            ctx.set_source_rgb(*((1.0, 0.85, 0.4) if on else (0.35, 0.3, 0.3)))
            ctx.fill()
            if on:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, x, y, 26, (1.0, 0.7, 0.3), 0.25 * k + 0.05)
                ctx.restore()

    def draw_ground(self, ctx, t, k):
        ctx.set_source(lin(0, GY - 60, 0, H + 200, ((0, mix(hex_rgb("#86C66A"), hex_rgb("#3E5A3A"), k)),
                                                    (1, mix(hex_rgb("#2F7A2A"), hex_rgb("#1A2A1E"), k)))))
        ctx.rectangle(-300, GY - 60, W + 600, H + 400)
        ctx.fill()
        ell(ctx, CX + 10, GY + 10, 380, 40)                               # soft shadow of the wheel base
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.fill()
        ctx.rectangle(CX - 330, GY - 6, 660, 22)                           # concrete base slab
        ctx.set_source(lin(0, GY - 6, 0, GY + 16, ((0, hex_rgb("#D8D4CC")), (1, hex_rgb("#8E8A82")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        for j in range(60):
            x, y = -60 + 1220 * hsh(j), GY + 40 + 340 * hsh(j, 0.754877)
            for q in (-1, 0, 1):
                ctx.move_to(x + 4 * q, y)
                ctx.line_to(x + 8 * q + 2 * math.sin(t * 2 + j), y - 12)
            ctx.set_source_rgba(0.1, 0.3, 0.1, 0.45)
            ctx.set_line_width(2.5)
            ctx.stroke()

    def draw_legs(self, ctx, back, k):
        ox, oy = BACK if back else (0.0, 0.0)
        for side in (-1, 1):
            fx = CX + side * 300 + ox
            hx, hy = CX + ox, CY + oy
            nx, ny = (hy - GY), -(hx - fx)                                 # normal to the leg for its width
            ln = math.hypot(nx, ny)
            nx, ny = nx / ln * 13, ny / ln * 13
            poly(ctx, ((hx - nx, hy - ny), (hx + nx, hy + ny), (fx + nx, GY + ny * 0.2), (fx - nx, GY - ny * 0.2)))
            if back:
                ctx.set_source_rgb(*mix(STEEL_LO, INK, 0.35))
            else:
                ctx.set_source(lin(fx - nx, 0, fx + nx, 0, ((0, STEEL_HI), (0.5, STEEL), (1, STEEL_LO))))
            ctx.fill_preserve()
            ink(ctx, 3.5)
            for q in range(1, 7):                                          # lattice cross braces
                u0, u1 = (q - 1) / 7 + 0.02, q / 7
                ax, ay = lerp(hx, fx, u0), lerp(hy, GY, u0)
                bx, by = lerp(hx, fx, u1), lerp(hy, GY, u1)
                ctx.move_to(ax - nx * 0.7, ay - ny * 0.7)
                ctx.line_to(bx + nx * 0.7, by + ny * 0.7)
                ctx.move_to(ax + nx * 0.7, ay + ny * 0.7)
                ctx.line_to(bx - nx * 0.7, by - ny * 0.7)
            ctx.set_source_rgba(*INK, 0.5)
            ctx.set_line_width(2.0)
            ctx.stroke()

    def draw_wheel(self, ctx, t, k, d, phi, back):
        ox, oy = BACK if back else (0.0, 0.0)
        cx, cy = CX + ox, CY + oy
        col_o = mix(STEEL_LO, INK, 0.35) if back else STEEL
        # spokes
        for i in range(N_GOND):
            th = math.radians(i * STEP) - phi
            for dth in (-0.035, 0.035):
                ctx.move_to(cx + 40 * math.cos(th), cy - 40 * math.sin(th))
                ctx.line_to(cx + (RP - 14) * math.cos(th + dth), cy - (RP - 14) * math.sin(th + dth))
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(7 if not back else 5)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*col_o)
            ctx.set_line_width(3.5 if not back else 2.5)
            ctx.stroke()
        # double rim with a zigzag truss between
        for r_, w_ in ((RP, 11), (RP - 26, 8)):
            ctx.new_sub_path()
            ctx.arc(cx, cy, r_, 0, TAU)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(w_ + 5)
            ctx.stroke_preserve()
            if back:
                ctx.set_source_rgb(*col_o)
            else:
                ctx.set_source(lin(cx - r_, cy - r_, cx + r_, cy + r_, ((0, STEEL_HI), (0.5, STEEL), (1, STEEL_LO))))
            ctx.set_line_width(w_)
            ctx.stroke()
        nz = 64
        for q in range(nz):
            a0 = TAU * q / nz - phi
            a1 = TAU * (q + 1) / nz - phi
            r0, r1 = (RP - 26, RP) if q % 2 == 0 else (RP, RP - 26)
            ctx.move_to(cx + r0 * math.cos(a0), cy - r0 * math.sin(a0))
            ctx.line_to(cx + r1 * math.cos(a1), cy - r1 * math.sin(a1))
        ctx.set_source_rgba(*(col_o if not back else mix(col_o, INK, 0.3)), 1.0)
        ctx.set_line_width(3.0)
        ctx.stroke()
        if back:
            return
        # bulbs on the rim: more come on as the strain builds, all of them chase after the reveal
        lit = clamp(0.12 + 0.88 * k)
        for q in range(48):
            a = TAU * q / 48 - phi
            x, y = cx + (RP - 13) * math.cos(a), cy - (RP - 13) * math.sin(a)
            on = hsh(q, 0.7548) < lit
            if d > 0:
                on = (q + int(d * 24)) % 3 != 0
            elif on:
                on = math.sin(t * (5 + 3 * k) + q * 0.9) > -0.7
            ell(ctx, x, y, 5, 5)
            ctx.set_source_rgb(*((1.0, 0.93, 0.6) if on else (0.55, 0.5, 0.48)))
            ctx.fill()
            if on:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, x, y, 22, (1.0, 0.75, 0.35), 0.10 + 0.30 * k + (0.2 if d > 0 else 0))
                ctx.restore()

    def draw_gondolas(self, ctx, t, k, d, phi):
        fl = self.fills(t)
        tgt = self.target(t)
        sw = self.swing(t)
        age, e = self.since_event(t)
        for i in range(N_GOND):
            px, py, th = self.pivot(i, phi)
            j = FILL_ORDER.index(i) if i in FILL_ORDER else -1
            psi = sw * (0.35 - 0.8 * math.sin(th))
            if j == tgt and d < 0:                                          # the gondola being filled sways
                psi += (0.05 + 0.04 * k) * math.sin(t * 4.2) + 0.08 * math.exp(-age / 0.25) * math.sin(age * 18)
            psi = 0.4 * math.tanh(psi / 0.4)
            nsq = fl[j] if j >= 0 else 0
            if j == 0:
                vis = math.log(1 + nsq) / math.log(1 + CAP)
            else:
                vis = (nsq / CAP) ** 0.6
            self.draw_gondola(ctx, px, py, psi, i, vis, t, k)

    def draw_gondola(self, ctx, px, py, psi, i, vis, t, k):
        c, chi = GCOL[i % 2]
        ctx.save()
        ctx.translate(px, py)
        ctx.rotate(psi)
        ctx.move_to(0, 0)                                                  # hanger rod
        ctx.line_to(0, 24)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(7)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*STEEL)
        ctx.set_line_width(3.5)
        ctx.stroke()
        ell(ctx, 0, 0, 7, 7)
        ctx.set_source_rgb(*STEEL_LO)
        ctx.fill_preserve()
        ink(ctx, 2.5)
        for sx in (-31, 31):                                               # posts
            ctx.rectangle(sx - 3, 30, 6, 26)
            ctx.set_source_rgb(*STEEL)
            ctx.fill_preserve()
            ink(ctx, 2.0)
        # squirrels peeking over the rim of the tub (behind the tub front)
        nv = int(round(11 * vis))
        for q in range(nv):
            row = 0 if q < 6 else 1
            slot = q if row == 0 else q - 6
            x = -24 + slot * 9.6 + (4.8 if row else 0) + 1.5 * math.sin(t * 5 + q + i)
            y = 54 - row * 9 - 2.0 * abs(math.sin(t * 7 + q * 1.7 + i))
            ctx.move_to(x - 4, y + 2)                                      # tail tuft
            ctx.curve_to(x - 14, y - 2, x - 12, y - 16, x - 5, y - 18)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(7)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*mix(FUR, INK, 0.15 * row))
            ctx.set_line_width(4.5)
            ctx.stroke()
            ell(ctx, x, y, 6.5, 6)
            ctx.set_source(rad(x, y, 7, ((0, FUR_HI), (1, mix(FUR, INK, 0.15 * row))), -2, -2))
            ctx.fill_preserve()
            ink(ctx, 1.8)
            for ex in (-3.5, 3.5):
                poly(ctx, ((x + ex - 2, y - 4), (x + ex, y - 10), (x + ex + 2, y - 4)))
                ctx.set_source_rgb(*FUR)
                ctx.fill_preserve()
                ink(ctx, 1.4)
            for ex in (-2.2, 2.2):
                ell(ctx, x + ex, y - 0.5, 1.2, 1.2)
                ctx.set_source_rgb(*INK)
                ctx.fill()
        if i == BAG_GOND:                                                  # the sandbag test load
            for q, (x, y) in enumerate(((-17, 50), (0, 49), (17, 50), (-8, 41), (9, 41))):
                ell(ctx, x, y, 11, 7.5)
                ctx.set_source(lin(0, y - 7, 0, y + 7, ((0, hex_rgb("#E6D3A8")), (1, hex_rgb("#A58A5A")))))
                ctx.fill_preserve()
                ink(ctx, 2.0)
        # tub
        poly(ctx, ((-38, 52), (38, 52), (31, 84), (-31, 84)))
        ctx.set_source(lin(-38, 0, 38, 0, ((0, chi), (0.35, c), (1, mix(c, INK, 0.45)))))
        ctx.fill_preserve()
        ink(ctx, 3.0)
        ctx.rectangle(-38, 52, 76, 6)
        ctx.set_source_rgba(1, 1, 1, 0.45)
        ctx.fill()
        ell(ctx, -20, 70, 5, 9, 0.1)
        ctx.set_source_rgba(1, 1, 1, 0.22)
        ctx.fill()
        # canopy
        ctx.move_to(-40, 32)
        ctx.curve_to(-36, 14, 36, 14, 40, 32)
        ctx.close_path()
        ctx.set_source(lin(0, 16, 0, 32, ((0, chi), (1, c))))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        for q in range(-2, 3):
            if q % 2 == 0:
                poly(ctx, ((q * 16 - 8, 34), (q * 16 + 8, 34), (q * 6 + 3, 14), (q * 6 - 3, 14)))
                ctx.set_source_rgba(1, 1, 1, 0.55)
                ctx.fill()
        ctx.restore()
        ctx.move_to(-40, 32)
        ctx.curve_to(-36, 14, 36, 14, 40, 32)
        ctx.close_path()
        ink(ctx, 3.0)
        ctx.restore()

    def draw_hub(self, ctx, t, k, d, phi):
        heat = clamp(0.2 + 0.8 * k) if d < 0 else clamp(1.0 - d / 0.8)
        # brake drum, turning with the wheel
        ell(ctx, CX, CY, 62, 62)
        ctx.set_source(rad(CX, CY, 64, ((0, mix(STEEL, hex_rgb("#FF5A2A"), 0.45 * heat)),
                                        (1, mix(STEEL_LO, hex_rgb("#A02010"), 0.5 * heat))), -18, -18))
        ctx.fill_preserve()
        ink(ctx, 4)
        for q in range(8):                                                 # bolts on the drum
            a = TAU * q / 8 - phi
            ell(ctx, CX + 42 * math.cos(a), CY - 42 * math.sin(a), 6, 6)
            ctx.set_source_rgb(*STEEL_HI)
            ctx.fill_preserve()
            ink(ctx, 2)
        ell(ctx, CX, CY, 22, 22)
        ctx.set_source(rad(CX, CY, 24, ((0, STEEL_HI), (1, STEEL_LO)), -6, -6))
        ctx.fill_preserve()
        ink(ctx, 3)
        # brake shoe clamped on the top right of the drum, on an arm from the leg
        ctx.save()
        ctx.translate(CX, CY)
        ctx.rotate(0.78)
        tr = 0.0
        _, catch, idx = self.lurch(t) if d < 0 else (0, -1, 0)
        if catch >= 0:
            tr = 3.0 * math.exp(-catch / 0.1) * math.sin(catch * 60)
        if d > 0:
            tr = -18.0 * ease_out(clamp(d / 0.25), 2)                      # the shoe lets go
        rounded_rect(ctx, -28, -86 + tr, 56, 22, 6)
        ctx.set_source(lin(0, -86, 0, -64, ((0, hex_rgb("#F2C230")), (1, hex_rgb("#9A6A10")))))
        ctx.fill_preserve()
        ink(ctx, 3.5)
        ctx.rectangle(-24, -66 + tr, 48, 5)
        ctx.set_source_rgb(*hex_rgb("#3A3A40"))
        ctx.fill()
        ctx.move_to(0, -86 + tr)
        ctx.line_to(0, -128)
        ctx.line_to(88, -150)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(12)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*hex_rgb("#F2C230"))
        ctx.set_line_width(6)
        ctx.stroke()
        ctx.restore()
        if heat > 0.05:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            cx_, cy_ = CX + 60 * math.cos(0.78), CY - 60 * math.sin(0.78)
            glow(ctx, cx_, cy_, 60 + 40 * heat, (1.0, 0.45, 0.15), 0.15 + 0.35 * heat * (0.8 + 0.2 * math.sin(t * 30)))
            ctx.restore()
        # bolts that pop off on the hardest surges
        for b in BOLTS:
            t0 = LURCHES[b]
            nxt = LURCHES[b + 1] if b + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.6 / max(0.5, nxt - t0))
            tb = t0 + 0.52 / sp
            a_ = t - tb
            if 0 <= a_ < 1.2:
                vx, vy = 260 + 140 * hsh(b), -620 - 180 * hsh(b, 0.75)
                x = CX + 42 + vx * a_
                y = CY - 30 + vy * a_ + 0.5 * 1900 * a_ * a_
                if y < GY:
                    ctx.save()
                    ctx.translate(x, y)
                    ctx.rotate(a_ * 18)
                    poly(ctx, [(9 * math.cos(q * TAU / 6), 9 * math.sin(q * TAU / 6)) for q in range(6)])
                    ctx.set_source_rgb(*STEEL_HI)
                    ctx.fill_preserve()
                    ink(ctx, 2.5)
                    ell(ctx, 0, 0, 3.5, 3.5)
                    ctx.set_source_rgb(*INK)
                    ctx.fill()
                    ctx.restore()

    def spark_events(self):
        ev = []
        for i, t0 in enumerate(LURCHES):
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.6 / max(0.5, nxt - t0))
            if i == NEAR:
                sp = 1.6 / (self.T_REV - 0.15 - t0)
            ev.append((t0 + 0.52 / sp, 0.3 + 0.7 * min(1.0, self.f[i]), i))
        ev.append((self.T_REV, 1.6, len(LURCHES)))
        return ev

    def draw_sparks(self, ctx, t, d):
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        ox, oy = CX + 60 * math.cos(0.78), CY - 60 * math.sin(0.78)
        for tc, s, i in self.spark_events():
            a_ = t - tc
            if not 0 <= a_ < 0.8:
                continue
            for q in range(int(8 + 22 * s)):
                life = 0.35 + 0.35 * hsh(q + 31 * i)
                if a_ > life:
                    continue
                ang = -1.2 + 2.0 * hsh(q * 7 + i, 0.7548)
                v = (300 + 520 * hsh(q + 3 * i, 0.381966)) * (0.7 + 0.3 * s)
                vx, vy = v * math.cos(ang), -v * math.sin(ang) * 0.9 - 200
                x, y = ox + vx * a_, oy + vy * a_ + 0.5 * 1800 * a_ * a_
                ux, uy = vx, vy + 1800 * a_
                ln = math.hypot(ux, uy)
                al = 1.0 - a_ / life
                ctx.move_to(x, y)
                ctx.line_to(x - ux / ln * 16, y - uy / ln * 16)
                ctx.set_source_rgba(1.0, 0.85, 0.45, al)
                ctx.set_line_width(3.2)
                ctx.stroke()
            glow(ctx, ox, oy, 90 * s, (1.0, 0.7, 0.3), 0.5 * math.exp(-a_ / 0.08))
        ctx.restore()

    def stream_path(self, t, phi):
        j = self.target(t)
        gi = FILL_ORDER[j]
        px, py, th = self.pivot(gi, phi)
        foot = (CX + 300, GY - 8)
        lx, ly = lerp(CX + 300, CX, 0.86), lerp(GY, CY, 0.86)
        hx, hy = CX + 70 * math.cos(th), CY - 70 * math.sin(th)
        return [(1140.0, GY - 8), foot, (lx - 6, ly - 10), (hx, hy), (px - 2, py - 4), (px, py + 46)]

    def draw_stream(self, ctx, t, k, d, phi):
        pts = self.stream_path(t, phi)
        seg = [math.hypot(pts[q + 1][0] - pts[q][0], pts[q + 1][1] - pts[q][1]) for q in range(len(pts) - 1)]
        tot = sum(seg)
        dens = clamp(0.25 + 0.75 * math.log(max(1, self.count(t))) / math.log(ANSWER))
        v0, v1 = 1 / 3.6, 1 / 1.9
        ph = v0 * t + (v1 - v0) * t * t / (2 * self.T_REV) if t < self.T_REV else (
            v0 * self.T_REV + (v1 - v0) * self.T_REV / 2 + v1 * (t - self.T_REV))
        M = 34
        for q in range(M):
            if hsh(q, 0.7548) > dens:
                continue
            u = (ph + q / M) % 1.0
            s_ = u * tot
            for p_ in range(len(seg)):
                if s_ <= seg[p_] or p_ == len(seg) - 1:
                    break
                s_ -= seg[p_]
            a, b = pts[p_], pts[p_ + 1]
            w_ = clamp(s_ / max(1e-6, seg[p_]))
            x, y = lerp(a[0], b[0], w_), lerp(a[1], b[1], w_)
            dx, dy = b[0] - a[0], b[1] - a[1]
            if p_ == len(seg) - 1:                                         # hops down into the gondola
                if w_ > 0.6:
                    continue
                squirrel(ctx, x, y, 26, 0.0, 1.0 if (q % 2) else -1.0, t * 14 + q)
                continue
            face = 1.0 if dx >= 0 else -1.0
            ang = math.atan2(dy, dx) if face > 0 else math.atan2(-dy, -dx)
            hop = 4.0 * abs(math.sin(t * 16 + q * 1.3))
            squirrel(ctx, x + hop * math.sin(ang), y - hop * math.cos(ang), 30, ang, face, t * 16 + q)

    # ------------------------------------------------------------ text
    QY = 352.0
    PILL_Y = 300.0                  # why pill center, clear of the counter after the reveal

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(t, self.T_REV - 0.12, self.T_REV - 0.01)          # gone before the why pill appears
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 840.0, 84.0)
            font.draw(ctx, self.QUESTION[0], HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=12,
                      shadow=7)
        if d > 0.0:                                                        # the why drops in where the question was
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sz = self._fit(font, self.WHY, 760.0, 60.0)
            cap = font.cap_height * sz
            w = max(font.width(x, sz) for x in self.WHY) + 64
            hh = 2 * cap + 0.5 * cap + 44
            y = self.PILL_Y - (1.0 - ease_out(clamp(d / 0.28), 3)) * 120.0
            ctx.save()
            ctx.translate(HX, y)
            rounded_rect(ctx, -w / 2, -hh / 2 + 6, w, hh, hh / 2)
            ctx.set_source_rgba(0, 0, 0, 0.35 * a)
            ctx.fill()
            rounded_rect(ctx, -w / 2, -hh / 2, w, hh, hh / 2)
            ctx.set_source_rgba(0.20, 0.06, 0.10, 0.92 * a)
            ctx.fill_preserve()
            ctx.set_source_rgba(1.0, 0.75, 0.35, a)
            ctx.set_line_width(5)
            ctx.stroke()
            font.draw(ctx, self.WHY[0], 0, -0.25 * cap, sz, hex_rgb("#FFD98A"), anchor="c", alpha=a)
            font.draw(ctx, self.WHY[1], 0, 1.25 * cap, sz, hex_rgb("#FFD98A"), anchor="c", alpha=a)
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
            pop = 1.0 + 0.1 * ease_out_back(clamp(d / 0.3)) - 0.03 * ramp(d, 0.3, 0.7)
            col = GOLD
        cy = 495.0 + (45.0 * ease_out(clamp(d / 0.10), 2) if d >= 0 else 0.0)   # drops below the why pill
        ctx.save()
        ctx.translate(HX, cy)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 260, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 124, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 54, 42, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 11)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        hits = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=23, gain=0.45)
        tt = np.arange(n) / sr
        # the steel groan of the strained wheel: louder and lower as the load grows
        kk = np.clip(tt / T_REVEAL, 0, 1)
        groan = au.noise(rng, self.dur, 90, 900) * (0.15 + 0.85 * kk ** 1.5) * (1.0 + 0.5 * np.sin(TAU * 0.7 * tt) ** 2)
        groan *= tt < T_REVEAL - 0.35
        fx[:n, 0] += 0.16 * groan
        fx[:n, 1] += 0.16 * groan
        for i, te in enumerate(self.ev_t[:-1]):                            # squirrel chitter as each batch hops in
            k = self.progress(te)
            if te > T_REVEAL - 0.4:
                continue
            for j in range(2 + int(2 * k)):
                f0 = rng.uniform(2600, 3600)
                au.place(hits, au.glide(f0, f0 * 1.3, 0.045, decay=0.02, harm=0.2), te + 0.035 * j,
                         0.05 + 0.05 * k, rng.uniform(-0.6, 0.6))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.2), te,
                         0.06 + 0.06 * k, -0.1)
        duck = np.ones(n + tail)
        duck2 = np.ones(n + tail)
        for (tc, s, i), t0 in zip(self.spark_events()[:-1], LURCHES):
            k = (i + 1) / len(LURCHES)
            ts = max(0.0, t0)
            au.place(fx, au.glide(95 + 25 * k, 150 + 50 * k, 0.55, decay=0.4, harm=0.95), ts + 0.03,
                     0.10 + 0.14 * k, 0.2)                                  # creak forward
            sq = au.glide(2400 + 600 * k, 3300 + 500 * k, 0.35, decay=0.2, harm=0.6)
            au.place(fx, sq, max(0.0, tc - 0.18), 0.05 + 0.07 * k, 0.35)    # brake squeal
            au.place(hits, au.boom(rng, 0.45, 140.0, 55.0), tc, 0.25 + 0.40 * k, 0.3)   # the brake catches
            clank = au.noise(rng, 0.14, 800, 5000) * np.exp(-np.arange(int(0.14 * sr)) / sr / 0.025)
            au.place(hits, clank, tc, 0.22 + 0.25 * k, 0.35)
            au.place(hits, au.marimba(au.hz(self.ROOT - 5), 0.3), tc, 0.10 + 0.1 * k, 0.0)
            i0, i1 = int((tc - 0.16) * sr), int(tc * sr)
            if i0 > 0:
                for dd in (duck, duck2):
                    dd[i0:i1] = np.minimum(dd[i0:i1], 0.03 + 0.97 * np.cos(np.linspace(0, np.pi / 2, i1 - i0)))
                duck[i1:i1 + int(0.3 * sr)] = np.minimum(duck[i1:i1 + int(0.3 * sr)],
                                                         np.linspace(0.03, 1.0, int(0.3 * sr)))
            if i in BOLTS:
                for j in range(3):                                          # the popped bolt bounces on the ground
                    au.place(hits, au.tick(1900 - 200 * j, 0.06), tc + 0.55 + 0.18 * j, 0.25 - 0.06 * j, 0.5)
        T = T_REVEAL
        swell = au.swept_noise(rng, 1.2, 250, 3500) * np.minimum(1, np.arange(int(1.2 * sr)) / (0.05 * sr))
        swell *= np.exp(-np.arange(len(swell)) / sr / 0.6)
        au.place(fx, swell, T, 0.45)
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        roll = au.noise(rng, self.dur - T, 60, 500) * np.minimum(1, np.arange(int((self.dur - T) * sr)) / (0.3 * sr))
        au.place(fx, roll, T, 0.25)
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
        title = "Seized Brake vs Squirrels: Can They Turn This Ferris Wheel?"
        assert len(title) <= 60
        desc = (
            "How many full gondolas of squirrels does it take? Comment your number \U0001F447\n"
            "A giant 30 m (98 ft) Ferris wheel is stuck with its brake partly seized. Squirrels pile into the "
            "gondolas on the right side, one gondola at a time, and their weight twists the wheel around its hub. "
            "That twist (torque) is weight times the sideways distance from the hub, so a squirrel at 3 o'clock "
            "counts most and one near the top or bottom counts far less. The wheel turns only when the squirrels' "
            "torque beats the brake plus the wheel's own out-of-balance.\n"
            "Model: wheel radius 15 m, 16 gondolas 22.5 degrees apart. Squirrel 0.5 kg (1.1 lb), g = 9.81 m/s2. Each "
            "gondola is filled to its 480 kg load rating, 960 squirrels, starting at 3 o'clock and working outward "
            "(3 o'clock, then 22.5, 45 and 67.5 degrees above and below). The seized brake holds 300 kN m, and a "
            "300 kg sandbag test load left in the 9 o'clock gondola pushes back with another 44 kN m. Ideal case: "
            "the squirrels sit still, the brake figure already includes bearing friction, the rest of the wheel is "
            "balanced and the squirrels still climbing count for nothing. The creaks, rock-backs and swings before "
            "the end are for show, not part of the math, and at exactly the right number the wheel would only just "
            "creep, so the roll at the end is sped up for show. The picture shows a sample of the squirrels, the "
            "counter has every one in the gondolas. Cartoon only, nobody is on the wheel.\n"
            "Made by Predixel: I put a sandbag on the far side so the squirrels fight the wheel's own weight too.\n"
            "New How Many? every day. Tomorrow: TOMORROW_PLACEHOLDER.\n"
            "Coded simulation, no footage, samples or stock media.")
        pinned = "Would you fill the 3 o'clock gondola first or the top one? Tell me why \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["squirrels", "ferris wheel", "how many squirrels", "torque", "lever", "physics", "fairground",
                  "physics simulation", "prediction", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of a Ferris wheel and squirrels, nothing "
                                              "realistic that could be mistaken for real animals or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "wheel turns when sum(n_i m g R cos(angle_i)) >= T_brake + T_imbalance",
                "gondola hangs from a rim pin, lever arm = horizontal distance hub to pin = R cos(angle)",
                "wheel diameter 30 m (R = 15 m), 16 gondolas 22.5 deg apart, the rest of the wheel balanced",
                "squirrel 0.5 kg, g = 9.81 m/s2: 4.905 N",
                f"gondola load rating 480 kg: {CAP} squirrels each",
                "fill order from 3 o'clock outward: 0, +22.5, -22.5, +45, -45, +67.5, -67.5 deg",
                "seized brake static holding torque 300,000 N m (includes bearing friction)",
                f"out-of-balance: 300 kg sandbags at 9 o'clock, {T_IMB:,.0f} N m",
                f"torque needed {T_NEED:,.0f} N m, six full gondolas {torque_of(6 * CAP):,.0f} N m, "
                f"last gondola {LAST_EXACT:.1f} squirrels, rounded up",
                "the creaks, rock-backs and gondola swings before the answer are for show, not part of the math",
                "at exactly the answer the net torque is tiny, the roll at the reveal is sped up for show",
            ],
        )
