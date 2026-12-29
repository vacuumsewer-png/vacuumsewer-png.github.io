"""UMBRELLA BUS (SCALE family): how many umbrellas to land a school bus softly?

A yellow school bus falls from high above a patchwork of fields, hanging under a cluster of open umbrellas. From frame
0 the countryside is visible far below and keeps rushing up. Wave after wave, more umbrellas pop open and clip on.
Every umbrella adds drag, so the falling speed shown under the counter drops. The bus touches down softly at the
moment its terminal speed falls to a soft parachute-landing speed (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  terminal speed v = sqrt(2 m g / (rho * (CdA_bus + n * CdA_umbrella)))
  * bus: m = 11,000 kg (24,251 lb) full-size school bus, falling level, roof up; its own drag area
    CdA_bus = 29 m^2 (Cd ~1.0 on a 12.1 m x 2.4 m plan area);
  * one open umbrella: 1.1 m (43 in) across, area 0.95 m^2, Cd 1.2 -> drag area CdA_umbrella = 1.14 m^2 (stated
    as an exact constant);
  * air: rho = 1.225 kg/m^3 (sea level, 15 C); g = 9.81 m/s^2;
  * soft landing: v <= 6 m/s (13.4 mph), a typical round-parachute landing speed;
  * n = ceil((2 m g / (rho v^2) - CdA_bus) / CdA_umbrella) = ceil((4,893.88 - 29) / 1.14) = ceil(4,267.44)
    = 4,268 (ANSWER, 0.44 above the integer below, so rounding in a viewer's recomputation does not flip it).
    With one umbrella the bus falls at 76 m/s (171 mph).
Assumptions: ideal cluster (every umbrella keeps its full drag, no shielding or cluster losses), umbrellas never
invert or tear, still air, the bus is always at the terminal speed for its current number of umbrellas. The cluster
on screen is thinned out (1:1 up to 30, then log-scaled) while the counter shows every umbrella. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
BUS_KG = 11000.0
G = 9.81
RHO = 1.225
CD_U = 1.2
D_U = 1.1
A_U = math.pi * (D_U / 2) ** 2
CDA_U = 1.14                    # = Cd 1.2 x 0.95 m^2, stated exactly
CDA_BUS = 29.0
V_SOFT = 6.0
MPH = 2.236936


def v_term(n):
    return math.sqrt(2 * BUS_KG * G / (RHO * (CDA_BUS + n * CDA_U)))


ANSWER = int(math.ceil((2 * BUS_KG * G / (RHO * V_SOFT ** 2) - CDA_BUS) / CDA_U - 1e-9))
assert v_term(ANSWER) <= V_SOFT < v_term(ANSWER - 1)

T_REVEAL = 23.2
T_TOTAL = 26.0
BX, BY = 470.0, 1550.0          # bus anchor on screen (bottom center, wheels)
RING = (10.0, -575.0)           # rigging ring, bus-local
M_SLOTS = 240
N_HAZE = 520
ONE_TO_ONE = 30
CANOPY = (((0.92, 0.18, 0.22), (1.0, 0.92, 0.90)), ((0.15, 0.45, 0.90), (0.98, 0.84, 0.20)),
          ((0.12, 0.62, 0.42), (0.96, 0.96, 0.92)), ((0.55, 0.25, 0.75), (0.98, 0.60, 0.25)),
          ((0.98, 0.55, 0.10), (0.20, 0.22, 0.30)), ((0.20, 0.70, 0.88), (0.95, 0.35, 0.55)))


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (M_SLOTS - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def haze(c):
    if c <= ONE_TO_ONE:
        return 0
    return int(N_HAZE * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def vgrad(ctx, x0, y0, x1, y1, *stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for p, c in stops:
        g.add_color_stop_rgb(p, *c)
    ctx.set_source(g)


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


# ---------------------------------------------------------------------- the umbrella
def draw_umbrella(ctx, x, y, L, o, rot, flap, cols, dim):
    """Open umbrella seen from slightly below: domed two-tone canopy, ribbed underside, shaft and hook.
    (x, y) = canopy rim center, L = width, o = openness 0..1."""
    c1, c2 = (tuple(c * dim for c in cols[0]), tuple(c * dim for c in cols[1]))
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    w = L * (0.35 + 0.65 * o)
    hgt = L * (0.40 + 0.35 * (1 - o))
    lw = max(1.0, 0.022 * L)
    # shaft and hook (behind the underside)
    ctx.move_to(0, -0.05 * L)
    ctx.line_to(0, 0.52 * L)
    ctx.set_line_width(max(1.2, 0.035 * L))
    ctx.set_source_rgb(0.18 * dim, 0.16 * dim, 0.15 * dim)
    ctx.stroke()
    ctx.arc(0.07 * L, 0.52 * L, 0.07 * L, 0, math.pi)
    ctx.set_line_width(max(1.5, 0.05 * L))
    ctx.set_source_rgb(0.40 * dim, 0.24 * dim, 0.12 * dim)
    ctx.stroke()
    # underside (visible because the cluster is above the camera)
    ctx.save()
    ctx.scale(w / 2, 0.11 * L)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgb(*(c * 0.45 for c in c1))
    ctx.fill_preserve()
    ctx.save()
    ctx.clip()
    for j in range(8):
        a = j * TAU / 8 + 0.2
        ctx.move_to(0, 0)
        ctx.line_to(math.cos(a) * w / 2, math.sin(a) * 0.11 * L)
    ctx.set_line_width(max(0.8, 0.012 * L))
    ctx.set_source_rgba(0.1, 0.1, 0.1, 0.6)
    ctx.stroke()
    ctx.restore()
    # dome: 6 visible panels with scalloped rim
    n = 6
    xs = [-w / 2 + w * j / n for j in range(n + 1)]
    sc = 0.07 * L * (1 + flap)
    for j in range(n):
        xa, xb = xs[j], xs[j + 1]
        ta, tb = xa / (w / 2), xb / (w / 2)
        ctx.new_path()
        ctx.move_to(0, -hgt)
        ctx.curve_to(xa * 0.55, -hgt, xa, -hgt * (1 - ta * ta) * 0.75, xa, 0)
        ctx.curve_to(lerp(xa, xb, 0.3), -sc, lerp(xa, xb, 0.7), -sc, xb, 0)
        ctx.curve_to(xb, -hgt * (1 - tb * tb) * 0.75, xb * 0.55, -hgt, 0, -hgt)
        ctx.close_path()
        base = c1 if j % 2 == 0 else c2
        g = cairo.LinearGradient(-w / 2, -hgt, w / 2, 0)
        g.add_color_stop_rgb(0, *(min(1.0, c + 0.25) for c in base))
        g.add_color_stop_rgb(0.5, *base)
        g.add_color_stop_rgb(1, *(c * 0.55 for c in base))
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(lw * 0.7)
        ctx.stroke()
    # gloss on the dome
    ctx.save()
    ctx.translate(-0.16 * w, -0.62 * hgt)
    ctx.rotate(-0.5)
    ctx.scale(0.16 * w, 0.07 * hgt + 0.02 * L)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgba(1, 1, 1, 0.35 * dim)
    ctx.fill()
    # outline and tip
    ctx.new_path()
    ctx.move_to(-w / 2, 0)
    ctx.curve_to(-w / 2, -hgt * 0.75, -w * 0.275, -hgt, 0, -hgt)
    ctx.curve_to(w * 0.275, -hgt, w / 2, -hgt * 0.75, w / 2, 0)
    ink(ctx, lw)
    ctx.move_to(0, -hgt)
    ctx.line_to(0, -hgt - 0.08 * L)
    ctx.set_line_width(max(1.2, 0.035 * L))
    ctx.set_source_rgb(0.15 * dim, 0.15 * dim, 0.15 * dim)
    ctx.stroke()
    ctx.restore()


# ---------------------------------------------------------------------- the bus (local px, origin = bottom center)
YEL = hex_rgb("#FFC21A")
YEL_D = hex_rgb("#C98A00")
YEL_L = hex_rgb("#FFE27A")
F_L, F_R, F_T, F_B = -390.0, -70.0, -470.0, -60.0
S_TB, S_BB = (390.0, -500.0), (390.0, -112.0)


def side_pt(u, v):
    tx, ty = lerp(F_R, S_TB[0], u), lerp(F_T, S_TB[1], u)
    bx, by = lerp(F_R, S_BB[0], u), lerp(F_B, S_BB[1], u)
    return lerp(tx, bx, v), lerp(ty, by, v)


def side_quad(ctx, u0, u1, v0, v1):
    ctx.move_to(*side_pt(u0, v0))
    ctx.line_to(*side_pt(u1, v0))
    ctx.line_to(*side_pt(u1, v1))
    ctx.line_to(*side_pt(u0, v1))
    ctx.close_path()


def wheel(ctx, x, y, r, spin):
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(0.78, 1.0)
    ctx.arc(0, 0, r, 0, TAU)
    g = cairo.RadialGradient(-0.2 * r, -0.3 * r, 0.1 * r, 0, 0, r)
    g.add_color_stop_rgb(0, 0.30, 0.30, 0.32)
    g.add_color_stop_rgb(1, 0.06, 0.06, 0.07)
    ctx.set_source(g)
    ctx.fill_preserve()
    ink(ctx, 4)
    ctx.arc(0, 0, 0.52 * r, 0, TAU)
    g = cairo.RadialGradient(-0.15 * r, -0.2 * r, 0.05 * r, 0, 0, 0.52 * r)
    g.add_color_stop_rgb(0, 0.92, 0.92, 0.94)
    g.add_color_stop_rgb(1, 0.45, 0.46, 0.50)
    ctx.set_source(g)
    ctx.fill_preserve()
    ink(ctx, 3)
    for j in range(5):
        a = spin + j * TAU / 5
        ctx.arc(0.32 * r * math.cos(a), 0.32 * r * math.sin(a), 0.06 * r, 0, TAU)
        ctx.set_source_rgb(0.25, 0.25, 0.28)
        ctx.fill()
    ctx.restore()


def draw_bus(ctx, t, squash):
    # roof sliver (seen from slightly above)
    ctx.new_path()
    ctx.move_to(F_L + 10, F_T)
    ctx.line_to(F_R, F_T)
    ctx.line_to(S_TB[0] - 8, S_TB[1])
    ctx.line_to(F_L + 10 + (S_TB[0] - F_R) - 18, S_TB[1] + 2)
    ctx.close_path()
    vgrad(ctx, 0, S_TB[1], 0, F_T, (0, (0.98, 0.97, 0.93)), (1, (0.80, 0.78, 0.72)))
    ctx.fill_preserve()
    ink(ctx, 4)
    # rear wheel and front-side wheel (behind the side skirt line)
    wheel(ctx, *side_pt(0.80, 1.0), 52, t * 0.5)
    wheel(ctx, *side_pt(0.16, 1.0), 60, t * 0.5 + 1)
    # side face
    side_quad(ctx, 0, 1, 0, 1)
    vgrad(ctx, F_R, 0, S_TB[0], 0, (0, YEL), (1, YEL_D))
    ctx.fill_preserve()
    ink(ctx, 5)
    for j in range(8):                                            # windows
        u0 = 0.05 + j * 0.115
        side_quad(ctx, u0, u0 + 0.088, 0.07, 0.40)
        p0, p1 = side_pt(u0, 0.07), side_pt(u0, 0.40)
        g = cairo.LinearGradient(p0[0], p0[1], p1[0], p1[1])
        g.add_color_stop_rgb(0, 0.55, 0.78, 0.95)
        g.add_color_stop_rgb(0.5, 0.20, 0.32, 0.45)
        g.add_color_stop_rgb(1, 0.10, 0.14, 0.20)
        ctx.set_source(g)
        ctx.fill_preserve()
        ink(ctx, 4)
        side_quad(ctx, u0 + 0.012, u0 + 0.03, 0.10, 0.30)
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.fill()
    for v0, v1 in ((0.47, 0.51), (0.66, 0.69), (0.84, 0.87)):     # black rub rails
        side_quad(ctx, 0, 1, v0, v1)
        ctx.set_source_rgb(0.08, 0.08, 0.10)
        ctx.fill()
    for u in (0.16, 0.80):                                        # wheel wells
        cx, cy = side_pt(u, 1.0)
        ctx.save()
        ctx.translate(cx, cy)
        ctx.scale(0.80, 1.0)
        ctx.arc(0, 0, 72, math.pi, TAU)
        ctx.restore()
        ctx.set_source_rgb(0.10, 0.08, 0.06)
        ctx.fill()
    wheel(ctx, *side_pt(0.80, 1.0 + squash), 52, t * 0.5)
    wheel(ctx, *side_pt(0.16, 1.0 + squash), 60, t * 0.5 + 1)
    for u in (0.35, 0.62):                                        # side marker lights
        x, y = side_pt(u, 0.58)
        ctx.arc(x, y, 7, 0, TAU)
        ctx.set_source_rgb(1.0, 0.55, 0.1)
        ctx.fill()
    # front face
    rounded_rect(ctx, F_L, F_T, F_R - F_L, F_B - F_T + 10, 22)
    vgrad(ctx, F_L, F_T, F_R, F_B, (0, YEL_L), (0.45, YEL), (1, mix(YEL, YEL_D, 0.5)))
    ctx.fill_preserve()
    ink(ctx, 5)
    # edge highlight down the front corner
    ctx.move_to(F_R - 6, F_T + 26)
    ctx.line_to(F_R - 6, F_B - 20)
    ctx.set_line_width(5)
    ctx.set_source_rgba(1, 0.97, 0.80, 0.8)
    ctx.stroke()
    # windshield
    for x0, x1 in ((F_L + 18, -232), (-224, F_R - 18)):
        rounded_rect(ctx, x0, F_T + 50, x1 - x0, 140, 12)
        g = cairo.LinearGradient(0, F_T + 50, 0, F_T + 190)
        g.add_color_stop_rgb(0, 0.62, 0.84, 0.98)
        g.add_color_stop_rgb(0.55, 0.24, 0.40, 0.58)
        g.add_color_stop_rgb(1, 0.10, 0.15, 0.22)
        ctx.set_source(g)
        ctx.fill_preserve()
        ink(ctx, 5)
        ctx.move_to(x0 + 20, F_T + 175)
        ctx.line_to(x0 + 70, F_T + 62)
        ctx.line_to(x0 + 95, F_T + 62)
        ctx.line_to(x0 + 45, F_T + 175)
        ctx.close_path()
        ctx.set_source_rgba(1, 1, 1, 0.28)
        ctx.fill()
    # warning lights on the header
    for x, col in ((F_L + 30, (0.95, 0.12, 0.10)), (F_L + 68, (1.0, 0.62, 0.08)), (F_R - 68, (1.0, 0.62, 0.08)),
                   (F_R - 30, (0.95, 0.12, 0.10))):
        blink = 0.55 + 0.45 * (math.sin(t * 7 + (0 if col[1] < 0.3 else 1.6)) > 0)
        ctx.arc(x, F_T + 25, 13, 0, TAU)
        ctx.set_source_rgb(*mix((0.3, 0.1, 0.05), col, blink))
        ctx.fill_preserve()
        ink(ctx, 3)
    # black stripe, grille, headlights, bumper
    ctx.rectangle(F_L + 2, F_T + 210, F_R - F_L - 4, 14)
    ctx.set_source_rgb(0.08, 0.08, 0.10)
    ctx.fill()
    rounded_rect(ctx, -300, F_T + 250, 140, 105, 10)
    ctx.set_source_rgb(0.14, 0.14, 0.16)
    ctx.fill_preserve()
    ink(ctx, 4)
    for j in range(5):
        ctx.rectangle(-292, F_T + 262 + j * 18, 124, 7)
    ctx.set_source_rgb(0.62, 0.63, 0.66)
    ctx.fill()
    for x in (F_L + 55, F_R - 55):
        ctx.arc(x, F_T + 300, 26, 0, TAU)
        g = cairo.RadialGradient(x - 7, F_T + 293, 2, x, F_T + 300, 26)
        g.add_color_stop_rgb(0, 1, 1, 0.95)
        g.add_color_stop_rgb(1, 0.85, 0.80, 0.55)
        ctx.set_source(g)
        ctx.fill_preserve()
        ink(ctx, 4)
    rounded_rect(ctx, F_L - 14, F_B - 38, F_R - F_L + 28, 42, 10)
    vgrad(ctx, 0, F_B - 38, 0, F_B + 4, (0, (0.30, 0.30, 0.33)), (0.4, (0.08, 0.08, 0.10)), (1, (0.02, 0.02, 0.03)))
    ctx.fill_preserve()
    ink(ctx, 4)
    # near-left front tire peeking under the bumper
    ctx.save()
    ctx.translate(F_L + 50, F_B + 20 + 40 * squash)
    ctx.scale(1.0, 0.55)
    ctx.arc(0, 0, 40, 0, math.pi)
    ctx.restore()
    ctx.set_source_rgb(0.07, 0.07, 0.08)
    ctx.fill()
    # rigging eyes on the roof
    for x, y in ((F_L + 40, F_T - 4), (F_R - 30, F_T - 4), (60, -490), (S_TB[0] - 40, S_TB[1] - 2)):
        ctx.arc(x, y, 8, 0, TAU)
        ctx.set_source_rgb(0.75, 0.77, 0.80)
        ctx.fill_preserve()
        ink(ctx, 3)


RIG_EYES = ((F_L + 40, F_T - 4), (F_R - 30, F_T - 4), (60, -490), (S_TB[0] - 40, S_TB[1] - 2))


class Scene(ScaleScene):
    QUESTION = ("HOW MANY UMBRELLAS", "TO LAND A BUS SOFTLY?")
    WHY = "13.4 MPH (6 M/S) IS A SOFT PARACHUTE LANDING"
    UNIT = ("UMBRELLA", "UMBRELLAS")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    HX = 475.0
    ROOT = 48
    EQ = ((50, -10.0), (120, -5.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        slots = []
        for i in range(M_SLOTS):
            rr = math.sqrt((i + 0.5) / M_SLOTS)
            a = i * 2.39996323 + 0.9
            z = clamp(0.5 + 0.5 * math.sin(a) * rr + 0.15 * (hash1(i, 5.0) - 0.5))
            x = 15 + 445 * rr * math.cos(a)
            y = -680 + 85 * rr * math.sin(a) - 40 * rr * (1 - z)
            L = (205 - 85 * rr) * (0.62 + 0.55 * z)
            slots.append(dict(x=x, y=y, z=z, L=L, ph=TAU * hash1(i, 9.0), cols=CANOPY[int(hash1(i, 13.0) * 6) % 6],
                              side=-1.0 if x < 15 else 1.0, hy=hash1(i, 17.0)))
        arr = [None] * M_SLOTS
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(M_SLOTS, drawn(c))
            for j, i in enumerate(range(prev, n)):
                arr[i] = te + 0.03 * j * (0.3 if n - prev > 6 else 1.0)
            prev = max(prev, n)
        for i in range(M_SLOTS):
            slots[i]["ta"] = arr[i] if arr[i] is not None else 1e9
        self.slots = slots
        self.order = sorted(range(M_SLOTS), key=lambda i: slots[i]["z"])
        self.haze_pts = [(15 + 560 * (2 * hash1(j, 21.0) - 1), -755 - 50 * hash1(j, 23.0), hash1(j, 29.0),
                          CANOPY[j % 6][0]) for j in range(N_HAZE)]
        # cloud scroll: integrate a visual speed that follows the falling speed
        nf = self.nframes + 2
        self.scroll = np.zeros(nf)
        for f in range(1, nf):
            tt = f / self.FPS
            self.scroll[f] = self.scroll[f - 1] + self.vis_speed(tt) / self.FPS
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            bus_kg=BUS_KG, bus_lb=round(BUS_KG / 0.45359237), bus_cda_m2=CDA_BUS, umbrella_d_m=D_U,
            umbrella_area_m2=round(A_U, 3), umbrella_cd=CD_U, umbrella_cda_m2=CDA_U, air_kg_m3=RHO, soft_landing_m_s=V_SOFT,
            soft_landing_mph=round(V_SOFT * MPH, 1), exact_umbrellas=round(
                (2 * BUS_KG * G / (RHO * V_SOFT ** 2) - CDA_BUS) / CDA_U, 2),
            v_one_umbrella_mph=round(v_term(1) * MPH, 1), v_before_reveal_mph=round(v_term(pre[-1]) * MPH, 2),
            v_answer_m_s=round(v_term(ANSWER), 3), v_one_fewer_m_s=round(v_term(ANSWER - 1), 4),
            umbrellas_drawn_max=M_SLOTS, far_specks_max=N_HAZE, touchdown_s=T_REVEAL,
            note="answer = ceil((2mg/(rho v^2) - CdA_bus) / CdA_umbrella); the bus touches down when the terminal speed "
                 "drops to 6 m/s; the drawn cluster is thinned out (1:1 up to 30, then log-scaled); the counter "
                 "is exact")

    # ------------------------------------------------------------ state
    def mph(self, t):
        d = t - self.T_REV
        n = self.count(t)
        return v_term(n) * MPH

    def vis_speed(self, t):
        d = t - self.T_REV
        v = v_term(self.count(min(t, self.T_REV - 1e-3))) if d < 0 else V_SOFT * (1 - ease_out(clamp(d / 0.5), 2))
        return 70 + 13.0 * v

    HY = 1235.0                  # horizon on screen

    def h_cam(self, t):
        """Camera height in screen units at unit distance: ground under the bus sits at HY + h_cam."""
        h0 = BY - self.HY
        d = t - self.T_REV
        if d >= 0:
            return h0
        return h0 + h0 * 46.0 * (1 - t / self.T_REV) ** 1.5

    def ground_y(self, t):
        return self.HY + self.h_cam(t)

    def shake(self, t):
        k = self.progress(t)
        age, e = self.since_event(t)
        amp = 0.4 + 5.5 * k ** 2.5
        if e > 0 and t < self.T_REV:
            amp += (1.0 + 4.0 * k) * math.exp(-age / 0.08)
        d = t - self.T_REV
        if 0 <= d < 1.2:
            amp = 16.0 * math.exp(-d / 0.18) + 1.0
        intro = -120.0 * (1 - ease_out(clamp(t / 1.1), 2))
        return amp * math.sin(t * 83.0), amp * math.cos(t * 67.0) + intro

    # ------------------------------------------------------------ backdrop
    def draw_sky(self, ctx, t, k):
        hy = self.HY
        vgrad(ctx, 0, 0, 0, hy, (0, mix(hex_rgb("#1F5FC4"), hex_rgb("#2C7BE0"), k)),
              (0.6, mix(hex_rgb("#5DA8EE"), hex_rgb("#86C4F5"), k)), (1, hex_rgb("#DCEEFF")))
        ctx.rectangle(0, 0, W, hy + 1)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 900, 330, 620, (1.0, 0.95, 0.80), 0.32)
        ctx.restore()

    def draw_clouds(self, ctx, t):
        sc = self.scroll[min(len(self.scroll) - 1, int(round(t * self.FPS)))]
        for layer, (n, par, r0, a0) in enumerate(((7, 0.35, 70, 0.55), (5, 1.0, 140, 0.80))):
            for i in range(n):
                h1, h2 = hash1(i, 3.0 + layer), hash1(i, 7.0 + layer)
                span = H + 700
                cy = (h2 * span - sc * par) % span - 350
                cx = -80 + 1240 * h1
                r = r0 * (0.8 + 0.6 * hash1(i, 11.0 + layer))
                a = a0 * clamp((self.HY - 60 - (cy + 0.4 * r)) / 200.0)     # no clouds over the fields
                if a > 0.01:
                    self.cloud(ctx, cx, cy, r, a)

    def cloud(self, ctx, cx, cy, r, a):
        for ox, oy, rr in ((-0.9, 0.15, 0.65), (0.0, -0.1, 1.0), (0.85, 0.12, 0.72), (0.35, -0.45, 0.6)):
            g = cairo.RadialGradient(cx + ox * r - 0.2 * rr * r, cy + oy * r - 0.35 * rr * r, 0.05 * r,
                                     cx + ox * r, cy + oy * r, rr * r)
            g.add_color_stop_rgba(0, 1, 1, 1, a)
            g.add_color_stop_rgba(0.75, 0.90, 0.94, 1.0, a * 0.85)
            g.add_color_stop_rgba(1, 0.78, 0.86, 0.96, 0)
            ctx.set_source(g)
            ctx.arc(cx + ox * r, cy + oy * r, rr * r, 0, TAU)
            ctx.fill()

    FIELDS = ((0.47, 0.70, 0.30), (0.62, 0.76, 0.32), (0.80, 0.74, 0.38), (0.36, 0.58, 0.26), (0.70, 0.56, 0.34),
              (0.55, 0.72, 0.40), (0.90, 0.82, 0.45))

    def draw_ground(self, ctx, t, k, d):
        """Patchwork farmland seen in perspective from the falling bus: world-fixed rows at Z = 1.12^j, so the fields
        stream up toward the horizon and grow as the bus drops."""
        hy, h = self.HY, self.h_cam(t)
        cx = BX
        haze = hex_rgb("#C9DDF0")
        vgrad(ctx, 0, hy, 0, H, (0, haze), (1, (0.35, 0.55, 0.28)))
        ctx.rectangle(-60, hy, W + 120, H - hy + 200)
        ctx.fill()
        lz = math.log(1.12)
        j0 = int(math.floor(math.log(max(1e-3, h / (H + 200 - hy))) / lz))
        j1 = int(math.ceil(math.log(h / 3.0) / lz))
        for j in range(j1, j0 - 1, -1):                               # far rows first
            z0, z1 = 1.12 ** j, 1.12 ** (j + 1)
            ya, yb = hy + h / z1, hy + h / z0                        # top (far) and bottom (near) edge
            if ya > H or yb < hy:
                continue
            fog = clamp(1.0 - (yb - hy) / 260.0) ** 1.6
            wcell = 300.0 * z0
            off = hash1(j, 5.0) * wcell
            i0 = int(math.floor(((0 - cx) * z0 - off) / wcell)) - 1
            i1 = int(math.ceil(((W - cx) * z0 - off) / wcell)) + 1
            for i in range(i0, i1 + 1):
                xa, xb = off + i * wcell, off + (i + 1) * wcell
                col = self.FIELDS[int(hash1(i, j * 1.7 + 0.3) * 7) % 7]
                col = mix(col, haze, 0.85 * fog)
                ctx.move_to(cx + xa / z1, ya)
                ctx.line_to(cx + xb / z1, ya)
                ctx.line_to(cx + xb / z0, yb)
                ctx.line_to(cx + xa / z0, yb)
                ctx.close_path()
                ctx.set_source_rgb(*col)
                ctx.fill_preserve()
                ctx.set_source_rgba(0.25, 0.32, 0.18, 0.35 * (1 - fog))
                ctx.set_line_width(max(0.6, min(3.0, (yb - ya) * 0.08)))
                ctx.stroke()
                if hash1(i, j + 0.77) < 0.22 and yb - ya > 3:          # a clump of trees in the field
                    tx = cx + (xa + xb) * 0.5 / ((z0 + z1) / 2)
                    ty = (ya + yb) / 2
                    r = 0.35 * (yb - ya)
                    ctx.arc(tx, ty, r, 0, TAU)
                    ctx.set_source_rgb(*mix((0.14, 0.36, 0.16), haze, 0.85 * fog))
                    ctx.fill()
        # two straight roads running to the horizon
        for X, wd in ((-1150.0, 26.0), (1500.0, 20.0)):
            zn = max(0.3, h / (H + 60 - hy))
            ctx.move_to(cx + (X - wd) / zn, hy + h / zn)
            ctx.line_to(cx, hy)
            ctx.line_to(cx + (X + wd) / zn, hy + h / zn)
            ctx.close_path()
            ctx.set_source_rgba(0.42, 0.42, 0.44, 0.9)
            ctx.fill()
        # distant hills on the horizon
        ctx.new_path()
        ctx.move_to(0, hy + 2)
        for xi in range(0, W + 41, 40):
            ctx.line_to(xi, hy - 18 - 14 * math.sin(xi * 0.008 + 1.0) - 7 * math.sin(xi * 0.021))
        ctx.line_to(W, hy + 2)
        ctx.close_path()
        ctx.set_source_rgb(*hex_rgb("#9DB8D2"))
        ctx.fill()
        gy = hy + h
        if gy < H + 200:
            # the landing circle and the bus shadow on the field under the bus
            ctx.save()
            ctx.translate(BX, gy + 6)
            ctx.scale(1.0, 0.16)
            ctx.arc(0, 0, 470 * (BY - hy) / h, 0, TAU)
            ctx.restore()
            ctx.set_source_rgba(1, 1, 1, 0.6)
            ctx.set_line_width(7)
            ctx.stroke()
            near = clamp(1 - (gy - BY) / 520.0)
            if near > 0:
                ctx.save()
                ctx.translate(BX + 30, gy + 4)
                ctx.scale(1.0, 0.10)
                ctx.arc(0, 0, 430 * (1.3 - 0.3 * near), 0, TAU)
                ctx.restore()
                ctx.set_source_rgba(0.05, 0.15, 0.05, 0.45 * near)
                ctx.fill()

    def draw_streaks(self, ctx, t, k):
        """Air rushing past (upward): many long streaks at high speed, few short ones when slow."""
        v = self.vis_speed(t)
        sc = self.scroll[min(len(self.scroll) - 1, int(round(t * self.FPS)))]
        n = int(6 + 16 * clamp((v - 70) / 900))
        ln = 30 + 0.16 * v
        for i in range(n):
            h1, h2 = hash1(i, 51.0), hash1(i, 53.0)
            x = 20 + 1040 * h1
            y = (h2 * (H + 400) - sc * (1.3 + 0.6 * hash1(i, 57.0))) % (H + 400) - 200
            ctx.move_to(x, y)
            ctx.line_to(x, y + ln)
        ctx.set_line_width(3)
        ctx.set_source_rgba(1, 1, 1, 0.38)
        ctx.stroke()

    # ------------------------------------------------------------ cluster
    def slot_pos(self, sl, t, d):
        u = (t - sl["ta"]) / 0.5 + 1.0
        x, y = sl["x"], sl["y"]
        y += 10 * math.sin(t * 2.3 + sl["ph"])
        x += 6 * math.sin(t * 1.7 + 2 * sl["ph"])
        if d > 0:
            y += 50 * ease_in_out(clamp(d / 1.6)) * (0.6 + 0.4 * sl["hy"])
        if u < 1.0:
            q = ease_out(clamp(u), 3)
            x0 = sl["side"] * (560 + 120 * sl["hy"]) + 15
            y0 = y - 40 - 60 * sl["hy"]
            return lerp(x0, x, q), lerp(y0, y, q) - 40 * math.sin(math.pi * q), q
        return x, y, 1.0

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.draw_sky(ctx, t, k)
        dx, dy = self.shake(t)
        ctx.save()
        ctx.translate(dx * 0.4, dy * 0.4)
        self.draw_ground(ctx, t, k, d)
        ctx.restore()
        self.draw_clouds(ctx, t)
        self.draw_streaks(ctx, t, k)
        ctx.save()
        ctx.translate(dx, dy)
        # bus sway about the ring
        sway = (0.010 + 0.010 * k) * math.sin(t * 2.1) if d < 0 else 0.010 * math.sin(t * 2.1) * math.exp(-d * 2)
        bounce = 0.0
        squash = 0.0
        if d >= 0:
            bounce = -22 * math.sin(d * 10) * math.exp(-d * 4.0) * (d < 1.5)
            squash = -0.03 * math.sin(d * 10) * math.exp(-d * 4.0)
        ox, oy = BX, BY + bounce
        rx, ry = ox + RING[0], oy + RING[1]
        # far haze umbrellas
        nh = haze(self.count(t)) if d < 0 else N_HAZE
        for j in range(nh):
            hx, hy, hz_, col = self.haze_pts[j]
            X = ox + hx + 5 * math.sin(t * 1.3 + 7 * hz_)
            Y = oy + hy + 6 * math.sin(t * 2.1 + 9 * hz_) + (40 * ease_in_out(clamp(d / 1.6)) if d > 0 else 0)
            r = 7 + 7 * hz_
            ctx.arc(X, Y, r, math.pi, TAU)
            ctx.close_path()
            ctx.set_source_rgb(*mix(col, (0.55, 0.70, 0.90), 0.45))
            ctx.fill()
        # tethers from the ring to the cluster
        live = [i for i in range(M_SLOTS) if self.slots[i]["ta"] - 0.5 <= t]
        sel = live if len(live) <= 36 else live[::max(1, len(live) // 36)]
        for i in sel:
            sl = self.slots[i]
            x, y, q = self.slot_pos(sl, t, d)
            L = sl["L"]
            ctx.move_to(rx, ry)
            sag = 30 * ease_in_out(clamp(d / 1.6)) if d > 0 else 0
            hx_, hy_ = ox + x + 0.07 * L, oy + y + 0.56 * L
            ctx.curve_to(rx, ry - 40, hx_, hy_ + 40 + sag, hx_, hy_)
        ctx.set_line_width(1.8)
        ctx.set_source_rgba(0.12, 0.12, 0.16, 0.7)
        ctx.stroke()
        # umbrellas, far first
        flapk = 0.15 + 0.35 * clamp(self.vis_speed(t) / 1000) + 0.25 * k
        for i in self.order:
            sl = self.slots[i]
            if sl["ta"] - 0.5 > t:
                continue
            x, y, q = self.slot_pos(sl, t, d)
            o = ease_out_back(clamp((t - sl["ta"] + 0.15) / 0.35), 2.2) if t < sl["ta"] + 0.2 else 1.0
            o = max(0.15, min(1.08, o))
            rot = 0.08 * (x / 450) + 0.05 * math.sin(t * 3.0 + sl["ph"]) * flapk * 2
            flap = 0.5 * flapk * math.sin(t * 13 + 3 * sl["ph"])
            draw_umbrella(ctx, ox + x, oy + y, sl["L"], o, rot, flap, sl["cols"], 0.70 + 0.30 * sl["z"])
        # bus + rigging (sways about the ring)
        ctx.save()
        ctx.translate(rx, ry)
        ctx.rotate(sway)
        ctx.translate(-rx, -ry)
        for ex, ey in RIG_EYES:
            ctx.move_to(rx, ry)
            ctx.line_to(ox + ex, oy + ey)
        ctx.set_line_width(5)
        ctx.set_source_rgb(0.15, 0.15, 0.18)
        ctx.stroke()
        ctx.arc(rx, ry, 16, 0, TAU)
        ctx.set_line_width(9)
        ctx.set_source_rgb(*INK)
        ctx.stroke_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(0.80, 0.82, 0.86)
        ctx.stroke()
        ctx.save()
        ctx.translate(ox, oy)
        draw_bus(ctx, t, squash)
        ctx.restore()
        ctx.restore()
        if d >= 0:
            self.draw_dust(ctx, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.13)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, BX, BY - 300, 1150, (1.0, 0.96, 0.85), 0.85 * a)
            ctx.set_source_rgba(1.0, 0.98, 0.92, 0.32 * math.exp(-d / 0.06))
            ctx.paint()
            ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_counter2(ctx, font, t, d)

    def draw_dust(self, ctx, d):
        for j in range(46):
            h1, h2, h3 = hash1(j, 61.0), hash1(j, 67.0), hash1(j, 71.0)
            side = -1 if j % 2 else 1
            x = BX + side * (150 + 320 * h1) + side * 260 * ease_out(clamp(d / 1.4), 2) * h2
            y = BY + 8 - 60 * ease_out(clamp(d / 1.0), 2) * h3
            r = 18 + 40 * h2 * ease_out(clamp(d / 1.2), 2)
            a = 0.55 * clamp(1 - d / 2.0)
            if a <= 0:
                continue
            g = cairo.RadialGradient(x - 0.3 * r, y - 0.3 * r, 0.1 * r, x, y, r)
            g.add_color_stop_rgba(0, 0.95, 0.92, 0.82, a)
            g.add_color_stop_rgba(1, 0.75, 0.70, 0.55, 0)
            ctx.set_source(g)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()

    # ------------------------------------------------------------ text
    QY = 560.0                   # question block (under the counter)
    CY = 300.0                   # counter block (top)
    END = "HOW CLOSE WAS YOUR GUESS?"

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.15) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 820.0, 78.0)
            font.draw(ctx, self.QUESTION[0], self.HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=12, shadow=6)
            font.draw(ctx, self.QUESTION[1], self.HX, self.QY + sz * 1.08, sz, hex_rgb("#FFD21F"), anchor="c",
                      alpha=aq, stroke=INK, stroke_w=12, shadow=6)
        if d > 0.25:
            a = ramp(d, 0.25, 0.45)
            sz = self._fit(font, (self.WHY,), 880.0, 64.0)
            kk = 0.9 + 0.1 * ease_out_back(ramp(d, 0.25, 0.55))
            ctx.save()
            ctx.translate(self.HX, self.QY + 30)
            ctx.scale(kk, kk)
            font.draw(ctx, self.WHY, 0, 0, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=11, shadow=6)
            ctx.restore()
        if d > 1.0:
            a = ramp(d, 1.0, 1.25)
            sz = self._fit(font, (self.END,), 820.0, 48.0)
            font.draw(ctx, self.END, self.HX, 662, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=10, shadow=5)

    def draw_counter2(self, ctx, font, t, d):
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.03 + 0.03 * k) * math.exp(-age / 0.07)
        if d < 0:
            f = 0.8 + 3.4 * k * k
            pop += 0.02 * k * max(0.0, math.sin(TAU * f * t)) ** 6
        col = mix(CREAM, hex_rgb("#FFE066"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.08 * ease_out_back(clamp(d / 0.35)) - 0.03 * ramp(d, 0.35, 0.8)
            col = GOLD
        pop = min(pop, 1.08)
        mph = v_term(n) * MPH
        sp = f"FALLING AT {mph:.0f} MPH" if mph >= 20 else f"FALLING AT {mph:.1f} MPH"
        if d >= 0:
            sp = f"LANDED AT {mph:.1f} MPH"
        spc = mix(hex_rgb("#FF8A7A"), hex_rgb("#9CF5B0"), ease_in_out(clamp(1 - (mph - 13.4) / 150))) if d < 0 \
            else hex_rgb("#9CF5B0")
        ctx.save()
        ctx.translate(self.HX, self.CY)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, 0, 330, (1.0, 0.80, 0.3), 0.5 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 58, 156, col, anchor="c", stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 118, 48, CREAM, anchor="c", stroke=INK,
                  stroke_w=10, tracking=3.0)
        font.draw(ctx, sp, 0, 172, 44, spc, anchor="c", stroke=INK, stroke_w=10, tracking=1.5)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def wind(self, n, rng):
        sr = au.SR
        tt = np.arange(n) / sr
        vv = np.array([self.vis_speed(x) for x in np.arange(0, n / sr + 0.1, 0.05)])
        v = np.interp(tt, np.arange(len(vv)) * 0.05, vv)
        roar = au.bandpass(rng.standard_normal(n), 180, 1600)
        roar /= np.abs(roar).max()
        roar *= 0.05 + 0.10 * np.clip((v - 70) / 900, 0, 1) ** 0.7
        k = np.clip(tt / self.T_REV, 0, 1)
        flut = au.bandpass(rng.standard_normal(n), 900, 5200)
        flut /= np.abs(flut).max()
        am = 0.55 + 0.45 * np.sin(TAU * np.cumsum(9 + 14 * k) / sr) ** 2
        flut *= am * (0.02 + 0.22 * k ** 1.5)
        tail = np.clip((self.T_TOTAL - 0.4 - tt) / 1.2, 0, 1)
        land = np.where(tt > self.T_REV, np.exp(-(tt - self.T_REV) / 0.5), 1.0)
        dip = 1 - 0.8 * np.exp(-((tt - (self.T_REV - 0.15)) / 0.12) ** 2)
        return (roar + flut) * tail * land * dip

    def audio(self):
        rng = np.random.default_rng(self.seed + 777)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=self.seed % 97 + 11, gain=0.48)
        wd = self.wind(n, rng)
        fx[:n, 0] += wd * 0.8
        fx[:n, 1] += wd * 0.8
        scale = (0, 3, 5, 7, 10)
        for i, te in enumerate(self.ev_t[1:-1], start=1):
            if te > self.T_REV - 0.35:
                continue
            k = te / self.T_REV
            side = -0.55 if i % 2 else 0.55
            # canopy pop: a short "fwump" (filtered noise sweeping up) plus a soft body thump
            pop = au.swept_noise(rng, 0.14, 260 * 2 ** (1.2 * k), 1400 * 2 ** (1.2 * k), width=0.5)
            m = len(pop)
            pop *= np.exp(-np.arange(m) / sr / 0.04) * np.minimum(1.0, np.arange(m) / sr / 0.004)
            pop /= max(1e-9, np.abs(pop).max())
            au.place(fx, pop, te - 0.03, 0.22 + 0.25 * k, side)
            au.place(fx, au.glide(170 * 2 ** k, 120 * 2 ** k, 0.12, decay=0.05, harm=0.2), te - 0.03, 0.10 + 0.08 * k,
                     side * 0.5)
            au.place(fx, au.tick(2600 + 1600 * k, 0.04), te, 0.16 + 0.10 * k, side * 0.4)
            step = scale[i % 5] + 12 * ((i // 5) % 3)
            au.place(fx, au.marimba(au.hz(self.ROOT + 19 + step), 0.25), te + 0.01, 0.07 + 0.07 * k, -side * 0.3)
            extra = drawn(self.ev_c[i]) - drawn(self.ev_c[i - 1])
            for j in range(min(4, max(0, extra - 1))):
                au.place(fx, au.tick(3200 + 700 * j, 0.03), te + 0.035 * (j + 1), 0.07 + 0.05 * k, side * 0.2)
        T = self.T_REV
        au.place(fx, au.boom(rng, 1.0, 85.0, 38.0), T, 0.40)                   # soft touchdown
        for j, dt in enumerate((0.0, 0.11, 0.20)):                              # suspension squeaks
            au.place(fx, au.glide(520 - 60 * j, 380 - 40 * j, 0.10, decay=0.05, harm=0.5), T + dt, 0.07)
        dust = au.noise(rng, 1.2, 300, 3000) * np.exp(-np.arange(int(1.2 * sr)) / sr / 0.35)
        au.place(fx, dust, T + 0.02, 0.22)
        for j, off in enumerate((0, 4, 7, 12, 16, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.6), T + 0.03 * j, 0.22, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((76, 79, 83, 88)):
            au.place(fx, au.bell(au.hz(m_), 1.4), T + 0.3 + 0.08 * j, 0.09)
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.4), self.T_TOTAL - 0.62 + 0.13 * j, 0.12)
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.04 * sr)] *= np.linspace(0, 1, int(0.04 * sr))[:, None]
        out[-int(0.25 * sr):] *= np.linspace(1, 0, int(0.25 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (self.DRIVE / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Umbrellas to Land a School Bus Softly?"
        assert len(title) <= 60
        desc = (
            "More or less than 1,000 umbrellas? Comment your number \U0001F447\n"
            "A yellow school bus falls from high above the fields, hanging under a cluster of open umbrellas. "
            "Wave after wave, more umbrellas pop open and clip on, and every one adds drag, so the falling speed "
            "under the counter drops. The bus only lands softly once its terminal speed falls to 6 m/s (13.4 mph), "
            "a typical round-parachute landing speed.\n"
            "The math: terminal speed v = sqrt(2mg / (air density x total drag area)), so umbrellas needed = "
            "(2mg / (air density x v\u00b2) - bus drag area) / umbrella drag area, rounded up. Constants: bus mass "
            "m = 11,000 kg (24,251 lb), g = 9.81 m/s\u00b2, sea-level air density 1.225 kg/m\u00b3, soft landing "
            "v = 6 m/s, the bus's own drag area 29 m\u00b2 (falling level, Cd 1.0), and a drag area of exactly "
            "1.14 m\u00b2 per umbrella (1.1 m or 43 in across, 0.95 m\u00b2, Cd 1.2). Ideal cluster: every "
            "umbrella keeps its full drag, with no shielding, no cluster losses and no umbrella turning inside out. "
            "The cluster on screen is thinned out while the counter shows every umbrella.\n"
            "Made by Predixel: I picked the school bus, the everyday umbrellas and the 6 m/s soft-landing limit. "
            "A coded 2D animation of a physics calculation with synthesized sound. No footage, samples or stock "
            "media.\n"
            "#physics #simulation #satisfying")
        assert f"{ANSWER:,}" not in desc and str(ANSWER) not in desc
        return dict(
            title=title,
            description=desc,
            tags=["umbrellas", "school bus", "how many umbrellas", "parachute", "terminal velocity", "air resistance",
                  "drag", "falling bus", "physics", "physics simulation", "prediction", "satisfying",
                  "made with code", "simulation"],
            pinned_comment="More or less than 1,000 umbrellas? \U0001F447 Closest guess gets a ✅. "
                           "What should fall next?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon school bus and umbrellas; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
