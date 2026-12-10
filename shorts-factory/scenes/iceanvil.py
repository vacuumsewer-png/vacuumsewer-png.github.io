"""ICE ANVIL (SCALE family): how many ice cubes until a red-hot anvil stops glowing?

A 50 kg steel anvil glows cherry red in a dark forge. Ice cubes are tossed onto its face, slowly at first, then
faster and faster. Each one hisses, dances, melts and boils off in a puff of steam, and the glow fades from cherry
red to dull red. The steam keeps piling up. The glow dies at the cube that takes the anvil below the Draper point
(the reveal).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * anvil: m = 50 kg (110 lb) of carbon steel starting at 800 C (1,472 F);
  * goal: below the Draper point, 525 C (977 F), where hot steel stops giving off visible light;
  * heat capacity of carbon steel from Eurocode EN 1993-1-2 (J/(kg K), theta in C):
      20-600 C   cp = 425 + 0.773 theta - 1.69e-3 theta^2 + 2.22e-6 theta^3
      600-735 C  cp = 666 + 13002 / (738 - theta)
      735-900 C  cp = 545 + 17820 / (theta - 731)      (peak of 5,000 at 735 C, the magnetic transition)
    heat to remove Q = 50 kg x integral of cp from 525 to 800 C = 13,997.5 kJ (integrated in closed form below);
  * one ice cube: 25 g from a freezer at -18 C. It absorbs
      warming the ice to 0 C   0.025 x 2.09 x 18     =  0.94 kJ
      melting                  0.025 x 334           =  8.35 kJ
      heating water to 100 C   0.025 x 4.186 x 100   = 10.47 kJ
      boiling it off           0.025 x 2,257         = 56.43 kJ
      total q = 76.18 kJ per cube;
  * cubes needed n = ceil(Q / q) = ceil(183.74) = 184 (ANSWER, 0.26 below the next integer). After 183 cubes the anvil
    is still just above 525 C. The temperature readout follows the same cp curve, so it lingers near 735 C.
Assumptions (ideal): every bit of the ice's heat comes out of the anvil (no heat lost to the air, the stump or
radiation, no steam superheating), and the whole anvil stays at one temperature. Cubes are drawn a little larger than
life. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
ANVIL_KG = 50.0
T0_C = 800.0
DRAPER_C = 525.0
CUBE_KG = 0.025
ICE_C, T_FREEZER = 2.09, -18.0
L_FUSION = 334.0
C_WATER = 4.186
L_VAPOR = 2257.0
Q_CUBE = CUBE_KG * (ICE_C * (0.0 - T_FREEZER) + L_FUSION + C_WATER * 100.0 + L_VAPOR)


def _F(th, branch):
    """Antiderivative of the EN 1993-1-2 carbon-steel cp (J/kg) on one branch."""
    if branch == 0:
        return 425 * th + 0.3865 * th ** 2 - 1.69e-3 / 3 * th ** 3 + 2.22e-6 / 4 * th ** 4
    if branch == 1:
        return 666 * th - 13002 * math.log(738 - th)
    return 545 * th + 17820 * math.log(th - 731)


def heat_above_draper(th):
    """J per kg released cooling from th down to 525 C (integral of cp)."""
    e = 0.0
    for br, (a, b) in enumerate(((525.0, 600.0), (600.0, 735.0), (735.0, 900.0))):
        lo, hi = a, min(b, th)
        if hi > lo:
            e += _F(hi, br) - _F(lo, br)
    return e


Q_NEED = ANVIL_KG * heat_above_draper(T0_C) / 1000.0          # kJ
ANSWER = int(math.ceil(Q_NEED / Q_CUBE - 1e-9))
assert (ANSWER - 1) * Q_CUBE < Q_NEED <= ANSWER * Q_CUBE
assert 0.2 < ANSWER - Q_NEED / Q_CUBE < 0.8


def temp_c(n):
    """Anvil temperature after n cubes (inverts the cp integral by bisection)."""
    e = ANVIL_KG * heat_above_draper(T0_C) - n * Q_CUBE * 1000.0
    if e <= 0:
        return DRAPER_C - 1e-3 * (-e) / ANVIL_KG / 700.0 * 1000.0
    lo, hi = DRAPER_C, T0_C
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if ANVIL_KG * heat_above_draper(mid) < e:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


assert temp_c(ANSWER - 1) > DRAPER_C > temp_c(ANSWER)


def c_to_f(c):
    return c * 9 / 5 + 32


T_REVEAL = 21.6
T_TOTAL = 24.0
AX, AY = 490.0, 1020.0           # anvil local origin (face top) on screen
SX, SY = 1.15, 1.38               # anvil drawn larger (local px -> screen)
FLIGHT = 0.42
CUBE_PX = 54.0


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def vgrad(ctx, x0, y0, x1, y1, *stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for p, c in stops:
        g.add_color_stop_rgb(p, *c)
    ctx.set_source(g)


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


GLOW_STOPS = ((800.0, (0.92, 0.20, 0.05)), (740.0, (0.86, 0.16, 0.04)), (680.0, (0.78, 0.12, 0.03)),
              (620.0, (0.68, 0.09, 0.03)), (560.0, (0.58, 0.06, 0.02)), (525.0, (0.50, 0.05, 0.02)))


def glow_color(tc):
    if tc >= GLOW_STOPS[0][0]:
        return GLOW_STOPS[0][1]
    for (t1, c1), (t0, c0) in zip(GLOW_STOPS, GLOW_STOPS[1:]):
        if tc >= t0:
            return mix(c0, c1, (tc - t0) / (t1 - t0))
    return GLOW_STOPS[-1][1]


def glow_level(tc):
    if tc <= DRAPER_C:
        return 0.0
    return 0.36 + 0.64 * ((tc - DRAPER_C) / (T0_C - DRAPER_C)) ** 1.1


# ---------------------------------------------------------------------- the anvil (local px, origin = face top)
def anvil_path(ctx):
    ctx.new_path()
    ctx.move_to(-170, 0)
    ctx.line_to(390, 0)
    ctx.line_to(392, 74)
    ctx.curve_to(330, 82, 258, 112, 248, 190)
    ctx.curve_to(244, 252, 300, 282, 386, 300)
    ctx.line_to(392, 338)
    ctx.line_to(-238, 338)
    ctx.line_to(-232, 300)
    ctx.curve_to(-150, 282, -95, 252, -98, 190)
    ctx.curve_to(-100, 122, -140, 96, -170, 92)
    ctx.curve_to(-262, 86, -342, 70, -405, 42)
    ctx.curve_to(-412, 39, -412, 33, -405, 30)
    ctx.curve_to(-330, 18, -250, 2, -170, 0)
    ctx.close_path()


def face_path(ctx):
    ctx.new_path()
    ctx.move_to(-170, 0)
    ctx.line_to(390, 0)
    ctx.line_to(370, -26)
    ctx.line_to(-162, -26)
    ctx.curve_to(-250, -24, -330, 8, -400, 27)
    ctx.curve_to(-330, 18, -250, 2, -170, 0)
    ctx.close_path()


def draw_anvil(ctx, gl, gcol, t):
    steel_t, steel_b = (0.30, 0.31, 0.35), (0.09, 0.09, 0.11)
    hot_t = mix(gcol, (1.0, 0.55, 0.30), 0.15 * gl)
    # body
    anvil_path(ctx)
    vgrad(ctx, 0, 0, 0, 338, (0, mix(steel_t, hot_t, gl)), (0.45, mix(mix(steel_t, steel_b, 0.5), lerp_c(gcol, 0.8), gl)),
          (1, mix(steel_b, mix(gcol, (0.15, 0.01, 0.0), 0.55), gl)))
    ctx.fill_preserve()
    ctx.save()
    ctx.clip()
    vgrad(ctx, -410, 0, 395, 0, (0, (0, 0, 0)), (0.35, (1, 1, 1)), (1, (0, 0, 0)))   # rounded sides
    ctx.paint_with_alpha(0.10)
    ctx.rectangle(-170, 6, 560, 10)                                                   # top-edge highlight
    ctx.set_source_rgba(*mix((0.8, 0.82, 0.88), (1.0, 0.95, 0.7), gl), 0.35 + 0.3 * gl)
    ctx.fill()
    ctx.rectangle(-240, 300, 640, 40)                                                 # foot shading
    ctx.set_source_rgba(0, 0, 0, 0.25)
    ctx.fill()
    ctx.move_to(-170, 92)                                                             # waist step line
    ctx.curve_to(-120, 96, -100, 60, -60, 74)
    ctx.line_to(392, 74)
    ctx.set_source_rgba(0, 0, 0, 0.25)
    ctx.set_line_width(4)
    ctx.stroke()
    ctx.restore()
    anvil_path(ctx)
    ink(ctx, 6)
    # polished face (brightest when hot)
    face_path(ctx)
    cold_face = (0.62, 0.64, 0.70)
    hot_face = mix(gcol, (1.0, 0.62, 0.35), 0.30)
    vgrad(ctx, 0, -26, 0, 0, (0, mix(lerp_c(cold_face, 1.15), hot_face, gl)), (1, mix((0.38, 0.40, 0.45), gcol, gl)))
    ctx.fill_preserve()
    ink(ctx, 5)
    # hardy and pritchel holes
    ctx.move_to(306, -18)
    ctx.line_to(334, -18)
    ctx.line_to(330, -7)
    ctx.line_to(302, -7)
    ctx.close_path()
    ctx.set_source_rgb(*mix((0.05, 0.05, 0.06), (0.35, 0.05, 0.0), gl))
    ctx.fill()
    ctx.save()
    ctx.translate(264, -13)
    ctx.scale(1.0, 0.45)
    ctx.arc(0, 0, 9, 0, TAU)
    ctx.restore()
    ctx.fill()


def lerp_c(c, k):
    return tuple(min(1.0, x * k) for x in c)


def draw_cube(ctx, x, y, s, rot, melt):
    """Pseudo-3D ice cube: frosty front, bright top, shaded side, outline. (x, y) = bottom center."""
    if s < 2:
        return
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    d = 0.32 * s
    r = 0.18 * s * (1 + 1.5 * melt)
    # side
    ctx.move_to(s / 2, 0)
    ctx.line_to(s / 2 + d, -d * 0.7)
    ctx.line_to(s / 2 + d, -s - d * 0.7)
    ctx.line_to(s / 2, -s)
    ctx.close_path()
    ctx.set_source_rgba(0.55, 0.78, 0.95, 0.95)
    ctx.fill_preserve()
    ink(ctx, max(1.5, 0.06 * s))
    # top
    ctx.move_to(-s / 2, -s)
    ctx.line_to(s / 2, -s)
    ctx.line_to(s / 2 + d, -s - d * 0.7)
    ctx.line_to(-s / 2 + d, -s - d * 0.7)
    ctx.close_path()
    ctx.set_source_rgba(0.93, 0.98, 1.0, 0.98)
    ctx.fill_preserve()
    ink(ctx, max(1.5, 0.06 * s))
    # front
    rounded_rect(ctx, -s / 2, -s, s, s, r)
    g = cairo.LinearGradient(-s / 2, -s, s / 2, 0)
    g.add_color_stop_rgba(0, 0.95, 0.99, 1.0, 0.97)
    g.add_color_stop_rgba(0.55, 0.72, 0.88, 0.98, 0.95)
    g.add_color_stop_rgba(1, 0.50, 0.72, 0.92, 0.95)
    ctx.set_source(g)
    ctx.fill_preserve()
    ink(ctx, max(1.5, 0.06 * s))
    ctx.move_to(-0.30 * s, -0.78 * s)
    ctx.line_to(-0.30 * s, -0.40 * s)
    ctx.set_line_width(max(1.0, 0.09 * s))
    ctx.set_source_rgba(1, 1, 1, 0.8)
    ctx.stroke()
    ctx.restore()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY ICE CUBES", "UNTIL IT STOPS GLOWING?")
    WHY = "STEEL STOPS GLOWING BELOW 977°F (525°C)"
    UNIT = ("ICE CUBE", "ICE CUBES")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    HX = 475.0
    ROOT = 43
    EQ = ((50, -10.0), (120, -5.0), (300, -1.0), (900, 0.0), (3000, 1.0), (8000, 0.0), (16000, -5.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        # one cube per event, landings closer together toward the reveal; the last cube lands at the reveal
        last = self.T_REV - 0.45
        self.ev_t = [last * ((n - 1) / (ANSWER - 2)) ** 0.685 for n in range(1, ANSWER)] + [self.T_REV]
        self.ev_c = list(range(1, ANSWER + 1))
        self.land = [-0.35] + self.ev_t[1:]
        self.cubes = []
        for i, tl in enumerate(self.land):
            h1, h2, h3 = hash1(i, 3.0), hash1(i, 5.0), hash1(i, 7.0)
            xl = -120 + 450 * ((i * 0.618034 + 0.2 * h1) % 1.0)
            side = -1 if i % 2 == 0 else 1
            self.cubes.append(dict(tl=tl, xl=xl, depth=-4 - 16 * h2, side=side, ph=TAU * h3, h1=h1,
                                   rot0=(h2 - 0.5) * 3.0, last=(i == len(self.land) - 1)))
        # steam puffs: (t0, x0, y0, vx, vy, r0, r1, life, alpha)
        puffs = []
        for i, c in enumerate(self.cubes):
            npf = (12 if c["tl"] < 6 else 8 if c["tl"] < 13 else 5) if not c["last"] else 44
            for j in range(npf):
                h1, h2, h3 = hash1(i * 31 + j, 11.0), hash1(i * 31 + j, 13.0), hash1(i * 31 + j, 17.0)
                t0 = c["tl"] + (0.11 * j if not c["last"] else 0.025 * j)
                life = 2.2 + 1.0 * h1
                sc = 1.25 - 0.05 * j if not c["last"] else 1.5
                puffs.append((t0, AX + SX * c["xl"] + 30 * (h2 - 0.5), AY + SY * c["depth"] - 10, 70 * (h3 - 0.5),
                              -(110 + 90 * h1) * (1.4 if c["last"] else 1.0), 14 * sc, (70 + 60 * h2) * sc, life,
                              (0.26 + 0.12 * h3) * max(0.3, sc)))
        self.puffs = sorted(puffs)
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            anvil_kg=ANVIL_KG, anvil_lb=round(ANVIL_KG / 0.45359237), steel_cp='EN 1993-1-2 carbon steel', start_c=T0_C,
            start_f=c_to_f(T0_C), draper_c=DRAPER_C, draper_f=c_to_f(DRAPER_C), heat_to_remove_kj=round(Q_NEED, 1),
            cube_g=CUBE_KG * 1000, cube_start_c=T_FREEZER, heat_per_cube_kj=round(Q_CUBE, 3),
            exact_cubes=round(Q_NEED / Q_CUBE, 3),
            temp_after_one_fewer_c=round(temp_c(ANSWER - 1), 2), temp_after_answer_c=round(temp_c(ANSWER), 2),
            glow_dies_s=T_REVEAL,
            note="answer = ceil(m_anvil x integral cp dT (525-800 C) / heat per cube); heat per cube = warm ice + melt + heat "
                 "water to 100 C + boil; cp of carbon steel from EN 1993-1-2 integrated 525-800 C; one cube per event, the counter is exact")
        self.stats["last_count_before_reveal"] = pre[-1]
        self.stats["first_counts"] = self.ev_c[:8]
        self.stats["events"] = len(self.ev_t)

    # ------------------------------------------------------------ state
    def temp_now(self, t):
        return temp_c(self.count_f(t))

    def glow_now(self, t):
        d = t - self.T_REV
        tc = self.temp_now(t)
        if d < 0:
            return glow_level(max(tc, DRAPER_C + 0.5)), glow_color(tc)
        g0 = glow_level(temp_c(ANSWER - 1))
        return g0 * (1 - ease_out(clamp(d / 0.7), 2)), glow_color(DRAPER_C)

    def shake(self, t):
        k = self.progress(t)
        age, e = self.since_event(t)
        amp = 0.4 + 5.0 * k ** 2.5
        if e > 0 and t < self.T_REV:
            amp += (1.0 + 4.0 * k) * math.exp(-age / 0.08)
        d = t - self.T_REV
        if 0 <= d < 1.2:
            amp = 14.0 * math.exp(-d / 0.2) + 1.0
        intro = 230.0 * (1 - ease_out(clamp(t / 1.2), 3))
        return amp * math.sin(t * 83.0) + intro, amp * math.cos(t * 67.0)

    # ------------------------------------------------------------ backdrop: dark forge
    def draw_forge(self, ctx, t, k, gl, gcol):
        vgrad(ctx, 0, 0, 0, H, (0, (0.07, 0.05, 0.05)), (0.6, (0.16, 0.10, 0.08)), (1, (0.10, 0.07, 0.06)))
        ctx.rectangle(-300, 0, W + 600, H)
        ctx.fill()
        # brick wall
        ctx.set_line_width(3)
        bh, bw = 58, 150
        for row in range(int(1430 / bh) + 1):
            y = row * bh
            off = (row % 2) * bw / 2
            for col in range(-3, int(W / bw) + 2):
                x = col * bw + off
                h1 = hash1(row * 17 + col, 3.0)
                rounded_rect(ctx, x + 3, y + 3, bw - 6, bh - 6, 6)
                ctx.set_source_rgb(*mix((0.20, 0.11, 0.08), (0.28, 0.15, 0.10), h1))
                ctx.fill()
        # wall light from the anvil (fades with the glow) and the side forge (steady flicker)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, AX, AY + 60, 900, gcol, 0.55 * gl)
        fl = 0.85 + 0.1 * math.sin(t * 11) + 0.05 * math.sin(t * 27 + 1)
        glow(ctx, 1080, 1180, 620, (1.0, 0.45, 0.12), 0.28 * fl)
        ctx.restore()
        # tongs and a hammer hanging on the wall (silhouettes)
        ctx.set_source_rgba(0.04, 0.03, 0.03, 0.9)
        for x0, ang in ((120, 0.10), (175, -0.06)):
            ctx.save()
            ctx.translate(x0, 640)
            ctx.rotate(ang)
            ctx.rectangle(-5, 0, 10, 330)
            ctx.rectangle(6, 0, 8, 320)
            ctx.fill()
            ctx.restore()
        ctx.rectangle(880, 650, 12, 260)
        ctx.fill()
        rounded_rect(ctx, 852, 640, 70, 40, 6)
        ctx.fill()
        ctx.arc(140, 630, 10, 0, TAU)
        ctx.fill()
        # stone floor
        fy = 1530
        vgrad(ctx, 0, fy, 0, H, (0, (0.17, 0.13, 0.11)), (1, (0.06, 0.05, 0.05)))
        ctx.rectangle(-300, fy, W + 600, H - fy)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        ctx.translate(AX, fy + 60)
        ctx.scale(1.0, 0.25)
        glow(ctx, 0, 0, 700, gcol, 0.45 * gl)
        ctx.restore()
        ctx.set_line_width(3)
        ctx.set_source_rgba(0, 0, 0, 0.45)
        for j in range(5):
            y = fy + 20 + j * (24 + 12 * j)
            ctx.move_to(0, y)
            ctx.line_to(W, y)
        ctx.stroke()
        # forge coals at the right edge
        ctx.save()
        rounded_rect(ctx, 990, 1080, 160, 200, 18)
        ctx.set_source_rgb(0.12, 0.10, 0.10)
        ctx.fill_preserve()
        ink(ctx, 5)
        for j in range(9):
            h1 = hash1(j, 81.0)
            x = 1005 + 70 * h1 + 10 * (j % 3)
            y = 1095 + 10 * (j % 2)
            b = 0.6 + 0.4 * math.sin(t * (5 + 3 * h1) + 6 * h1)
            ctx.arc(x, y, 14, 0, TAU)
            ctx.set_source_rgb(1.0 * b, 0.42 * b, 0.10 * b)
            ctx.fill()
        ctx.restore()

    def draw_stump(self, ctx):
        top, bot = AY + 455, AY + 720
        ctx.new_path()
        ctx.move_to(AX - 250, top)
        ctx.line_to(AX + 270, top)
        ctx.curve_to(AX + 285, top + 120, AX + 290, bot - 60, AX + 320, bot)
        ctx.line_to(AX - 300, bot)
        ctx.curve_to(AX - 270, bot - 60, AX - 265, top + 120, AX - 250, top)
        ctx.close_path()
        vgrad(ctx, AX - 300, 0, AX + 320, 0, (0, (0.18, 0.10, 0.05)), (0.35, (0.42, 0.25, 0.12)),
              (1, (0.14, 0.08, 0.04)))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        ctx.set_line_width(4)
        ctx.set_source_rgba(0.08, 0.04, 0.02, 0.6)
        for j in range(12):
            x = AX - 250 + j * 46 + 12 * hash1(j, 91.0)
            ctx.move_to(x, top)
            ctx.curve_to(x + 8, top + 100, x - 6, bot - 100, x + 4 * (j - 6), bot)
        ctx.stroke()
        ctx.restore()
        ctx.new_path()
        ctx.move_to(AX - 250, top)
        ctx.line_to(AX + 270, top)
        ctx.curve_to(AX + 285, top + 120, AX + 290, bot - 60, AX + 320, bot)
        ctx.line_to(AX - 300, bot)
        ctx.curve_to(AX - 270, bot - 60, AX - 265, top + 120, AX - 250, top)
        ctx.close_path()
        ink(ctx, 5)

    # ------------------------------------------------------------ cubes and steam
    def cube_state(self, c, t):
        """Returns (x, y, size, rot, melt, phase) in screen px or None."""
        u = (t - c["tl"]) / FLIGHT + 1.0
        if u < 0:
            return None
        xl, yl = AX + SX * c["xl"], AY + SY * c["depth"]
        if u < 1.0:
            x0 = (-80 if c["side"] < 0 else W + 80)
            y0 = 940 - 40 * c["h1"]
            x = lerp(x0, xl, u)
            y = lerp(y0, yl, u) - 190 * math.sin(math.pi * u) * (0.6 + 0.4 * c["h1"]) + 220 * u * u * 0
            return x, y, CUBE_PX, c["rot0"] * (1 - u) + 0.6 * math.sin(u * 6), 0.0, "fly"
        a = t - c["tl"]
        dur = 1.1 if not c["last"] else 0.7
        m = clamp(a / dur)
        if m >= 1.0:
            return None
        jit = (3.0 + 4.0 * (1 - m)) * math.sin(a * 42 + c["ph"])
        hop = abs(math.sin(a * 21 + c["ph"])) * 5 * (1 - m)
        bounce = 14 * math.exp(-a / 0.05) * abs(math.sin(a * 40)) if a < 0.15 else 0.0
        return xl + jit, yl - hop - bounce, CUBE_PX * (1 - m) ** 0.55, 0.05 * math.sin(a * 30 + c["ph"]), m, "melt"

    def draw_water(self, ctx, c, t):
        a = t - c["tl"]
        if a < 0.3 or a > 1.9:
            return
        r = 15 * (1 - ramp(a, 0.9, 1.9)) * ramp(a, 0.3, 0.5)
        if r < 1:
            return
        x = AX + SX * c["xl"] + 8 * math.sin(a * 23 + c["ph"])
        y = AY + SY * c["depth"] + 2
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(1.0, 0.45)
        ctx.arc(0, 0, r * 1.4, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0.75, 0.90, 1.0, 0.85)
        ctx.fill()

    def draw_steam(self, ctx, t, k):
        # accumulated haze: builds with the cube count
        n = self.count(t) if t < self.T_REV else ANSWER
        hz = (n / ANSWER) ** 1.2
        d = t - self.T_REV
        if d > 0:
            hz += 0.6 * math.exp(-d / 1.5) * ramp(d, 0, 0.2)
        for j in range(5):
            cx = AX - 300 + j * 160 + 60 * math.sin(t * 0.5 + j)
            cy = AY - 170 - 50 * j % 3 + 20 * math.sin(t * 0.7 + 2 * j)
            r = 260 + 40 * j % 3
            g = cairo.RadialGradient(cx, cy, 10, cx, cy, r)
            g.add_color_stop_rgba(0, 0.85, 0.85, 0.88, 0.20 * hz)
            g.add_color_stop_rgba(1, 0.85, 0.85, 0.88, 0)
            ctx.set_source(g)
            ctx.arc(cx, cy, r, 0, TAU)
            ctx.fill()
        for (t0, x0, y0, vx, vy, r0, r1, life, al) in self.puffs:
            if t0 > t:
                break
            age = t - t0
            if age > life:
                continue
            q = age / life
            x = x0 + vx * age + 18 * math.sin(age * 2.2 + x0)
            y = y0 + vy * age * (1 - 0.35 * q)
            r = lerp(r0, r1, ease_out(q, 2))
            a = al * (1 - q) ** 1.3 * min(1.0, age / 0.08)
            g = cairo.RadialGradient(x - 0.3 * r, y - 0.35 * r, 0.05 * r, x, y, r)
            g.add_color_stop_rgba(0, 1.0, 1.0, 1.0, a)
            g.add_color_stop_rgba(0.6, 0.88, 0.88, 0.92, a * 0.6)
            g.add_color_stop_rgba(1, 0.80, 0.80, 0.85, 0)
            ctx.set_source(g)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()

    def draw_splash(self, ctx, c, t):
        a = t - c["tl"]
        if a < 0 or a > 0.45:
            return
        for j in range(7):
            h1, h2 = hash1(j, c["xl"]), hash1(j + 9, c["xl"])
            vx = (h1 - 0.5) * 520
            vy = -(220 + 260 * h2)
            x = AX + SX * c["xl"] + vx * a
            y = AY + SY * c["depth"] + vy * a + 0.5 * 2400 * a * a
            ctx.arc(x, y, 4.5 * (1 - a / 0.45) + 1, 0, TAU)
            ctx.set_source_rgba(0.85, 0.95, 1.0, 0.9)
            ctx.fill()

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        gl, gcol = self.glow_now(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        dx, dy = self.shake(t)
        ctx.save()
        ctx.translate(0.55 * dx, 0.3 * dy)
        self.draw_forge(ctx, t, k, gl, gcol)
        ctx.restore()
        ctx.save()
        ctx.translate(dx, dy)
        self.draw_stump(ctx)
        # halo around the hot anvil
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, AX, AY + 180, 760, gcol, 0.55 * gl)
        ctx.restore()
        ctx.save()
        ctx.translate(AX, AY)
        ctx.scale(SX, SY)
        draw_anvil(ctx, gl, gcol, t)
        ctx.restore()
        for c in self.cubes:
            self.draw_water(ctx, c, t)
        for c in self.cubes:
            st = self.cube_state(c, t)
            if st is None or st[5] != "melt":
                continue
            x, y, s, rot, m, _ = st
            draw_cube(ctx, x, y, s, rot, m)
            # hot contact rim under the cube
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, x, y, 0.9 * CUBE_PX, (1.0, 0.95, 0.9), 0.25 * (1 - m))
            ctx.restore()
        for c in self.cubes:
            self.draw_splash(ctx, c, t)
        self.draw_steam(ctx, t, k)
        for c in self.cubes:                                    # cubes in flight are in front of the steam
            st = self.cube_state(c, t)
            if st is None or st[5] != "fly":
                continue
            x, y, s, rot, m, _ = st
            draw_cube(ctx, x, y, s, rot, 0.0)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.13)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, AX, AY - 60, 1100, (1.0, 0.96, 0.92), 0.80 * a)
            ctx.set_source_rgba(1.0, 0.98, 0.95, 0.30 * math.exp(-d / 0.06))
            ctx.paint()
            ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_counter2(ctx, font, t, d)

    # ------------------------------------------------------------ text
    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.15) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 860.0, 96.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 255, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 255 + sz * 1.08, sz, hex_rgb("#FF8A3D"), anchor="c", alpha=aq,
                      stroke=INK, stroke_w=14, shadow=7)
        if d > 0.25:
            a = ramp(d, 0.25, 0.45)
            sz = self._fit(font, (self.WHY,), 900.0, 70.0)
            kk = 0.9 + 0.1 * ease_out_back(ramp(d, 0.25, 0.55))
            ctx.save()
            ctx.translate(self.HX, 320)
            ctx.scale(kk, kk)
            font.draw(ctx, self.WHY, 0, 0, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    def draw_counter2(self, ctx, font, t, d):
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.06 + 0.08 * k) * math.exp(-age / 0.07)
        if d < 0:
            f = 0.8 + 3.4 * k * k
            pop += 0.05 * k * max(0.0, math.sin(TAU * f * t)) ** 6
        col = mix(CREAM, hex_rgb("#BFEFFF"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.22 * ease_out_back(clamp(d / 0.35)) - 0.06 * ramp(d, 0.35, 0.8)
            col = GOLD
        tf = c_to_f(temp_c(n))
        tl = f"ANVIL AT {tf:,.0f}°F"
        tcol = mix(glow_color(temp_c(n)), (1, 1, 1), 0.55) if d < 0 else hex_rgb("#BFEFFF")
        ctx.save()
        ctx.translate(self.HX, 470)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, 0, 330, (0.6, 0.85, 1.0), 0.45 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 58, 168, col, anchor="c", stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 122, 52, CREAM, anchor="c", stroke=INK,
                  stroke_w=10, tracking=3.0)
        font.draw(ctx, tl, 0, 184, 50, tcol, anchor="c", stroke=INK, stroke_w=10, tracking=1.5)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def hiss(self, rng, dur, f_lo, f_hi, crackle):
        sr = au.SR
        m = int(dur * sr)
        x = au.bandpass(rng.standard_normal(m), f_lo, f_hi)
        tt = np.arange(m) / sr
        env = np.minimum(1.0, tt / 0.012) * np.exp(-tt / (dur * 0.38))
        cr = 1.0 + crackle * (rng.random(m) < 0.004).astype(float) * 6.0
        cr = np.convolve(cr, np.ones(40) / 40, mode="same") * 40 / 40
        x = x * env * (0.7 + 0.3 * np.sin(TAU * 31 * tt + rng.uniform(0, TAU))) * np.minimum(cr, 3.0)
        return x / max(1e-9, np.abs(x).max())

    def ambience(self, n, rng):
        sr = au.SR
        tt = np.arange(n) / sr
        rum = au.bandpass(rng.standard_normal(n), 70, 420)
        rum /= np.abs(rum).max()
        crk = np.zeros(n)
        for ti in np.sort(rng.uniform(0, n / sr, 90)):
            i = int(ti * sr)
            m = min(n - i, int(0.012 * sr))
            crk[i:i + m] += rng.standard_normal(m) * np.exp(-np.arange(m) / sr / 0.003) * rng.uniform(0.3, 1.0)
        crk = au.bandpass(crk, 1200, 7000)
        crk /= max(1e-9, np.abs(crk).max())
        tail = np.clip((self.T_TOTAL - 0.4 - tt) / 1.2, 0, 1)
        return (0.07 * rum + 0.05 * crk) * tail

    def audio(self):
        rng = np.random.default_rng(self.seed + 991)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=self.seed % 97 + 23, gain=0.34,
                                 bpm0=90.0, bpm1=128.0)
        amb = self.ambience(n, rng)
        fx[:n, 0] += amb
        fx[:n, 1] += amb
        hb = np.zeros((n + tail, 2))                               # hiss layer, shortened as the rate rises
        scale = (0, 3, 7, 10, 12)
        accents, last_acc = [], -9.0
        for i, c in enumerate(self.cubes):
            te = c["tl"]
            if c["last"] or te > self.T_REV - 0.35:
                continue
            k = clamp(te / self.T_REV)
            pan = clamp((c["xl"] - 100) / 350, -0.7, 0.7)
            acc = te >= 0 and te - last_acc >= 0.85
            if te >= 0:
                au.place(fx, au.tick(3000 + 2000 * k, 0.04), te, 0.26 + 0.10 * k, pan)
            if acc:                                                # accent: ring of the anvil plus a chip note
                last_acc = te
                accents.append(te)
                au.place(fx, au.bell(au.hz(86 + 12 * k) * (1 + 0.03 * c["h1"]), 0.45), te, 0.22 + 0.12 * k, pan)
                au.place(fx, au.clap(rng, 0.08), te, 0.30 + 0.25 * k, pan * 0.5)
                step = scale[len(accents) % 5] + 12 * ((len(accents) // 5) % 2)
                au.place(fx, au.chip(au.hz(self.ROOT + 24 + step), 0.18), te + 0.01, 0.10 + 0.08 * k, -pan * 0.3)
            hd = 0.9 - 0.6 * k
            hs = self.hiss(rng, hd, 2600 * 2 ** (0.5 * k), 8500 * 2 ** (0.2 * k), 0.6 + 0.6 * k)
            au.place(hb, hs, max(0.0, te + 0.03), (0.11 + 0.10 * k) * (1.0 - 0.45 * k), pan)
        fx += hb
        gduck = np.ones(n + tail)                                  # whole mix dips just before each accent
        for te in accents:
            i0, i1 = int((te - 0.07) * sr), int((te + 0.005) * sr)
            if 0 <= i0 < i1 <= n:
                gduck[i0:i1] *= 0.18 + 0.82 * np.cos(np.linspace(0, np.pi, i1 - i0)) ** 2
        T = self.T_REV
        big = self.hiss(rng, 2.4, 1800, 9000, 1.2)
        au.place(fx, big, T, 0.55)
        au.place(fx, au.bell(au.hz(69), 2.4), T + 0.05, 0.16)                  # the cooled anvil rings
        au.place(fx, au.bell(au.hz(76), 2.0), T + 0.08, 0.08, 0.3)
        for j, off in enumerate((0, 3, 7, 12, 15, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.6), T + 0.03 * j, 0.20, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((60, 63, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.4), self.T_TOTAL - 0.62 + 0.13 * j, 0.12)
        mix_ = (au.reverb(fx, rng, decay=1.3, wet=0.16) + bed) * gduck[:, None]
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.04 * sr)] *= np.linspace(0, 1, int(0.04 * sr))[:, None]
        out[-int(0.25 * sr):] *= np.linspace(1, 0, int(0.25 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (self.DRIVE / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Ice Cubes Until a Red-Hot Anvil Stops Glowing?"
        assert len(title) <= 60
        desc = (
            "More or less than 100 ice cubes? Comment your number \U0001F447\n"
            "A 50 kg (110 lb) steel anvil glows cherry red in a dark forge. Ice cubes land on it, faster and faster. "
            "Each one hisses, melts and boils away as steam, and the anvil cools a little. The glow fades from "
            "cherry red to dull red, and it dies when the anvil drops below the Draper point, 525\u00b0C "
            "(977\u00b0F), the temperature where hot steel stops giving off visible light.\n"
            "The math: the anvil starts at 800\u00b0C (1,472\u00b0F). The heat capacity of carbon steel comes from "
            "Eurocode EN 1993-1-2, and it is not constant: it climbs to a sharp peak near 735\u00b0C, so cooling "
            "from 800\u00b0C to 525\u00b0C releases about 14,000 kJ. Each 25 g ice cube comes from a -18\u00b0C "
            "(0\u00b0F) freezer and soaks up about 76 kJ four ways: warming the ice, melting it (334 kJ/kg), "
            "heating the water to 100\u00b0C and boiling it off (2,257 kJ/kg). Boiling takes by far the most. "
            "Ideal case: all of the ice's heat comes out of the anvil, none is lost to the air or the stump, and the "
            "whole anvil stays at one temperature. The cubes are drawn a little larger than life.\n"
            "Made by Predixel: I picked the 50 kg anvil, the freezer ice cubes and the glow-out point as the finish "
            "line. A coded 2D animation of a physics calculation with synthesized sound. No footage, samples or "
            "stock media.\n"
            "#physics #simulation #satisfying")
        assert f" {ANSWER} " not in desc and f"{ANSWER} cubes" not in desc and f"{ANSWER} ice" not in desc
        return dict(
            title=title,
            description=desc,
            tags=["ice cubes", "anvil", "red hot", "red hot metal", "glowing steel", "how many ice cubes", "steam",
                  "heat", "physics", "physics simulation", "prediction", "satisfying", "made with code",
                  "simulation"],
            pinned_comment="Over or under 100 ice cubes? \U0001F447 Nearest number wins a ✅. "
                           "What should we cool down next?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon anvil and ice cubes; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
