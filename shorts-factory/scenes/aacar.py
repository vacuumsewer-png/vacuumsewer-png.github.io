"""AA CAR (SCALE family): how many AA batteries until this car starts?

Night, a dark garage. A small silver car faces the camera with its hood up. On the concrete floor in front of it a
battery bank grows: AA alkaline cells click in eight at a time as series strings (8 x 1.5 V class cells for a 12 V
string), and each new string is added in parallel. Heavy cables run to the car's battery terminals. With every
string the headlights glow a little brighter and the starter tries to turn the engine (a click, a groan, a fraction
of a turn). The garage light shifts from cool blue to hot amber as the available current rises. The engine cranks
and starts only when the bank can push the starter's current while holding a workable cranking voltage (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * starter current for a small 4-cylinder gasoline car: 150 A (typical 100 to 200 A while cranking);
  * minimum cranking voltage 9.6 V (the classic load-test limit for a 12 V system);
  * fresh alkaline AA: 1.6 V open circuit (1.5 V nominal), about 0.15 ohm internal resistance at room temperature;
  * one string of 8 in series: 12.8 V open circuit and 1.2 ohm inside;
  * amps per string held at 9.6 V: (12.8 - 9.6) / 1.2 = 2.667 A;
  * strings = ceil(150 / 2.667) = ceil(56.25) = 57, ANSWER = 8 x 57 = 456 batteries.
  Cross-check (whole bank as one source): V = 12.8 - 150 x 1.2 / n. n = 57 gives 9.642 V (enough), n = 56 gives
  9.586 V (sags below 9.6 V).
Ideal case: fresh cells at room temperature, the load shared evenly, zero-resistance wiring, a few seconds of
cranking. The seed only changes cosmetics. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
I_START = 150.0
V_CRANK = 9.6
V_OC = 1.6
R_CELL = 0.15
CELLS = 8
V_STR = CELLS * V_OC
R_STR = CELLS * R_CELL
I_STR = (V_STR - V_CRANK) / R_STR
EXACT_STR = I_START / I_STR
STRINGS = int(math.ceil(EXACT_STR - 1e-9))
ANSWER = CELLS * STRINGS


def v_bank(n, amps=I_START):
    return V_STR - amps * R_STR / n


assert v_bank(STRINGS) >= V_CRANK > v_bank(STRINGS - 1)

T_REVEAL = 22.0
T_TOTAL = 24.6
T_CATCH = 0.5                     # the engine catches this long after the starter engages at the reveal


def join_times():
    t_last = T_REVEAL - 0.7
    ts = [t_last * ((n - 1) / (STRINGS - 2)) ** 0.9 for n in range(1, STRINGS)]
    return ts + [T_REVEAL]


JOIN = join_times()
CX, GY = 470.0, 1290.0           # car centre x, floor line under the tires


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def ink(ctx, w, a=1.0):
    ctx.set_source_rgba(*INK, a)
    ctx.set_line_width(w)
    ctx.stroke()


# ---------------------------------------------------------------------- bank layout
PER_ROW = 6
CELL_W, CELL_H, CELL_GAP = 12.0, 13.0, 1.0
STR_GAP = 38.0
ROW_Y0, ROW_DY = 1336.0, 15.0
STR_W = CELLS * (CELL_W + CELL_GAP) - CELL_GAP
X0 = CX - (PER_ROW * STR_W + (PER_ROW - 1) * STR_GAP) / 2


def string_pos(n):
    """Top-left of string n (1-based)."""
    r, c = divmod(n - 1, PER_ROW)
    return X0 + c * (STR_W + STR_GAP), ROW_Y0 + r * ROW_DY


def make_garage():
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    g = cairo.LinearGradient(0, 0, 0, GY)
    g.add_color_stop_rgb(0, 0.04, 0.06, 0.11)
    g.add_color_stop_rgb(1, 0.10, 0.14, 0.22)
    ctx.set_source(g)
    ctx.paint()
    # closed sectional garage door behind the car
    rounded_rect(ctx, 30, 420, 880, GY - 410, 6)
    ctx.set_source_rgb(0.13, 0.17, 0.25)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.03, 0.04, 0.07)
    ctx.set_line_width(6)
    ctx.stroke()
    for y in range(520, int(GY), 110):
        ctx.rectangle(34, y, 872, 5)
        ctx.set_source_rgb(0.06, 0.08, 0.13)
        ctx.fill()
        ctx.rectangle(34, y + 5, 872, 3)
        ctx.set_source_rgba(0.35, 0.42, 0.55, 0.35)
        ctx.fill()
    # shelf with cans on the right wall (decor only)
    ctx.rectangle(925, 760, 160, 10)
    ctx.set_source_rgb(0.20, 0.16, 0.12)
    ctx.fill()
    for x, h_, col in ((935, 60, (0.35, 0.20, 0.15)), (978, 46, (0.22, 0.28, 0.35)), (1018, 70, (0.30, 0.30, 0.18))):
        rounded_rect(ctx, x, 760 - h_, 36, h_, 4)
        ctx.set_source_rgb(*col)
        ctx.fill()
    # floor
    g = cairo.LinearGradient(0, GY - 40, 0, H)
    g.add_color_stop_rgb(0, 0.17, 0.19, 0.23)
    g.add_color_stop_rgb(1, 0.07, 0.08, 0.10)
    ctx.set_source(g)
    ctx.rectangle(0, GY - 40, W, H - GY + 40)
    ctx.fill()
    rng = np.random.default_rng(4)
    for _ in range(1800):
        x, y = rng.uniform(0, W), rng.uniform(GY - 30, H)
        ctx.rectangle(x, y, 2, 2)
        c = rng.uniform(0.0, 0.25)
        ctx.set_source_rgba(c, c, c + 0.02, 0.5)
        ctx.fill()
    for y in (1420.0, 1640.0):                                # expansion joints
        ctx.move_to(0, y)
        ctx.line_to(W, y + 10)
    ctx.set_source_rgba(0, 0, 0, 0.45)
    ctx.set_line_width(3)
    ctx.stroke()
    ctx.save()                                                 # oil stain
    ctx.translate(700, 1700)
    ctx.scale(1.0, 0.3)
    gg = cairo.RadialGradient(0, 0, 0, 0, 0, 140)
    gg.add_color_stop_rgba(0, 0.02, 0.02, 0.03, 0.55)
    gg.add_color_stop_rgba(1, 0.02, 0.02, 0.03, 0)
    ctx.set_source(gg)
    ctx.arc(0, 0, 140, 0, TAU)
    ctx.fill()
    ctx.restore()
    surf.flush()
    return surf


SILVER_L = hex_rgb("#E4E8EE")
SILVER = hex_rgb("#A9B0BB")
SILVER_D = hex_rgb("#5E6572")


def make_car():
    """Static parts of the car (origin = (320, 700) is the floor point under the car centre)."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 800, 760)
    ctx = cairo.Context(surf)
    ctx.translate(400, 700)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    # raised hood (underside facing us) and prop rod
    ctx.new_path()
    ctx.move_to(-282, -392)
    ctx.line_to(282, -392)
    ctx.line_to(306, -640)
    ctx.curve_to(200, -656, -200, -656, -306, -640)
    ctx.close_path()
    g = cairo.LinearGradient(0, -650, 0, -392)
    g.add_color_stop_rgb(0, *SILVER_D)
    g.add_color_stop_rgb(1, *mix(SILVER_D, (0.1, 0.1, 0.12), 0.5))
    ctx.set_source(g)
    ctx.fill_preserve()
    ink(ctx, 6)
    rounded_rect(ctx, -230, -610, 460, 180, 26)               # insulation pad
    ctx.set_source_rgb(0.12, 0.12, 0.14)
    ctx.fill_preserve()
    ctx.save()
    ctx.clip()
    for k in range(-14, 14):
        ctx.move_to(k * 34, -620)
        ctx.line_to(k * 34 + 190, -420)
        ctx.move_to(k * 34, -620)
        ctx.line_to(k * 34 - 190, -420)
    ctx.set_source_rgba(0.3, 0.3, 0.34, 0.5)
    ctx.set_line_width(2)
    ctx.stroke()
    ctx.restore()
    ctx.move_to(250, -392)
    ctx.line_to(222, -600)
    ink(ctx, 5)
    # mirrors
    for sg in (-1, 1):
        rounded_rect(ctx, sg * 352 - 22, -436, 44, 34, 9)
        ctx.set_source_rgb(*SILVER)
        ctx.fill_preserve()
        ink(ctx, 4)
    # tires
    for sg in (-1, 1):
        rounded_rect(ctx, sg * 262 - 46, -118, 92, 118, 18)
        g = cairo.LinearGradient(sg * 262 - 46, 0, sg * 262 + 46, 0)
        g.add_color_stop_rgb(0, 0.05, 0.05, 0.06)
        g.add_color_stop_rgb(0.4, 0.22, 0.22, 0.25)
        g.add_color_stop_rgb(1, 0.04, 0.04, 0.05)
        ctx.set_source(g)
        ctx.fill_preserve()
        ink(ctx, 4)
    # engine bay (dark cavity), drawn before the body front
    ctx.new_path()
    ctx.move_to(-300, -322)
    ctx.line_to(300, -322)
    ctx.line_to(282, -396)
    ctx.line_to(-282, -396)
    ctx.close_path()
    ctx.set_source_rgb(0.06, 0.07, 0.09)
    ctx.fill_preserve()
    ink(ctx, 5)
    rounded_rect(ctx, -110, -392, 200, 42, 10)               # valve cover
    g = cairo.LinearGradient(0, -392, 0, -350)
    g.add_color_stop_rgb(0, 0.42, 0.44, 0.48)
    g.add_color_stop_rgb(1, 0.16, 0.17, 0.20)
    ctx.set_source(g)
    ctx.fill_preserve()
    ink(ctx, 3)
    ctx.arc(40, -372, 9, 0, TAU)
    ctx.set_source_rgb(0.85, 0.70, 0.15)
    ctx.fill()
    rounded_rect(ctx, -262, -394, 88, 50, 6)                 # 12 V battery (cables clamp here)
    ctx.set_source_rgb(0.10, 0.10, 0.11)
    ctx.fill_preserve()
    ink(ctx, 3)
    # body front
    ctx.new_path()
    ctx.move_to(-300, -326)
    ctx.curve_to(-336, -322, -346, -300, -346, -268)
    ctx.line_to(-348, -120)
    ctx.curve_to(-348, -70, -330, -54, -296, -54)
    ctx.line_to(296, -54)
    ctx.curve_to(330, -54, 348, -70, 348, -120)
    ctx.line_to(346, -268)
    ctx.curve_to(346, -300, 336, -322, 300, -326)
    ctx.close_path()
    g = cairo.LinearGradient(-350, 0, 350, 0)
    g.add_color_stop_rgb(0, *SILVER_D)
    g.add_color_stop_rgb(0.28, *SILVER_L)
    g.add_color_stop_rgb(0.6, *SILVER)
    g.add_color_stop_rgb(1, *SILVER_D)
    ctx.set_source(g)
    ctx.fill_preserve()
    ink(ctx, 6)
    ctx.move_to(-320, -312)                                    # shoulder highlight
    ctx.line_to(320, -312)
    ctx.set_source_rgba(1, 1, 1, 0.5)
    ctx.set_line_width(4)
    ctx.stroke()
    rounded_rect(ctx, -150, -262, 300, 66, 14)                 # grille
    ctx.set_source_rgb(0.07, 0.08, 0.10)
    ctx.fill_preserve()
    ink(ctx, 4)
    for j in range(4):
        ctx.rectangle(-140, -252 + j * 15, 280, 5)
    ctx.set_source_rgb(0.30, 0.32, 0.36)
    ctx.fill()
    rounded_rect(ctx, -356, -132, 712, 72, 22)                 # bumper
    g = cairo.LinearGradient(0, -132, 0, -60)
    g.add_color_stop_rgb(0, *SILVER)
    g.add_color_stop_rgb(1, *SILVER_D)
    ctx.set_source(g)
    ctx.fill_preserve()
    ink(ctx, 5)
    rounded_rect(ctx, -190, -108, 380, 30, 10)                 # lower intake
    ctx.set_source_rgb(0.06, 0.06, 0.08)
    ctx.fill()
    rounded_rect(ctx, -66, -178, 132, 40, 5)                   # blank plate
    ctx.set_source_rgb(0.90, 0.91, 0.88)
    ctx.fill_preserve()
    ink(ctx, 3)
    surf.flush()
    return surf


def draw_cell(ctx, x, y, a=1.0, hot=0.0):
    """One upright AA cell seen from the front and a little above: metal top cap, generic teal label."""
    rounded_rect(ctx, x, y + 3, CELL_W, CELL_H - 3, 3)
    g = cairo.LinearGradient(x, 0, x + CELL_W, 0)
    g.add_color_stop_rgba(0, 0.05, 0.30, 0.34, a)
    g.add_color_stop_rgba(0.35, 0.30, 0.80, 0.80, a)
    g.add_color_stop_rgba(1, 0.03, 0.22, 0.26, a)
    ctx.set_source(g)
    ctx.fill()
    ctx.rectangle(x, y + 3, CELL_W, 4)
    ctx.set_source_rgba(0.85, 0.87, 0.90, a)
    ctx.fill()
    ctx.save()
    ctx.translate(x + CELL_W / 2, y + 3)
    ctx.scale(CELL_W / 2, 2.6)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgba(*mix((0.92, 0.93, 0.95), (1.0, 0.75, 0.35), hot), a)
    ctx.fill()
    ctx.rectangle(x + CELL_W / 2 - 2, y, 4, 3)
    ctx.set_source_rgba(0.75, 0.77, 0.80, a)
    ctx.fill()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY AA BATTERIES", "UNTIL THIS CAR STARTS?")
    UNIT = ("BATTERY", "BATTERIES")
    WHY = "EVERY STRING OF 8 BATTERIES ADDS 2.67 A"
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    HX = 470.0
    ROOT = 46
    EQ = ((50, -18.0), (120, -10.0), (300, -3.0), (900, 0.0), (3000, 2.5), (8000, 1.5), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t = list(JOIN)
        self.ev_c = [CELLS * n for n in range(1, STRINGS + 1)]
        # pulley angle: integrate the crank speed per frame
        nf = self.nframes + 2
        self.ang = np.zeros(nf)
        for f in range(1, nf):
            tt = f / self.FPS
            self.ang[f] = self.ang[f - 1] + self.crank_speed(tt) / self.FPS
        self.stats = self.base_drama(
            starter_amps=I_START, min_cranking_volts=V_CRANK, aa_open_circuit_volts=V_OC,
            aa_internal_resistance_ohm=R_CELL, cells_per_string=CELLS, string_volts=V_STR, string_ohm=R_STR,
            amps_per_string_at_cranking_v=round(I_STR, 4), exact_strings=round(EXACT_STR, 4), strings=STRINGS,
            exact_batteries=round(CELLS * EXACT_STR, 2),
            bank_volts_at_answer=round(v_bank(STRINGS), 4), bank_volts_one_string_fewer=round(v_bank(STRINGS - 1), 4),
            engine_cranks_s=T_REVEAL, engine_catches_s=T_REVEAL + T_CATCH,
            note="answer = 8 x ceil(starter amps / ((8 x 1.6 V - 9.6 V) / (8 x 0.15 ohm))); cross-checked with the "
                 "whole bank: V = 12.8 - 150 x 1.2 / strings must stay at or above 9.6 V")

    # ------------------------------------------------------------ state
    def count_f(self, t):
        """Exactly the batteries drawn: string 1 is in on frame 0, later batteries count as they appear."""
        n = CELLS
        for tj in JOIN[1:]:
            if t < tj - 0.21:
                break
            n += sum(1 for c in range(CELLS) if t >= tj - 0.21 + 0.03 * c)
        return float(n)

    def strings_at(self, t):
        return sum(1 for tj in JOIN if tj <= t)

    def ratio(self, t):
        """Available current at the cranking voltage as a fraction of the starter's need (smoothed)."""
        n = self.strings_at(t)
        r = n * I_STR / I_START
        e = self.event_index(t)
        if 0 < e < len(JOIN):
            r = lerp((n - 1) * I_STR / I_START, r, ease_out(clamp((t - JOIN[e]) / 0.3), 2))
        return min(1.0, r)

    def attempt(self, t):
        """0..1 while the starter is trying after a new string (before the reveal)."""
        e = self.event_index(t)
        if e < 1 or t >= T_REVEAL:
            return 0.0
        r = (e + 1) * I_STR / I_START
        u = t - JOIN[e] - 0.05
        dur = 0.10 + 0.30 * r
        return 1.0 if 0 <= u < dur else 0.0

    def crank_speed(self, t):
        d = t - T_REVEAL
        if d >= T_CATCH:
            return 60.0
        if d >= 0:
            return 14.0 + 10.0 * d / T_CATCH
        r = self.ratio(t)
        return self.attempt(t) * (1.0 + 9.0 * r ** 1.5)

    def brightness(self, t):
        d = t - T_REVEAL
        if d >= T_CATCH:
            return 1.0
        if d >= 0:
            return 0.75
        b = 0.12 + 0.62 * self.ratio(t)
        return b * (1.0 - 0.45 * self.attempt(t) * (1.0 - self.ratio(t)))

    def warm(self, t):
        d = t - T_REVEAL
        return 1.0 if d >= 0 else self.ratio(t) ** 1.2

    # ------------------------------------------------------------ frame
    def episode_resources(self, res):
        res["garage"] = make_garage()
        res["car"] = make_car()

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        w = self.warm(t)
        b = self.brightness(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        zoom = 1.03 + 0.10 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.04 * k ** 1.4
        if d > 0:
            zoom += 0.04 * ease_in_out(clamp(d / 1.0))
        amp = 0.3 + 1.5 * k ** 2 + (14.0 * math.exp(-(d - T_CATCH) / 0.25) if d > T_CATCH else 0.0)
        ctx.save()
        ctx.translate(CX + amp * math.sin(t * 77.0), 1100 + amp * math.cos(t * 59.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-CX, -1100)
        ctx.set_source_surface(res["garage"], 0, 0)
        ctx.paint()
        self.draw_beams(ctx, t, b, w)
        self.draw_car(ctx, t, d, b, w, res)
        self.draw_cables(ctx, t, w, k)
        self.draw_bank(ctx, t, d, w)
        ctx.restore()
        # color temperature of the whole room: cool blue -> hot amber with the current
        ctx.save()
        ctx.set_source_rgba(0.15, 0.35, 1.0, 0.16 * (1 - w))
        ctx.paint()
        ctx.set_source_rgba(1.0, 0.55, 0.12, 0.14 * w)
        ctx.paint()
        ctx.restore()
        if d >= T_CATCH:
            a = math.exp(-(d - T_CATCH) / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, CX, 1060, 1100, (1.0, 0.92, 0.75), 0.8 * a)
                ctx.set_source_rgba(1.0, 0.96, 0.88, 0.25 * math.exp(-(d - T_CATCH) / 0.07))
                ctx.paint()
                ctx.restore()
        font = res["font"]
        self.draw_count(ctx, font, t, d)
        self.draw_text(ctx, font, t, d)

    def draw_beams(self, ctx, t, b, w):
        """Headlight beams spilling onto the floor toward the camera."""
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        col = mix((0.70, 0.85, 1.0), (1.0, 0.85, 0.55), w)
        for sg in (-1, 1):
            x = CX + sg * 235
            ctx.save()
            ctx.translate(x + sg * 60, GY + 260)
            ctx.scale(1.0, 0.45)
            g = cairo.RadialGradient(0, -300, 20, 0, 0, 520)
            g.add_color_stop_rgba(0, *col, 0.55 * b ** 1.5)
            g.add_color_stop_rgba(1, *col, 0.0)
            ctx.set_source(g)
            ctx.arc(0, 0, 520, 0, TAU)
            ctx.fill()
            ctx.restore()
        ctx.restore()

    def draw_car(self, ctx, t, d, b, w, res):
        att = self.attempt(t)
        r = self.ratio(t)
        rock = 0.0
        if d < 0:
            rock = att * (0.002 + 0.006 * r) * math.sin(t * 38.0)
        elif d < T_CATCH:
            rock = 0.006 * math.sin(t * 45.0)
        else:
            rock = 0.006 * math.sin(t * 90.0) + 0.022 * math.exp(-(d - T_CATCH) / 0.3) * math.sin(t * 30.0)
        ctx.save()
        ctx.translate(CX, GY)
        ctx.rotate(rock)
        ctx.set_source_surface(res["car"], -400, -700)
        ctx.paint()
        # pulleys and belt in the bay (they turn when the starter tries)
        a = self.ang[min(len(self.ang) - 1, int(round(t * self.FPS)))]
        for px, py, pr, sp in ((150, -366, 22, 1.0), (222, -380, 12, 1.8)):
            ctx.arc(px, py, pr, 0, TAU)
            g = cairo.RadialGradient(px - 5, py - 5, 2, px, py, pr)
            g.add_color_stop_rgb(0, 0.85, 0.86, 0.88)
            g.add_color_stop_rgb(1, 0.35, 0.36, 0.40)
            ctx.set_source(g)
            ctx.fill_preserve()
            ink(ctx, 3)
            for j in range(3):
                aa = a * sp + j * TAU / 3
                ctx.move_to(px, py)
                ctx.line_to(px + 0.85 * pr * math.cos(aa), py + 0.85 * pr * math.sin(aa))
            ink(ctx, 3)
        ctx.move_to(150, -388)
        ctx.line_to(222, -392)
        ctx.move_to(150, -344)
        ctx.line_to(222, -368)
        ink(ctx, 3)
        # headlights
        for sg in (-1, 1):
            ctx.new_path()
            ctx.move_to(sg * 168, -272)
            ctx.line_to(sg * 316, -284)
            ctx.line_to(sg * 322, -226)
            ctx.line_to(sg * 176, -214)
            ctx.close_path()
            ctx.set_source_rgb(*mix((0.25, 0.28, 0.32), (1.0, 0.97, 0.88), b))
            ctx.fill_preserve()
            ink(ctx, 4)
            ctx.arc(sg * 260, -248, 20, 0, TAU)
            ctx.set_source_rgb(*mix((0.55, 0.58, 0.62), (1.0, 1.0, 0.96), b))
            ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        col = mix((0.75, 0.88, 1.0), (1.0, 0.86, 0.55), w)
        for sg in (-1, 1):
            glow(ctx, sg * 250, -248, 90 + 230 * b, col, 0.10 + 0.75 * b ** 1.3)
        ctx.restore()
        ctx.restore()
        if d >= T_CATCH:
            self.draw_exhaust(ctx, d - T_CATCH)

    def draw_exhaust(self, ctx, u):
        if u < 1.0:                                            # the first big puff when the engine catches
            g = cairo.RadialGradient(CX - 330, GY - 110, 0, CX - 330, GY - 110, 120 + 220 * u)
            g.add_color_stop_rgba(0, 0.93, 0.93, 0.96, 0.92 * (1 - u) ** 0.7)
            g.add_color_stop_rgba(1, 0.85, 0.85, 0.90, 0)
            ctx.set_source(g)
            ctx.arc(CX - 330, GY - 110, 120 + 220 * u, 0, TAU)
            ctx.fill()
        for j in range(12):
            age = (u + j * 0.19) % 2.3
            if age > u + 0.01:
                continue
            x = CX - 375 - 60 * age - 30 * hash1(j, 3.0)
            y = GY - 60 - 260 * age
            rr = 45 + 95 * age
            a = 0.8 * clamp(1 - age / 2.3)
            g = cairo.RadialGradient(x, y, 0, x, y, rr)
            g.add_color_stop_rgba(0, 0.75, 0.75, 0.80, a)
            g.add_color_stop_rgba(1, 0.75, 0.75, 0.80, 0)
            ctx.set_source(g)
            ctx.arc(x, y, rr, 0, TAU)
            ctx.fill()

    def draw_cables(self, ctx, t, w, k):
        n = self.strings_at(t)
        if n < 1:
            return
        rows = (n - 1) // PER_ROW + 1
        for j, (col, xs, bx) in enumerate((((0.85, 0.12, 0.10), 86.0, CX - 238), ((0.10, 0.10, 0.11), 68.0, CX - 198))):
            y0 = ROW_Y0 + 4
            ctx.new_path()
            ctx.move_to(xs, y0 + (rows - 1) * ROW_DY)
            ctx.line_to(xs, y0)
            ctx.curve_to(xs - 10, 1150, 70 + 18 * j, 960, bx, GY - 392)
            path = ctx.copy_path()
            ink(ctx, 16)
            ctx.append_path(path)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(10)
            ctx.stroke()
            if j == 0:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                ctx.append_path(path)
                ctx.set_source_rgba(*mix((0.3, 0.55, 1.0), (1.0, 0.6, 0.15), w), 0.10 + 0.55 * w)
                ctx.set_line_width(6 + 14 * w)
                ctx.stroke()
                ctx.restore()

    def draw_bank(self, ctx, t, d, w):
        n_all = self.strings_at(t + 0.22)
        rows = (max(1, n_all) - 1) // PER_ROW + 1
        for r in range(rows):                                  # copper bus bars
            y = ROW_Y0 + r * ROW_DY
            last = min(PER_ROW, n_all - r * PER_ROW)
            x1 = X0 + last * (STR_W + STR_GAP) - STR_GAP
            ctx.rectangle(X0 - 22, y + 1, x1 - X0 + 26, 2.5)
            ctx.rectangle(X0 - 22, y + CELL_H - 1, x1 - X0 + 26, 2.5)
        ctx.set_source_rgb(*mix((0.72, 0.45, 0.25), (1.0, 0.70, 0.30), w))
        ctx.fill()
        for n in range(1, n_all + 1):
            tj = JOIN[n - 1]
            sx, sy = string_pos(n)
            for c in range(CELLS):
                tc = tj - 0.21 + 0.03 * c if n > 1 else -1.0
                u = clamp((t - tc) / 0.10)
                if u <= 0:
                    continue
                yy = sy - 34 * (1 - ease_out(u, 2))
                draw_cell(ctx, sx + c * (CELL_W + CELL_GAP), yy, u, w * 0.6)
            if n > 1 and 0 <= t - tj < 0.3:                    # spark when the string is complete
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, sx + STR_W, sy + 9, 70, (1.0, 0.8, 0.4), 0.9 * (1 - (t - tj) / 0.3))
                ctx.restore()
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, CX, ROW_Y0 + 100, 520, (1.0, 0.65, 0.25), 0.35 * (0.6 + 0.4 * math.exp(-d / 0.4)))
            ctx.restore()

    # ------------------------------------------------------------ text: counter on top, question under it
    def tail(self, t):
        """End text fades out before the dissolve back to frame 0, so nothing ghosts over the question."""
        return 1.0 - ramp(t, self.T_TOTAL - 0.95, self.T_TOTAL - 0.50)

    def draw_count(self, ctx, font, t, d):
        """The counter sits on the raised hood."""
        n = self.count(t)
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.04 + 0.06 * k) * math.exp(-age / 0.07)
        col = mix(hex_rgb("#BFE3FF"), hex_rgb("#FFB13D"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.16 * ease_out_back(clamp(d / 0.35)) - 0.05 * ramp(d, 0.35, 0.8)
            col = GOLD
        ctx.save()
        ctx.translate(CX, 800)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -50, 300, (1.0, 0.75, 0.3), ta * 0.45 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 140, col, anchor="c", alpha=ta, stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 54, 44, CREAM, anchor="c", alpha=ta,
                  stroke=INK, stroke_w=10, tracking=4.0)
        ctx.restore()

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.15) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 860.0, 92.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 300, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=13,
                      shadow=6)
            font.draw(ctx, self.QUESTION[1], self.HX, 300 + sz * 1.1, sz, hex_rgb("#7FD3FF"), anchor="c", alpha=aq,
                      stroke=INK, stroke_w=13, shadow=6)
        if d > 0.6:
            a = ramp(d, 0.6, 0.8) * self.tail(t)
            sz = self._fit(font, (self.WHY,), 860.0, 70.0)
            kk = 0.9 + 0.1 * ease_out_back(ramp(d, 0.6, 0.9))
            ctx.save()
            ctx.translate(self.HX, 340)
            ctx.scale(kk, kk)
            font.draw(ctx, self.WHY, 0, 0, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each string: 8 cells snapping in, the solenoid click, a starter groan that gets longer and higher as the
        bank gets stronger, a hit and a rising marimba step."""
        r = (i + 1) * I_STR / I_START
        out = []
        for c in range(CELLS):
            dt = -0.21 + 0.03 * c + 0.1
            if t + dt - 0.1 > 0.02:
                out.append((au.tick(1700 + 500 * rng.random() + 900 * k, 0.02), 0.05 + 0.04 * k,
                            -0.4 + 0.1 * c, dt - 0.1))
        out.append((au.clap(rng, 0.09), 0.18 + 0.28 * k, 0.0, 0.0))
        out.append((au.tick(950, 0.05), 0.14 + 0.06 * k, 0.1, 0.05))
        dur = 0.10 + 0.30 * r
        f = 55 + 95 * r
        pulses = 1 + int(4 * r)
        for p in range(pulses):
            out.append((au.glide(f * 1.25, f, min(0.12, dur / pulses + 0.03), decay=0.05, harm=0.95),
                        0.10 + 0.22 * r, -0.1, 0.06 + p * dur / pulses))
        scale = (0, 3, 5, 7, 10)
        step = scale[i % 5] + 12 * ((i // 5) % 2)
        out.append((au.marimba(au.hz(self.ROOT + 14 + step + int(5 * k)), 0.25), 0.06 + 0.07 * k, 0.35, 0.0))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        au.place(fx, au.tick(950, 0.05), T, 0.25)
        for p in range(9):                                     # cranking: rr-rr-rr getting faster
            dt = sum(0.075 - 0.004 * q for q in range(p))
            au.place(fx, au.glide(150 + 12 * p, 115 + 10 * p, 0.07, decay=0.04, harm=0.95), T + 0.04 + dt, 0.32)
        Tc = T + T_CATCH
        au.place(fx, au.boom(rng, 1.2, 95.0, 42.0), Tc, 0.45)
        n = int(1.9 * sr)
        tt = np.arange(n) / sr
        idle = au.noise(rng, 1.9, 60, 600) * (0.6 + 0.4 * np.sin(TAU * 26 * tt)) * np.minimum(1, tt / 0.1)
        idle *= np.exp(-np.maximum(0, tt - 1.3) / 0.35)
        au.place(fx, idle, Tc, 0.40)
        for j, off in enumerate((0, 4, 7, 12, 16, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.4), Tc + 0.03 * j, 0.20, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((77, 81, 84, 89)):
            au.place(fx, au.bell(au.hz(m_), 1.2), Tc + 0.25 + 0.08 * j, 0.08)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many AA Batteries Until This Car Starts?"
        assert len(title) <= 60
        desc = (
            "Pick one: 100, 300 or 900 AA batteries? \U0001F447\n"
            "In a dark garage, AA batteries click into a growing bank wired to a small car's starter, eight at a "
            "time in series for 12.8 volts open circuit, string after string side by side. The headlights glow brighter and the "
            "engine tries to turn, but the car only cranks and starts once the bank can push the starter's current "
            "without its voltage sagging too far.\n"
            "The math: one string of 8 fresh alkaline AA batteries has 8 x 1.6 V = 12.8 V open circuit and "
            "8 x 0.15 ohm = 1.2 ohm of internal resistance. Held at a minimum cranking voltage of 9.6 V, each string "
            "can deliver (12.8 - 9.6) / 1.2 = 2.67 A. A small 4-cylinder gasoline car's starter needs about 150 A "
            "(typical starters draw 100 to 200 A), so strings needed = 150 A / 2.67 A, rounded up, and batteries = "
            "8 x strings. Ideal case: fresh batteries at room temperature, every string shares the load evenly, "
            "zero-resistance wiring and only a few seconds of cranking.\n"
            "Made by Predixel: I picked a modest 150 A starter, the 9.6 V test limit and fresh alkaline AA "
            "batteries, then wired the bank string by string until the circuit math said go.\n"
            "Built entirely in code with synthesized audio, so there is no footage, samples or stock media here.\n"
            "#physics #electricity #satisfying")
        pinned = ("Which number did you pick before it started? \U0001F447 Closest guess wins a ✅ from us. "
                  "What else should run on AA batteries?")
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and str(STRINGS) not in txt
        return dict(
            title=title,
            description=desc,
            tags=["aa batteries", "car battery", "jump start", "how many batteries", "starter motor", "electricity",
                  "ohms law", "internal resistance", "physics", "physics simulation", "prediction", "satisfying",
                  "made with code", "simulation"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon car, garage and batteries; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
