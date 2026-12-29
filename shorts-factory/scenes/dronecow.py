"""DRONE COW (SCALE family): how many toy drones until a dairy cow lifts off?

A dairy cow stands in a pasture at dawn, wearing a lifting harness with a steel ring above her back. Small toy
quadcopters fly in, wave after wave, and clip their tethers to the ring. The swarm grows into a ceiling of drones, the
hum climbs, the rotor wash flattens the grass, and the sky warms from blue dawn to sunrise. The hooves leave the grass
only when the summed spare lift of the drones beats the cow plus her harness (the reveal).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * cow: 700 kg (1,543 lb) dairy cow; harness, ring and tethers 12 kg (26 lb) -> 712 kg to lift;
  * one toy drone: 55 g (about 2 oz) of spare lift after carrying itself and its tether;
  * drones needed = ceil(712 kg / 0.055 kg) = ceil(12,945.5) = 12,946 (ANSWER). With one fewer, 25 g short.
Assumptions: all drones pull straight up together, no wind, no downwash losses, no safety margin. The swarm on screen is
thinned out: up to 60 drones are drawn one for one, beyond that the drawn swarm and the distant specks grow with the
log of the count while the counter shows the true number. Drones drawn larger than life. Deterministic.
"""
import bisect
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
COW_KG = 700.0
HARNESS_KG = 12.0
DRONE_KG = 0.055
LIFT_KG = COW_KG + HARNESS_KG
ANSWER = int(math.ceil(LIFT_KG / DRONE_KG - 1e-9))
assert (ANSWER - 1) * DRONE_KG < LIFT_KG <= ANSWER * DRONE_KG

T_REVEAL = 22.4
T_TOTAL = 25.0
CX, GY = 480.0, 1500.0
M_SLOTS = 380
N_HAZE = 900
ONE_TO_ONE = 60
RING_Y = 1.84


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c):
    """Drones drawn for a true count c: one for one up to 60, then growing with log(count)."""
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (M_SLOTS - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def haze(c):
    if c <= ONE_TO_ONE:
        return 0
    return int(N_HAZE * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def vgrad(ctx, y0, y1, *stops):
    g = cairo.LinearGradient(0, y0, 0, y1)
    for p, c in stops:
        g.add_color_stop_rgb(p, *c)
    ctx.set_source(g)


SHELLS = ((0.95, 0.96, 0.98), (0.98, 0.42, 0.20), (0.22, 0.24, 0.30), (1.0, 0.80, 0.18), (0.30, 0.62, 0.95))
LEDS = ((0.35, 1.0, 0.65), (1.0, 0.30, 0.30), (0.35, 0.75, 1.0))


def draw_drone(ctx, x, y, L, t, ph, shell, led, dim):
    """A small toy quadcopter seen slightly from the side: blurred rotors, glossy shell, LED."""
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(0.06 * math.sin(t * 2.3 + ph))
    lw = max(1.2, 0.05 * L)
    rot = ((-0.46, -0.10, 0.85), (0.46, -0.10, 0.85), (-0.34, 0.03, 1.0), (0.34, 0.03, 1.0))
    ctx.set_line_width(max(1.5, 0.07 * L))
    ctx.set_source_rgb(0.12 * dim, 0.12 * dim, 0.15 * dim)
    for rx, ry, rs in rot:                                       # arms
        ctx.move_to(0, 0)
        ctx.line_to(rx * L, ry * L + 0.04 * L)
    ctx.stroke()
    for j, (rx, ry, rs) in enumerate(rot[:2]):                   # back rotors (behind the shell)
        _rotor(ctx, rx * L, ry * L, L * rs, t, ph + j, dim)
    rounded_rect(ctx, -0.20 * L, -0.08 * L, 0.40 * L, 0.17 * L, 0.07 * L)
    g = cairo.LinearGradient(0, -0.08 * L, 0, 0.09 * L)
    g.add_color_stop_rgb(0, *(min(1.0, c * dim + 0.25) for c in shell))
    g.add_color_stop_rgb(0.45, *(c * dim for c in shell))
    g.add_color_stop_rgb(1, *(c * dim * 0.45 for c in shell))
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(lw)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    ctx.rectangle(-0.13 * L, -0.06 * L, 0.12 * L, 0.03 * L)       # gloss
    ctx.set_source_rgba(1, 1, 1, 0.55 * dim)
    ctx.fill()
    for j, (rx, ry, rs) in enumerate(rot[2:]):                   # front rotors
        _rotor(ctx, rx * L, ry * L, L * rs, t, ph + 2 + j, dim)
    blink = 0.5 + 0.5 * math.sin(t * 9 + ph * 3)
    ctx.arc(0, 0.11 * L, max(1.2, 0.035 * L), 0, TAU)
    ctx.set_source_rgb(*mix(led, (1, 1, 1), 0.3 * blink))
    ctx.fill()
    ctx.restore()


def _rotor(ctx, x, y, L, t, ph, dim):
    ctx.save()
    ctx.translate(x, y)
    ctx.rectangle(-0.025 * L, -0.01 * L, 0.05 * L, 0.06 * L)    # motor
    ctx.set_source_rgb(0.10 * dim, 0.10 * dim, 0.12 * dim)
    ctx.fill()
    ctx.scale(1.0, 0.26)
    r = 0.20 * L
    fl = 0.75 + 0.25 * math.sin(t * 47 + ph * 5)
    g = cairo.RadialGradient(0, 0, 0, 0, 0, r)
    g.add_color_stop_rgba(0, 0.9, 0.95, 1.0, 0.15 * fl)
    g.add_color_stop_rgba(0.75, 0.85, 0.9, 1.0, 0.45 * fl * dim)
    g.add_color_stop_rgba(1, 0.85, 0.9, 1.0, 0.0)
    ctx.set_source(g)
    ctx.arc(0, 0, r, 0, TAU)
    ctx.fill()
    ctx.restore()


# ---------------------------------------------------------------------- the cow (metres, y up is negative)
def body_path(ctx):
    ctx.new_path()
    ctx.move_to(-0.80, -0.95)
    ctx.curve_to(-0.84, -1.30, -0.70, -1.47, -0.50, -1.48)
    ctx.curve_to(-0.10, -1.42, 0.40, -1.40, 0.78, -1.45)
    ctx.curve_to(0.96, -1.45, 1.03, -1.30, 1.01, -1.10)
    ctx.curve_to(1.00, -0.86, 0.92, -0.74, 0.80, -0.72)
    ctx.curve_to(0.40, -0.65, -0.20, -0.61, -0.60, -0.70)
    ctx.curve_to(-0.75, -0.74, -0.80, -0.82, -0.80, -0.95)
    ctx.close_path()


def head_path(ctx):
    ctx.new_path()
    ctx.move_to(-0.90, -1.47)
    ctx.curve_to(-1.06, -1.50, -1.15, -1.42, -1.18, -1.30)
    ctx.curve_to(-1.22, -1.17, -1.32, -1.08, -1.31, -0.98)
    ctx.curve_to(-1.29, -0.89, -1.15, -0.88, -1.08, -0.94)
    ctx.curve_to(-1.00, -1.02, -0.92, -1.12, -0.86, -1.20)
    ctx.curve_to(-0.82, -1.30, -0.82, -1.42, -0.90, -1.47)
    ctx.close_path()


def hide_fill(ctx, light, base, dark, x0, y0, r):
    g = cairo.RadialGradient(x0, y0, 0.02, x0 + 0.2, y0 + 0.3, r)
    g.add_color_stop_rgb(0, *light)
    g.add_color_stop_rgb(0.5, *base)
    g.add_color_stop_rgb(1, *dark)
    ctx.set_source(g)


PATCH = ((-0.45, -1.25, 0.24, 0.17, 0.3), (0.12, -1.18, 0.30, 0.19, -0.2), (0.66, -1.30, 0.22, 0.16, 0.5),
         (0.32, -0.84, 0.17, 0.09, 0.1), (-0.25, -0.83, 0.12, 0.08, 0.0), (0.92, -0.95, 0.12, 0.16, 0.0))
HIDE_L, HIDE_M, HIDE_D = (1.0, 1.0, 0.98), (0.90, 0.90, 0.92), (0.52, 0.55, 0.66)
BLACK = (0.07, 0.07, 0.09)


def draw_leg(ctx, x, top, w0, w1, near, swing):
    ctx.save()
    ctx.translate(x, top)
    ctx.rotate(swing)
    ctx.new_path()
    ctx.move_to(-w0 / 2, 0)
    ctx.line_to(w0 / 2, 0)
    ctx.curve_to(w0 / 2, 0.3, w1 / 2 + 0.01, 0.45, w1 / 2, -top - 0.07)
    ctx.line_to(-w1 / 2, -top - 0.07)
    ctx.curve_to(-w1 / 2 - 0.01, 0.45, -w0 / 2, 0.3, -w0 / 2, 0)
    ctx.close_path()
    sh = 1.0 if near else 0.78
    g = cairo.LinearGradient(-w0 / 2, 0, w0 / 2, 0)
    g.add_color_stop_rgb(0, *(c * sh for c in HIDE_D))
    g.add_color_stop_rgb(0.35, *(c * sh for c in HIDE_L))
    g.add_color_stop_rgb(1, *(c * sh * 0.8 for c in HIDE_M))
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(0.016)
    ctx.stroke()
    rounded_rect(ctx, -w1 / 2 - 0.01, -top - 0.08, w1 + 0.02, 0.08, 0.02)   # hoof
    ctx.set_source_rgb(0.20 * sh, 0.18 * sh, 0.18 * sh)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    ctx.restore()


def draw_cow(ctx, t, k, d, lift):
    dangle = 0.0 if d < 0 else 0.10 * ease_out(clamp(d / 0.6), 2) * (1 + 0.3 * math.sin(d * 6) * math.exp(-d))
    # far legs
    draw_leg(ctx, -0.47, -0.86, 0.17, 0.10, False, -dangle * 0.6)
    draw_leg(ctx, 0.62, -0.86, 0.19, 0.10, False, dangle * 0.6)
    # tail
    sw = (0.08 + 0.10 * k) * math.sin(t * (2.2 + 3.0 * k)) + (0.15 * math.sin(d * 5) * math.exp(-d) if d > 0 else 0)
    tx, ty = 1.10 + sw, -0.52
    ctx.new_path()
    ctx.move_to(0.98, -1.38)
    ctx.curve_to(1.06, -1.25, 1.06 + sw * 0.4, -0.90, tx, ty + 0.08)
    ctx.set_line_width(0.035)
    ctx.set_source_rgb(*INK)
    ctx.stroke_preserve()
    ctx.set_line_width(0.022)
    ctx.set_source_rgb(0.85, 0.85, 0.88)
    ctx.stroke()
    ctx.save()
    ctx.translate(tx, ty)
    ctx.scale(0.045, 0.09)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgb(*BLACK)
    ctx.fill()
    # neck (behind the head and body)
    ctx.new_path()
    ctx.move_to(-0.55, -1.47)
    ctx.curve_to(-0.75, -1.50, -0.88, -1.46, -0.95, -1.38)
    ctx.line_to(-0.98, -1.12)
    ctx.curve_to(-0.92, -0.95, -0.85, -0.88, -0.75, -0.80)
    ctx.close_path()
    hide_fill(ctx, HIDE_L, HIDE_M, HIDE_D, -0.85, -1.4, 0.7)
    ctx.fill_preserve()
    ctx.set_line_width(0.018)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    # body
    body_path(ctx)
    hide_fill(ctx, HIDE_L, HIDE_M, HIDE_D, -0.3, -1.35, 1.25)
    ctx.fill_preserve()
    ctx.save()
    ctx.clip()
    for x, y, rx, ry, a in PATCH:
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(a)
        ctx.scale(rx, ry)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgb(*BLACK)
        ctx.fill()
    g = cairo.LinearGradient(0, -1.48, 0, -0.62)                # round the barrel
    g.add_color_stop_rgba(0, 1, 1, 1, 0.18)
    g.add_color_stop_rgba(0.45, 1, 1, 1, 0.0)
    g.add_color_stop_rgba(1, 0.1, 0.12, 0.25, 0.40)
    ctx.set_source(g)
    ctx.paint()
    for bx in (-0.50, 0.45):                                    # harness bands
        ctx.save()
        ctx.translate(bx, -1.05)
        ctx.rotate(-0.08)
        ctx.rectangle(-0.055, -0.6, 0.11, 1.2)
        g = cairo.LinearGradient(-0.055, 0, 0.055, 0)
        g.add_color_stop_rgb(0, 0.30, 0.14, 0.05)
        g.add_color_stop_rgb(0.4, 0.70, 0.40, 0.16)
        g.add_color_stop_rgb(1, 0.28, 0.13, 0.05)
        ctx.set_source(g)
        ctx.fill()
        ctx.set_source_rgba(1.0, 0.85, 0.55, 0.7)
        ctx.set_line_width(0.008)
        ctx.set_dash([0.03, 0.025])
        for sx in (-0.035, 0.035):
            ctx.move_to(sx, -0.6)
            ctx.line_to(sx, 0.6)
        ctx.stroke()
        ctx.set_dash([])
        ctx.restore()
    ctx.restore()
    body_path(ctx)
    ctx.set_line_width(0.02)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    # udder
    ctx.save()
    ctx.translate(0.50, -0.66)
    ctx.scale(0.17, 0.09)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    g = cairo.RadialGradient(0.46, -0.69, 0.01, 0.5, -0.66, 0.17)
    g.add_color_stop_rgb(0, 1.0, 0.82, 0.84)
    g.add_color_stop_rgb(1, 0.85, 0.50, 0.56)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(0.014)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    for tx_ in (0.42, 0.48, 0.55, 0.61):
        rounded_rect(ctx, tx_ - 0.014, -0.60, 0.028, 0.055, 0.012)
        ctx.set_source_rgb(0.88, 0.55, 0.60)
        ctx.fill()
    # near legs
    draw_leg(ctx, -0.60, -0.86, 0.18, 0.11, True, -dangle)
    draw_leg(ctx, 0.74, -0.84, 0.21, 0.11, True, dangle)
    # head (bobs and chews)
    ang = 0.05 * math.sin(t * 2.6) + 0.02 * math.sin(t * 7.1) + (0.10 * math.sin(d * 4) * math.exp(-d) if d > 0 else 0)
    ctx.save()
    ctx.translate(-0.80, -1.25)
    ctx.rotate(ang)
    ctx.translate(0.80, 1.25)
    ear = 0.25 * math.sin(t * (1.3 + 4 * k)) ** 8 + (0.3 * math.exp(-d) if d > 0 else 0)
    for near, ex in ((False, -0.93), (True, -0.97)):
        ctx.save()
        ctx.translate(ex, -1.43)
        ctx.rotate(-0.35 - ear if near else -2.6 + ear)
        ctx.scale(0.13, 0.05)
        ctx.arc(1, 0, 1, 0, TAU)
        ctx.restore()
        hide_fill(ctx, HIDE_L, HIDE_M, HIDE_D, ex, -1.45, 0.2) if near else ctx.set_source_rgb(*BLACK)
        ctx.fill_preserve()
        ctx.set_line_width(0.014)
        ctx.set_source_rgb(*INK)
        ctx.stroke()
    head_path(ctx)
    hide_fill(ctx, HIDE_L, HIDE_M, HIDE_D, -1.05, -1.40, 0.6)
    ctx.fill_preserve()
    ctx.save()
    ctx.clip()
    ctx.save()
    ctx.translate(-1.02, -1.36)
    ctx.rotate(0.6)
    ctx.scale(0.16, 0.10)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgb(*BLACK)
    ctx.fill()
    ctx.restore()
    head_path(ctx)
    ctx.set_line_width(0.018)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    chew = 0.012 * math.sin(t * 9.0)
    ctx.save()                                                  # muzzle
    ctx.translate(-1.22, -0.99 + chew)
    ctx.scale(0.10, 0.075)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    g = cairo.RadialGradient(-1.25, -1.02, 0.01, -1.22, -0.99, 0.10)
    g.add_color_stop_rgb(0, 1.0, 0.80, 0.80)
    g.add_color_stop_rgb(1, 0.85, 0.50, 0.55)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(0.014)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    for nx in (-1.27, -1.19):
        ctx.save()
        ctx.translate(nx, -1.00 + chew)
        ctx.scale(0.018, 0.012)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgb(0.35, 0.12, 0.15)
        ctx.fill()
    blink = 1.0 if (t % 3.7) > 0.12 else 0.2
    ctx.save()                                                  # eye
    ctx.translate(-1.09, -1.31)
    ctx.scale(0.035, 0.03 * blink)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill()
    ctx.arc(-1.10, -1.31, 0.018 * (1.0 + (0.4 * math.exp(-d) if d > 0 else 0)), 0, TAU)
    ctx.set_source_rgb(0.05, 0.03, 0.03)
    ctx.fill()
    ctx.arc(-1.106, -1.318, 0.006, 0, TAU)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill()
    ctx.restore()
    # D-rings on top of the bands
    for bx in (-0.52, 0.47):
        ctx.arc(bx, -1.50, 0.03, 0, TAU)
        ctx.set_line_width(0.016)
        ctx.set_source_rgb(0.75, 0.78, 0.82)
        ctx.stroke()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY TOY DRONES", "TO LIFT A COW?")
    WHY = "EACH DRONE ADDS ONLY 2 OUNCES OF LIFT"
    END = "Got it right? Subscribe for the next one."
    UNIT = ("DRONE", "DRONES")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    HX = 480.0
    ROOT = 50
    EQ = ((50, -10.0), (120, -5.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        # slot geometry (sunflower spread inside a wide, flat ellipse above the ring)
        slots = []
        for i in range(M_SLOTS):
            rr = math.sqrt((i + 0.5) / M_SLOTS)
            a = i * 2.39996323 + 0.7
            z = hash1(i, 5.0)
            x = 2.05 * rr * math.cos(a)
            y = 1.99 + 0.17 * rr + 0.19 * rr * math.sin(a) + 0.05 * (z - 0.5)
            slots.append(dict(x=x, y=y, z=z, ph=TAU * hash1(i, 9.0), shell=SHELLS[int(hash1(i, 13.0) * 5) % 5],
                              led=LEDS[i % 3], side=-1.0 if x < 0 else 1.0, hy=hash1(i, 17.0)))
        # arrival time of each slot: the event at which the drawn swarm first reaches it
        arr = [None] * M_SLOTS
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(M_SLOTS, drawn(c))
            for j, i in enumerate(range(prev, n)):
                arr[i] = te + 0.025 * j * (0.3 if n - prev > 8 else 1.0)
            prev = max(prev, n)
        for i in range(M_SLOTS):
            slots[i]["ta"] = arr[i] if arr[i] is not None else 1e9
        self.slots = slots
        self.order = sorted(range(M_SLOTS), key=lambda i: slots[i]["z"])
        self.haze_pts = [(2.7 * (2 * hash1(j, 21.0) - 1), 2.08 + 0.32 * hash1(j, 23.0), hash1(j, 29.0))
                         for j in range(N_HAZE)]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            cow_kg=COW_KG, harness_kg=HARNESS_KG, lift_kg=LIFT_KG, cow_lb=round(COW_KG / 0.45359237),
            drone_spare_lift_g=DRONE_KG * 1000, drone_spare_lift_oz=round(DRONE_KG * 1000 / 28.3495, 2),
            exact_drones=round(LIFT_KG / DRONE_KG, 2), short_with_one_fewer_g=round((LIFT_KG - (ANSWER - 1) * DRONE_KG) * 1000, 1),
            drones_drawn_max=M_SLOTS, far_specks_max=N_HAZE, cow_lifts_s=T_REVEAL,
            note="answer = ceil((cow + harness) / spare lift per drone); the cow lifts when the summed lift passes "
                 "the load; the drawn swarm is thinned out (1:1 up to 60, then log-scaled); the counter is exact")
        self.stats["last_count_before_reveal"] = pre[-1]

    # ------------------------------------------------------------ camera and state
    def s_of(self, t):
        return lerp(345.0, 300.0, ease_in_out(clamp(t / self.T_REV)))

    def lift(self, t):
        d = t - self.T_REV
        if d <= 0:
            return 0.0
        return 0.34 * ease_out_back(clamp(d / 1.0), 1.4)

    def shake(self, t):
        k = self.progress(t)
        age, e = self.since_event(t)
        amp = 0.4 + 6.0 * k ** 2.5
        if e > 0 and t < self.T_REV:
            amp += (1.0 + 4.0 * k) * math.exp(-age / 0.08)
        d = t - self.T_REV
        if 0 <= d < 1.0:
            amp = 14.0 * math.exp(-d / 0.2) + 1.5
        intro = 110.0 * (1 - ease_out(clamp(t / 1.1), 2))          # the camera is already sliding on frame 0
        return amp * math.sin(t * 83.0) + intro, amp * math.cos(t * 67.0)

    # ------------------------------------------------------------ backdrop: pasture at dawn
    def draw_backdrop(self, ctx, t, k, s):
        hor = 1270.0
        vgrad(ctx, 0, hor, (0, mix(hex_rgb("#2B3A78"), hex_rgb("#6E2E6A"), k)),
              (0.6, mix(hex_rgb("#7B8FC8"), hex_rgb("#F07A6A"), k)), (1, mix(hex_rgb("#C9D6F0"), hex_rgb("#FFD08A"), k)))
        ctx.rectangle(0, 0, W, hor + 2)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        sy = hor + 60 - 260 * ease_out(k, 1.5)
        glow(ctx, 800, sy, 520 + 240 * k, mix((0.6, 0.7, 1.0), (1.0, 0.70, 0.35), k), 0.15 + 0.45 * k)
        ctx.restore()
        if k > 0.05:
            ctx.arc(800, sy, 70, 0, TAU)
            ctx.set_source_rgba(1.0, 0.92, 0.70, 0.9 * ramp(k, 0.05, 0.4))
            ctx.fill()
        z = s / 345.0
        for layer, (base, amp, col0, col1) in enumerate(((1190, 40, "#4A5A92", "#8A4A6E"),
                                                         (1240, 30, "#3B6E6A", "#7A6A3A"))):
            ctx.new_path()
            ctx.move_to(0, H)
            for xi in range(0, W + 41, 40):
                xx = (xi - CX) / (0.92 + 0.08 * z) + CX
                y = base + amp * math.sin(xx * 0.006 + layer * 2.0) + 0.5 * amp * math.sin(xx * 0.017 + layer)
                ctx.line_to(xi, y)
            ctx.line_to(W, H)
            ctx.close_path()
            ctx.set_source_rgb(*mix(hex_rgb(col0), hex_rgb(col1), k))
            ctx.fill()
        ctx.save()                                                  # mist
        ctx.set_operator(cairo.OPERATOR_ADD)
        ctx.translate(CX, 1255)
        ctx.scale(1.0, 0.12)
        glow(ctx, 0, 0, 900, (0.8, 0.85, 1.0), 0.28 * (1 - 0.6 * k))
        ctx.restore()
        vgrad(ctx, 1262, H, (0, mix((0.40, 0.62, 0.42), (0.55, 0.62, 0.28), k)),
              (0.35, mix((0.24, 0.50, 0.30), (0.40, 0.55, 0.20), k)), (1, mix((0.08, 0.24, 0.14), (0.16, 0.26, 0.08), k)))
        ctx.rectangle(0, 1262, W, H - 1262)
        ctx.fill()
        # fence
        fz = 0.9 + 0.1 * z
        ctx.set_line_cap(cairo.LINE_CAP_BUTT)
        for i in range(-1, 14):
            x = CX + (i * 84 - 560) * fz
            rounded_rect(ctx, x - 6, 1205, 12, 85, 3)
            ctx.set_source_rgb(*mix((0.30, 0.26, 0.32), (0.42, 0.26, 0.18), k))
            ctx.fill()
        ctx.set_line_width(7)
        for y in (1225, 1258):
            ctx.move_to(0, y)
            ctx.line_to(W, y)
        ctx.set_source_rgb(*mix((0.36, 0.32, 0.40), (0.50, 0.32, 0.22), k))
        ctx.stroke()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)

    def draw_grass(self, ctx, t, k, d, front):
        wash = 0.08 + 0.55 * k ** 1.6 + (0.4 * math.exp(-d / 0.6) if d > 0 else 0.0)
        f = 2.0 + 10.0 * k
        n = 70 if front else 50
        for j in range(n):
            h1, h2, h3 = hash1(j, 41.0 + front), hash1(j, 43.0 + front), hash1(j, 47.0 + front)
            x = -40 + 1160 * h1
            y = GY + (8 + 40 * h2 if front else -18 + 20 * h2)
            hgt = (30 + 34 * h3) * (1.2 if front else 0.8)
            dist = abs(x - CX) / 540.0
            ang = wash * (0.6 + 0.4 * h2) * (1 if x > CX else -1) * (1 - 0.5 * dist) + 0.12 * math.sin(t * f + 7 * h1)
            tipx = x + hgt * math.sin(ang)
            tipy = y - hgt * math.cos(ang)
            ctx.move_to(x - 5, y)
            ctx.curve_to(x - 3, y - hgt * 0.5, (x + tipx) / 2, (y + tipy) / 2, tipx, tipy)
            ctx.curve_to((x + tipx) / 2 + 4, (y + tipy) / 2, x + 3, y - hgt * 0.5, x + 5, y)
            ctx.close_path()
            ctx.set_source_rgb(*mix((0.20, 0.55, 0.25), (0.45, 0.62, 0.18), k * h3))
            ctx.fill()

    # ------------------------------------------------------------ frame
    def to_screen(self, x, y, s):
        return CX + x * s, GY - y * s

    def drone_pos(self, sl, t, s, lift):
        u = (t - sl["ta"]) / 0.55 + 1.0                          # 0 at launch, 1 on arrival
        x, y = sl["x"], sl["y"] + lift
        bob = 0.025 * math.sin(t * 3.1 + sl["ph"])
        if u < 1.0:
            q = ease_out(clamp(u), 3)
            x0 = sl["side"] * (2.9 + 0.5 * sl["hy"])
            y0 = y + 0.1 + 0.4 * sl["hy"]
            xm = lerp(x0, x, q)
            ym = lerp(y0, y, q) + 0.12 * math.sin(math.pi * q)
            return xm, ym + bob, q
        return x, y + bob, 1.0

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        s = self.s_of(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.draw_backdrop(ctx, t, k, s)
        dx, dy = self.shake(t)
        lift = self.lift(t)
        ctx.save()
        ctx.translate(dx, dy)
        self.draw_grass(ctx, t, k, d, False)
        # shadow
        ctx.save()
        ctx.translate(CX + 0.1 * s, GY + 6)
        ctx.scale(1.0, 0.12)
        ctx.arc(0, 0, 1.05 * s * (1 - 0.35 * lift / 0.34), 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0.05, 0.1, 0.05, 0.38 * (1 - 0.5 * lift / 0.34))
        ctx.fill()
        # haze specks (far drones)
        nh = haze(self.count(t)) if d < 0 else N_HAZE
        for j in range(nh):
            hx, hy, hz_ = self.haze_pts[j]
            X, Y = self.to_screen(hx, hy + lift, s)
            Y += 4 * math.sin(t * 2.7 + 9 * hz_)
            r = 2.0 + 2.5 * hz_
            ctx.rectangle(X - r * 1.6, Y - r * 0.5, r * 3.2, r)
            ctx.set_source_rgba(0.15, 0.13, 0.22, 0.75)
            ctx.fill()
            if j % 3 == 0:
                ctx.arc(X, Y + r, 1.4, 0, TAU)
                ctx.set_source_rgb(*LEDS[j % 3])
                ctx.fill()
        # cow
        ctx.save()
        ctx.translate(CX, GY - lift * s)
        ctx.scale(s, s)
        draw_cow(ctx, t, k, d, lift)
        ctx.restore()
        ring = self.to_screen(0.0, RING_Y + lift, s)
        for bx in (-0.52, 0.47):                                    # harness lines to the ring
            p = self.to_screen(bx, 1.50 + lift, s)
            ctx.move_to(*p)
            ctx.line_to(*ring)
        ctx.set_line_width(5)
        ctx.set_source_rgb(*INK)
        ctx.stroke()
        n_now = sum(1 for sl in self.slots if sl["ta"] - 0.55 <= t)
        # bundled tethers fanning out to the swarm
        bund = min(n_now, 34)
        for i in range(bund):
            sl = self.slots[i * max(1, M_SLOTS // 34) % M_SLOTS] if n_now > 40 else self.slots[i]
            if sl["ta"] - 0.55 > t:
                continue
            x, y, q = self.drone_pos(sl, t, s, lift)
            X, Y = self.to_screen(x, y, s)
            ctx.move_to(*ring)
            ctx.line_to(X, Y + 8)
        ctx.set_line_width(1.6)
        ctx.set_source_rgba(0.12, 0.10, 0.16, 0.65)
        ctx.stroke()
        ctx.arc(ring[0], ring[1], 0.06 * s, 0, TAU)
        ctx.set_line_width(0.028 * s)
        ctx.set_source_rgb(*INK)
        ctx.stroke_preserve()
        ctx.set_line_width(0.016 * s)
        ctx.set_source_rgb(0.85, 0.88, 0.92)
        ctx.stroke()
        # drones, far first
        for i in self.order:
            sl = self.slots[i]
            if sl["ta"] - 0.55 > t:
                continue
            x, y, q = self.drone_pos(sl, t, s, lift)
            X, Y = self.to_screen(x, y, s)
            if X < -80 or X > W + 80:
                continue
            L = s * 0.19 * (0.7 + 0.5 * sl["z"])
            draw_drone(ctx, X, Y, L, t, sl["ph"], sl["shell"], sl["led"], 0.72 + 0.28 * sl["z"])
        self.draw_grass(ctx, t, k, d, True)
        if d >= 0:
            self.draw_puff(ctx, d, s)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.13)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, CX, GY - 1.2 * s, 1150, (1.0, 0.95, 0.82), 0.85 * a)
            ctx.set_source_rgba(1.0, 0.97, 0.90, 0.32 * math.exp(-d / 0.06))
            ctx.paint()
            ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_counter2(ctx, font, t, d)

    def draw_puff(self, ctx, d, s):
        """Grass and dust kicked up as the hooves leave the ground."""
        for j in range(60):
            h1, h2, h3 = hash1(j, 61.0), hash1(j, 67.0), hash1(j, 71.0)
            hx = (-0.6, -0.47, 0.62, 0.74)[j % 4]
            x0, y0 = self.to_screen(hx, 0.0, s)
            vx = (h1 - 0.5) * 700
            vy = -(250 + 500 * h2)
            x = x0 + vx * d
            y = y0 + vy * d + 0.5 * 1600 * d * d
            a = clamp(1.0 - d / 1.2)
            if a <= 0:
                continue
            ctx.save()
            ctx.translate(x, y)
            ctx.rotate(h3 * 6 + d * 9 * (h1 - 0.5))
            ctx.rectangle(-7, -2, 14, 4)
            ctx.set_source_rgba(*mix((0.30, 0.62, 0.22), (0.62, 0.52, 0.35), h3), a)
            ctx.fill()
            ctx.restore()

    # ------------------------------------------------------------ text
    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.15) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 860.0, 96.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 255, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 255 + sz * 1.08, sz, hex_rgb("#7CF2C6"), anchor="c", alpha=aq,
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
        if d > 1.0:
            a = ramp(d, 1.0, 1.25)
            sz = self._fit(font, (self.END,), 880.0, 54.0)
            font.draw(ctx, self.END, self.HX, 1660, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=10, shadow=5)

    def draw_counter2(self, ctx, font, t, d):
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.05 + 0.08 * k) * math.exp(-age / 0.07)
        if d < 0:
            f = 0.8 + 3.4 * k * k
            pop += 0.05 * k * max(0.0, math.sin(TAU * f * t)) ** 6
        col = mix(CREAM, hex_rgb("#FF9F6B"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.22 * ease_out_back(clamp(d / 0.35)) - 0.06 * ramp(d, 0.35, 0.8)
            col = GOLD
        ctx.save()
        ctx.translate(self.HX, 500)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, 0, 330, (1.0, 0.75, 0.3), 0.5 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 58, 160, col, anchor="c", stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 122, 52, CREAM, anchor="c", stroke=INK,
                  stroke_w=10, tracking=3.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def moo(self, f0, f1, dur):
        sr = au.SR
        tt = np.arange(int(dur * sr)) / sr
        f = f0 * (f1 / f0) ** (tt / dur) * (1 + 0.012 * np.sin(TAU * 5.5 * tt))
        ph = TAU * np.cumsum(f) / sr
        x = sum(np.sin(n * ph) / n ** 0.9 for n in range(1, 16))
        x = au.bandpass(x, 250, 2600)
        env = np.minimum(1.0, tt / 0.08) * np.minimum(1.0, (dur - tt) / 0.25)
        x = x * env
        return x / max(1e-9, np.abs(x).max())

    def hum(self, n, rng):
        sr = au.SR
        tt = np.arange(n) / sr
        k = np.clip(tt / self.T_REV, 0, 1)
        f = 150.0 * 2 ** (1.4 * k ** 1.2) * (1 + 0.04 * np.clip((tt - self.T_REV) / 0.6, 0, 1))
        lvl = 0.05 + 0.20 * k ** 1.4
        dip = 1 - 0.75 * np.exp(-((tt - (self.T_REV - 0.18)) / 0.12) ** 2)
        tail = np.clip((self.T_TOTAL - 0.4 - tt) / 1.2, 0, 1)
        out = np.zeros(n)
        for det in (-0.012, -0.004, 0.005, 0.013):
            ph = TAU * np.cumsum(f * (1 + det)) / sr + rng.uniform(0, TAU)
            out += np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.35 * np.sin(3 * ph) + 0.2 * np.sin(5 * ph)
        out *= 1 + 0.35 * np.sin(TAU * np.cumsum(30 + 45 * k) / sr)
        out /= np.abs(out).max()
        wash = au.bandpass(rng.standard_normal(n), 1200, 5200)
        wash /= np.abs(wash).max()
        duck = np.ones(n)                                          # the hum ducks just before each wave clips on
        for te in self.ev_t[1:-1]:
            if te > self.T_REV - 0.35:
                continue
            i0, i1 = int((te - 0.12) * sr), int((te + 0.02) * sr)
            if 0 <= i0 < i1 <= n:
                duck[i0:i1] *= 0.25 + 0.75 * np.cos(np.linspace(0, np.pi, i1 - i0)) ** 2
        return (out * 0.8 + wash * (0.25 + 0.5 * k)) * lvl * dip * tail * duck

    def audio(self):
        rng = np.random.default_rng(self.seed + 777)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=self.seed % 97 + 3, gain=0.48)
        hm = self.hum(n, rng)
        fx[:n, 0] += hm * 0.55
        fx[:n, 1] += hm * 0.55
        au.place(fx, self.moo(150, 118, 0.95), 0.75, 0.30, -0.2)
        scale = (0, 2, 4, 7, 9)
        for i, te in enumerate(self.ev_t[1:-1], start=1):
            if te > self.T_REV - 0.35:
                continue
            k = te / self.T_REV
            jump = drawn(self.ev_c[i]) - drawn(self.ev_c[i - 1])
            side = -0.6 if i % 2 else 0.6
            wd = 0.30
            wh = au.swept_noise(rng, wd, 600 * 2 ** k, 2600 * 2 ** k, width=0.35)
            m = len(wh)
            wh *= np.sin(np.pi * np.arange(m) / m) ** 2
            wh /= max(1e-9, np.abs(wh).max())
            au.place(fx, wh, te - 0.28, 0.10 + 0.14 * k, side)
            au.place(fx, au.tick(2400 + 1800 * k, 0.05), te, 0.22 + 0.10 * k, side * 0.5)
            au.place(fx, au.clap(rng, 0.12), te, 0.20 + 0.35 * k, side * 0.3)
            step = scale[i % 5] + 12 * ((i // 5) % 3)
            au.place(fx, au.chip(au.hz(self.ROOT + 19 + step), 0.18), te + 0.01, 0.07 + 0.06 * k, -side * 0.3)
            for j in range(min(4, max(0, jump - 1))):
                au.place(fx, au.tick(3000 + 900 * j, 0.04), te + 0.03 * (j + 1), 0.08 + 0.05 * k, side * 0.3)
        T = self.T_REV
        for j, off in enumerate((0, 7, 12, 16, 19, 24)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.6), T + 0.02 * j, 0.24, 0.25 * (j - 2.5) / 2.5)
        au.place(fx, au.boom(rng, 1.2, 100.0, 40.0), T, 0.35)
        wh = au.swept_noise(rng, 1.3, 300, 4200) * np.exp(-np.arange(int(1.3 * sr)) / sr / 0.45)
        au.place(fx, wh, T + 0.02, 0.38)
        au.place(fx, self.moo(190, 270, 0.7), T + 0.45, 0.26, 0.1)
        for j, m_ in enumerate((74, 78, 81, 86)):
            au.place(fx, au.bell(au.hz(m_), 1.4), T + 0.3 + 0.08 * j, 0.10)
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
        title = "How Many Toy Drones Until a Cow Lifts Off?"
        assert len(title) <= 60
        desc = (
            "Over or under 1,000 drones? Lock in your number before her hooves leave the grass \U0001F447\n"
            "A dairy cow stands in a pasture at dawn, wearing a lifting harness with a steel ring above her back. "
            "Small toy quadcopters fly in, wave after wave, and clip their tethers to the ring. The swarm hums "
            "louder and the rotor wash flattens the grass, but her hooves only leave the ground when the drones' "
            "spare lift beats her weight plus the harness.\n"
            "Assumptions: a 700 kg (1,543 lb) dairy cow, 12 kg (26 lb) of harness, ring and tethers, and 55 g "
            "(about 2 oz) of spare lift per toy drone after it carries itself and its tether. All drones pull "
            "straight up together, no wind, no downwash losses and no safety margin. Real toy drones could not fly "
            "this close together. The drones are drawn larger than life, and the swarm on screen is thinned out "
            "while the counter shows every drone.\n"
            "Made by Predixel: I picked the dairy cow, the toy quadcopters and the 55 g of spare lift each. "
            "A coded 2D animation of a physics calculation with synthesized sound. No footage, samples or stock media.\n"
            "#physics #simulation #satisfying")
        assert f"{ANSWER:,}" not in desc and str(ANSWER) not in desc
        return dict(
            title=title,
            description=desc,
            tags=["drones", "toy drones", "drone swarm", "quadcopter", "cow", "flying cow", "how many drones",
                  "lift", "physics", "physics simulation", "prediction", "satisfying", "made with code",
                  "simulation"],
            pinned_comment="Over or under 1,000 drones? \U0001F447 And what should the swarm lift next?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon cow and toy drones; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
