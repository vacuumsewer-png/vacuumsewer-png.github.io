"""SUB BEACH (SCALE family, friction against a rising tide): how many seagulls drag a stranded submarine past the posts?

Side view of a steep sandy beach face. A small yellow research submarine (20 t) lies stranded at the waterline, its
skids sunk into the wet sand. Seagulls, each holding a short string tied to a harness round the sub's bow, try to drag
it up the beach past a row of marker posts. The tide is coming in: the sea visibly rises around the hull through the
whole video, and the water it pushes aside lifts part of the sub's weight off its skids. It is already straining on
frame 0: a wave slams the stern, the hull creaks, sand piles at the bow, the gulls flap hard. Waves shove it up and the
backwash drags it back (cosmetic only, they never decide anything). More gulls join one by one. The reveal is the first
moment the flock's pull beats the pull needed at the current tide height, and the sub slides clear past the posts.

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * buoyancy B = seawater density 1,025 kg/m3 x g x hull volume under water. The hull is the drawn capsule (5.6 m long,
    2.75 m across, 27.8 m3), tilted with the beach, integrated on a 4 cm grid against the tide height drawn on screen;
  * buoyancy acts straight up, so it reduces the effective weight W - B for both parts of the pull:
    pull needed = (W - B) x (mu x cos(theta) + sin(theta));
  * steel skids on wet packed sand mu = 0.5, steep beach face 1 in 5 (20% grade): theta = 11.31 deg (drawn to scale);
  * research submarine M = 20,000 kg (44,100 lb), g = 9.81 m/s2: W = 196,200 N;
  * the tide rises from 0.50 m below to 0.75 m above the sand under the sub's middle, reaching the top at the reveal;
  * answer at these numbers: 47,008 gulls, 12.7% of the weight floated off at the posts (24.3% where it starts);
  * safe = the whole sub (fin and propeller included) past the posts. Up there less of the hull is under water, so the
    pull is worked out at that end point, the hardest point of the trip ;
  * a herring gull weighs about 1 kg and can keep up a steady pull of 2.5 N, a quarter of its weight;
  * gulls = ceil(pull at the posts at full tide / 2.5) -> ANSWER (asserted below). Every earlier count is short of the
    pull needed at the tide height of its own moment (asserted in Scene.__init__).
Ideal case: every gull pulls at the same moment along the slope, the hull stays level on its skids, the skids, sail and
thruster add no buoyancy, and the gulls do not tire. The flock on screen is thinned (1:1 up to 10, then log-scaled),
the counter shows every gull. With only just enough gulls the real slide would be a slow crawl, the reveal plays it
faster. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G = 9.81
M_SUB = 20000.0
WEIGHT = M_SUB * G
MU = 0.5
GRADE = 0.20
THETA = math.atan(GRADE)
RHO_SEA = 1025.0
GULL_PULL = 2.5
SINK = 0.45                     # skids sunk this deep into the wet sand, m
HULL_R, HULL_HALF, HULL_YC = 1.375, 1.425, 1.975   # drawn capsule: radius, half length of the straight part, axis height
ZW0, ZW1 = -0.50, 0.75          # tide height above the sand under the sub's middle: start, reveal (m)
SUB_LB = M_SUB / 0.45359237


def _hull_points(d=0.04):
    x = np.arange(-2.8, 2.8, d) + d / 2
    y = np.arange(HULL_YC - HULL_R, HULL_YC + HULL_R, d) + d / 2
    z = np.arange(-HULL_R, HULL_R, d) + d / 2
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    ax = np.clip(X, -HULL_HALF, HULL_HALF)
    inside = (X - ax) ** 2 + (Y - HULL_YC) ** 2 + Z ** 2 <= HULL_R ** 2
    wz = (-X * math.sin(THETA) + Y * math.cos(THETA))[inside] - SINK     # height above the sand under the middle
    return np.sort(wz), d ** 3


HULL_Z, CELL = _hull_points()
HULL_V = len(HULL_Z) * CELL


def buoyancy(zw, s):
    """Buoyancy (N) with the tide zw m above the sand at the start point, sub slid s m up the slope."""
    n = np.searchsorted(HULL_Z, zw - s * math.sin(THETA))
    return RHO_SEA * G * n * CELL


def pull_needed(zw, s):
    return (WEIGHT - buoyancy(zw, s)) * (MU * math.cos(THETA) + math.sin(THETA))


T_REVEAL = 23.0
T_TOTAL = 24.5

S = 115.0                       # px per metre
BX, BY = 470.0, 1420.0          # sand surface under the sub's middle on screen at rest (skids sink SINK below it)
A_SL = THETA                    # the beach is drawn at the same 20% slope as the math
HX = 475.0                      # text center
ONE_TO_ONE = 10
GOAL_GAP = 95.0                 # posts this many px up the beach from the sub's rear-most point at rest
PAST = 45.0                     # at the end the rear-most point is this many px past the posts
RIGHT_PTS = ((3.2, -3.5), (3.36, -1.42), (3.36, -2.18), (3.05, -3.55), (2.75, -1.25), (2.4, 0.0))
LURCHES = (-0.10, 2.0, 3.9, 5.5, 7.0, 8.5, 9.9, 11.2, 12.4, 14.3, 15.4, 16.4, 17.3, 18.1, 18.9, 19.6, 20.3, 21.0,
           21.7, 22.35)
NEAR = 8                        # the near-escape wave (12.4 s): shoves the rear almost to the posts


def _rest_x(lx, ly):
    c, s_ = math.cos(A_SL), math.sin(A_SL)
    return BX + (lx * c - ly * s_) * S


REST_RIGHT = max(_rest_x(lx, ly) for lx, ly in RIGHT_PTS)
X_GOAL = REST_RIGHT - GOAL_GAP
SLIDE = (GOAL_GAP + PAST) / (S * math.cos(A_SL))          # metres up the slope to put the whole sub past the posts
PULL = pull_needed(ZW1, SLIDE)
EXACT = PULL / GULL_PULL
ANSWER = int(math.ceil(EXACT))
PULL_LBF = PULL / 4.44822
FLOAT_GOAL = buoyancy(ZW1, SLIDE) / WEIGHT
FLOAT_START = buoyancy(ZW1, 0.0) / WEIGHT
assert abs(HULL_V - 27.8) < 0.2 and round(SUB_LB, -2) == 44100
assert buoyancy(ZW0, 0.0) == 0.0 and 0.10 < FLOAT_GOAL < FLOAT_START < 0.30
assert 40000 < ANSWER < 50000, ANSWER
YEL_HI, YEL, YEL_LO = hex_rgb("#FFF0A0"), hex_rgb("#FFC928"), hex_rgb("#B57A0C")
SAND_HI, SAND, SAND_LO = hex_rgb("#F6DFA8"), hex_rgb("#E2BE7A"), hex_rgb("#A8834A")
WET = hex_rgb("#9C7A4A")
SEA_HI, SEA, SEA_LO = hex_rgb("#7FE0E6"), hex_rgb("#2A9FBF"), hex_rgb("#0E4F78")
STEEL = hex_rgb("#8A929E")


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


def sy(x):
    """Sand surface on screen (y down): the 20% beach face, rising to the left."""
    return BY + (x - BX) * GRADE


def wave_shape(u, hold):
    """(along-slope shove, stern lift, spray) for one wave. Shove: 0 -> -1 (up the beach) -> +0.35 (backwash) -> 0."""
    if u <= 0 or u >= 1.45 + hold:
        return 0.0, 0.0
    lift = math.sin(math.pi * clamp(u / 0.42)) if u < 0.42 else 0.0
    if u < 0.28:
        return -ease_out(u / 0.28, 2), lift
    if u < 0.5 + hold:
        return -1.0 + 0.08 * math.sin((u - 0.28) * 45.0) ** 2, lift
    v = u - hold
    if v < 0.80:
        return -1.0 + 1.35 * ease_in((v - 0.5) / 0.30, 2), 0.0
    return 0.35 * (1.0 - ease_out((v - 0.80) / 0.65, 2)), 0.0


class Scene(ScaleScene):
    QUESTION = ("HOW MANY SEAGULLS TO CLEAR THE POSTS?",)
    UNIT = ("SEAGULL", "SEAGULLS")
    WHY = ("RISING WATER TAKES WEIGHT OFF THE SKIDS",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 41
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        rng = np.random.default_rng(11)
        slots = []
        tries = 0
        while len(slots) < 72 and tries < 5000:
            tries += 1
            x, y = 20 + 460 * rng.random(), 700 + 290 * rng.random()
            if x > 150 and y > 935:                                    # keep clear of the ring and the hull top
                continue
            if any(math.hypot(x - s_["x"], y - s_["y"]) < 46 for s_ in slots):
                continue
            slots.append(dict(x=x, y=y, ph=TAU * rng.random(), sz=0.62 + 0.38 * rng.random(),
                              key=math.hypot(x - 330, y - 1000) + 60 * rng.random()))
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
        self.slots = sorted(slots, key=lambda s_: s_["sz"])         # small (far) gulls first
        self.f = [0.25 + 0.60 * (i / (len(LURCHES) - 1)) ** 0.9 for i in range(len(LURCHES))]
        self.amp = [0.08 + 0.20 * v for v in self.f]
        lo, hi = 0.2, 1.2                                              # near escape: closest gap to the posts 34 px
        for _ in range(30):
            self.amp[NEAR] = 0.5 * (lo + hi)
            if self.closest_gap(LURCHES[NEAR], LURCHES[NEAR + 1]) > 34.0:
                lo = self.amp[NEAR]
            else:
                hi = self.amp[NEAR]
        self.amp[NEAR] = lo
        self.gap = self.closest_gap(0.0, self.T_REV - 1e-3, 0.01)
        gap_other = min(self.closest_gap(0.0, LURCHES[NEAR], 0.01), self.closest_gap(LURCHES[NEAR + 1], self.T_REV - 1e-3, 0.01))
        assert 30.0 <= self.gap and gap_other > self.gap + 10.0, (self.gap, gap_other)
        self.end_gap = X_GOAL - max(self.to_scr(T_TOTAL - 0.4, lx, ly)[0] for lx, ly in RIGHT_PTS)
        assert self.end_gap >= 30.0, self.end_gap
        for te, c in zip(self.ev_t[:-1], self.ev_c[:-1]):              # every earlier flock is short at its own tide
            assert c * GULL_PULL < pull_needed(self.zw(te), SLIDE)
        assert ANSWER * GULL_PULL >= pull_needed(self.zw(self.T_REV), SLIDE)
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        reac = []
        for i, t0 in enumerate(LURCHES):
            if 5.0 <= t0 <= 15.0:
                tt = np.linspace(t0, t0 + 1.2, 90)
                pts = [self.to_scr(t, 3.0, -1.5) for t in tt]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                reac.append(round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1))
        self.reactions = reac
        self.stats = self.base_drama(
            sub_kg=M_SUB, sub_lb=round(SUB_LB), friction_mu=MU, slope_grade=GRADE,
            slope_deg=round(math.degrees(THETA), 2), pull_needed_N=round(PULL, 1), pull_needed_lbf=round(PULL_LBF),
            gull_pull_N=GULL_PULL, exact_gulls=round(EXACT, 2),
            pack_before_reveal_pct=round(100 * pre[-1] / EXACT, 1), gulls_drawn_max=self.m,
            waves_s=list(LURCHES), near_escape_s=LURCHES[NEAR], sub_reaction_px_5_to_15s=reac,
            tide_m=[ZW0, ZW1], hull_volume_m3=round(HULL_V, 2), floated_at_posts=round(FLOAT_GOAL, 3),
            floated_at_start=round(FLOAT_START, 3), slide_m=round(SLIDE, 3), posts_x=round(X_GOAL, 1),
            near_miss_gap_px=round(self.gap, 1), end_past_posts_px=round(self.end_gap, 1),
            note="answer = ceil((W - B) (mu cos theta + sin theta) / gull pull) at the posts at full tide; "
                 "flock thinned on screen, counter exact")
        assert len([r for r in reac if r > 40]) >= 3

    # ------------------------------------------------------------ motion
    def wave(self, t):
        """(shove m along the slope, + is down the beach, stern lift 0..1, index, u, hold) of the latest wave."""
        sh, lift, idx, uu, hold = 0.0, 0.0, -1, -1.0, 0.0
        for i, t0 in enumerate(LURCHES):
            if t0 < t:
                nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
                hd = 0.35 if i == NEAR else 0.0
                sp = max(1.0, (1.45 + hd) / max(0.5, nxt - t0))
                u = (t - t0) * sp
                a, l_ = wave_shape(u, hd)
                sh, lift, idx, uu, hold = a * self.amp[i], l_ * (0.4 + 0.6 * self.f[i]), i, u, hd
        return sh, lift, idx, uu, hold

    def pose(self, t):
        """shove along slope (m, + down the beach), lift (m), tilt (rad, + stern up), jitter px"""
        k = self.progress(t)
        d = t - self.T_REV
        amp = 1.0 + 3.5 * k * k
        if d < 0:
            sh, lift, idx, u, hold = self.wave(t)
            tilt = 0.075 * lift
            if idx >= 0 and 0.5 + hold < u < 1.45 + hold:               # backwash: the bow rocks up as it slides back
                v = u - hold
                tilt -= 0.035 * self.f[idx] * math.sin((v - 0.5) / 0.95 * math.pi) * (1 if v < 1.45 else 0)
                amp += 3.0 * self.f[idx] * (1.0 - (v - 0.5) / 0.95)
            lift_m = 0.16 * lift
        else:
            sh = -SLIDE * ease_in_out(clamp(d / 0.6))
            tilt = 0.02 * math.sin(d * 10.0) * math.exp(-d / 0.4)
            lift_m = 0.0
            amp = 5.0 * math.exp(-d / 0.35) + 1.0
        jx = amp * math.sin(t * 57.0) * 0.6
        jy = amp * math.cos(t * 43.0) * 0.5
        return sh, lift_m, tilt, jx, jy

    def to_scr(self, t, lx, ly):
        sh, lift, tilt, jx, jy = self.pose(t)
        pv = -2.3 if tilt > 0 else 2.3
        x, y = lx - pv, ly
        c, s = math.cos(-tilt), math.sin(-tilt)
        x, y = pv + x * c - y * s, x * s + y * c
        c, s = math.cos(A_SL), math.sin(A_SL)
        X, Y = (x * c - y * s) * S, (x * s + y * c) * S
        return (BX + sh * S * c + X + jx, BY + SINK * S + sh * S * s - lift * S + Y + jy)

    def sub_xform(self, ctx, t):
        sh, lift, tilt, jx, jy = self.pose(t)
        c, s = math.cos(A_SL), math.sin(A_SL)
        ctx.translate(BX + sh * S * c + jx, BY + SINK * S + sh * S * s - lift * S + jy)
        ctx.rotate(A_SL)
        pv = (-2.3 if tilt > 0 else 2.3) * S
        ctx.translate(pv, 0)
        ctx.rotate(-tilt)
        ctx.translate(-pv, 0)
        ctx.scale(S, S)

    def sub_dx(self, t):
        sh = self.pose(t)[0]
        return sh * S * math.cos(A_SL), sh * S * math.sin(A_SL)

    def closest_gap(self, t0, t1, dt=0.005):
        return min(max(self.to_scr(t, lx, ly)[0] for lx, ly in RIGHT_PTS) - X_GOAL for t in np.arange(t0, t1, dt))

    def zw(self, t):
        """Tide height above the sand under the sub's middle (m): rises through the build, held after the reveal."""
        return ZW0 + (ZW1 - ZW0) * ease_in_out(self.progress(t))

    def tide_level(self, t):
        return BY - self.zw(t) * S

    def tide_x(self, t):
        """Where the still water meets the sand."""
        return BX - self.zw(t) * S / GRADE

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        zoom = (1.0 + 0.08 * (1.0 - ease_out(clamp(t / 5.0), 2)) + 0.05 * k ** 2
                + 0.05 * (1 - ease_out(clamp(t / 0.6), 2)))
        shake = 1.2 * k * k
        _, _, _, u, _ = self.wave(t)
        if d < 0 and 0 < u < 0.2:
            shake += 5.0 * k * (1.0 - u / 0.2)
        pan = 0.0
        if d > 0:
            zoom *= 1.0 + 0.05 * ease_in_out(clamp(d / 0.8))
            shake += 9.0 * math.exp(-d / 0.3)
            pan = 30.0 * ease_in_out(clamp(d / 0.7))
        cx, cy = 520.0, 1250.0
        ctx.save()
        ctx.translate(cx + pan + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_sky(ctx, t, k)
        self.draw_beach(ctx, t, k, d)
        self.draw_sea(ctx, t, k)
        self.draw_shadow(ctx, t)
        self.draw_grooves(ctx, t, d)
        self.draw_sub(ctx, t, k, d)
        self.draw_sand_front(ctx, t, k)
        self.draw_pile(ctx, t, k, d)
        self.draw_front_post(ctx, t, d)
        self.draw_water_front(ctx, t, k)
        self.draw_swash(ctx, t, k, d)
        self.draw_spray(ctx, t, k, d)
        self.draw_flock(ctx, t, k, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, HX, 1100, 900, (1.0, 0.95, 0.8), 0.35 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k):
        hz_y = 1050.0
        ctx.set_source(lin(0, -200, 0, hz_y, ((0, mix(hex_rgb("#3C8FE0"), hex_rgb("#3A2A6E"), k)),
                                              (0.65, mix(hex_rgb("#9ED4F6"), hex_rgb("#D8607A"), k)),
                                              (1, mix(hex_rgb("#E8F6FF"), hex_rgb("#FFB36A"), k)))))
        ctx.rectangle(-400, -400, W + 800, hz_y + 400)
        ctx.fill()
        ctx.save()                                                       # low sun sinking toward the sea
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 900, 760 + 260 * k, 520, mix((1.0, 1.0, 0.9), (1.0, 0.6, 0.3), k), 0.22 + 0.25 * k)
        ctx.restore()
        ell(ctx, 900, 760 + 260 * k, 46, 46)
        ctx.set_source_rgba(*mix((1.0, 0.98, 0.85), (1.0, 0.78, 0.45), k), 0.9)
        ctx.fill()
        for i in range(5):
            h1 = (i * 0.618034) % 1.0
            x = (h1 * 1500 + 12 * t * (0.6 + 0.4 * h1)) % 1500 - 220
            y = 640 + 300 * ((i * 0.381966 + 0.2) % 1.0)
            for ox, rr in ((-0.8, 0.7), (0.0, 1.0), (0.85, 0.75)):
                ell(ctx, x + ox * 110, y, rr * 110, rr * 38)
                ctx.set_source_rgba(1, 1, 1, 0.22 * (1 - 0.5 * k))
                ctx.fill()
        # distant sea to the horizon
        ctx.set_source(lin(0, hz_y, 0, 1500, ((0, mix(hex_rgb("#3AA6C8"), hex_rgb("#5A4A86"), k)),
                                             (1, mix(SEA, hex_rgb("#2A3E6E"), k)))))
        ctx.rectangle(-400, hz_y, W + 800, 700)
        ctx.fill()
        for j in range(26):                                              # glints on the water
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            x = (h1 * 1300 + 20 * t * (0.5 + h2)) % 1300 - 110
            y = hz_y + 12 + 300 * h2 ** 1.4
            a = 0.35 + 0.35 * math.sin(t * 4 + j * 1.7)
            ctx.move_to(x - 14 - 20 * h2, y)
            ctx.line_to(x + 14 + 20 * h2, y)
            ctx.set_source_rgba(1, 1, 0.95, a * (0.5 + 0.5 * k))
            ctx.set_line_width(3)
            ctx.stroke()
        # dunes with beach grass on the left, behind the beach
        ctx.move_to(-400, 1500)
        for xi in range(-400, 920, 20):
            ctx.line_to(xi, 1120 - 110 * math.exp(-((xi - 60) / 330.0) ** 2) - 50 * math.exp(-((xi - 420) / 170.0) ** 2)
                        + max(0.0, xi - 420) * 0.9)
        ctx.line_to(920, 1600)
        ctx.close_path()
        ctx.set_source(lin(0, 1000, 0, 1400, ((0, mix(SAND_HI, hex_rgb("#C9906A"), k)),
                                              (1, mix(SAND, hex_rgb("#8E6446"), k)))))
        ctx.fill_preserve()
        ink(ctx, 3)
        for j in range(22):
            h1 = (j * 0.618034) % 1.0
            x = -60 + 560 * h1
            y = 1120 - 110 * math.exp(-((x - 60) / 330.0) ** 2) - 50 * math.exp(-((x - 420) / 170.0) ** 2) + 6
            for q in (-2, -1, 0, 1, 2):
                ctx.move_to(x + 3 * q, y)
                ctx.line_to(x + 9 * q + 4 * math.sin(t * 2.5 + j), y - 26 - 8 * abs(q % 2))
            ctx.set_source_rgba(*mix(hex_rgb("#6E9A3E"), hex_rgb("#4A4A3A"), k), 0.9)
            ctx.set_line_width(3)
            ctx.stroke()

    def draw_beach(self, ctx, t, k, d):
        xs = list(range(-400, W + 420, 20))
        ctx.move_to(-400, H + 400)
        for x in xs:
            ctx.line_to(x, sy(x))
        ctx.line_to(W + 420, H + 400)
        ctx.close_path()
        ctx.set_source(lin(0, 1330, 0, H, ((0, mix(SAND_HI, hex_rgb("#E8B88A"), k)), (0.25, mix(SAND, hex_rgb("#C8946A"), k)),
                                          (1, mix(SAND_LO, hex_rgb("#6E4A36"), k)))))
        ctx.fill()
        # wet sand below the tide line
        xt = self.tide_x(t) - 110.0
        for th, al in ((90.0, 0.30), (45.0, 0.35)):
            xs_w = list(range(int(xt), W + 420, 20))
            ctx.move_to(xt, sy(xt))
            for x in xs_w:
                ctx.line_to(x, sy(x))
            for x in reversed(xs_w):
                ctx.line_to(x, sy(x) + th)
            ctx.line_to(xt + 30, sy(xt) + th * 0.5)
            ctx.close_path()
            ctx.set_source_rgba(*mix(WET, hex_rgb("#5A3E36"), k), al)
            ctx.fill()
        # surface rim highlight
        ctx.move_to(-400, sy(-400))
        for x in xs:
            ctx.line_to(x, sy(x))
        ctx.set_source_rgba(1, 1, 0.9, 0.35)
        ctx.set_line_width(4)
        ctx.stroke()
        # pebbles and shells in the sand
        for j in range(40):
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            x = -40 + 1160 * h1
            y = sy(x) + 30 + 420 * h2
            ell(ctx, x, y, 7 + 6 * h2, 3 + 3 * h2)
            ctx.set_source_rgba(*SAND_LO, 0.5)
            ctx.fill()
        self.draw_goal_line(ctx, t, d)

    def goal_glow(self, t, d):
        return ramp(d, 0.35, 0.6) * (1.0 - ramp(t, T_TOTAL - 0.4, T_TOTAL - 0.1)) if d > 0 else 0.0

    def draw_goal_line(self, ctx, t, d):
        """Back posts of the goal row (behind the sub) and the glow when the sub clears it."""
        ga = self.goal_glow(t, d)
        if ga > 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, X_GOAL, sy(X_GOAL), 260, (1.0, 0.85, 0.35), 0.75 * ga)
            ctx.restore()
        for dx, dy, sc in ((-62, -46, 0.55), (-32, -22, 0.75)):
            self.draw_post(ctx, X_GOAL + dx, sy(X_GOAL) + dy, sc, ga)

    def draw_post(self, ctx, x, y, sc, ga):
        h, w = 150 * sc, 16 * sc
        ell(ctx, x, y + 2, w * 1.4, w * 0.45)
        ctx.set_source_rgba(0, 0, 0, 0.3)
        ctx.fill()
        ctx.rectangle(x - w / 2, y - h, w, h)
        ctx.set_source(lin(x - w / 2, 0, x + w / 2, 0, ((0, CREAM), (1, mix(CREAM, INK, 0.3)))))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        for q in range(4):
            ctx.rectangle(x - w, y - h + h * (0.1 + 0.25 * q), 2 * w, h * 0.12)
        ctx.set_source_rgb(*mix(hex_rgb("#E8412E"), GOLD, ga))
        ctx.fill()
        ctx.restore()
        ctx.rectangle(x - w / 2, y - h, w, h)
        ink(ctx, 3.5 * sc + 1)
        ell(ctx, x, y - h, w * 0.8, w * 0.8)
        ctx.set_source_rgb(*GOLD)
        ctx.fill_preserve()
        ink(ctx, 3)

    def draw_front_post(self, ctx, t, d):
        """The goal row in front: a dashed cream and gold line across the sand and the front post, so the sub clearly
        has to get all the way past it."""
        ga = self.goal_glow(t, d)
        x0, y0 = X_GOAL - 70, sy(X_GOAL) - 52
        x1, y1 = X_GOAL + 22, sy(X_GOAL) + 50
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.set_source_rgba(*INK, 0.9)
        ctx.set_line_width(18)
        ctx.stroke()
        n = 6
        for q in range(n):
            a, b = q / n, (q + 0.6) / n
            ctx.move_to(lerp(x0, x1, a), lerp(y0, y1, a))
            ctx.line_to(lerp(x0, x1, b), lerp(y0, y1, b))
            ctx.set_source_rgb(*(GOLD if q % 2 else CREAM))
            ctx.set_line_width(11)
            ctx.stroke()
        self.draw_post(ctx, X_GOAL + 8, sy(X_GOAL) + 34, 1.25, ga)

    def draw_sand_front(self, ctx, t, k):
        """The near lip of the sand over the sunk skids."""
        x0, x1 = -400.0, W + 420.0
        ctx.move_to(x0, sy(x0))
        for x in np.arange(x0, x1 + 1, 20):
            ctx.line_to(x, sy(x))
        ctx.line_to(x1, H + 400)
        ctx.line_to(x0, H + 400)
        ctx.close_path()
        ctx.set_source(lin(0, 1330, 0, H, ((0, mix(SAND_HI, hex_rgb("#E8B88A"), k)), (0.25, mix(SAND, hex_rgb("#C8946A"), k)),
                                          (1, mix(SAND_LO, hex_rgb("#6E4A36"), k)))))
        ctx.fill()
        xt = self.tide_x(t) - 110.0
        ctx.move_to(xt, sy(xt))
        for x in np.arange(xt, x1 + 1, 20):
            ctx.line_to(x, sy(x))
        ctx.line_to(x1, sy(x1) + 70)
        ctx.line_to(xt + 30, sy(xt) + 35)
        ctx.close_path()
        ctx.set_source_rgba(*mix(WET, hex_rgb("#5A3E36"), k), 0.5)
        ctx.fill()
        for j in range(40):                                              # pebbles and shells in the sand
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            x = -40 + 1160 * h1
            y = sy(x) + 30 + 420 * h2
            ell(ctx, x, y, 7 + 6 * h2, 3 + 3 * h2)
            ctx.set_source_rgba(*SAND_LO, 0.5)
            ctx.fill()
        ctx.move_to(x0, sy(x0))
        for x in np.arange(x0, x1 + 1, 20):
            ctx.line_to(x, sy(x))
        ctx.set_source_rgba(1, 1, 0.9, 0.35)
        ctx.set_line_width(4)
        ctx.stroke()

    def draw_water_front(self, ctx, t, k):
        """The risen sea in front of the hull: see-through, so the flooded part of the sub shows under it."""
        xw = self.tide_x(t)
        yl = self.tide_level(t)
        ctx.move_to(xw, yl)
        for x in np.arange(xw, W + 421, 24):
            ctx.line_to(x, yl + 4 * math.sin(x / 40.0 + t * 3.0))
        ctx.line_to(W + 420, H + 400)
        ctx.line_to(xw, H + 400)
        ctx.close_path()
        ctx.save()
        ctx.clip()
        ctx.move_to(-400, H + 400)                                       # only above the sand
        ctx.line_to(-400, -400)
        ctx.line_to(W + 420, -400)
        ctx.line_to(W + 420, sy(W + 420))
        for x in np.arange(W + 420, -401, -20):
            ctx.line_to(x, sy(x))
        ctx.close_path()
        ctx.set_source_rgba(*mix(hex_rgb("#3EC0D8"), hex_rgb("#5A5A9A"), k), 0.45)
        ctx.fill()
        ctx.restore()
        ctx.move_to(xw, yl)
        for x in np.arange(xw, W + 421, 24):
            ctx.line_to(x, yl + 4 * math.sin(x / 40.0 + t * 3.0))
        ctx.set_source_rgba(1, 1, 1, 0.8)
        ctx.set_line_width(5)
        ctx.stroke()

    def draw_sea(self, ctx, t, k):
        """The sea at the right: level water from the tide edge outward, a breaking wave rolls in before each surge."""
        xw = self.tide_x(t)
        yl = self.tide_level(t)
        ctx.move_to(xw, yl)
        ctx.line_to(W + 420, yl)
        ctx.line_to(W + 420, H + 400)
        for x in range(W + 420, int(xw) - 1, -20):
            ctx.line_to(x, sy(x) + 0)
        ctx.close_path()
        ctx.set_source(lin(0, yl, 0, yl + 200, ((0, mix(SEA_HI, hex_rgb("#7A7AB0"), k)), (1, mix(SEA_LO, hex_rgb("#1E2A50"), k)))))
        ctx.fill()
        for i, t0 in enumerate(LURCHES):                                  # breaking crest rolling in
            dt = t - t0
            if -0.55 < dt < 0.12:
                u = clamp((dt + 0.55) / 0.55)
                x = lerp(W + 160, xw + 20, ease_in(u, 2))
                h = (55 + 60 * self.f[i]) * (1.0 - 0.6 * ramp(dt, 0.0, 0.12))
                ctx.move_to(x - 40, yl)
                ctx.curve_to(x - 20, yl - h * 0.6, x + 10, yl - h * 1.05, x + 60, yl - h)
                ctx.curve_to(x + 95, yl - h * 0.95, x + 110, yl - h * 0.55, x + 90, yl - h * 0.45)
                ctx.curve_to(x + 120, yl - h * 0.2, x + 160, yl, x + 220, yl)
                ctx.close_path()
                ctx.set_source(lin(0, yl - h, 0, yl, ((0, mix(SEA_HI, hex_rgb("#9A9AD0"), k)), (1, mix(SEA, hex_rgb("#3A4A80"), k)))))
                ctx.fill_preserve()
                ink(ctx, 3)
                ell(ctx, x + 60, yl - h * 0.95, 34, 12)
                ctx.set_source_rgba(1, 1, 1, 0.9)
                ctx.fill()

    def swash_front(self, t):
        """x of the wave run-up front and the water depth scale (0..1), from the latest wave."""
        xw = self.tide_x(t)
        best = (xw, 0.0)
        for i, t0 in enumerate(LURCHES):
            dt = t - t0
            if -0.05 < dt < 1.6:
                run = 140 + 180 * self.f[i] + (60 if i == NEAR else 0)
                if dt < 0.35:
                    x = lerp(xw, xw - run, ease_out(clamp(dt / 0.35), 2))
                    dep = ease_out(clamp(dt / 0.15), 2)
                elif dt < 0.6:
                    x, dep = xw - run, 1.0 - 0.3 * (dt - 0.35) / 0.25
                else:
                    e = ease_in(clamp((dt - 0.6) / 1.0), 2)
                    x, dep = lerp(xw - run, xw, e), 0.7 * (1.0 - e)
                best = (x, dep * (0.6 + 0.4 * self.f[i]))
        return best

    def draw_swash(self, ctx, t, k, d):
        xf, dep = self.swash_front(t)
        if dep <= 0.01:
            return
        xw = self.tide_x(t)
        pts_top = []
        for x in np.linspace(xf, W + 200, 40):
            th = dep * min(60.0, (x - xf) * 0.22) + 3.0 * math.sin(x / 30.0 + t * 9.0) * dep
            pts_top.append((x, min(sy(x) - th, self.tide_level(t) - 10.0 * dep)))
        ctx.move_to(*pts_top[0])
        for p in pts_top[1:]:
            ctx.line_to(*p)
        for x in np.linspace(W + 200, xf, 40):
            ctx.line_to(x, sy(x) + 2)
        ctx.close_path()
        ctx.set_source_rgba(*mix(SEA_HI, hex_rgb("#8A8AC0"), k), 0.62)
        ctx.fill()
        ctx.move_to(*pts_top[0])
        for p in pts_top[1:16]:
            ctx.line_to(*p)
        ctx.set_source_rgba(1, 1, 1, 0.85 * min(1.0, dep * 1.5))
        ctx.set_line_width(7)
        ctx.stroke()
        for j in range(14):                                              # foam bubbles along the front
            h1 = (j * 0.618034) % 1.0
            x = xf + 10 + 170 * h1
            ell(ctx, x, sy(x) - 4 - 10 * h1 * dep, 5 + 5 * h1, 3 + 2 * h1)
            ctx.set_source_rgba(1, 1, 1, 0.8 * dep)
            ctx.fill()

    def draw_grooves(self, ctx, t, d):
        """On the slide: the skids plough two grooves from where the sub lay to where it is now."""
        if d <= 0:
            return
        for lx in (-2.1, 2.4):
            x0, y0 = self.to_scr(t, lx, 0.0)
            x1 = BX + lx * S * math.cos(A_SL)
            ctx.move_to(x0, sy(x0) + 3)
            ctx.line_to(x1, sy(x1) + 3)
            ctx.set_source_rgba(0.35, 0.24, 0.12, 0.55)
            ctx.set_line_width(12)
            ctx.stroke()
            ctx.move_to(x0, sy(x0) - 3)
            ctx.line_to(x1, sy(x1) - 3)
            ctx.set_source_rgba(1, 0.95, 0.8, 0.35)
            ctx.set_line_width(4)
            ctx.stroke()

    def draw_shadow(self, ctx, t):
        x0, y0 = self.to_scr(t, 0.0, 0.0)
        ell(ctx, x0 + 10, y0 + 8, 3.1 * S, 0.22 * S, A_SL)
        ctx.set_source_rgba(0, 0, 0, 0.28)
        ctx.fill()

    # ------------------------------------------------------------ the submarine (local metres, y down, origin skid bottom center)
    def draw_sub(self, ctx, t, k, d):
        ctx.save()
        self.sub_xform(ctx, t)
        lw = 4.0 / S
        # skids and struts
        for x in (-1.5, -0.2, 1.1, 2.0):
            ctx.rectangle(x - 0.07, -0.75, 0.14, 0.55)
            ctx.set_source_rgb(*mix(STEEL, INK, 0.2))
            ctx.fill_preserve()
            ink(ctx, lw * 0.7)
        ctx.move_to(-2.55, -0.32)
        ctx.curve_to(-2.45, -0.02, -2.3, 0.0, -2.1, 0.0)
        ctx.line_to(2.4, 0.0)
        ctx.line_to(2.4, -0.24)
        ctx.line_to(-2.2, -0.24)
        ctx.close_path()
        ctx.set_source(lin(0, -0.24, 0, 0, ((0, hex_rgb("#B8C0CC")), (1, hex_rgb("#5A626E")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # stern thruster and fin
        poly(ctx, ((2.2, -2.9), (3.05, -3.55), (3.2, -3.5), (2.9, -2.3)))
        ctx.set_source(lin(2.2, 0, 3.2, 0, ((0, YEL), (1, YEL_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        rounded_rect(ctx, 2.75, -2.35, 0.55, 1.1, 0.18)
        ctx.set_source(lin(0, -2.35, 0, -1.25, ((0, hex_rgb("#C8CED8")), (0.5, STEEL), (1, hex_rgb("#4A525E")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        spin = t * 14.0
        for q in range(3):                                                # propeller blades turning
            a = spin + q * TAU / 3
            ell(ctx, 3.3, -1.8 + 0.38 * math.sin(a), 0.06, 0.16 * abs(math.cos(a)) + 0.03)
            ctx.set_source_rgb(*hex_rgb("#F0F0F0"))
            ctx.fill_preserve()
            ink(ctx, lw * 0.6)
        # hull
        rounded_rect(ctx, -2.8, -3.35, 5.6, 2.75, 1.375)
        ctx.set_source(lin(0, -3.35, 0, -0.6, ((0, YEL_HI), (0.28, YEL), (0.8, mix(YEL, YEL_LO, 0.6)), (1, YEL_LO))))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        ell(ctx, -0.6, -2.95, 2.4, 0.22)                                  # specular streak along the top
        ctx.set_source_rgba(1, 1, 1, 0.45)
        ctx.fill()
        ctx.rectangle(-3, -1.55, 6, 0.16)                                 # white stripe
        ctx.set_source_rgba(1, 1, 1, 0.75)
        ctx.fill()
        ctx.rectangle(-3, -1.39, 6, 0.07)
        ctx.set_source_rgba(0.85, 0.2, 0.15, 0.85)
        ctx.fill()
        for q in range(7):                                                # panel seams
            xx = -2.2 + 0.75 * q
            ctx.move_to(xx, -3.4)
            ctx.line_to(xx, -0.6)
        ctx.set_source_rgba(*YEL_LO, 0.35)
        ctx.set_line_width(lw * 0.5)
        ctx.stroke()
        ctx.restore()
        rounded_rect(ctx, -2.8, -3.35, 5.6, 2.75, 1.375)
        ink(ctx, lw * 1.2)
        # portholes
        for x in (0.3, 1.2, 2.0):
            ell(ctx, x, -2.2, 0.2, 0.2)
            ctx.set_source_rgb(*hex_rgb("#5A626E"))
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
            ell(ctx, x, -2.2, 0.13, 0.13)
            ctx.set_source(rad(x, -2.2, 0.13, ((0, hex_rgb("#A8E4FF")), (1, hex_rgb("#1E4A7A"))), -0.05, -0.05))
            ctx.fill()
        # bow viewport dome and lights
        ell(ctx, -2.35, -1.95, 0.5, 0.55)
        ctx.set_source(rad(-2.35, -1.95, 0.55, ((0, hex_rgb("#6AC8F0")), (0.6, hex_rgb("#1A4E86")), (1, hex_rgb("#0A1E3A"))),
                           -0.15, -0.2))
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, -2.5, -2.15, 0.13, 0.08, -0.5)
        ctx.set_source_rgba(1, 1, 1, 0.8)
        ctx.fill()
        for y in (-2.75, -1.1):
            ell(ctx, -2.55 if y < -2 else -2.6, y, 0.11, 0.11)
            ctx.set_source_rgb(*hex_rgb("#FFF6D0"))
            ctx.fill_preserve()
            ink(ctx, lw * 0.7)
        # folded manipulator arm under the bow
        ctx.move_to(-2.2, -0.95)
        ctx.line_to(-2.75, -0.7)
        ctx.line_to(-2.55, -0.42)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.16)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*STEEL)
        ctx.set_line_width(0.09)
        ctx.stroke()
        # sail (tower) with hatch
        poly(ctx, ((-0.25, -3.2), (-0.1, -4.2), (1.25, -4.2), (1.45, -3.2)))
        ctx.set_source(lin(-0.25, 0, 1.45, 0, ((0, YEL_HI), (0.5, YEL), (1, mix(YEL, YEL_LO, 0.7)))))
        ctx.fill_preserve()
        ink(ctx, lw)
        rounded_rect(ctx, 0.1, -4.42, 0.9, 0.24, 0.1)
        ctx.set_source_rgb(*hex_rgb("#E84A3A"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ell(ctx, 0.35, -3.7, 0.12, 0.12)
        ctx.set_source(rad(0.35, -3.7, 0.12, ((0, hex_rgb("#A8E4FF")), (1, hex_rgb("#1E4A7A")))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.6)
        ctx.move_to(1.0, -4.42)                                           # little mast with a blinking light
        ctx.line_to(1.0, -4.75)
        ink(ctx, lw * 0.8)
        blink = 0.5 + 0.5 * math.sin(t * 7.0)
        ell(ctx, 1.0, -4.78, 0.06, 0.06)
        ctx.set_source_rgb(*mix(hex_rgb("#802018"), hex_rgb("#FF4030"), blink))
        ctx.fill()
        # harness: strap round the hull near the bow, ring on top
        rounded_rect(ctx, -1.55, -3.37, 0.26, 2.8, 0.1)
        ctx.set_source(lin(-1.55, 0, -1.29, 0, ((0, hex_rgb("#F07A2A")), (1, hex_rgb("#A8481A")))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ell(ctx, -1.42, -3.5, 0.16, 0.16)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.1)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*hex_rgb("#D8DCE2"))
        ctx.set_line_width(0.05)
        ctx.stroke()
        # strain creases at the strap when a wave shoves
        sh, lift, idx, u, hold = self.wave(t)
        if d < 0 and 0 < u < 0.6 + hold:
            a = (1.0 - u / (0.6 + hold)) * (0.4 + 0.6 * k)
            for q in range(3):
                ctx.move_to(-1.75 - 0.12 * q, -2.9 + 0.5 * q)
                ctx.line_to(-1.95 - 0.12 * q, -2.75 + 0.5 * q)
            ctx.set_source_rgba(1, 1, 1, a)
            ctx.set_line_width(0.05)
            ctx.stroke()
        ctx.restore()

    def draw_pile(self, ctx, t, k, d):
        """Sand bulldozed up in front of the bow skid, growing with every shove."""
        x0, _ = self.to_scr(t, -2.45, 0.0)
        y0 = sy(x0)
        sh = self.pose(t)[0]
        h = (0.14 + 0.18 * k + 0.2 * max(0.0, -sh) / 1.2) * S
        if d > 0:
            h = (0.32 + 0.15 * ease_out(clamp(d / 0.6))) * S
        w = 0.9 * S
        xa, xb = x0 + 0.35 * w, x0 - 1.1 * w
        ctx.move_to(xa, sy(xa) + 2)
        ctx.curve_to(x0 + 0.1 * w, y0 - h * 1.2, x0 - 0.5 * w, sy(x0 - 0.5 * w) - h * 0.9, xb, sy(xb) + 2)
        ctx.close_path()
        ctx.set_source(lin(0, y0 - h, 0, y0, ((0, mix(SAND_HI, hex_rgb("#E8B88A"), k)), (1, mix(SAND, hex_rgb("#A0704E"), k)))))
        ctx.fill_preserve()
        ctx.set_source_rgba(*INK, 0.8)
        ctx.set_line_width(3)
        ctx.stroke()

    def draw_spray(self, ctx, t, k, d):
        """Water spray when a wave slams the stern, sand spray when the backwash drags the sub back."""
        for i, t0 in enumerate(LURCHES):
            dt = t - t0
            f = self.f[i]
            if 0 <= dt < 0.75:                                            # water burst at the stern
                sx, sy_ = self.to_scr(min(t, t0 + 0.05), 3.0, -0.6)
                for j in range(int(18 + 20 * f)):
                    h1 = (j * 0.618034 + i * 0.13) % 1.0
                    h2 = (j * 0.754877 + i * 0.29) % 1.0
                    ang = math.radians(100 + 70 * h1)
                    v = (420 + 520 * h2) * (0.6 + 0.6 * f)
                    x = sx + math.cos(ang) * v * dt * 0.9
                    y = sy_ - math.sin(ang) * v * dt + 900 * dt * dt
                    r = (9 + 9 * h2) * (1.0 - dt / 0.75)
                    if r > 0.5:
                        ell(ctx, x, y, r, r)
                        ctx.set_source_rgba(1, 1, 1, 0.85 * (1.0 - dt / 0.75))
                        ctx.fill()
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            hd = 0.35 if i == NEAR else 0.0
            sp = max(1.0, (1.45 + hd) / max(0.5, nxt - t0))
            tb = t0 + (0.55 + hd) / sp                                    # backwash starts dragging
            db = t - tb
            if 0 <= db < 0.7 and t < self.T_REV:
                for src, (lx, base_ang) in enumerate(((-2.6, 120), (1.5, 60))):
                    px, py = self.to_scr(tb, lx, 0.0)
                    for j in range(int(10 + 18 * f)):
                        h1 = (j * 0.618034 + i * 0.21 + src * 0.4) % 1.0
                        h2 = (j * 0.754877 + i * 0.37) % 1.0
                        ang = math.radians(base_ang - 30 + 60 * h1)
                        v = (260 + 380 * h2) * (0.5 + 0.7 * f)
                        x = px + math.cos(ang) * v * db
                        y = py - math.sin(ang) * v * db + 1100 * db * db
                        r = (4 + 5 * h2) * (1.0 - db / 0.7)
                        if r > 0.5 and y < sy(x) + 4:
                            ell(ctx, x, y, r, r)
                            ctx.set_source_rgba(*mix(SAND, hex_rgb("#C08A5A"), k), 0.95 * (1.0 - db / 0.7))
                            ctx.fill()
        if d > 0 and d < 0.9:                                             # a sand wave rolls off the skids on the slide
            px, py = self.to_scr(t, 2.2, 0.0)
            for j in range(40):
                h1 = (j * 0.618034) % 1.0
                h2 = (j * 0.754877) % 1.0
                dd = (d + 0.3 * h1) % 0.6
                x = px + 60 * h1 + 200 * dd * (0.5 + h2)
                y = py - (300 * dd - 900 * dd * dd) * (0.4 + h2)
                if y < sy(x) + 4:
                    ell(ctx, x, y, 6 * (1 - dd / 0.6) + 1, 6 * (1 - dd / 0.6) + 1)
                    ctx.set_source_rgba(*SAND, 0.9)
                    ctx.fill()

    # ------------------------------------------------------------ the flock
    def draw_gull(self, ctx, x, y, s, ph, t, k, pull):
        flap = math.sin(t * (14.0 + 6.0 * k) + ph)
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(s, s)
        ctx.rotate(-0.25 - 0.1 * pull)                                    # body leans into the pull (up the beach)
        for side, dk in ((1, 0.25), (-1, 0.0)):                           # far wing, body, near wing
            if side == -1:
                ell(ctx, 0, 0, 30, 13)                                    # body
                ctx.set_source(lin(0, -13, 0, 13, ((0, hex_rgb("#FFFFFF")), (0.6, hex_rgb("#EEF2F6")), (1, hex_rgb("#B8C2CC")))))
                ctx.fill_preserve()
                ink(ctx, 2.5)
                poly(ctx, ((24, -2), (52, -5), (50, 5), (22, 7)))          # tail
                ctx.set_source_rgb(*hex_rgb("#F4F6F8"))
                ctx.fill_preserve()
                ink(ctx, 2.2)
                ell(ctx, -30, -10, 12, 11)                                # head
                ctx.set_source(rad(-30, -10, 12, ((0, hex_rgb("#FFFFFF")), (1, hex_rgb("#D8DEE4"))), -3, -4))
                ctx.fill_preserve()
                ink(ctx, 2.5)
                poly(ctx, ((-40, -12), (-56, -8), (-40, -5)))              # beak
                ctx.set_source_rgb(*hex_rgb("#FFC21A"))
                ctx.fill_preserve()
                ink(ctx, 1.8)
                ell(ctx, -46, -7.5, 2.2, 2.2)
                ctx.set_source_rgb(*hex_rgb("#E03020"))
                ctx.fill()
                ell(ctx, -32, -13, 2.6, 2.6)
                ctx.set_source_rgb(*INK)
                ctx.fill()
                for q in (-1, 1):                                         # feet gripping the string
                    ctx.move_to(-2 + 5 * q, 10)
                    ctx.line_to(-6 + 5 * q, 20)
                ctx.set_source_rgb(*hex_rgb("#E89A5A"))
                ctx.set_line_width(3)
                ctx.stroke()
            tip_y = -side * 0 - 46 * flap * (1.0 if side == -1 else 0.85) - 4
            root = (-6, -6)
            tipx = 14 + 10 * side
            ctx.move_to(*root)
            ctx.curve_to(-2, tip_y * 0.5 - 8, tipx - 10, tip_y - 6, tipx + 30, tip_y)
            ctx.curve_to(tipx + 10, tip_y * 0.6 + 6, 12, -2, 10, -2)
            ctx.close_path()
            ctx.set_source(lin(0, tip_y, 0, 0, ((0, mix(hex_rgb("#9AA6B2"), INK, dk)), (1, mix(hex_rgb("#D8E0E8"), INK, dk)))))
            ctx.fill_preserve()
            ink(ctx, 2.2)
            ctx.move_to(tipx + 30, tip_y)                                  # black wing tip
            ctx.curve_to(tipx + 20, tip_y + 2, tipx + 12, tip_y * 0.8 + 4, tipx + 10, tip_y * 0.75 + 3)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5)
            ctx.stroke()
        ctx.restore()

    def draw_flock(self, ctx, t, k, d):
        rx, ry = self.to_scr(t, -1.42, -3.5)                             # the harness ring
        dx, dy = self.sub_dx(t)
        sh, lift, idx, u, hold = self.wave(t)
        yank = 0.0
        if d < 0 and idx >= 0:
            v = u - hold
            if 0.5 < v < 1.2:
                yank = 18.0 * self.f[idx] * math.sin((v - 0.5) / 0.7 * math.pi)   # backwash yanks the flock back
        gs = []
        for sl in self.slots:
            if t < sl["ta"]:
                continue
            age = t - sl["ta"]
            e = ease_out(clamp(age / 0.45), 2) if sl["ta"] > 0 else 1.0
            bob = 9.0 * math.sin(t * (14.0 + 6.0 * k) + sl["ph"] + 1.2)
            x = sl["x"] + 0.85 * dx + yank * (0.6 + 0.4 * sl["sz"])
            y = sl["y"] + 0.85 * dy + bob
            if d > 0:
                x -= 60.0 * ease_in_out(clamp(d / 0.6))
            x = lerp(x - 320, x, e)
            y = lerp(y - 240, y, e)
            gs.append((x, y, sl))
        ctx.set_line_width(1.6)                                           # strings to the harness ring
        for x, y, sl in gs:
            ctx.move_to(x - 2 * sl["sz"], y + 19 * sl["sz"])
            ctx.line_to(rx, ry)
        ctx.set_source_rgba(0.15, 0.15, 0.2, 0.55)
        ctx.stroke()
        for x, y, sl in gs:
            self.draw_gull(ctx, x, y, 1.05 * sl["sz"], sl["ph"], t, k, yank / 18.0)

    # ------------------------------------------------------------ text
    QY = 370.0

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
            ctx.set_source_rgba(0.04, 0.16, 0.26, 0.92 * a)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.5, 0.95, 1.0, a)
            ctx.set_line_width(5)
            ctx.stroke()
            font.draw(ctx, self.WHY[0], 0, font.cap_height * sz / 2, sz, hex_rgb("#9AF4FF"), anchor="c", alpha=a)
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
            pop = min(1.1, 1.0 + 0.1 * ease_out_back(clamp(d / 0.3))) - 0.04 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(HX, 560)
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
    @staticmethod
    def squawk(rng, k):
        f = 1250.0 * 2 ** (0.4 * rng.random() + 0.2 * k)
        out = []
        for q in range(1 + int(rng.random() * 2)):
            dur = 0.16 + 0.08 * rng.random()
            x = au.glide(f * 1.05, f * 0.72, dur, decay=dur * 0.7, harm=0.95)
            tt = np.arange(len(x)) / au.SR
            out.append(x * (0.6 + 0.4 * np.sin(TAU * 30.0 * tt)))
        gap = int(0.05 * au.SR)
        y = np.zeros(sum(len(o) + gap for o in out))
        p = 0
        for o in out:
            y[p:p + len(o)] += o
            p += len(o) + gap
        return y

    def audio(self):
        rng = np.random.default_rng(self.seed + 17)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        hits = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=37, gain=0.45)
        tt = np.arange(n) / sr
        k_t = np.clip(tt / T_REVEAL, 0, 1)
        flap = au.noise(rng, self.dur, 150, 1200) * (0.5 + 0.5 * np.abs(np.sin(TAU * 7.0 * tt)))  # wing beats, thicker with the flock
        flap *= (0.10 + 0.9 * k_t ** 1.3) * (tt < T_REVEAL - 0.35)
        fx[:n, 0] += 0.12 * flap
        fx[:n, 1] += 0.12 * flap
        for i, te in enumerate(self.ev_t[:-1]):                        # a squawk and a marimba note as gulls join
            k = self.progress(te)
            if te > T_REVEAL - 0.4:
                continue
            if i % 2 == 0 or k > 0.45:
                for _ in range(1 + int(1.5 * k)):
                    au.place(fx, self.squawk(rng, k), te + 0.08 * rng.random(), 0.05 + 0.10 * k, rng.uniform(-0.8, 0.0))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.2), te,
                         0.07 + 0.06 * k, -0.1)
        duck = np.ones(n + tail)
        duck2 = np.ones(n + tail)
        for i, t0 in enumerate(LURCHES):                                # wave crash, hull creak, backwash drag
            k = (i + 1) / len(LURCHES)
            f = self.f[i]
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            hd = 0.35 if i == NEAR else 0.0
            sp = max(1.0, (1.45 + hd) / max(0.5, nxt - t0))
            ts = max(0.0, t0)
            crash = au.noise(rng, 0.9, 200, 5000) * np.exp(-np.arange(int(0.9 * sr)) / sr / 0.28)
            crash *= np.minimum(1, np.arange(len(crash)) / (0.01 * sr))
            au.place(hits, crash, ts, 0.22 + 0.35 * f, 0.5)
            au.place(hits, au.boom(rng, 0.5, 120.0, 55.0), ts, 0.20 + 0.30 * f, 0.3)
            au.place(fx, au.glide(110 + 30 * k, 190 + 70 * k, 0.5, decay=0.35, harm=0.95), ts + 0.08, 0.08 + 0.12 * k, -0.2)
            tb = t0 + (0.55 + hd) / sp
            hiss = au.swept_noise(rng, 0.7, 5000, 900) * np.exp(-np.arange(int(0.7 * sr)) / sr / 0.3)
            au.place(fx, hiss, tb, 0.10 + 0.16 * f, 0.4)
            grind = au.noise(rng, 0.45, 80, 900) * np.exp(-np.arange(int(0.45 * sr)) / sr / 0.2)
            au.place(hits, grind, tb + 0.05, 0.15 + 0.25 * f, -0.1)
            tc = t0 + 0.80 / sp + hd / sp
            au.place(hits, au.boom(rng, 0.4, 150.0, 60.0), tc, 0.18 + 0.30 * k, -0.2)
            i0, i1 = int((ts - 0.12) * sr), int(ts * sr)                 # a short hush, then the wave slams
            if i0 > 0 and i:
                for dd in (duck, duck2):
                    dd[i0:i1] = np.minimum(dd[i0:i1], 0.06 + 0.94 * np.cos(np.linspace(0, np.pi / 2, i1 - i0)) ** 2)
                duck[i1:i1 + int(0.25 * sr)] = np.minimum(duck[i1:i1 + int(0.25 * sr)],
                                                          np.linspace(0.06, 1.0, int(0.25 * sr)) ** 0.5)
        T = T_REVEAL
        swell = au.swept_noise(rng, 1.2, 250, 3500) * np.minimum(1, np.arange(int(1.2 * sr)) / (0.05 * sr))
        swell *= np.exp(-np.arange(len(swell)) / sr / 0.6)
        au.place(fx, swell, T, 0.40)
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        slide = au.noise(rng, 0.7, 100, 1500) * np.exp(-np.arange(int(0.7 * sr)) / sr / 0.35)
        au.place(fx, slide, T + 0.05, 0.3, 0.0)
        for j in range(8):
            au.place(fx, self.squawk(rng, 1.0), T + 0.15 + 0.07 * j, 0.08, rng.uniform(-0.7, 0.3))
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
        title = "The Tide Lifts a Stranded Submarine. Can Seagulls Free It?"
        assert len(title) <= 60
        desc = (
            "Guess the flock before the tide does its part. Type your number \U0001F447\n"
            "A 20 metric ton (44,100 lb) research submarine is stranded on a steep 1 in 5 beach with its skids sunk in "
            "wet sand. Seagulls on strings must drag it up past the row of posts, and the whole sub, fin and propeller "
            "included, has to clear them. Steel skids on wet sand have a friction coefficient of 0.5, g = 9.81 m/s2.\n"
            "The tide really helps. The rising sea pushes up on the hull with the weight of the water it displaces "
            "(1,025 kg per cubic meter), worked out from the drawn hull and the drawn water level, so the skids press "
            "down less and the slope pulls back less. Pull needed = (weight - buoyancy) x (0.5 x cos(slope) + "
            "sin(slope)). Past the posts less of the hull is under water, so that end point sets the count. Each gull "
            "keeps up 2.5 N (about 9 oz), a quarter of its body weight, and they all pull at once.\n"
            "The waves only rock the sub for drama and never change the count. A flock of exactly the right size "
            "would inch the sub past the posts, the video plays that last slide faster. Only some gulls are drawn, "
            "the counter tracks all of them.\n"
            "Made by Predixel: coded frame by frame in Python, with the buoyancy computed from the hull shape and the "
            "tide height you see on screen.\n"
            "New How Many? every day. Tomorrow: TOMORROW_PLACEHOLDER.\n"
            "Coded simulation, no footage, samples or stock media.")
        pinned = "Tide or gulls, which one does more of the lifting here? Reply with your guess \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["seagulls", "submarine", "beach", "tide", "buoyancy", "friction", "physics", "how many seagulls",
                  "physics simulation", "prediction", "made with code", "simulation"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of seagulls and a yellow submarine, nothing "
                                              "realistic that could be mistaken for real animals or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "pull needed = (W - B) (mu cos(theta) + sin(theta)), buoyancy acts straight up and lowers both parts",
                "B = 1,025 kg/m3 x g x hull volume under water, hull = drawn capsule 5.6 m x 2.75 m "
                f"({HULL_V:.1f} m3), tilted with the beach, 4 cm grid, skids sunk {SINK} m into the sand",
                f"steel skids on wet packed sand mu = {MU}, beach face 1 in 5: theta = {math.degrees(THETA):.2f} deg, "
                "drawn to the same slope",
                "research submarine 20,000 kg (44,100 lb), g = 9.81 m/s2: W = 196,200 N",
                f"tide rises from {ZW0} m to {ZW1} m above the sand under the sub's middle, top reached at the reveal",
                f"safe = whole sub past the posts, a {SLIDE:.2f} m slide up the slope, buoyancy there "
                f"{100 * FLOAT_GOAL:.1f}% of W (at the start position {100 * FLOAT_START:.1f}%)",
                f"pull needed at the posts at full tide = {PULL:,.0f} N ({PULL_LBF:,.0f} lbf)",
                f"gull steady pull 2.5 N: gulls = {PULL:,.0f} / 2.5 = {EXACT:,.1f}, rounded up",
                "every earlier count is short of the pull needed at the tide height of its moment (asserted)",
                "waves are cosmetic, they rock the sub but never decide anything, nearest approach to the posts "
                f"{self.gap:.0f} px",
                "with exactly enough gulls the real slide would be very slow, the reveal plays it faster",
            ],
        )
