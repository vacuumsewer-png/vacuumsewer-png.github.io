"""FRIDGE MAGNET (SCALE family, friction hold): how many fridge magnets stop a touring motorcycle sliding down a wall?

Face-on view of a tall painted-steel garage wall. A heavy touring motorcycle is pressed side-on against the wall and is
already sliding down it on frame 0, scraping a trail. Fridge magnets are slapped into the gap between the bike's steel
crash bars / frame and the wall in growing batches. The bike slips, jolts, tilts and spits a magnet off now and then,
almost holds, slips again, and stops dead only when the magnets can carry its weight (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * a magnet clamps the steel bike frame to the steel wall with its pull-off force N. It does not hold the weight with
    that pull: the weight is carried sideways (shear) by friction, mu x N per magnet;
  * strong ceramic fridge magnet: pull-off force N = 5 N (about 0.5 kgf). Magnet on painted steel: mu = 0.3 (assumed,
    same at both faces);
  * touring motorcycle 380 kg (838 lb) -> weight m g = 3,727.8 N;
  * magnets = m g / (mu N) = 3,727.8 / 1.5 = 2,485.2 -> ANSWER = 2,486.
The pulls simply add (every magnet seated flat, no gaps, same N each). The slips on the way are slowed down for the
camera and are for show, not part of the math. The wall shows a sample of the magnets (1:1 up to 12, then log-scaled),
the counter shows every magnet. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G = 9.81
M_BIKE = 380.0
PULL = 5.0                     # N, pull-off force of one strong ceramic fridge magnet
MU = 0.3                       # magnet on painted steel (assumed, same at both faces)
WEIGHT = M_BIKE * G
HOLD = MU * PULL               # N of shear one magnet can carry
EXACT = WEIGHT / HOLD
ANSWER = int(math.ceil(EXACT))
assert ANSWER == 2486

T_REVEAL = 23.0
T_TOTAL = 24.07

S = 360.0                      # px per metre
BXS = 490.0                    # screen x of the bike origin (midpoint between the wheel contact points)
FLOOR_SY = 1400.0              # floor on screen when the camera sits at 0
HX = 520.0
Y0, Y_END = 4.60, 0.32         # bike bottom height above the floor: frame 0 and the stop
DROP = Y0 - Y_END
T_FINAL = 22.40                # last slip, accelerating, ends dead at the reveal
ONE_TO_ONE = 12
FRONT = 30                     # first magnets drawn over the bike (on the crash bar and rail) so they read on a phone
M_SLOTS = 170
RW = (-0.82, 0.34)             # wheel centres (local metres, y up), radius
FW = (0.86, 0.34)
WR = 0.34
CONTACTS = ((0.47, 0.50), (-0.70, 0.62))   # crash bar and saddlebag rail scraping on the wall

# (time, kind, size): what the bike does while the magnets pile on
JOLTS = ((0.85, "slip", 1.0), (2.35, "slip", 0.9), (3.85, "tilt", 0.6), (4.75, "pop", 0.5), (5.60, "slip", 1.0),
         (6.85, "pop", 0.6), (7.90, "tilt", 0.7), (9.05, "slip", 0.9), (10.25, "pop", 0.6), (11.00, "slip", 0.7),
         (12.75, "slip", 1.15), (13.80, "tilt", 0.6), (14.80, "pop", 0.5), (15.85, "slip", 0.8), (16.90, "tilt", 0.5),
         (17.80, "pop", 0.5), (19.35, "slip", 0.95), (20.20, "tilt", 0.4), (20.90, "pop", 0.4), (21.55, "slip", 0.6))
HOLDS = ((11.35, 12.70), (18.40, 19.30), (21.85, 22.40))   # creep nearly stops ("almost holds"), then slips again

PAINT = (hex_rgb("#E0484E"), hex_rgb("#9E1622"), hex_rgb("#4A0710"))          # candy red: hi, mid, low
CHROME = (hex_rgb("#FFFFFF"), hex_rgb("#BCC5D2"), hex_rgb("#565E6B"))
STEEL = (hex_rgb("#7F8EA3"), hex_rgb("#5D6B80"), hex_rgb("#3B4657"))
MAG_COLS = ((hex_rgb("#FF5D73"), "heart"), (hex_rgb("#FFC531"), "star"), (hex_rgb("#3FC1FF"), "disc"),
            (hex_rgb("#6BE36B"), "square"), (hex_rgb("#B07CFF"), "pill"), (hex_rgb("#FF8B3D"), "disc"))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m=M_SLOTS):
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


def ell(ctx, x, y, rx, ry):
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(rx, ry)
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def rrect(ctx, x0, y0, x1, y1, r):
    r = min(r, abs(x1 - x0) / 2, abs(y1 - y0) / 2)
    ctx.new_sub_path()
    ctx.arc(x1 - r, y1 - r, r, 0, math.pi / 2)
    ctx.arc(x0 + r, y1 - r, r, math.pi / 2, math.pi)
    ctx.arc(x0 + r, y0 + r, r, math.pi, 1.5 * math.pi)
    ctx.arc(x1 - r, y0 + r, r, 1.5 * math.pi, TAU)
    ctx.close_path()


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def tube(ctx, w, col=CHROME):
    """Stroke the current path as a shiny tube: dark outline, body, highlight."""
    path = ctx.copy_path()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w * 1.35)
    ctx.stroke()
    ctx.append_path(path)
    ctx.set_source_rgb(*col[2])
    ctx.set_line_width(w)
    ctx.stroke()
    ctx.append_path(path)
    ctx.set_source_rgb(*col[1])
    ctx.set_line_width(w * 0.65)
    ctx.stroke()
    ctx.append_path(path)
    ctx.set_source_rgba(*col[0], 0.9)
    ctx.set_line_width(w * 0.22)
    ctx.stroke()


def jolt_shape(u):
    """Displacement of one slip, 0 -> 1: a sharp drop that is over in ~0.2 s."""
    return ease_out(clamp(u / 0.20), 2) if u > 0 else 0.0


class Scene(ScaleScene):
    QUESTION = ("WHEN DOES THE MOTORCYCLE", "STOP SLIDING?")
    UNIT = ("MAGNET", "MAGNETS")
    WHY = ("FRICTION HOLDS IT,", "NOT THE MAGNETIC PULL")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.24, 0.05)
    ROOT = 44
    CEILING_DB = -5.0             # metal clicks overshoot after AAC, keep true peak under -1 dBTP
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        # ---- slide path: creep (slows with the build, nearly stops in the holds) + sharp slips + the last slip
        dt = 1.0 / 240
        tg = np.arange(0.0, self.T_TOTAL + 0.5, dt)
        creep = np.zeros_like(tg)
        for i, t in enumerate(tg):
            if t >= T_FINAL:
                continue
            k = t / self.T_REV
            m = 1.0
            for a, b in HOLDS:
                m = min(m, 1.0 - 0.94 * ramp(t, a, a + 0.35) * (1.0 - ramp(t, b - 0.15, b)))
            creep[i] = (1.0 - 0.65 * k ** 1.5) * m
        ci = np.cumsum(creep) * dt
        ci /= ci[-1]
        jsum = sum(s for _, _, s in JOLTS)
        jp = np.array([sum(s * jolt_shape(t - t0) for t0, _, s in JOLTS) for t in tg]) / jsum
        fin = np.array([ease_in(clamp((t - T_FINAL) / (self.T_REV - T_FINAL)), 2) for t in tg])
        pos = DROP * (0.40 * ci + 0.47 * jp + 0.13 * fin)
        self.tg, self.by = tg, Y0 - pos
        # camera: follows the bike with a lag, so every slip shows on screen before it catches up
        off = np.array([lerp(0.76, Y_END, ease_in(clamp(t / self.T_REV), 1.4)) for t in tg])
        tgt = self.by - off
        cam = np.empty_like(tgt)
        cam[0] = tgt[0]
        a = 1.0 - math.exp(-dt / 0.32)
        for i in range(1, len(tg)):
            cam[i] = cam[i - 1] + (tgt[i] - cam[i - 1]) * a
        self.cam_g = cam
        # ---- magnet slots (local bike metres): densest at the two contact points, spreading out
        rng = np.random.default_rng(57)
        slots = []
        cand = []
        for _ in range(40000):
            x, y = rng.uniform(-1.25, 1.25), rng.uniform(0.0, 1.4)
            if ((x - 0.0) / 1.25) ** 2 + ((y - 0.68) / 0.65) ** 2 > 1.0:
                continue
            dmin = min(math.hypot(x - cx, (y - cy) * 1.3) for cx, cy in CONTACTS)
            cand.append((dmin + 0.25 * rng.random(), x, y))
        cand.sort()
        for _, x, y in cand:
            if all((x - o["x"]) ** 2 + (y - o["y"]) ** 2 > 0.098 ** 2 for o in slots):
                c, shape = MAG_COLS[int(rng.integers(0, len(MAG_COLS)))]
                slots.append(dict(x=x, y=y, r=rng.uniform(0.056, 0.068), col=c, shape=shape,
                                  rot=rng.uniform(-0.5, 0.5), ang=rng.uniform(0, TAU)))
            if len(slots) >= M_SLOTS:
                break
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.025 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        # ---- magnets that pop off: hidden until the next batch replaces them, the counter dips by one meanwhile
        self.pops = []
        used = set()
        for t0, kind, _ in JOLTS:
            if kind != "pop":
                continue
            vis = [i for i, s in enumerate(slots) if s["ta"] < t0 - 0.4 and i not in used]
            i = max(vis, key=lambda j: math.hypot(slots[j]["x"] / 1.25, (slots[j]["y"] - 0.68) / 0.65))
            used.add(i)
            nxt = min(te for te in self.ev_t if te > t0 + 0.05)
            self.pops.append(dict(t=t0, i=i, back=nxt, vx=(1 if slots[i]["x"] > 0 else -1) * rng.uniform(380, 560),
                                  vy=-rng.uniform(700, 900), spin=rng.uniform(8, 14)))
        # ---- reaction check: how far the bike moves on screen around each event between 5 s and 15 s
        reac = []
        for t0, kind, _ in JOLTS:
            if 5.0 <= t0 <= 15.0:
                ts = np.linspace(t0, t0 + 0.6, 60)
                pts = [self.local_to_screen(0.80, 1.40, t) for t in ts]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                reac.append((kind, round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1)))
        self.reactions = reac
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            bike_kg=M_BIKE, weight_N=round(WEIGHT, 1), magnet_pull_N=PULL, friction_mu=MU,
            hold_per_magnet_N=HOLD, exact_magnets=round(EXACT, 2), pack_before_reveal_pct=round(100 * pre[-1] / EXACT, 1),
            magnets_drawn_max=self.m, events_s=[t for t, _, _ in JOLTS], reactions_5_to_15s_px=reac,
            reactions_5_to_15s=len(reac), pops_s=[p["t"] for p in self.pops],
            note="answer = ceil(m g / (mu N)); slides slowed for the camera; magnets thinned on screen, counter exact")

    # ------------------------------------------------------------ motion
    def _g(self, arr, t):
        return float(np.interp(t, self.tg, arr))

    def bike_y(self, t):
        return self._g(self.by, t)

    def cam(self, t):
        return self._g(self.cam_g, t)

    def tilt(self, t):
        """Bike rotation (rad, + = nose drops) and a bounce offset (m) from the latest slips and tilts."""
        rot, bob = 0.0, 0.0
        for t0, kind, s in JOLTS:
            u = t - t0
            if u <= 0 or u > 2.5:
                continue
            if kind == "tilt":
                rot += math.radians(5.5 * s) * (ease_out(clamp(u / 0.18), 2) * math.exp(-max(0.0, u - 0.18) / 0.55)
                                                * math.cos(max(0.0, u - 0.18) * 7.0))
            else:
                rot += math.radians(1.6 * s) * math.exp(-u / 0.30) * math.sin(u * 22.0)
                bob += 0.030 * s * math.exp(-u / 0.12) * math.sin(u * 34.0)
        d = t - self.T_REV
        if d > 0:
            bob += 0.045 * math.exp(-d / 0.10) * math.sin(d * 46.0)
            rot += math.radians(1.2) * math.exp(-d / 0.15) * math.sin(d * 30.0)
        return rot, bob

    def sliding(self, t):
        """0..1: how hard the bike is moving right now (sparks, scrape)."""
        v = (self.bike_y(t - 0.02) - self.bike_y(t + 0.02)) / 0.04
        return clamp(v / 1.2)

    def sy(self, wy, t):
        return FLOOR_SY - (wy - self.cam(t)) * S

    def local_to_screen(self, x, y, t):
        rot, bob = self.tilt(t)
        px, py = CONTACTS[0]
        c, s_ = math.cos(-rot), math.sin(-rot)
        dx, dy = x - px, y - py
        x2, y2 = px + dx * c - dy * s_, py + dx * s_ + dy * c
        return BXS + x2 * S, self.sy(self.bike_y(t) + y2 - bob, t)

    def count(self, t):
        n = super().count(t)
        if t < self.T_REV and any(p["t"] <= t < p["back"] for p in self.pops):
            n -= 1
        return n

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        sl = self.sliding(t)
        zoom = 1.0 + 0.06 * (1 - ease_out(clamp(t / 0.7), 2)) + 0.05 * k ** 2
        shake = 1.0 * k + 7.0 * sl * (0.4 + 0.6 * k) + (14.0 * math.exp(-d / 0.22) if d > 0 else 0.0)
        cx, cy = 520.0, 1050.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 57.0), cy + shake * math.cos(t * 43.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_wall(ctx, t, k)
        self.draw_trails(ctx, t)
        self.draw_magnets(ctx, t, k)
        self.draw_bike(ctx, t, k)
        self.draw_magnets(ctx, t, k, front=True)
        self.draw_sparks(ctx, t, d)
        self.draw_pops(ctx, t)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, HX, 950, 950, (1.0, 0.95, 0.82), 0.55 * a)
                ctx.set_source_rgba(1.0, 0.97, 0.9, 0.28 * math.exp(-d / 0.06))
                ctx.paint()
                ctx.restore()
        self.draw_vignette(ctx)
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_wall(self, ctx, t, k):
        top, mid, low = (mix(STEEL[0], hex_rgb("#A08C86"), 0.55 * k), mix(STEEL[1], hex_rgb("#6E5560"), 0.55 * k),
                         mix(STEEL[2], hex_rgb("#3A2834"), 0.55 * k))
        ctx.set_source(lin(0, 0, W, 0, ((0, low), (0.35, mid), (0.62, top), (1, mid))))
        ctx.rectangle(-200, -200, W + 400, H + 400)
        ctx.fill()
        ctx.save()                                                      # garage light: cool, warming with the build
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 640, 520, 900, mix((0.75, 0.85, 1.0), (1.0, 0.62, 0.32), k), 0.20 + 0.18 * k)
        ctx.restore()
        cam = self.cam(t)
        for j in range(14):                                             # brushed streaks, scroll with the wall
            h1, h2 = (j * 0.618034) % 1.0, (j * 0.754877) % 1.0
            y = (h2 * 2600 + cam * S) % 2600 - 300
            ctx.move_to(-50 + 1100 * h1, y)
            ctx.line_to(-50 + 1100 * h1 + 260, y - 30)
            ctx.set_source_rgba(1, 1, 1, 0.05 + 0.04 * h1)
            ctx.set_line_width(6 + 10 * h2)
            ctx.stroke()
        # panel seams and rivets: vertical fixed, horizontal every 1.2 m of wall (they slide up as the bike drops)
        ys = []
        n0 = int(math.floor((cam - 2.0) / 1.2))
        for n in range(n0, n0 + 7):
            y = self.sy(n * 1.2, t)
            if -40 < y < H + 40 and n * 1.2 > 0.05:
                ys.append(y)
        for x in (12.0, 372.0, 732.0, 1092.0):
            ctx.move_to(x, -100)
            ctx.line_to(x, H + 100)
            ctx.set_source_rgba(0, 0, 0, 0.35)
            ctx.set_line_width(5)
            ctx.stroke()
            ctx.move_to(x + 4, -100)
            ctx.line_to(x + 4, H + 100)
            ctx.set_source_rgba(1, 1, 1, 0.12)
            ctx.set_line_width(2)
            ctx.stroke()
        for y in ys:
            ctx.move_to(-100, y)
            ctx.line_to(W + 100, y)
            ctx.set_source_rgba(0, 0, 0, 0.35)
            ctx.set_line_width(5)
            ctx.stroke()
            ctx.move_to(-100, y + 4)
            ctx.line_to(W + 100, y + 4)
            ctx.set_source_rgba(1, 1, 1, 0.12)
            ctx.set_line_width(2)
            ctx.stroke()
            for i in range(25):
                for dy in (-14, 18):
                    ell(ctx, 30 + i * 45, y + dy, 5, 5)
                    ctx.set_source(rad(30 + i * 45, y + dy, 6, ((0, (0.85, 0.88, 0.92)), (1, (0.25, 0.28, 0.33))),
                                       -1.5, -1.5))
                    ctx.fill()
        # floor at the bottom of the wall (comes into view near the end): hazard stripe, concrete, a toolbox
        fy = self.sy(0.0, t)
        if fy < H + 40:
            sy0 = fy - 0.30 * S
            ctx.save()
            ctx.rectangle(-100, sy0, W + 200, 0.30 * S)
            ctx.clip()
            ctx.set_source_rgb(*hex_rgb("#F2C21B"))
            ctx.paint()
            for i in range(-2, 24):
                x = i * 70
                poly(ctx, ((x, fy), (x + 35, fy), (x + 35 + 0.30 * S, sy0), (x + 0.30 * S, sy0)))
                ctx.set_source_rgb(*hex_rgb("#1C1C22"))
                ctx.fill()
            ctx.restore()
            ctx.set_source(lin(0, fy, 0, fy + 500, ((0, hex_rgb("#8E8A84")), (1, hex_rgb("#45423F")))))
            ctx.rectangle(-100, fy, W + 200, 900)
            ctx.fill()
            ctx.move_to(-100, fy)
            ctx.line_to(W + 100, fy)
            ink(ctx, 5)
            tx = 860.0                                                  # red toolbox on the floor, right side
            rrect(ctx, tx, fy - 150, tx + 190, fy + 6, 10)
            ctx.set_source(lin(tx, 0, tx + 190, 0, ((0, hex_rgb("#8E1018")), (0.4, hex_rgb("#E23A3A")),
                                                    (1, hex_rgb("#6E0A12")))))
            ctx.fill_preserve()
            ink(ctx, 4)
            for j in range(3):
                yy = fy - 130 + j * 45
                rrect(ctx, tx + 12, yy, tx + 178, yy + 36, 5)
                ctx.set_source_rgba(0, 0, 0, 0.18)
                ctx.fill_preserve()
                ink(ctx, 2.5)
                rrect(ctx, tx + 70, yy + 14, tx + 120, yy + 22, 3)
                ctx.set_source_rgb(*CHROME[1])
                ctx.fill()

    def draw_trails(self, ctx, t):
        """Scrape marks on the wall above each contact point: several thin jagged scratches that fade upward."""
        for j, (cx, cy) in enumerate(CONTACTS):
            x, y = self.local_to_screen(cx, cy, t)
            ln = 420.0
            for q in range(5):
                h = ((q * 3 + j * 5) * 0.618034) % 1.0
                xo = (q - 2) * 7 + 4 * (h - 0.5)
                ctx.move_to(x + xo, y)
                yy = y
                step = 0
                while yy > y - ln:
                    yy -= 18
                    step += 1
                    w = 2.5 * math.sin(step * 1.7 + q * 2.1 + (self.cam(t) * S) / 18.0 * 0.0)
                    ctx.line_to(x + xo + w, yy)
                g = cairo.LinearGradient(0, y, 0, y - ln * (0.6 + 0.4 * h))
                c = (1, 1, 1) if q % 2 else (0.05, 0.06, 0.08)
                g.add_color_stop_rgba(0, *c, 0.55 if q % 2 else 0.35)
                g.add_color_stop_rgba(1, *c, 0.0)
                ctx.set_source(g)
                ctx.set_line_width(2.5 if q % 2 else 3.5)
                ctx.stroke()

    # ------------------------------------------------------------ magnets
    def magnet(self, ctx, x, y, r, col, shape, rot, alpha=1.0):
        """One fridge magnet seen face-on, in screen px. Soft shadow on the wall, glossy face, dark rim."""
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(rot)
        for pass_ in range(2):
            ctx.save()
            if pass_ == 0:
                ctx.translate(r * 0.18, r * 0.28)
            if shape == "disc":
                ell(ctx, 0, 0, r, r)
            elif shape == "square":
                rrect(ctx, -r * 0.9, -r * 0.9, r * 0.9, r * 0.9, r * 0.28)
            elif shape == "pill":
                rrect(ctx, -r * 1.15, -r * 0.6, r * 1.15, r * 0.6, r * 0.6)
            elif shape == "heart":
                ctx.move_to(0, r * 0.95)
                ctx.curve_to(-r * 1.5, -r * 0.1, -r * 0.75, -r * 1.25, 0, -r * 0.45)
                ctx.curve_to(r * 0.75, -r * 1.25, r * 1.5, -r * 0.1, 0, r * 0.95)
                ctx.close_path()
            else:
                pts = []
                for q in range(10):
                    rr = r * (1.12 if q % 2 == 0 else 0.5)
                    a = -math.pi / 2 + q * math.pi / 5
                    pts.append((rr * math.cos(a), rr * math.sin(a)))
                poly(ctx, pts)
            if pass_ == 0:
                ctx.set_source_rgba(0, 0, 0, 0.35 * alpha)
                ctx.fill()
            else:
                ctx.set_source(rad(0, 0, r * 1.2, ((0, mix(col, (1, 1, 1), 0.55)), (0.55, col), (1, mix(col, INK, 0.45))),
                                   -r * 0.35, -r * 0.4))
                ctx.fill_preserve()
                ctx.set_source_rgba(*INK, alpha)
                ctx.set_line_width(max(2.0, r * 0.13))
                ctx.stroke()
                ell(ctx, -r * 0.32, -r * 0.36, r * 0.28, r * 0.15)
                ctx.set_source_rgba(1, 1, 1, 0.65 * alpha)
                ctx.fill()
            ctx.restore()
        ctx.restore()

    def draw_magnets(self, ctx, t, k, front=False):
        """Behind the bike: the pile. In front (front=True): the first FRONT magnets, bigger, and every one flying in."""
        hidden = {p["i"]: p for p in self.pops if p["t"] <= t < p["back"]}
        for i, sl in enumerate(self.slots):
            ta = sl["ta"]
            for p in self.pops:
                if p["i"] == i and t >= p["back"]:
                    ta = p["back"]                                      # replaced by the next batch: slaps on again
            age = t - ta
            if age < 0 or i in hidden:
                continue
            top = i < FRONT or (age < 0.30 and ta > 0)
            if top != front:
                continue
            x, y = self.local_to_screen(sl["x"], sl["y"], t)
            r = sl["r"] * S * (1.6 if i < FRONT else 1.0)
            if age < 0.14 and ta > 0:                                   # flies in and slaps flat onto the wall
                e = ease_out(age / 0.14, 2)
                x += math.cos(sl["ang"]) * 220 * (1 - e)
                y += math.sin(sl["ang"]) * 220 * (1 - e)
                r *= 1.0 + 0.7 * (1 - e)
            elif age < 0.30 and ta > 0:
                r *= 1.0 - 0.10 * math.sin((age - 0.14) / 0.16 * math.pi)
            self.magnet(ctx, x, y, r, sl["col"], sl["shape"], sl["rot"])
            if 0.12 < age < 0.34 and ta > 0:                            # clack ring
                u = (age - 0.12) / 0.22
                ell(ctx, x, y, r * (1.1 + 1.2 * u), r * (1.1 + 1.2 * u))
                ctx.set_source_rgba(1, 1, 0.9, 0.6 * (1 - u))
                ctx.set_line_width(4)
                ctx.stroke()

    def draw_pops(self, ctx, t):
        for p in self.pops:
            u = t - p["t"]
            if not 0 <= u < 1.6:
                continue
            sl = self.slots[p["i"]]
            x0, y0 = self.local_to_screen(sl["x"], sl["y"], p["t"])
            x = x0 + p["vx"] * u
            y = y0 + p["vy"] * u + 0.5 * 2600 * u * u
            r = sl["r"] * S * (1.6 if p["i"] < FRONT else 1.0) * (1.0 + 0.25 * math.sin(min(1.0, u * 4) * math.pi))
            self.magnet(ctx, x, y, r, sl["col"], sl["shape"], sl["rot"] + p["spin"] * u)
            if u < 0.25:                                                # ping flash where it left
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, x0, y0, 90, (1.0, 0.95, 0.7), 0.7 * (1 - u / 0.25))
                ctx.restore()

    def draw_sparks(self, ctx, t, d):
        for j, (cx, cy) in enumerate(CONTACTS):
            x, y = self.local_to_screen(cx, cy, t)
            for n in range(16):
                # continuous sparks while sliding: each spark lives 0.3 s, staggered
                ph = (t * 3.3 + n / 16.0 + j * 0.37) % 1.0
                h = ((n * 7 + j * 3) * 0.618034) % 1.0
                born = t - ph * 0.3
                inten = self.sliding(born) if born < self.T_REV else 0.0
                if inten < 0.05:
                    continue
                u = ph
                vx = (h - 0.5) * 520
                vy = -120 - 260 * ((n * 0.754877) % 1.0)
                sx = x + vx * u * 0.3 / 0.3 * 0.3
                syy = y - 40 * u + (vy * u + 1400 * u * u) * 0.3 + 120 * u
                ctx.move_to(sx, syy)
                ctx.line_to(sx - vx * 0.03, syy - (vy + 2800 * u * 0.3) * 0.03)
                ctx.set_source_rgba(1.0, 0.85 - 0.4 * u, 0.4 - 0.3 * u, inten * (1 - u))
                ctx.set_line_width(3.5)
                ctx.stroke()
            if d > 0 and d < 0.5:                                       # reveal: a last burst, then nothing
                for n in range(22):
                    h = (n * 0.618034) % 1.0
                    u = d / 0.5
                    a = TAU * h
                    r0, r1 = 40 + 150 * u, 70 + 190 * u
                    ctx.move_to(x + math.cos(a) * r0, y + math.sin(a) * r0 * 0.7)
                    ctx.line_to(x + math.cos(a) * r1, y + math.sin(a) * r1 * 0.7)
                    ctx.set_source_rgba(1.0, 0.85, 0.45, 1 - u)
                    ctx.set_line_width(4)
                    ctx.stroke()

    # ------------------------------------------------------------ motorcycle (faces right, local metres, y up)
    def draw_bike(self, ctx, t, k):
        rot, bob = self.tilt(t)
        ox, oy = self.local_to_screen(0.0, 0.0, t)
        px, py = CONTACTS[0]
        ctx.save()
        ctx.translate(BXS, self.sy(self.bike_y(t) - bob, t))
        ctx.scale(S, -S)
        ctx.translate(px, py)
        ctx.rotate(-rot)
        ctx.translate(-px, -py)
        lw = 4.0 / S
        # soft contact shadow on the wall
        for (sx, sy_, rx, ry, a) in ((0.05, 0.55, 1.35, 0.55, 0.30), (0.0, 0.35, 1.1, 0.30, 0.25)):
            ctx.save()
            ctx.translate(sx + 0.05, sy_ - 0.07)
            ctx.scale(rx, ry)
            g = cairo.RadialGradient(0, 0, 0, 0, 0, 1)
            g.add_color_stop_rgba(0, 0, 0, 0, a)
            g.add_color_stop_rgba(1, 0, 0, 0, 0)
            ctx.set_source(g)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        # swingarm and rear frame
        ctx.move_to(*RW)
        ctx.line_to(-0.05, 0.42)
        tube(ctx, 0.06, (hex_rgb("#6B707A"), hex_rgb("#2C3038"), hex_rgb("#15181D")))
        ctx.move_to(-0.05, 0.80)
        ctx.line_to(-0.75, 0.86)
        ctx.move_to(-0.15, 0.42)
        ctx.line_to(-0.62, 0.82)
        tube(ctx, 0.04, (hex_rgb("#6B707A"), hex_rgb("#2C3038"), hex_rgb("#15181D")))
        self.wheel(ctx, RW, t, False)
        self.wheel(ctx, FW, t, True)
        # exhaust: header to a long chrome muffler under the saddlebag
        ctx.move_to(0.32, 0.36)
        ctx.curve_to(0.20, 0.18, -0.10, 0.20, -0.45, 0.24)
        tube(ctx, 0.07)
        rrect(ctx, -1.22, 0.17, -0.42, 0.31, 0.07)
        ctx.set_source(lin(0, 0.31, 0, 0.17, ((0, CHROME[1]), (0.3, CHROME[0]), (0.7, CHROME[1]), (1, CHROME[2]))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # engine: crankcase and two finned cylinders (V-twin)
        rrect(ctx, -0.22, 0.24, 0.34, 0.52, 0.08)
        ctx.set_source(lin(0, 0.52, 0, 0.24, ((0, hex_rgb("#9BA3AF")), (0.4, hex_rgb("#5B626D")), (1, hex_rgb("#23272E")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, 0.08, 0.38, 0.11, 0.09)
        ctx.set_source(rad(0.08, 0.38, 0.12, ((0, CHROME[0]), (0.6, CHROME[1]), (1, CHROME[2])), -0.03, 0.03))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        for (cx, ang) in ((-0.06, 0.45), (0.22, -0.45)):
            ctx.save()
            ctx.translate(cx, 0.50)
            ctx.rotate(ang)
            rrect(ctx, -0.09, 0.0, 0.09, 0.30, 0.03)
            ctx.set_source(lin(-0.09, 0, 0.09, 0, ((0, hex_rgb("#3A3F48")), (0.45, hex_rgb("#C9CED6")), (1, hex_rgb("#3A3F48")))))
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
            for f in range(7):
                yy = 0.04 + f * 0.037
                ctx.move_to(-0.12, yy)
                ctx.line_to(0.12, yy)
            ctx.set_source_rgba(0.08, 0.09, 0.12, 0.85)
            ctx.set_line_width(0.012)
            ctx.stroke()
            rrect(ctx, -0.10, 0.28, 0.10, 0.34, 0.02)
            ctx.set_source_rgb(*CHROME[1])
            ctx.fill_preserve()
            ink(ctx, lw * 0.6)
            ctx.restore()
        # saddlebag (hard case) and top case, in the paint color
        for (x0, y0, x1, y1) in ((-1.14, 0.36, -0.44, 0.84), (-1.24, 0.98, -0.70, 1.33)):
            rrect(ctx, x0, y0, x1, y1, 0.09)
            ctx.set_source(lin(0, y1, 0, y0, ((0, PAINT[0]), (0.3, PAINT[1]), (1, PAINT[2]))))
            ctx.fill_preserve()
            ink(ctx, lw)
            ctx.move_to(x0 + 0.03, y1 - 0.11)
            ctx.line_to(x1 - 0.03, y1 - 0.11)
            ctx.set_source_rgb(*CHROME[1])
            ctx.set_line_width(0.022)
            ctx.stroke()
            ctx.move_to(x0 + 0.08, y1 - 0.04)
            ctx.line_to(x1 - 0.12, y1 - 0.04)
            ctx.set_source_rgba(1, 1, 1, 0.45)
            ctx.set_line_width(0.018)
            ctx.stroke()
        rrect(ctx, -1.255, 1.04, -1.20, 1.20, 0.02)                    # taillight
        ctx.set_source_rgb(*hex_rgb("#FF3B30"))
        ctx.fill()
        ctx.move_to(-0.70, 0.62)                                        # saddlebag rail (scrapes the wall)
        ctx.line_to(-0.42, 0.62)
        ctx.line_to(-0.30, 0.50)
        tube(ctx, 0.035)
        # seat: rider + passenger, black leather
        ctx.move_to(-0.80, 0.93)
        ctx.curve_to(-0.70, 1.04, -0.52, 1.02, -0.40, 0.94)
        ctx.curve_to(-0.30, 0.90, -0.12, 0.90, 0.02, 0.92)
        ctx.line_to(0.04, 0.84)
        ctx.line_to(-0.80, 0.84)
        ctx.close_path()
        ctx.set_source(lin(0, 1.04, 0, 0.84, ((0, hex_rgb("#5A5552")), (0.35, hex_rgb("#26221F")), (1, hex_rgb("#0E0C0B")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # fuel tank
        ctx.move_to(-0.02, 0.86)
        ctx.curve_to(0.00, 1.02, 0.16, 1.08, 0.36, 1.07)
        ctx.curve_to(0.52, 1.06, 0.62, 0.98, 0.64, 0.86)
        ctx.close_path()
        ctx.set_source(lin(0, 1.08, 0, 0.86, ((0, PAINT[0]), (0.35, PAINT[1]), (1, PAINT[2]))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(0.10, 1.02)
        ctx.curve_to(0.22, 1.05, 0.40, 1.05, 0.52, 1.00)
        ctx.set_source_rgba(1, 1, 1, 0.55)
        ctx.set_line_width(0.025)
        ctx.stroke()
        # fork and front fender
        for dx in (0.0, 0.035):
            ctx.move_to(FW[0] + dx, FW[1])
            ctx.line_to(0.66 + dx, 0.98)
            tube(ctx, 0.05)
        ctx.new_sub_path()
        ctx.arc(FW[0], FW[1], WR + 0.05, math.radians(25), math.radians(160))
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.08)
        ctx.stroke()
        ctx.new_sub_path()
        ctx.arc(FW[0], FW[1], WR + 0.05, math.radians(25), math.radians(160))
        ctx.set_source_rgb(*PAINT[1])
        ctx.set_line_width(0.055)
        ctx.stroke()
        # batwing fairing, headlight, windscreen
        ctx.move_to(0.50, 0.80)
        ctx.curve_to(0.60, 0.74, 0.86, 0.80, 0.98, 0.92)
        ctx.curve_to(1.02, 1.04, 0.96, 1.16, 0.86, 1.20)
        ctx.line_to(0.56, 1.18)
        ctx.close_path()
        ctx.set_source(lin(0, 1.2, 0, 0.74, ((0, PAINT[0]), (0.3, PAINT[1]), (1, PAINT[2]))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, 0.95, 0.98, 0.055, 0.085)
        ctx.set_source(rad(0.95, 0.98, 0.09, ((0, (1, 1, 0.92)), (0.6, (0.95, 0.92, 0.75)), (1, CHROME[2]))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ctx.move_to(0.62, 1.18)
        ctx.curve_to(0.70, 1.36, 0.80, 1.50, 0.90, 1.52)
        ctx.line_to(0.88, 1.19)
        ctx.close_path()
        ctx.set_source_rgba(0.55, 0.75, 0.95, 0.45)
        ctx.fill_preserve()
        ink(ctx, lw * 0.9)
        ctx.move_to(0.72, 1.28)
        ctx.line_to(0.80, 1.44)
        ctx.set_source_rgba(1, 1, 1, 0.7)
        ctx.set_line_width(0.02)
        ctx.stroke()
        ctx.move_to(0.58, 1.17)                                         # handlebar and mirror
        ctx.line_to(0.44, 1.23)
        tube(ctx, 0.035, (hex_rgb("#6B707A"), hex_rgb("#2C3038"), hex_rgb("#15181D")))
        ctx.move_to(0.70, 1.18)
        ctx.line_to(0.66, 1.30)
        ink(ctx, 0.018)
        ell(ctx, 0.65, 1.32, 0.05, 0.03)
        ctx.set_source_rgb(*CHROME[1])
        ctx.fill_preserve()
        ink(ctx, lw * 0.7)
        # floorboard and the chrome crash bar that is pinned to the wall by the magnets
        rrect(ctx, 0.02, 0.27, 0.36, 0.31, 0.02)
        ctx.set_source_rgb(*hex_rgb("#2C3038"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.6)
        ctx.move_to(0.36, 0.78)
        ctx.curve_to(0.58, 0.74, 0.62, 0.52, 0.50, 0.30)
        ctx.curve_to(0.46, 0.22, 0.36, 0.20, 0.30, 0.24)
        tube(ctx, 0.05)
        ctx.restore()

    def wheel(self, ctx, c, t, front):
        x, y = c
        ell(ctx, x, y, WR, WR)
        ctx.set_source(rad(x, y, WR, ((0, hex_rgb("#3A3D46")), (0.70, hex_rgb("#1E2026")), (0.9, hex_rgb("#30323A")),
                                      (1, hex_rgb("#0B0C0F"))), -0.05, 0.06))
        ctx.fill_preserve()
        ink(ctx, 4.0 / S)
        ell(ctx, x, y, WR * 0.66, WR * 0.66)
        ctx.set_source(rad(x, y, WR * 0.66, ((0, hex_rgb("#3A3F48")), (0.82, hex_rgb("#22262C")), (0.9, CHROME[0]),
                                             (1, CHROME[2]))))
        ctx.fill_preserve()
        ink(ctx, 3.0 / S)
        if front:                                                       # brake disc
            ell(ctx, x, y, WR * 0.48, WR * 0.48)
            ctx.set_source(rad(x, y, WR * 0.48, ((0, CHROME[2]), (0.6, CHROME[1]), (1, CHROME[0]))))
            ctx.fill_preserve()
            ink(ctx, 2.0 / S)
            for j in range(12):
                a = j * TAU / 12
                ell(ctx, x + 0.38 * WR * math.cos(a), y + 0.38 * WR * math.sin(a), 0.012, 0.012)
                ctx.set_source_rgb(*INK)
                ctx.fill()
        for j in range(5):                                              # cast spokes
            a = j * TAU / 5 + 0.3
            ctx.move_to(x + 0.12 * WR * math.cos(a), y + 0.12 * WR * math.sin(a))
            ctx.line_to(x + 0.62 * WR * math.cos(a + 0.18), y + 0.62 * WR * math.sin(a + 0.18))
            tube(ctx, 0.028)
        ell(ctx, x, y, 0.045, 0.045)
        ctx.set_source(rad(x, y, 0.05, ((0, CHROME[0]), (1, CHROME[2]))))
        ctx.fill_preserve()
        ink(ctx, 2.5 / S)
        ctx.new_sub_path()
        ctx.arc(x, y, WR * 0.92, math.radians(100), math.radians(150))
        ctx.set_source_rgba(1, 1, 1, 0.25)
        ctx.set_line_width(0.02)
        ctx.stroke()

    def draw_vignette(self, ctx):
        g = cairo.RadialGradient(W / 2, H * 0.55, 400, W / 2, H * 0.55, 1250)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.0)
        g.add_color_stop_rgba(1, 0, 0, 0, 0.45)
        ctx.set_source(g)
        ctx.paint()

    # ------------------------------------------------------------ text
    QY = 228.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.2, self.T_TOTAL - 0.07)

    def two(self, ctx, font, lines, cols, a, cap):
        sz = self._fit(font, lines, 860.0, cap)
        for i, (ln, c) in enumerate(zip(lines, cols)):
            font.draw(ctx, ln, 0, i * sz * 1.08, sz, c, anchor="c", alpha=a, stroke=INK, stroke_w=13, shadow=7)

    def draw_text(self, ctx, font, t, d):
        aq = 0.0 if d >= 0 else 1.0
        if aq > 0.01:
            ctx.save()
            ctx.translate(HX, self.QY)
            self.two(ctx, font, self.QUESTION, (CREAM, hex_rgb("#FFC23D")), aq, 84.0)
            ctx.restore()
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.0
            ctx.save()
            ctx.translate(HX, self.QY)
            ctx.scale(sc, sc)
            self.two(ctx, font, self.WHY, (CREAM, GOLD), a, 84.0)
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
        dip = [p for p in self.pops if p["t"] <= t < p["back"]]
        if dip and d < 0:                                               # a magnet just fell off: count flashes red
            col = mix(hex_rgb("#FF4A4A"), col, clamp((t - dip[0]["t"]) / 0.4))
            pop += 0.08 * math.exp(-(t - dip[0]["t"]) / 0.08)
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(HX, 470 + 25 * ease_out(clamp(d / 0.2), 2) if d >= 0 else 470)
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
    def clack(rng, f):
        n = int(0.06 * au.SR)
        env = np.exp(-np.arange(n) / au.SR / 0.012)
        return au.tick(f, 0.06) * 0.8 + au.noise(rng, 0.06, 1800, 7000) * env * 0.9

    def audio(self):
        rng = np.random.default_rng(self.seed + 11)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=29, gain=0.5)
        for i, te in enumerate(self.ev_t[1:-1], start=1):              # clacks: denser and higher as batches grow
            if te > self.T_REV - 0.3:
                continue
            k = self.progress(te)
            for j in range(1 + int(4 * k)):
                f = 1300.0 * 2 ** (1.3 * k + 0.25 * rng.random())
                au.place(fx, self.clack(rng, f), te + 0.11 + j * (0.03 + 0.02 * rng.random()), 0.12 + 0.10 * k,
                         rng.uniform(-0.6, 0.6))
            if i % 2 == 0:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(7 * k)), 0.2), te,
                         0.06 + 0.06 * k, 0.1)
        hits = np.zeros((n + tail, 2))
        duck = np.ones(n + tail)
        for i, (t0, kind, s) in enumerate(JOLTS):                       # scrape, thunk, creak, ping
            k = (i + 1) / len(JOLTS)
            if kind in ("slip", "pop"):
                sc = au.swept_noise(rng, 0.45, 3600, 1200) * np.exp(-np.arange(int(0.45 * sr)) / sr / 0.16)
                au.place(hits, sc, t0, (0.16 + 0.12 * k) * s, -0.2)
                au.place(hits, au.noise(rng, 0.05, 2000, 8000) * np.exp(-np.arange(int(0.05 * sr)) / sr / 0.012), t0,
                         0.14 + 0.10 * k, -0.2)
                au.place(hits, au.boom(rng, 0.35, 160.0, 70.0), t0 + 0.18, (0.25 + 0.30 * k) * s, 0.1)
                au.place(hits, au.noise(rng, 0.06, 1500, 6000) * np.exp(-np.arange(int(0.06 * sr)) / sr / 0.015),
                         t0 + 0.18, 0.12 + 0.12 * k, 0.1)
            tc = t0                                                    # duck the bed into each hit so it cuts through
            i0, i1 = int((tc - 0.12) * sr), int(tc * sr)
            duck[i0:i1] = np.minimum(duck[i0:i1], 0.22 + 0.78 * np.cos(np.linspace(0, np.pi / 2, i1 - i0)) ** 2)
            duck[i1:i1 + int(0.25 * sr)] = np.minimum(duck[i1:i1 + int(0.25 * sr)], np.linspace(0.22, 1.0, int(0.25 * sr)))
            if kind == "tilt":
                au.place(fx, au.glide(120 + 30 * k, 70, 0.55, decay=0.3, harm=0.9), t0, 0.22 + 0.10 * k, 0.3)
                au.place(fx, au.glide(900, 600, 0.3, decay=0.15, harm=0.6), t0 + 0.05, 0.06, -0.3)
            if kind == "pop":
                au.place(fx, au.bell(2600.0 + 300 * rng.random(), 0.7), t0 + 0.02, 0.10 + 0.04 * k, 0.5)
                au.place(fx, au.glide(1800, 3400, 0.12, decay=0.06, harm=0.3), t0, 0.08, 0.5)
        # the last slip: a long rising scrape that stops dead on the reveal
        lf = self.T_REV - T_FINAL
        sc = au.swept_noise(rng, lf, 900, 4800) * np.linspace(0.3, 1.0, int(lf * sr)) ** 1.5
        au.place(fx, sc, T_FINAL, 0.26, -0.1)
        T = T_REVEAL
        au.place(hits, au.boom(rng, 1.2, 80.0, 38.0), T, 0.35)
        au.place(fx, au.bell(au.hz(self.ROOT + 24), 1.4), T, 0.16, -0.2)
        au.place(fx, au.bell(au.hz(self.ROOT + 31), 1.2), T + 0.02, 0.12, 0.2)
        for j in range(8):
            au.place(fx, self.clack(rng, 2600.0 + 200 * j), T + 0.03 * j, 0.12, rng.uniform(-0.7, 0.7))
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.16, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = (au.reverb(fx, rng, decay=1.0, wet=0.12) + bed) * duck[:, None] + au.reverb(hits, rng, decay=0.6, wet=0.08)
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (2.0 / max(1e-9, pk)))             # gentler drive: AAC overshoots less

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Magnets Keep Slapping On... When Will the Motorcycle Stop Sliding?"
        assert len(title) <= 100
        desc = (
            "Over or under 1,000 magnets? \U0001F447\n"
            "A 380 kg (838 lb) touring motorcycle is sliding down a painted steel wall, and fridge magnets are being "
            "slapped in between its steel crash bars and the wall. The trick: a magnet does not hold the bike up with "
            "its pull. Its pull only presses the bike against the wall, and friction carries the weight. So each "
            "magnet holds only friction x pull. Model: a strong ceramic fridge magnet with a 5 N pull (about 0.5 kgf, "
            "1.1 lbf), friction 0.3 between a magnet and painted steel (assumed, same at both faces), so each magnet carries 1.5 N, and the bike weighs "
            "3,728 N. Simplified: there is room for every magnet, each sits flat and pulls its full 5 N, the pulls "
            "just add up, and the painted steel wall and the frame are clean and dry. The slides on the way are slowed down for the camera, and a magnet "
            "that pops off is replaced in the next batch. The wall shows a sample of the magnets, the counter has "
            "every one.\n"
            "Made by Predixel: I chose friction instead of pull because that is the part almost everyone gets wrong. "
            "The wall, the bike and every clack are drawn and synthesized from plain math, with no footage, samples "
            "or stock media.\n"
            "New How Many? every day. Tomorrow: another giant vs tiny question.\n"
            "#physics #magnets #motorcycle #simulation")
        pinned = "Guess the number of magnets \U0001F447 Closest guess gets a \u2705"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["fridge magnets", "magnets", "motorcycle", "friction", "how many magnets", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of a motorcycle and magnets on a wall, "
                                              "nothing realistic that could be mistaken for a real event.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "touring motorcycle 380 kg (838 lb), weight m g = 3,727.8 N (g = 9.81 m/s^2)",
                "strong ceramic fridge magnet, pull-off force N = 5 N (about 0.5 kgf), each magnet seated flat",
                "friction mu = 0.3 between a magnet and painted steel, assumed the same at both faces (stated simplification), "
                "the pull presses, friction holds",
                "hold per magnet = mu x N = 1.5 N, pulls add up with no losses",
                f"magnets = {WEIGHT:,.1f} N / {HOLD:.1f} N = {EXACT:,.1f}, rounded up",
                "the slides on the way are slowed down for the camera and are for show, not part of the math",
            ],
        )
