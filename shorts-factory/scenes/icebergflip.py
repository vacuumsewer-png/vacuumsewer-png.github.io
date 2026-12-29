"""ICEBERG FLIP (SCALE family, floating stability): how many emperor penguins roll an iceberg over?

Cutaway view at the waterline. Penguins leap out on the left, belly-slide across the snow and all crowd the right edge.
Every group rocks the berg: they crowd the edge, it leans, they scramble back to the middle, it swings back. It leans a little
further each time, and one single penguin finally takes it past the point of no return (the reveal): it rolls, everybody dives.

Physics (the outline that is drawn is the outline that is computed, nothing is tuned per frame):
  * iceberg = the drawn outline, 8 m deep into the picture, ice 900 kg/m3, sea water 1,025 kg/m3;
  * penguin = 30 kg, center of mass 0.45 m above the snow, huddled at 8 per square meter from the right edge inward
    (22 rows of depth, 0.354 m apart), every penguin is drawn and counted;
  * at each lean the water level is solved so the displaced water weighs as much as ice + penguins, and the turning
    moment is the sum of weights x lever minus buoyancy x lever (buoyancy acts at the centroid of the wet outline);
  * ANSWER = the first count for which no lean balances any more.
The motion is the same model integrated in time (1.5x inertia for the water that moves along, linear damping), played
faster than real time. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, FPS, GOLD, INK, H, W, ScaleScene

RHO_ICE, RHO_SEA, DEPTH, M_PEN, H_PEN = 900.0, 1025.0, 8.0, 30.0, 0.45
ROWS, STEP = 22, 1.0 / math.sqrt(8.0)
G = 9.81
BW, BH = 6.5, 8.0
# the flock scrambles back from the edge (time, metres), then crowds it again
SCARES = ((2.7, 2.9), (4.9, 2.9), (7.1, 2.9), (9.3, 2.7), (11.5, 2.4), (13.6, 2.1), (15.5, 1.4))
DAMP = 0.20                         # linear roll damping, 1/s

HX = 520.0
WL = 985.0                         # waterline on screen
S = 88.0                           # px per metre
DX, DY = 4.6, 10.0                 # screen offset per depth row
T_LAND, T_SLIDE = 0.30, 0.50       # leap, then belly-slide to the slot
TF0, TF1, TF2 = 11.0, 50.0, 22.0              # playback speed: before / after the last penguin / during the roll


def centroid(p):
    a = cx = cy = 0.0
    for i in range(len(p)):
        x0, y0 = p[i - 1]
        x1, y1 = p[i]
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    return (abs(a) / 2, cx / (3 * a), cy / (3 * a)) if a else (0.0, 0.0, 0.0)


def outline():
    w, h = BW, BH
    p = [(-.5 * w, h), (.5 * w, h), (.53 * w, .80 * h), (.5 * w, .55 * h), (.52 * w, .30 * h), (.40 * w, .06 * h),
         (.12 * w, 0), (-.2 * w, .02 * h), (-.43 * w, .10 * h), (-.5 * w, .33 * h), (-.52 * w, .6 * h),
         (-.5 * w, .82 * h)]
    _, cx, cy = centroid(p)
    return [(x - cx, y - cy) for x, y in p]


OUT = outline()
AREA = centroid(OUT)[0]
M_ICE = AREA * DEPTH * RHO_ICE
TOP_Y, X_R, X_L = OUT[0][1], OUT[1][0], OUT[0][0]


def rot(x, y, th):
    """Body -> world (y up), positive th leans to the right (clockwise)."""
    c, s = math.cos(th), math.sin(th)
    return x * c + y * s, -x * s + y * c


def wet(q, h):
    o = []
    for i in range(len(q)):
        a, b = q[i - 1], q[i]
        if (a[1] <= h) != (b[1] <= h):
            u = (h - a[1]) / (b[1] - a[1])
            o.append((a[0] + u * (b[0] - a[0]), h))
        if b[1] <= h:
            o.append(b)
    return o


def float_at(th, mass):
    """(x of the buoyancy center, water level), both relative to the ice's center of mass."""
    q = [rot(x, y, th) for x, y in OUT]
    lo, hi = min(y for _, y in q), max(y for _, y in q)
    need = mass / (RHO_SEA * DEPTH)
    for _ in range(34):
        m = (lo + hi) / 2
        c = wet(q, m)
        if (centroid(c)[0] if len(c) > 2 else 0.0) < need:
            lo = m
        else:
            hi = m
    return centroid(wet(q, hi))[1], hi


def slot_x(j):
    return X_R - 0.15 - STEP / 2 - STEP * (j // ROWS)


def net_moment(th, n, sumx):
    bx, _ = float_at(th, M_ICE + n * M_PEN)
    return M_PEN * (sumx * math.cos(th) + n * (TOP_Y + H_PEN) * math.sin(th)) - (M_ICE + n * M_PEN) * bx


def balance(n):
    """Lean (deg) at which n penguins at rest balance, or None if none does."""
    sumx = sum(slot_x(j) for j in range(n))
    for i in range(-4, 121):
        if net_moment(math.radians(i / 4), n, sumx) <= 0:
            return i / 4
    return None


def find_answer():
    lo, hi = 1, 600                # the lean only grows with n, so bisect
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if balance(mid) is None:
            hi = mid
        else:
            lo = mid
    return hi


def scare(t):
    """(0..1 how far back, metres): 0 = crowding the edge, 1 = scrambled back toward the middle."""
    for t0, back in SCARES:
        u = t - t0
        if 0 < u < 1.35:
            return ease_in_out(clamp(u / 0.45)) * (1.0 - ease_in_out(clamp((u - 0.75) / 0.6))), back
    return 0.0, 0.0


def score_seed(seed):
    return dict(seed=seed, score=1.0)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgb(o, *c)
    return g


def ell(ctx, x, y, rx, ry, rot_=0.0):
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot_)
    ctx.scale(rx, ry)
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY PENGUINS FLIP THIS ICEBERG?",)
    UNIT = ("PENGUIN", "PENGUINS")
    WHY = ("NO LEAN CAN BALANCE THIS MANY PENGUINS",)
    XFADE = (0.42, 0.05)
    ROOT = 41
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        ans = find_answer()
        # groups of growing size, then the last ones one by one
        n_single = 5
        tb = [0.12]
        while tb[-1] < 17.2:
            tb.append(tb[-1] + lerp(0.95, 0.72, tb[-1] / 17.2))
        wts = np.array([0.70 + 0.30 * i / (len(tb) - 1) for i in range(len(tb))])
        cum = np.maximum(1 + np.arange(1, len(tb) + 1),
                         np.round(1 + (ans - n_single - 1) * np.cumsum(wts) / wts.sum())).astype(int)
        cum[-1] = ans - n_single
        ev = [(0.0, 1)] + [(t, int(c)) for t, c in zip(tb, cum)]
        ts = tb[-1] + 1.0
        for i in range(n_single):
            ev.append((ts, ans - n_single + 1 + i))
            ts += 0.52
        self.t_last = ev[-1][0]
        self.batches = ev
        self.pens = [dict(j=0, ta=-9.0)]
        for i in range(1, len(ev)):
            n0, n1 = ev[i - 1][1], ev[i][1]
            for q, j in enumerate(range(n0, n1)):
                self.pens.append(dict(j=j, ta=ev[i][0] + 0.18 * q / max(1, n1 - n0)))
        rng = np.random.default_rng(9)
        for p in self.pens:
            p.update(x=slot_x(p["j"]), r=(p["j"] * 7) % ROWS, ph=TAU * rng.random(), v=rng.random(), u=rng.random())
        self.rnd = rng.random((46, 2)).tolist()
        self.simulate(ans)
        self.peak = np.maximum.accumulate(self.th)              # cracks never heal
        assert self.t_flip > self.t_last + T_LAND + T_SLIDE, f'rolled too early: {self.t_flip}'
        self.T_REV = round(self.t_flip * FPS) / FPS
        self.T_TOTAL = self.T_REV + 1.70
        super().__init__(seed, ans)
        self.ev_t = [0.0] + [t + T_LAND for t, _ in ev[1:]]
        self.ev_c = [c for _, c in ev]
        self.order = sorted(range(len(self.pens)), key=lambda i: (-self.pens[i]["r"], self.pens[i]["x"]))
        leans = [round(balance(n), 2) for n in (ans // 4, ans // 2, 3 * ans // 4, ans - 1)]
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner=str(ans), answer=ans, events=len(ev), reveal_s=self.T_REV,
            last_penguin_lands_s=round(self.t_last + T_LAND, 2), ice_tonnes=round(M_ICE / 1000, 1),
            penguin_kg=M_PEN, ice_density=RHO_ICE, sea_density=RHO_SEA, depth_m=DEPTH,
            resting_lean_deg={str(n): v for n, v in zip((ans // 4, ans // 2, 3 * ans // 4, ans - 1), leans)},
            edge_under_at_deg=self.edge_under(ans - 1),
            lean_range_5_to_15s=[round(float(math.degrees(f(self.th[5 * FPS:15 * FPS]))), 2) for f in (np.min, np.max)],
            playback_speed=[TF0, TF1, TF2],
            note="answer = first count with no balancing lean for the drawn outline, every penguin is drawn")

    @staticmethod
    def edge_under(n):
        for i in range(0, 160):
            th = math.radians(i / 4)
            if rot(X_R, TOP_Y, th)[1] <= float_at(th, M_ICE + n * M_PEN)[1]:
                return i / 4
        return None

    # ------------------------------------------------------------ physics in time
    def pen_x(self, p, t):
        """Body x of a penguin on the snow, None while it is still in the air or in the water."""
        u = t - p["ta"] - T_LAND
        if u < 0:
            return None
        a, back = scare(t)
        goal = max(X_L + 0.45, p["x"] - back * a)
        return lerp(X_L + 0.45, goal, ease_in_out(clamp(u / T_SLIDE)))

    def simulate(self, ans):
        ths = np.radians(np.arange(-40, 221, 2.0))
        ms = np.linspace(M_ICE, M_ICE + ans * M_PEN, 4)
        bx = np.zeros((len(ms), len(ths)))
        lv = np.zeros_like(bx)
        for a, m in enumerate(ms):
            for b, th in enumerate(ths):
                bx[a, b], lv[a, b] = float_at(th, m)

        def look(tab, m, th):
            f = clamp((m - ms[0]) / (ms[-1] - ms[0])) * (len(ms) - 1)
            i = min(int(f), len(ms) - 2)
            return (1 - (f - i)) * np.interp(th, ths, tab[i]) + (f - i) * np.interp(th, ths, tab[i + 1])

        k2 = 1.5 * (BW ** 2 + BH ** 2) / 12.0
        sub = 12
        n = int(30 * FPS)
        th = math.radians(balance(1) or 0.0)
        om = 0.06                                             # a small leftover roll, so frame 0 already moves
        self.th, self.lv = np.zeros(n), np.zeros(n)
        self.t_flip = None
        for f in range(n):
            self.th[f] = th
            t = f / FPS
            on = [x for x in (self.pen_x(p, t) for p in self.pens) if x is not None]
            gone = self.t_flip is not None and t > self.t_flip + 0.1     # they dive off during the roll
            cnt, sx = (0, 0.0) if gone else (len(on), sum(on))
            m = M_ICE + cnt * M_PEN
            self.lv[f] = look(lv, m, th)
            tf = TF0 if t < self.t_last + T_LAND + T_SLIDE else (TF1 if self.t_flip is None else TF2)
            for _ in range(sub):
                h = tf / FPS / sub
                mom = G * (M_PEN * (sx * math.cos(th) + cnt * (TOP_Y + H_PEN) * math.sin(th)) - m * look(bx, m, th))
                acc = mom / (m * k2) - DAMP * om
                om += acc * h
                th += om * h
            if self.t_flip is None and th > math.radians(27.0):
                self.t_flip = t

    def state(self, t):
        f = clamp(t * FPS, 0, len(self.th) - 1)
        i = min(int(f), len(self.th) - 2)
        u = f - i
        return lerp(self.th[i], self.th[i + 1], u), lerp(self.lv[i], self.lv[i + 1], u)

    def scr(self, x, y, st, r=0.0):
        a, b = rot(x, y, st[0])
        return HX + a * S + (r - ROWS / 2) * DX, WL - (b - st[1]) * S - r * DY

    # ------------------------------------------------------------ sprites
    def episode_resources(self, res):
        res["pen"] = [self.penguin_sprite(f, belly) for belly in (False, True) for f in (-1, 0, 1)]

    def penguin_sprite(self, f, belly):
        q = 2.0
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(120 * q), int(150 * q))
        c = cairo.Context(surf)
        c.scale(q, q)
        c.translate(60, 135)                                  # origin = feet center, 100 units tall
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        black, white = hex_rgb("#1B2233"), hex_rgb("#FFFDF6")

        def outline_(w=4.0):
            c.set_source_rgb(*INK)
            c.set_line_width(w)
            c.stroke()

        for sg in (-1, 1):
            ell(c, sg * 11 + 2 * f, -2, 11, 5)
            c.set_source_rgb(1.0, 0.58, 0.15)
            c.fill_preserve()
            outline_(3)
        for sg in (-1, 1):                                    # flippers
            a = 0.35 + (0.9 if belly else 0.28 * (1 + f * sg))
            c.save()
            c.translate(sg * 23, -62)
            c.rotate(-sg * a)
            ell(c, 0, 18, 7, 23)
            c.restore()
            c.set_source_rgb(*black)
            c.fill_preserve()
            outline_(3)
        c.move_to(0, -100)
        c.curve_to(26, -100, 24, -76, 27, -60)
        c.curve_to(34, -28, 30, -4, 0, -4)
        c.curve_to(-30, -4, -34, -28, -27, -60)
        c.curve_to(-24, -76, -26, -100, 0, -100)
        c.close_path()
        c.set_source(lin(-30, 0, 30, 0, ((0, hex_rgb("#39445E")), (0.5, black), (1, hex_rgb("#10141F")))))
        c.fill_preserve()
        outline_()
        ell(c, 0, -36, 20, 30)
        c.set_source(lin(0, -66, 0, -6, ((0, hex_rgb("#FFD978")), (0.28, white), (1, hex_rgb("#DDE7F2")))))
        c.fill()
        for sg in (-1, 1):
            ell(c, sg * 15, -76, 5.5, 9, sg * 0.35)           # yellow ear patch
            c.set_source_rgb(1.0, 0.74, 0.15)
            c.fill()
            ell(c, sg * 8, -86, 4.6, 5.2)
            c.set_source_rgb(1, 1, 1)
            c.fill()
            ell(c, sg * 7.4 + f, -85.5, 2.4, 3.0)
            c.set_source_rgb(*INK)
            c.fill()
        c.move_to(-6, -79)
        c.line_to(6, -79)
        c.line_to(0, -68)
        c.close_path()
        c.set_source_rgb(1.0, 0.55, 0.12)
        c.fill_preserve()
        outline_(2)
        surf.flush()
        return surf

    def put(self, ctx, res, x, y, rot_, frame, belly=False, size=1.0, alpha=1.0):
        sp = res["pen"][(3 if belly else 0) + frame]
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(rot_)
        k = 1.1 * S / 100.0 * size / 2.0
        ctx.scale(k, k)
        ctx.set_source_surface(sp, -120, -270)
        ctx.paint_with_alpha(alpha)
        ctx.restore()

    # ------------------------------------------------------------ frame
    def danger(self, t):
        return clamp(math.degrees(self.peak[int(min(t, self.T_REV) * FPS)]) / 17.0)

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        st = self.state(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        zoom = 1.0 + 0.10 * (1.0 - ease_out(clamp(t / 1.2), 2)) + 0.06 * k ** 2
        shake = 2.0 * k ** 3 + (9.0 * math.exp(-d / 0.35) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(HX + shake * math.sin(t * 47.0), WL + shake * math.cos(t * 39.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-HX, -WL)
        self.draw_sky(ctx, t, k)
        self.draw_deep(ctx, t, k)
        self.draw_berg(ctx, t, k, st)
        self.draw_flock(ctx, res, t, st, d)
        self.draw_sea_front(ctx, t, k, st, d)
        self.draw_divers(ctx, res, t, d)
        ctx.restore()
        if 0 <= d < 0.6:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, HX, WL, 900, (0.9, 0.97, 1.0), 0.30 * math.exp(-d / 0.14))
            ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k):
        ctx.set_source(lin(0, 0, 0, WL, ((0, mix(hex_rgb("#1E5E9E"), hex_rgb("#1A1440"), k)),
                                         (0.6, mix(hex_rgb("#6FC3E8"), hex_rgb("#A23C7A"), k)),
                                         (1, mix(hex_rgb("#E9FAFF"), hex_rgb("#FF9A62"), k)))))
        ctx.rectangle(-200, -200, W + 400, WL + 200)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 820, 800 + 120 * k, 460, mix((1, 1, 0.9), (1, 0.6, 0.35), k), 0.35)
        ctx.restore()
        for i, (x, w_, h_) in enumerate(((90, 170, 120), (300, 130, 70), (720, 150, 80), (980, 220, 150))):
            x += 5 * math.sin(t * 0.5 + i)                     # far bergs
            ctx.move_to(x - w_ / 2, WL)
            ctx.line_to(x - w_ * 0.36, WL - h_ * 0.7)
            ctx.line_to(x - w_ * 0.05, WL - h_)
            ctx.line_to(x + w_ * 0.22, WL - h_ * 0.6)
            ctx.line_to(x + w_ / 2, WL)
            ctx.close_path()
            ctx.set_source_rgb(*mix(hex_rgb("#BFE3F2"), hex_rgb("#8A5A8C"), k))
            ctx.fill()

    def draw_deep(self, ctx, t, k):
        ctx.set_source(lin(0, WL, 0, H, ((0, mix(hex_rgb("#2FA8C8"), hex_rgb("#3A5C9A"), k)),
                                         (0.5, mix(hex_rgb("#126A98"), hex_rgb("#1C2F66"), k)),
                                         (1, hex_rgb("#06203F")))))
        ctx.rectangle(-200, WL, W + 400, H - WL + 250)
        ctx.fill()
        for i in range(6):                                     # light shafts
            x = 60 + i * 200 + 26 * math.sin(t * 0.6 + i * 1.7)
            ctx.move_to(x, WL)
            ctx.line_to(x + 70, WL)
            ctx.line_to(x - 90, WL + 820)
            ctx.line_to(x - 230, WL + 820)
            ctx.close_path()
            g = cairo.LinearGradient(0, WL, 0, WL + 820)
            g.add_color_stop_rgba(0, 0.8, 1, 1, 0.16)
            g.add_color_stop_rgba(1, 0.8, 1, 1, 0.0)
            ctx.set_source(g)
            ctx.fill()
        wx = 1250 - (t * 62) % 1700                             # a whale passing far below
        wy = 1755 + 16 * math.sin(t * 0.8)
        ctx.move_to(wx - 190, wy)
        ctx.curve_to(wx - 150, wy - 70, wx + 60, wy - 66, wx + 190, wy - 8)
        ctx.line_to(wx + 262, wy - 44 + 14 * math.sin(t * 2.2))
        ctx.line_to(wx + 236, wy + 4)
        ctx.line_to(wx + 262, wy + 38 + 14 * math.sin(t * 2.2))
        ctx.curve_to(wx + 130, wy + 30, wx - 90, wy + 62, wx - 190, wy)
        ctx.close_path()
        ctx.set_source_rgba(0.02, 0.09, 0.2, 0.75)
        ctx.fill()
        for i in range(12):                                    # little fish
            h1 = (i * 0.618034) % 1.0
            x = (h1 * 1300 + t * (50 + 50 * h1)) % 1300 - 110
            y = 1150 + 600 * ((i * 0.381966) % 1.0) + 9 * math.sin(t * 3 + i)
            ell(ctx, x, y, 17, 8)
            ctx.move_to(x - 13, y)
            ctx.line_to(x - 27, y - 9)
            ctx.line_to(x - 27, y + 9)
            ctx.close_path()
            ctx.set_source_rgba(0.75, 0.95, 1.0, 0.5)
            ctx.fill()

    def path(self, ctx, st, r):
        for i, (x, y) in enumerate(OUT):
            (ctx.move_to if i == 0 else ctx.line_to)(*self.scr(x, y, st, r))
        ctx.close_path()

    def draw_berg(self, ctx, t, k, st):
        n = 11
        for i in range(n, 0, -1):                              # the body swept back into the picture
            self.path(ctx, st, i * (ROWS - 1) / n)
            ctx.set_source_rgb(*mix(hex_rgb("#4F9CC4"), hex_rgb("#86C6E2"), 1 - i / n))
            ctx.fill_preserve()
            ctx.set_source_rgb(*(INK if i == n else mix(hex_rgb("#4F9CC4"), hex_rgb("#86C6E2"), 1 - i / n)))
            ctx.set_line_width(6 if i == n else 2)
            ctx.stroke()
        th = st[0]
        if math.cos(th) * DY + math.sin(th) * -DX * 0 > 0:      # snow on top, seen while the top faces up
            a, b = self.scr(X_L, TOP_Y, st, 0), self.scr(X_R, TOP_Y, st, 0)
            c, e = self.scr(X_R, TOP_Y, st, ROWS - 1), self.scr(X_L, TOP_Y, st, ROWS - 1)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.line_to(*c)
            ctx.line_to(*e)
            ctx.close_path()
            ctx.set_source(lin(a[0], a[1], e[0], e[1], ((0, (1, 1, 1)), (1, mix((0.84, 0.94, 1.0), (1.0, 0.82, 0.8), k)))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5)
            ctx.stroke()
        self.path(ctx, st, 0)                                  # front face
        x0, y0 = self.scr(0, TOP_Y, st)
        x1, y1 = self.scr(0, TOP_Y - BH, st)
        ctx.set_source(lin(x0, y0, x1, y1, ((0, hex_rgb("#F7FDFF")), (0.18, hex_rgb("#C4ECFA")),
                                            (0.6, hex_rgb("#6CC4E4")), (1, hex_rgb("#2E86B8")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        for (xa, ya), (xb, yb), (xc, yc), c, a in (            # facets
                ((-3.2, 3.8), (-1.4, 1.6), (-3.2, -0.4), (1, 1, 1), 0.30), ((-1.4, 1.6), (0.9, 3.9), (1.6, 0.2), (1, 1, 1), 0.16),
                ((1.6, 0.2), (3.2, 2.2), (3.3, -1.4), (0, 0.2, 0.4), 0.14), ((-1.4, 1.6), (1.6, 0.2), (-0.6, -2.4), (0, 0.2, 0.4), 0.10),
                ((-0.6, -2.4), (1.6, 0.2), (2.4, -3.2), (1, 1, 1), 0.12), ((-3.0, -1.4), (-0.6, -2.4), (-1.6, -3.7), (0, 0.2, 0.4), 0.14)):
            ctx.move_to(*self.scr(xa, ya, st))
            ctx.line_to(*self.scr(xb, yb, st))
            ctx.line_to(*self.scr(xc, yc, st))
            ctx.close_path()
            ctx.set_source_rgba(*c, a)
            ctx.fill()
        dg = 0.7                                              # a fixed surface crack, only a marking
        ctx.move_to(*self.scr(-2.2, TOP_Y - 0.05, st))
        for j, (x, y) in enumerate(((-1.8, 3.2), (-2.1, 2.6), (-1.5, 2.0), (-1.7, 1.3), (-1.0, 0.7), (-1.2, 0.0))):
            if dg * 6 > j:
                u = clamp(dg * 6 - j)
                px_, py_ = ((-2.2, TOP_Y - 0.05), (-1.8, 3.2), (-2.1, 2.6), (-1.5, 2.0), (-1.7, 1.3), (-1.0, 0.7))[j]
                ctx.line_to(*self.scr(lerp(px_, x, u), lerp(py_, y, u), st))
        ctx.set_source_rgba(0.05, 0.25, 0.42, 0.8)
        ctx.set_line_width(5)
        ctx.stroke()

    def draw_flock(self, ctx, res, t, st, d):
        if d > 0.10:
            return
        lean = st[0] * 0.75
        for i in self.order:
            p = self.pens[i]
            u = t - p["ta"]
            if u < 0:
                continue
            sx0, sy0 = self.scr(X_L + 0.45, TOP_Y, st, p["r"])
            if u < T_LAND:                                     # leap out of the sea
                q = u / T_LAND
                x = lerp(sx0 - 150, sx0, q)
                y = lerp(WL + 40, sy0, q) - 150 * math.sin(math.pi * q) * 0.8
                self.put(ctx, res, x, y, -0.5 + 1.2 * q, 0, belly=True)
                continue
            bx = self.pen_x(p, t)
            x, y = self.scr(bx, TOP_Y, st, p["r"])
            s_ = (u - T_LAND) / T_SLIDE
            if s_ < 1.0:                                       # belly slide
                self.put(ctx, res, x - 35, y - 12, math.pi / 2 * 0.92 + lean, 0, belly=True)
            else:
                pop = 1.0 + 0.10 * math.exp(-(s_ - 1) * 4) * math.sin((s_ - 1) * 14)
                w_ = math.sin(t * (5 + 3 * p["v"] + 0.0) + p["ph"]) if not 0 < scare(t)[0] < 1 else math.sin(t * 24 + p["ph"])
                fr = -1 if w_ < -0.4 else (1 if w_ > 0.4 else 0)
                hop = 5.0 * max(0.0, math.sin(t * 6 + p["ph"])) if p["v"] > 0.7 else 0.0
                self.put(ctx, res, x, y - hop, lean * 0.8 + 0.06 * w_, fr, size=pop * (0.94 + 0.12 * p["u"]))

    def draw_sea_front(self, ctx, t, k, st, d):
        """Translucent water in front of the wet part, the surface line, splashes on every landing and on the roll."""
        def surface(x):
            return WL + 5 * math.sin(x * 0.016 + t * 2.4) + 3 * math.sin(x * 0.041 - t * 3.3)
        ctx.move_to(-200, surface(-200))
        for x in range(-180, W + 220, 20):
            ctx.line_to(x, surface(x))
        ctx.line_to(W + 220, H + 250)
        ctx.line_to(-200, H + 250)
        ctx.close_path()
        ctx.set_source_rgba(*mix(hex_rgb("#1487B4"), hex_rgb("#243C84"), k), 0.34)
        ctx.fill()
        ctx.move_to(-200, surface(-200))
        for x in range(-180, W + 220, 20):
            ctx.line_to(x, surface(x))
        ctx.set_source_rgba(1, 1, 1, 0.9)
        ctx.set_line_width(6)
        ctx.stroke()
        xl = HX + X_L * S - 70
        for tb, _ in self.batches[1:]:                         # droplets where the group jumps out
            u = (t - tb) / 0.6
            if 0 <= u < 1:
                for j in range(9):
                    h = (j * 0.618034) % 1.0
                    ell(ctx, xl + (2 * h - 1) * 90 * u - 30, WL - 130 * h * math.sin(math.pi * u), 7 * (1 - u) + 3,
                        7 * (1 - u) + 3)
                ctx.set_source_rgba(0.92, 0.99, 1, 0.9 * (1 - u))
                ctx.fill()
        xr = self.scr(X_R, TOP_Y, st, 0)
        wet_ = clamp((xr[1] - (WL - 45)) / 45.0)                # foam where the right edge starts to dip
        if wet_ > 0 and d < 0:
            for j in range(7):
                ell(ctx, xr[0] - 30 + 22 * j, WL - 3 + 4 * math.sin(t * 9 + j), 16 + 8 * wet_, 9 + 7 * wet_)
            ctx.set_source_rgba(1, 1, 1, 0.8 * wet_)
            ctx.fill()
        for (tb, c), (_, c0) in zip(self.batches[2:], self.batches[1:]):   # foam jumps at the edge as each single arrives
            u = (t - tb - T_LAND - T_SLIDE) / 0.45
            if c - c0 == 1 and 0 <= u < 1 and d < 0:
                for j in range(12):
                    h1, h2 = self.rnd[j]
                    ell(ctx, xr[0] + 10 + (2 * h1 - 1) * 110 * (0.4 + u), WL - (60 + 120 * h2) * math.sin(math.pi * u),
                        6 + 7 * h1, 6 + 7 * h1)
                ctx.set_source_rgba(0.95, 1, 1, 0.9 * (1 - u))
                ctx.fill()
        if d > -0.1:                                            # the roll throws two walls of spray
            u = clamp((d + 0.1) / 1.3)
            for j in range(46):
                h1, h2 = self.rnd[j]
                sg = 1 if j % 2 else -1
                x = HX + sg * (250 + (120 + 330 * h1) * u)
                y = WL - (170 + 330 * h2) * math.sin(math.pi * clamp(u * (0.9 + 0.5 * h1)))
                ell(ctx, x, y, 8 + 15 * h1, 8 + 15 * h1)
            ctx.set_source_rgba(0.94, 0.99, 1, 0.85 * (1 - u))
            ctx.fill()

    def draw_divers(self, ctx, res, t, d):
        """After the roll starts every penguin hops off to the right and dives."""
        if d <= 0.10:
            return
        e = d - 0.10
        st = self.state(self.T_REV + 0.10)
        for i in self.order:
            p = self.pens[i]
            x0, y0 = self.scr(p["x"], TOP_Y, st, p["r"])
            vx, vy = -260 + 760 * p["u"], -(520 + 420 * p["v"])
            x = x0 + vx * e - 260 * (p["v"] - 0.5) * e
            y = y0 + vy * e + 0.5 * 2300 * e * e
            a = 1.0
            if y > WL + 20:
                over = y - WL - 20
                y = WL + 20 + 190 * (1 - math.exp(-over / 260))
                a = 0.75
            self.put(ctx, res, x, y, 0.4 + (2.0 + 1.6 * p["u"]) * clamp(e * 1.8), 1, belly=True, alpha=a)

    # ------------------------------------------------------------ text
    QY = 262.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 820.0, 80.0)
            font.draw(ctx, self.QUESTION[0], HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=13,
                      shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 800.0, 74.0)
            ctx.save()
            ctx.translate(HX, self.QY)
            ctx.scale(sc, sc)
            font.draw(ctx, self.WHY[0], 0, 0, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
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
            pop += (0.06 + 0.12 * k) * math.exp(-age / 0.09)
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
        rng = np.random.default_rng(self.seed + 11)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=23, gain=0.5)

        def splash(dur, lo, hi, dec):
            return au.noise(rng, dur, lo, hi) * np.exp(-np.arange(int(dur * sr)) / sr / dec)

        for i, (tb, c) in enumerate(self.batches[1:]):
            k = self.progress(tb)
            au.place(fx, splash(0.35, 600, 5000, 0.09), tb, 0.12 + 0.10 * k, -0.6)
            grp = c - self.batches[i][1]
            for j in range(min(6, grp)):                        # squawks as they land, notes climb with the count
                f = 520 * 2 ** (0.4 * rng.random() + 0.5 * k)
                au.place(fx, au.glide(f, f * 0.72, 0.10, decay=0.05, harm=0.95), tb + T_LAND + 0.05 * j,
                         0.07 + 0.06 * k, lerp(-0.5, 0.5, j / 6))
            au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 7, 10, 12)[i % 5] + int(7 * k)), 0.25), tb + T_LAND,
                     0.10 + 0.08 * k, 0.0)
            au.place(fx, splash(0.4, 1500, 6000, 0.16), tb + T_LAND, 0.05 + 0.04 * k, 0.1)      # belly slide hiss
            au.place(fx, au.glide(210 + 30 * rng.random(), 150, 0.5, decay=0.28, harm=0.97), tb + T_LAND + 0.4,
                     0.06 + 0.18 * k * k, 0.3)                                                    # ice groan
            if grp <= 1 and i > 2:
                au.place(fx, au.boom(rng, 0.5, 170.0, 85.0), tb + T_LAND + T_SLIDE, 0.34, 0.0)
                au.place(fx, au.clap(rng, 0.05), tb + T_LAND + T_SLIDE, 0.16, 0.3)
        T = self.T_REV
        au.place(fx, au.boom(rng, 1.3, 85.0, 36.0), T, 0.34)
        au.place(fx, splash(1.2, 300, 6000, 0.45), T + 0.02, 0.34, 0.2)
        for j in range(10):
            au.place(fx, splash(0.25, 700, 6000, 0.07), T + 0.35 + 0.07 * j, 0.10, rng.uniform(-0.6, 0.6))
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.17, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=1.1, wet=0.14) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "One Penguin Too Many Flips This Iceberg… Which One? \U0001F427"
        assert len(title) <= 60
        tons = M_ICE / 1000.0
        desc = (
            "Guess the penguin that tips it: before 100 or after 100? \U0001F447\n"
            f"Most of an iceberg hides under water, and a tall one is only just stable. This one weighs about "
            f"{tons:.0f} metric tons. Each emperor penguin weighs 30 kg (66 lb) and they all want the same edge. As the "
            "berg leans they scramble back, then crowd the edge again. The further it leans the harder the water pushes "
            "back. Once the edge dips under, that push grows more slowly, and soon it cannot keep up with the crowd. Then "
            "no lean balances and the ice rolls. For every lean I solve how deep the drawn shape "
            "floats (ice 900, sea water 1,025 kg per cubic meter). The answer is the first crowd too heavy to "
            "come to rest on that edge. Every penguin you see is counted, and time runs faster "
            "than real life.\n"
            "Made by Predixel: real icebergs do roll over, usually with no penguin to blame. Sea, ice and squawks "
            "are all original here, with no camera and no borrowed sound.\n"
            "New How Many? every day.\n"
            "#simulation #penguin #physics")
        pinned = "Which penguin would you blame? Drop its number \U0001F427"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(self.answer) not in txt
        return dict(
            title=title, description=desc,
            tags=["iceberg", "penguin", "iceberg flip", "how many penguins", "buoyancy", "stability", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of an iceberg and penguins, nothing "
                                              "realistic that could be mistaken for real animals or events.",
            answer=self.answer, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                f"iceberg outline about 6.5 m wide and 8 m tall, 8 m deep, {AREA:.1f} m2 x 8 m x 900 kg/m3 = "
                f"{tons:.0f} t",
                "emperor penguin 30 kg, center of mass 0.45 m above the snow, huddle of 8 per m2 from the right edge",
                "sea water 1,025 kg/m3, calm water, penguins keep their grip on the leaning snow",
                "answer = first count for which no lean balances (weights x lever against buoyancy x lever)",
                "motion: same model in time, 1.5x inertia for the water that moves along, linear damping, sped up",
            ],
        )
