"""CASTLE LEAK (SCALE family, fan curve vs orifice leaks): how many thumbtacks until the bouncy castle falls?

Front view of a big empty inflatable bouncy castle on a lawn, its electric blower roaring beside it. Thumbtacks rain
onto it in growing batches and every tack leaves a small hole. The blower pushes more air as the pressure drops, but
the holes keep adding up: after each batch a tower droops and pops back, the walls sag, the roof wrinkles and the
blower whines louder. The towers fold only when the honest pressure balance falls below what they need (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * blower (about 1 hp, typical bounce-house size) fan curve Q = Q0 (1 - p / p_max), Q0 = 0.45 m3/s free air,
    p_max = 1,000 Pa shutoff pressure (about 4 inches of water);
  * every opening leaks like an orifice: Q = Cd A sqrt(2 p / rho), Cd = 0.61, air rho = 1.2 kg/m3;
  * the seams, stitching and vents leak like one opening of 170 cm2 (0.017 m2), so the castle runs at about 400 Pa;
  * each tack leaves a round hole the size of its shank, 1.0 mm across (0.785 mm2), and the hole stays open;
  * steady state: blower flow = seam leak + n hole leaks, solved for the pressure p(n);
  * the towers need at least 200 Pa inside to stand (assumed). ANSWER = first n with p(n) < 200 Pa.
Tacks on screen are a sample (the counter has every tack). The sagging is drawn from the computed pressure, the
wobbles after each batch are for show. Nobody is on the castle. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

Q0, P_MAX = 0.45, 1000.0
CD, RHO = 0.61, 1.2
A_SEAM = 0.017
D_HOLE = 1.0e-3
A_HOLE = math.pi * D_HOLE ** 2 / 4.0
P_MIN = 200.0


def pressure(n):
    """Steady pressure (Pa) with n tack holes: Q0 (1 - p/p_max) = Cd (A_seam + n A_hole) sqrt(2 p / rho)."""
    a = CD * (A_SEAM + n * A_HOLE) * math.sqrt(2.0 / RHO)
    lo, hi = 0.0, P_MAX
    for _ in range(80):
        p = 0.5 * (lo + hi)
        if Q0 * (1.0 - p / P_MAX) - a * math.sqrt(p) > 0:
            lo = p
        else:
            hi = p
    return 0.5 * (lo + hi)


def flow(p):
    return Q0 * (1.0 - p / P_MAX)


P0 = pressure(0)
# closed form for the count: holes needed to carry the blower flow at P_MIN beyond the seams
N_EXACT = (flow(P_MIN) / (CD * math.sqrt(2.0 * P_MIN / RHO)) - A_SEAM) / A_HOLE
ANSWER = math.floor(N_EXACT) + 1
assert pressure(ANSWER) < P_MIN <= pressure(ANSWER - 1)
assert 350.0 < P0 < 450.0

T_REVEAL = 23.0
T_TOTAL = 24.2
S = 160.0                         # px per metre
GY = 1450.0                       # lawn line under the castle
XC = 452.0                        # castle center
BASE_W, BASE_H = 4.4, 0.6
WALL_H = 1.55
TOWER_H, TOWER_R = 2.25, 0.36
DROPS = (-0.05, 2.4, 5.2, 7.5, 9.6, 11.5, 13.3, 14.9, 16.4, 17.7, 18.9, 20.0, 20.9, 21.7, 22.4)
M_TACKS = 170

TEAL, TEAL_HI, TEAL_LO = hex_rgb("#17C3B2"), hex_rgb("#8DF0E4"), hex_rgb("#08766C")
CORAL, CORAL_HI, CORAL_LO = hex_rgb("#FF6B6B"), hex_rgb("#FFB0A8"), hex_rgb("#B02A3A")
SUN, SUN_HI, SUN_LO = hex_rgb("#FFD84D"), hex_rgb("#FFF0A8"), hex_rgb("#C79400")
NAVY = hex_rgb("#283A8C")
BLOW, BLOW_LO = hex_rgb("#2E5BFF"), hex_rgb("#13277A")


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
    ctx.scale(max(rx, 0.01), max(ry, 0.01))
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def rrect(ctx, x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def ink(ctx, w, a=1.0):
    ctx.set_source_rgba(*INK, a)
    ctx.set_line_width(w)
    ctx.stroke()


def wob_shape(u):
    """A tower's response to a batch: droops, springs back past upright, settles."""
    if u <= 0 or u > 2.2:
        return 0.0
    return math.exp(-u / 0.45) * math.sin(TAU * u / 0.9) * min(1.0, u / 0.05)


class Scene(ScaleScene):
    QUESTION = ("HOW MANY THUMBTACKS", "TO FLATTEN THIS CASTLE?")
    UNIT = ("TACK", "TACKS")
    WHY = ("19,512 TINY HOLES ADD UP", "TO ONE 5.5 INCH HOLE")
    END = "ONE MORE FOR YOUR STREAK"
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 47
    HX = 475.0
    EQ = ((50, -16.0), (120, -10.0), (250, -4.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.0), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, _ = schedule(self.answer, self.T_REV, dt0=0.40, dt1=0.15)
        cs = [1]
        for te in self.ev_t[1:-1]:
            u = te / self.T_REV
            cs.append(min(ANSWER - 1, max(cs[-1] + 1, int(round(ANSWER * u ** 2.2)))))
        self.ev_c = cs + [ANSWER]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        assert max(pre) < ANSWER and self.ev_c[-1] == ANSWER
        rng = np.random.default_rng(seed + 41)
        self.tack_pos = [(rng.uniform(-1, 1), rng.uniform(0, 1), rng.uniform(0, TAU)) for _ in range(M_TACKS)]
        self.stats = self.base_drama(
            blower_free_air_m3s=Q0, blower_shutoff_pa=P_MAX, cd=CD, rho=RHO, seam_area_m2=A_SEAM,
            hole_diameter_mm=1000 * D_HOLE, tower_min_pa=P_MIN, pressure_no_holes_pa=round(P0, 1),
            holes_exact=round(N_EXACT, 1), pressure_at_answer_pa=round(pressure(ANSWER), 3),
            pressure_one_less_pa=round(pressure(ANSWER - 1), 3),
            pressure_at_last_count_pa=round(pressure(pre[-1]), 1),
            blower_flow_at_answer_m3s=round(flow(pressure(ANSWER)), 4), drops_s=list(DROPS), tacks_drawn_max=M_TACKS,
            note="answer = first n with p(n) < 200 Pa, steady balance fan curve = orifice leaks")

    # ------------------------------------------------------------ state
    def press(self, t):
        return pressure(self.count_f(t))

    def weak(self, t):
        """0 = full pressure, 1 = at the 200 Pa limit (from the computed pressure)."""
        return clamp((P0 - self.press(t)) / (P0 - P_MIN))

    def wobble(self, t):
        if t >= self.T_REV:
            return 0.0, 0.0
        wb = rip = 0.0
        nd = len(DROPS)
        for i, t0 in enumerate(DROPS):
            u = t - t0
            if u <= 0 or u > 2.2:
                continue
            w = 0.5 + 0.5 * i / (nd - 1)
            wb += w * wob_shape(u - 0.12)
            rip += w * math.exp(-u / 0.35) * math.sin(TAU * u / 0.22)
        return wb, rip

    def drawn_tacks(self, t):
        c = self.count_f(t)
        if c <= 20:
            return int(c)
        return int(20 + (M_TACKS - 20) * math.log(c / 20) / math.log(ANSWER / 20))

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        wk = self.weak(t)
        wb, rip = self.wobble(t)
        fall = ease_in(clamp(d / 0.6), 2) if d >= 0 else 0.0
        zoom = 1.0 + 0.085 * ease_out(clamp(t / self.T_REV), 1.4) + 0.05 * (1 - ease_out(clamp(t / 0.7), 2))
        shake = 1.0 * k * k + 2.5 * abs(rip) * k + (9.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        cx, cy = 452.0, 1200.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 49.0), cy + shake * math.cos(t * 37.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_bg(ctx, t, k)
        self.draw_blower(ctx, t, k, wk, d)
        self.draw_castle(ctx, t, k, wk, wb, rip, fall, d)
        self.draw_rain(ctx, t, k, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, XC, 1150, 950, (1.0, 0.95, 0.85), 0.42 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    # ------------------------------------------------------------ backdrop
    def draw_bg(self, ctx, t, k):
        hz_y = 1180.0
        top = mix(hex_rgb("#6C8CF0"), hex_rgb("#8A3FA8"), k)
        mid = mix(hex_rgb("#CFE0FF"), hex_rgb("#FF9E7A"), k)
        ctx.set_source(lin(0, 0, 0, hz_y, ((0, top), (1, mid))))
        ctx.rectangle(-200, -200, W + 400, hz_y + 210)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 160, 1000 - 60 * k, 500, mix((0.85, 0.9, 1.0), (1.0, 0.65, 0.4), k), 0.18 + 0.28 * k)
        ctx.restore()
        # hedges and trees far away
        for j in range(9):
            x = -60 + j * 140 + 30 * math.sin(j * 1.7)
            r = 70 + 25 * ((j * 7) % 3)
            ell(ctx, x, hz_y - 30, r, r * 0.8)
            ctx.set_source(rad(x, hz_y - 30, r, ((0, mix(hex_rgb("#4FA35A"), hex_rgb("#6E8A3E"), k)),
                                                 (1, mix(hex_rgb("#2C6B3A"), hex_rgb("#3E4A26"), k))), -20, -25))
            ctx.fill()
        # lawn
        ctx.set_source(lin(0, hz_y, 0, H, ((0, mix(hex_rgb("#7BCB5A"), hex_rgb("#9BB24A"), k)),
                                          (1, mix(hex_rgb("#2F7A35"), hex_rgb("#3F5A22"), k)))))
        ctx.rectangle(-200, hz_y, W + 400, H - hz_y + 200)
        ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.07)
        for j in range(8):                                  # mowing stripes
            y0 = hz_y + 30 + j * j * 11
            ctx.rectangle(-200, y0, W + 400, 6 + 2 * j)
            ctx.fill()
        rng = np.random.default_rng(5)
        ctx.set_source_rgba(0.1, 0.3, 0.1, 0.35)
        for _ in range(140):
            x, y = rng.uniform(-100, 1180), rng.uniform(hz_y + 30, H)
            h = 6 + 14 * (y - hz_y) / 700
            ctx.move_to(x, y)
            ctx.line_to(x + rng.uniform(-3, 3), y - h)
            ctx.set_line_width(2)
            ctx.stroke()

    # ------------------------------------------------------------ castle
    def tube(self, ctx, x0, y0, ln, r, ang, bend, cols, stripes=True):
        """A tower drawn as a bent inflated tube from (x0, y0) going up. ang = lean at the root, bend = extra lean at
        the tip. Returns the tip point and direction."""
        n = 14
        pts = []
        x, y = x0, y0
        a = ang
        pts.append((x, y))
        for i in range(n):
            s = (i + 0.5) / n
            a = ang + bend * s * s
            x += math.sin(a) * ln / n
            y -= math.cos(a) * ln / n
            pts.append((x, y))

        def path():
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
        path()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2 * r + 12)
        ctx.stroke()
        path()
        ctx.set_source_rgb(*cols[2])
        ctx.set_line_width(2 * r)
        ctx.stroke()
        path()
        ctx.set_source_rgb(*cols[0])
        ctx.set_line_width(1.5 * r)
        ctx.stroke()
        if stripes:
            ctx.save()
            path()
            ctx.set_source_rgb(*SUN)
            ctx.set_line_width(1.5 * r)
            ctx.set_dash([0.12 * ln, 0.22 * ln], 0.05 * ln)
            ctx.set_line_cap(cairo.LINE_CAP_BUTT)
            ctx.stroke()
            ctx.restore()
        ctx.save()
        ctx.translate(-0.45 * r * math.cos(ang), -0.45 * r * math.sin(ang))
        path()
        ctx.set_source_rgba(1, 1, 1, 0.38)
        ctx.set_line_width(0.28 * r)
        ctx.stroke()
        ctx.restore()
        return pts[-1], a

    def cap(self, ctx, tip, a, r, col):
        x, y = tip
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(a)
        ctx.move_to(-1.25 * r, 6)
        ctx.curve_to(-0.9 * r, -0.5 * r, -0.2 * r, -1.2 * r, 0, -1.9 * r)
        ctx.curve_to(0.2 * r, -1.2 * r, 0.9 * r, -0.5 * r, 1.25 * r, 6)
        ctx.close_path()
        ctx.set_source(lin(-r, 0, r, 0, ((0, col[1]), (0.5, col[0]), (1, col[2]))))
        ctx.fill_preserve()
        ink(ctx, 6)
        ell(ctx, 0, -1.95 * r, 0.22 * r, 0.22 * r)
        ctx.set_source_rgb(*SUN)
        ctx.fill_preserve()
        ink(ctx, 4)
        ctx.restore()

    def draw_castle(self, ctx, t, k, wk, wb, rip, fall, d):
        bw = BASE_W * S
        x0, x1 = XC - bw / 2, XC + bw / 2
        sag = 0.14 * wk ** 1.2 + 0.38 * fall              # fraction of the wall height lost
        base_sq = 0.16 * wk ** 1.2 + 0.35 * fall
        bh = BASE_H * S * (1 - base_sq)
        by = GY - bh
        # shadow
        ell(ctx, XC, GY + 8, bw * 0.58, 34)
        ctx.set_source_rgba(0.05, 0.18, 0.05, 0.40)
        ctx.fill()
        wall_top = by - WALL_H * S * (1 - sag)
        # back towers (smaller, behind)
        lean = 0.06 * wk ** 1.5 + 0.14 * wb
        for side in (-1, 1):
            tl = TOWER_H * S * 0.92 * (1 - 0.18 * wk - 0.3 * fall)
            ang = side * (0.04 + 0.6 * lean - 1.25 * fall)
            tip, a = self.tube(ctx, XC + side * 1.3 * S, by, tl + (by - wall_top) * 0.2, TOWER_R * S * 0.8,
                               ang, side * (0.15 * wk - 0.8 * fall), (CORAL, CORAL_HI, CORAL_LO), stripes=False)
            self.cap(ctx, tip, a, TOWER_R * S * 0.8, (TEAL, TEAL_HI, TEAL_LO))
        # center gable roof (arch) behind the front wall
        rt = wall_top - 0.95 * S * (1 - 0.4 * wk - 0.6 * fall) + 10.0 * rip
        ctx.move_to(XC - 1.25 * S, wall_top + 10)
        ctx.curve_to(XC - 1.0 * S, rt, XC + 1.0 * S, rt, XC + 1.25 * S, wall_top + 10)
        ctx.close_path()
        ctx.set_source(lin(0, rt, 0, wall_top, ((0, CORAL_HI), (0.5, CORAL), (1, CORAL_LO))))
        ctx.fill_preserve()
        ink(ctx, 7)
        if wk > 0.05 or fall > 0:                           # roof wrinkles
            a_w = clamp(wk * 1.3 + fall)
            for j in range(5):
                xx = XC - 0.8 * S + j * 0.4 * S
                ctx.move_to(xx, rt + 0.35 * S)
                ctx.curve_to(xx + 12, rt + 0.5 * S, xx - 12, wall_top - 0.15 * S, xx + 6, wall_top)
                ctx.set_source_rgba(*CORAL_LO, 0.6 * a_w)
                ctx.set_line_width(4)
                ctx.stroke()
        # front wall: mesh panels in a puffy frame, the top edge sags in the middle
        dip = 0.36 * S * wk ** 1.2 + 0.6 * S * fall + 16.0 * rip
        wl, wr = x0 + 0.25 * S, x1 - 0.25 * S
        ctx.move_to(wl, by)
        ctx.line_to(wl, wall_top + 0.25 * dip)
        ctx.curve_to(wl + 0.3 * (wr - wl), wall_top + dip, wl + 0.7 * (wr - wl), wall_top + dip, wr,
                     wall_top + 0.25 * dip)
        ctx.line_to(wr, by)
        ctx.close_path()
        ctx.set_source(lin(0, wall_top, 0, by, ((0, TEAL_HI), (0.2, TEAL), (1, TEAL_LO))))
        ctx.fill_preserve()
        ink(ctx, 7)
        # mesh windows
        for j in range(4):
            if j in (1, 2):
                continue
            mx = wl + (0.08 + 0.24 * j) * (wr - wl) + (0.12 if j == 3 else 0.0) * (wr - wl)
            mw = 0.2 * (wr - wl)
            my = wall_top + 0.35 * dip + 0.18 * S
            mh = (by - my) * 0.62
            rrect(ctx, mx, my, mw, mh, 16)
            ctx.set_source_rgba(0.1, 0.15, 0.3, 0.55)
            ctx.fill_preserve()
            ink(ctx, 4)
            ctx.save()
            rrect(ctx, mx, my, mw, mh, 16)
            ctx.clip()
            ctx.set_source_rgba(1, 1, 1, 0.35)
            for g in range(-6, 14):
                ctx.move_to(mx + g * 14, my)
                ctx.line_to(mx + g * 14 + mh, my + mh)
                ctx.move_to(mx + g * 14 + mh, my)
                ctx.line_to(mx + g * 14, my + mh)
            ctx.set_line_width(1.5)
            ctx.stroke()
            ctx.restore()
        # arch door (dark, empty inside)
        ah = (by - wall_top) * 0.78
        ctx.move_to(XC - 0.55 * S, by)
        ctx.line_to(XC - 0.55 * S, by - ah + 0.55 * S)
        ctx.arc(XC, by - ah + 0.55 * S, 0.55 * S, math.pi, 0)
        ctx.line_to(XC + 0.55 * S, by)
        ctx.close_path()
        ctx.set_source(lin(0, by - ah, 0, by, ((0, hex_rgb("#1C2B5E")), (1, hex_rgb("#0E1530")))))
        ctx.fill_preserve()
        ink(ctx, 6)
        # wrinkles on the wall
        if wk > 0.1 or fall > 0:
            a_w = clamp((wk - 0.1) * 1.4 + fall)
            for j in range(7):
                xx = wl + (j + 0.5) * (wr - wl) / 7
                yy = wall_top + 0.3 * dip + 20
                ctx.move_to(xx - 14, yy)
                ctx.curve_to(xx, yy + 30, xx + 10, yy + 50, xx - 6, yy + 80)
                ctx.set_source_rgba(*TEAL_LO, 0.7 * a_w)
                ctx.set_line_width(4)
                ctx.stroke()
        # bouncy floor / base bumper
        rrect(ctx, x0, by, bw, bh, bh * 0.45)
        ctx.set_source(lin(0, by, 0, GY, ((0, SUN_HI), (0.3, SUN), (1, SUN_LO))))
        ctx.fill_preserve()
        ink(ctx, 7)
        for j in range(1, 8):
            xx = x0 + j * bw / 8
            ctx.move_to(xx, by + 8)
            ctx.line_to(xx, GY - 8)
            ctx.set_source_rgba(*SUN_LO, 0.6)
            ctx.set_line_width(3)
            ctx.stroke()
        ctx.set_source_rgba(1, 1, 1, 0.35)
        rrect(ctx, x0 + 30, by + 6, bw - 60, 10, 5)
        ctx.fill()
        # front towers
        for side in (-1, 1):
            tl = TOWER_H * S * (1 - 0.14 * wk - 0.25 * fall)
            droop = side * (0.03 + lean - 1.45 * fall * (1.0 if side < 0 else 0.85))   # folds in over the roof
            tip, a = self.tube(ctx, XC + side * (BASE_W / 2 - 0.18) * S, GY - 4, tl + bh * 0.3, TOWER_R * S,
                               droop, side * (0.08 * wk + 0.24 * abs(wb) - 0.9 * fall), (TEAL, TEAL_HI, TEAL_LO))
            self.cap(ctx, tip, a, TOWER_R * S, (CORAL, CORAL_HI, CORAL_LO))
        # tacks stuck in the castle (a sample)
        nd = self.drawn_tacks(t) if d < 0 else M_TACKS
        for i in range(nd):
            u, v, ph = self.tack_pos[i]
            tx = XC + u * (bw / 2 - 30)
            ty = lerp(wall_top + 0.4 * dip + 20, GY - 16, v)
            if abs(tx - XC) < 0.6 * S and ty < by - 6:
                continue
            ctx.arc(tx, ty, 3.6, 0, TAU)
            ctx.set_source_rgb(*mix(hex_rgb("#C9D2DE"), (1, 1, 1), 0.5 + 0.5 * math.sin(ph + 6 * t)))
            ctx.fill_preserve()
            ctx.set_source_rgba(*INK, 0.8)
            ctx.set_line_width(1.5)
            ctx.stroke()

    # ------------------------------------------------------------ blower
    def draw_blower(self, ctx, t, k, wk, d):
        bx, byy = 830.0, 1590.0
        r = 54.0
        # duct into the castle's side
        ctx.move_to(bx - 20, byy - 30)
        ctx.curve_to(bx - 60, byy - 80, XC + BASE_W / 2 * S - 40, GY - 20, XC + BASE_W / 2 * S - 90, GY - 30)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(58)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*TEAL_LO)
        ctx.set_line_width(46)
        ctx.stroke()
        on = 1.0 if d < 0.25 else math.exp(-(d - 0.25) / 0.4)
        ell(ctx, bx, byy + r * 0.95, r * 1.2, 14)
        ctx.set_source_rgba(0, 0, 0, 0.3)
        ctx.fill()
        ell(ctx, bx, byy, r, r)
        ctx.set_source(rad(bx, byy, r, ((0, hex_rgb("#6E8DFF")), (0.7, BLOW), (1, BLOW_LO)), -18, -20))
        ctx.fill_preserve()
        ink(ctx, 6)
        ell(ctx, bx, byy, r * 0.7, r * 0.7)
        ctx.set_source_rgb(*hex_rgb("#11163A"))
        ctx.fill()
        spin = t * (30.0 + 25.0 * wk) * on
        for j in range(5):
            a = spin + j * TAU / 5
            ctx.move_to(bx, byy)
            ctx.line_to(bx + 0.62 * r * math.cos(a), byy + 0.62 * r * math.sin(a))
            ctx.set_source_rgba(0.75, 0.8, 0.95, 0.7)
            ctx.set_line_width(10)
            ctx.stroke()
        for j in range(4):                                  # grille
            ell(ctx, bx, byy, r * (0.2 + 0.17 * j), r * (0.2 + 0.17 * j))
            ctx.set_source_rgba(0.85, 0.9, 1.0, 0.5)
            ctx.set_line_width(2)
            ctx.stroke()
        # shake lines that grow as the blower works harder
        if d < 0:
            a = 0.25 + 0.6 * wk
            for j in range(3):
                ang = -2.2 + 0.45 * j
                ctx.move_to(bx + (r + 10) * math.cos(ang), byy + (r + 10) * math.sin(ang))
                ctx.line_to(bx + (r + 26 + 10 * wk) * math.cos(ang), byy + (r + 26 + 10 * wk) * math.sin(ang))
                ctx.set_source_rgba(1, 1, 1, a * (0.6 + 0.4 * math.sin(t * 40 + j)))
                ctx.set_line_width(5)
                ctx.stroke()

    # ------------------------------------------------------------ falling tacks (a sample of each batch)
    def draw_rain(self, ctx, t, k, d):
        if d > 0.1:
            return
        bw = BASE_W * S
        for e in range(max(0, self.event_index(t) - 3), self.event_index(t) + 1):
            if e >= len(self.ev_t) - 1:
                continue
            te = self.ev_t[e]
            u = (t - te) / 0.45
            if u < 0 or u > 1:
                continue
            nb = 2 + int(8 * k)
            rng = np.random.default_rng(1000 + e)
            for j in range(nb):
                x = XC + rng.uniform(-0.48, 0.48) * bw
                y0 = 640 + rng.uniform(0, 80)
                y1 = rng.uniform(900, 1380)
                y = lerp(y0, y1, u * u)
                a = 1.0 - ramp(u, 0.85, 1.0)
                rot = rng.uniform(0, TAU) + 8 * u
                ctx.save()
                ctx.translate(x, y)
                ctx.rotate(rot)
                ell(ctx, 0, 0, 9, 9)
                ctx.set_source_rgba(*mix(hex_rgb("#E0E6EE"), (1, 1, 1), 0.3), a)
                ctx.fill_preserve()
                ctx.set_source_rgba(*INK, a)
                ctx.set_line_width(2.5)
                ctx.stroke()
                ctx.move_to(0, 0)
                ctx.line_to(0, 15)
                ctx.set_source_rgba(0.6, 0.65, 0.72, a)
                ctx.set_line_width(3)
                ctx.stroke()
                ctx.restore()

    # ------------------------------------------------------------ text
    QY = 238.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 790.0, 74.0)
            for j, (line, col) in enumerate(zip(self.QUESTION, (CREAM, hex_rgb("#8DF0E4")))):
                font.draw(ctx, line, self.HX, self.QY + j * sz * 1.06, sz, col, anchor="c", alpha=aq, stroke=INK,
                          stroke_w=13, shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 790.0, 66.0)
            ctx.save()
            ctx.translate(self.HX, self.QY)
            ctx.scale(sc, sc)
            for j, line in enumerate(self.WHY):
                font.draw(ctx, line, 0, j * sz * 1.08, sz, GOLD if j else CREAM, anchor="c", alpha=a, stroke=INK,
                          stroke_w=12, shadow=6)
            ctx.restore()
            ae = ramp(d, 0.35, 0.5) * self.tail(t)
            if ae > 0.01:
                sz = self._fit(font, (self.END,), 760.0, 50.0)
                font.draw(ctx, self.END, self.HX, 600, sz, CREAM, anchor="c", alpha=ae, stroke=INK, stroke_w=10,
                          shadow=5)

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.05 + 0.09 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, hex_rgb("#FF8A8A"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.13 * ease_out_back(clamp(d / 0.3)) - 0.04 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(self.HX, 444)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 112, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 46, 38, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 13)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=37, gain=0.30)
        # blower: a fan hum whose pitch and level rise as it unloads (more flow, less pressure)
        tt = np.arange(n) / sr
        ts = np.arange(0, self.dur, 0.05)
        wk = np.array([self.weak(x) for x in ts])
        wk_s = np.interp(tt, ts, wk)
        on = np.where(tt < T_REVEAL + 0.25, 1.0, np.exp(-(tt - T_REVEAL - 0.25) / 0.4))
        f = (118.0 + 40.0 * wk_s) * (0.6 + 0.4 * on)
        ph = TAU * np.cumsum(f) / sr
        hum = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.4 * np.sin(5 * ph) + 0.25 * np.sin(7 * ph)) * (0.5 + 0.5 * wk_s)
        hiss = au.bandpass(rng.standard_normal(n), 1800, 7000) * (0.15 + 0.85 * wk_s) * 0.6
        drone = (0.04 * hum + 0.03 * hiss) * on
        fx[:n, 0] += drone * 0.8
        fx[:n, 1] += drone * 1.0
        for i, te in enumerate(self.ev_t[1:-1], start=1):         # tacks pattering on vinyl, denser as it builds
            k = self.progress(te)
            if te > T_REVEAL - 0.3:
                continue
            m = 1 + int(5 * k)
            for j in range(m):
                dt = 0.35 + rng.uniform(0, 0.12)
                fq = 2600 + 1600 * k + rng.uniform(-300, 300)
                au.place(fx, au.tick(fq, 0.05), te + dt + 0.02 * j, 0.14 + 0.08 * k, rng.uniform(-0.6, 0.6))
            au.place(fx, au.clap(rng, 0.10), te + 0.36, 0.22 + 0.12 * k, 0.0)                   # pins punch the vinyl
            au.place(fx, au.chip(au.hz(self.ROOT + 31 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.25), te + 0.38,
                     0.04 + 0.05 * k, 0.1)
        for i, t0 in enumerate(DROPS):                            # vinyl whump, sag groan, blower surge
            k = (i + 1) / len(DROPS)
            au.place(fx, au.boom(rng, 0.40, 220.0, 90.0), t0 + 0.15, 0.40 + 0.30 * k, -0.05)
            au.place(fx, au.glide(260 + 120 * k, 170 + 60 * k, 0.45, decay=0.25, harm=0.5), t0 + 0.2,
                     0.06 + 0.07 * k, 0.2)
            au.place(fx, au.swept_noise(rng, 0.5, 900, 2600 + 1500 * k), t0 + 0.25, 0.10 + 0.10 * k, 0.5)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.3, 70.0, 30.0), T, 0.32)
        au.place(fx, au.glide(420.0, 90.0, 0.9, decay=0.5, harm=0.6), T + 0.05, 0.14, -0.2)   # the castle sighs out
        au.place(fx, au.swept_noise(rng, 0.9, 3000, 400), T, 0.16, 0.3)
        for j, off in enumerate((0, 3, 7, 10, 15)):
            au.place(fx, au.bell(au.hz(self.ROOT + 24 + off), 1.4), T + 0.05 + 0.05 * j, 0.11, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 63, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Thumbtack Holes Can a Bouncy Castle Blower Beat?"
        assert len(title) <= 60
        guess = int(round(ANSWER * 0.5, -3))
        desc = (
            "The blower fights back against every new hole. Guess the tack that finally drops the towers \U0001F447\n"
            "The blower is a typical 1 hp bounce-house fan: 0.45 m\u00b3/s of free air, falling in a straight line to "
            "zero at 1,000 Pa. The seams, stitching and vents already leak like one 170 cm\u00b2 opening, so the empty "
            "castle runs at about 400 Pa.\n"
            "Each thumbtack leaves a round hole the size of its 1 mm shank, and every opening leaks Q = 0.61 x area x "
            "\u221a(2 p / 1.2 kg/m\u00b3). For each tack count the blower flow is balanced against all the leaks to get "
            "the pressure.\n"
            "The towers need at least 200 Pa inside to stand (assumed), the count stops at the first tack that drops "
            "the castle below it. The flying tacks are a sample, the wobbles are for show, and nobody is on the castle.\n"
            "Made by Predixel: my favorite part is the blower whining higher and higher as it fights every new hole. "
            "I drew the castle and synthesized every ping and whoosh from plain math, with no footage, samples or "
            "stock media.\n"
            "New How Many? every day.\n"
            "#physics #simulation #bouncycastle #howmany")
        pinned = "Hundreds, thousands or tens of thousands? Pick before the towers fold \U0001F3F0"
        assert len(" ".join(self.QUESTION).split()) <= 8
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt.replace(",", "")
        assert ";" not in "".join(self.QUESTION + self.WHY + self.UNIT) + self.END
        assert self.WHY[0].startswith(f"{ANSWER:,} ")
        return dict(
            title=title, description=desc,
            tags=["bouncy castle", "thumbtacks", "how many tacks", "air leak", "fan curve", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "inflatable"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of an inflatable castle, nothing realistic "
                                              "that could be mistaken for a real place or event.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "blower (about 1 hp): Q = 0.45 m3/s x (1 - p / 1,000 Pa)",
                "orifice leak Q = 0.61 x A x sqrt(2 p / 1.2), seams and vents = one 0.017 m2 opening",
                f"no holes: the castle runs at {P0:.0f} Pa",
                "each tack leaves a 1.0 mm round hole (0.785 mm2) that stays open",
                "the towers stand while the inside pressure is at least 200 Pa",
                f"answer = first tack count with p < 200 Pa: {ANSWER:,} ({pressure(ANSWER):.2f} Pa, one fewer "
                f"{pressure(ANSWER - 1):.2f} Pa)",
                "flying tacks are a sample, the wobbles after each batch are for show, nobody is on the castle",
            ],
        )
