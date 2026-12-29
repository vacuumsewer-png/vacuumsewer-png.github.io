"""RUBBER BAND TRAIN (SCALE family, energy against elastic energy): how many rubber bands stop a 50-ton steam train?

Side view, camera locked on a generic steam tank locomotive that rolls right along a straight track toward a buffer stop
at a cliff edge. Office rubber bands are stretched across the track between pairs of posts, in bundles that get bigger
along the track. The engine's buffer catches each bundle, the bands stretch into a V and snap. Every snap takes a little
energy out of the train, every big bundle jolts it (nose dips, shudder, wheel sparks, a smoke puff stalls, the cab
gauge needle kicks back). It stops only when the bands have soaked up all of its kinetic energy (the reveal).

Physics (constants stated here and in the description, the answer comes out of the integration, nothing is tuned):
  * locomotive 50,000 kg (110,000 lb) rolling at 20 mph (8.94 m/s): KE = 1/2 m v^2 = 2.0 MJ.
  * one #64 office band (3.5 x 1/4 in) stretches about 0.55 m before it snaps, its pull climbing to about 45 N at the
    break along a rubber-like curve F(s) = 45 N x (0.35 (1 - e^(-8u)) + 0.65 u^3), u = s / 0.55 m.
  * energy one band absorbs = integral of F ds, integrated numerically below (about 11.6 J).
  * the bundles are fed in one by one, each band takes its share of the energy, v = v0 sqrt(1 - E_bands / KE),
    the train stops inside the bundle where the energy runs out -> ANSWER = bands touched by then.
  * worst case: no brakes, no rolling resistance (both would only help).
The bands on the track are a sample (1 to 7 strands per bundle), the counter has every band. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

M_TRAIN = 50000.0
MPH = 20.0
V0 = MPH * 0.44704
F_BREAK, S_BREAK = 45.0, 0.55
KE = 0.5 * M_TRAIN * V0 ** 2


def band_force(s):
    u = np.clip(s / S_BREAK, 0.0, 1.0)
    return F_BREAK * (0.35 * (1.0 - np.exp(-8.0 * u)) + 0.65 * u ** 3)


_S = np.linspace(0.0, S_BREAK, 4001)
_F = band_force(_S)
E_BAND = float(np.sum(0.5 * (_F[1:] + _F[:-1]) * np.diff(_S)))      # trapezoid integral of F ds
EXACT = KE / E_BAND

T_REVEAL = 23.0
T_TOTAL = 24.1

FRONT_X = 720.0                   # screen x of the locomotive's local origin (front of the buffer beam)
RAIL = 1462.0                     # near rail top on screen
RAIL_FAR = 1420.0
TS = 0.9                          # locomotive drawing scale (local px -> screen px)
APEX = (FRONT_X + 64.0 * TS, RAIL - 145.0 * TS)   # where the bands meet the buffer
VPX = 420.0                       # screen px per second at full speed (slow motion)
SNAP_PX = 80.0                    # stretch drawn before a band snaps (exaggerated for a phone screen)
GAP_PX = 58.0                     # buffer stop face, measured from the buffer plate where the train stops
CHUFF_PX = 2 * math.pi * 88 / 4   # four chuffs per driving-wheel turn
JOLT_AT = (5.5, 8.2, 10.8, 13.1, 14.9, 16.5, 17.9, 19.2, 20.3, 21.2, 22.0, 22.6)

SKY = ((hex_rgb("#4C86E0"), hex_rgb("#4A2466")), (hex_rgb("#A8D4FF"), hex_rgb("#F2703E")),
       (hex_rgb("#E8F6FF"), hex_rgb("#FFC27A")))
RUBBER = (hex_rgb("#D8B07A"), hex_rgb("#E8483C"), hex_rgb("#3C7EE0"), hex_rgb("#F2C440"), hex_rgb("#3FB070"))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=int(math.ceil(EXACT)))


def schedule_cubic(answer, t_rev, dt0=0.42, dt1=0.17):
    """Event times and the count after each event. Count 1 on frame 0, then answer x (t / t_rev)^3 (at least +1 per
    event): the speed drop v = v0 sqrt(1 - n/N) becomes visible from the middle on. Last event = answer at t_rev."""
    ts, t = [0.0], 0.0
    while True:
        t += dt0 + (dt1 - dt0) * (t / t_rev)
        if t > t_rev - 0.6 * dt1:
            break
        ts.append(t)
    cs = [1]
    for t in ts[1:]:
        cs.append(min(answer - 1, max(cs[-1] + 1, int(round(answer * (t / t_rev) ** 3)))))
    return ts + [t_rev], cs + [answer]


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


def ink(ctx, w, a=1.0):
    ctx.set_source_rgba(*INK, a)
    ctx.set_line_width(w)
    ctx.stroke()


def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def imp(u, peak=0.06):
    """Impulse 0 -> 1 (at peak) -> 0 for u >= 0."""
    if u <= 0:
        return 0.0
    return (u / peak) * math.exp(1.0 - u / peak)


def hsh(*a):
    return (math.sin(sum((i + 1) * 12.9898 * x for i, x in enumerate(a)) + 78.233) * 43758.5453) % 1.0


class Scene(ScaleScene):
    QUESTION = ("HOW MANY RUBBER BANDS STOP THIS TRAIN?",)
    UNIT = ("RUBBER BAND", "RUBBER BANDS")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 43
    EQ = ((50, -16.0), (120, -10.0), (250, -5.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        answer = int(math.ceil(EXACT))
        super().__init__(seed, answer)
        self.ev_t, self.ev_c = schedule_cubic(answer, self.T_REV)
        # ---- the integration: feed the bundles in order, each band takes E_BAND out of the train
        e_left, used, stop_bundle = KE, 0, None
        for i, c in enumerate(self.ev_c):
            size = c - (self.ev_c[i - 1] if i else 0)
            if size * E_BAND >= e_left:
                used += int(math.ceil(e_left / E_BAND - 1e-12))
                stop_bundle = i
                break
            e_left -= size * E_BAND
            used += size
        assert stop_bundle == len(self.ev_c) - 1 and used == answer, (used, answer, stop_bundle)
        self.WHY = (f"{KE / 1e6:.0f} MILLION JOULES, ONLY {E_BAND:.1f} PER BAND",)
        # ---- visual track position X(t) in screen px, from the speed v(t) = v0 sqrt(1 - n(t) / N)
        self.grid_t = np.arange(-1.0, self.T_TOTAL + 0.5, 1.0 / 240.0)
        v = np.array([self.speed(t) for t in self.grid_t])
        self.grid_x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(self.grid_t))]) * VPX
        self.x_rev = self.X(self.T_REV)
        # bundles: post world x (engaged when the buffer reaches it), snap time, strands drawn
        self.bundles = []
        for i, (te, c) in enumerate(zip(self.ev_t, self.ev_c)):
            xp = self.X(te - 0.06)
            j = int(np.searchsorted(self.grid_x, xp + SNAP_PX))
            ts = float(self.grid_t[j]) if j < len(self.grid_t) and self.grid_t[j] < self.T_REV else 1e9
            k = clamp(te / self.T_REV)
            self.bundles.append(dict(x=xp, t=te, ts=ts, n=1 + min(5, int(6 * k ** 0.8)), col=i % 5, dense=False))
        jolts = []
        for tj in JOLT_AT:
            i = int(np.argmin([abs(t - tj) for t in self.ev_t[:-1]]))
            self.bundles[i]["dense"] = True
            self.bundles[i]["n"] = min(7, self.bundles[i]["n"] + 2)
            jolts.append(self.ev_t[i])
        self.jolts = sorted(set(jolts))
        # chuffs (smoke puffs) every CHUFF_PX of travel
        self.puffs = []
        xs = np.arange(CHUFF_PX, self.X(self.T_REV), CHUFF_PX)
        for x in xs:
            j = int(np.searchsorted(self.grid_x, x))
            self.puffs.append((float(self.grid_t[j]), float(x)))
        self.puffs = [(-1.6 + 0.4 * i, self.X(-1.6 + 0.4 * i)) for i in range(4)] + self.puffs
        self.stop_x = self.x_rev + APEX[0] + GAP_PX     # buffer stop face in world px
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        v_at = {s: round(self.speed(s) * MPH, 1) for s in (5.0, 10.0, 15.0, 20.0, 22.0)}
        self.stats = self.base_drama(
            locomotive_kg=M_TRAIN, speed_mph=MPH, speed_m_s=round(V0, 3), kinetic_energy_j=round(KE, 0),
            band_break_force_n=F_BREAK, band_stretch_to_break_m=S_BREAK, band_energy_j=round(E_BAND, 3),
            exact_bands=round(EXACT, 1), bundles=len(self.ev_c), stop_bundle_index=stop_bundle,
            speed_mph_at_s=v_at, reactions_s=[round(t, 2) for t in self.jolts],
            reactions_5_15_s=[round(t, 2) for t in self.jolts if 5.0 <= t <= 15.0],
            stop_gap_px=GAP_PX, stop_gap_m=round(GAP_PX / 77.0, 2),
            bands_before_reveal_pct=round(100 * pre[-1] / EXACT, 1),
            note="E_band = trapezoid integral of F(s), bundles fed in order until KE is used up, bands drawn are a "
                 "sample, counter exact")

    # ------------------------------------------------------------ motion
    def n_f(self, t):
        if t <= 0:
            return 0.0
        if t >= self.T_REV:
            return float(self.answer)
        return self.count_f(t)

    def speed(self, t):
        """Speed as a fraction of v0 from the energy left: v = v0 sqrt(1 - n / N)."""
        return math.sqrt(max(0.0, 1.0 - self.n_f(t) / EXACT))

    def X(self, t):
        x = float(np.interp(t, self.grid_t, self.grid_x)) if t >= -1.0 else (t + 1.0) * VPX
        if t > self.T_REV:          # stretched bands push it back a hair after it stops
            d = t - self.T_REV
            x = float(np.interp(self.T_REV, self.grid_t, self.grid_x)) - 9.0 * math.sin(clamp(d / 0.5) * math.pi / 2)
        return x

    def jolt(self, t):
        """(nose dip 0..1, shudder px, needle kick) summed over recent bundles."""
        dip = shud = 0.0
        for te in self.jolts:
            u = t - te
            if 0 < u < 1.2:
                a = 0.55 + 0.45 * clamp(te / self.T_REV)
                dip += a * imp(u, 0.07)
                shud += a * 7.0 * math.exp(-u / 0.18) * math.sin(u * 70.0)
        e = self.event_index(t)
        if 0 <= e < len(self.ev_t) and t < self.T_REV + 0.01:
            u = t - self.ev_t[e]
            a = 0.10 + 0.30 * clamp(t / self.T_REV) ** 2
            dip += a * imp(u, 0.05)
            shud += a * 4.0 * math.exp(-u / 0.12) * math.sin(u * 80.0)
        d = t - self.T_REV
        if d > 0:
            dip += 1.4 * imp(d, 0.10)
            shud += 10.0 * math.exp(-d / 0.25) * math.sin(d * 55.0)
        return dip, shud

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        x = self.X(t)
        dip, shud = self.jolt(t)
        zoom = 1.0 + 0.06 * (1.0 - ease_out(clamp(t / 0.8), 2)) + 0.04 * k ** 2
        sh = 1.2 * k * k + 2.2 * abs(shud) * (0.4 + k) + (9.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(540 + sh * math.sin(t * 53.0), 1250 + sh * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-540, -1250)
        self.draw_sky(ctx, t, k, x)
        self.draw_ground(ctx, t, k, x)
        self.draw_end(ctx, t, x)
        self.draw_bands(ctx, t, x, far=True)
        self.draw_smoke(ctx, t, x, k)
        self.draw_train(ctx, t, x, dip, shud, k, d)
        self.draw_bands(ctx, t, x, far=False)
        self.draw_sparks(ctx, t, x)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, APEX[0], APEX[1], 900, (1.0, 0.95, 0.8), 0.35 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k, x):
        kk = ease_out(k, 1.6) ** 1.3
        ctx.set_source(lin(0, 0, 0, 1180, [(o, mix(c0, c1, kk)) for o, (c0, c1) in zip((0, 0.62, 1), SKY)]))
        ctx.rectangle(-200, -200, W + 400, 1400)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 230, 700 + 330 * kk, 520, mix((1, 0.95, 0.8), (1, 0.55, 0.3), kk), 0.25 + 0.25 * kk)
        ctx.restore()
        for layer, (par, base, amp, col0, col1) in enumerate(((0.08, 1110, 90, "#7FA6C8", "#8A4A6A"),
                                                              (0.22, 1170, 70, "#4F8A62", "#5A3A50"))):
            ctx.move_to(-200, 1300)
            off = x * par
            for i in range(0, 1500, 30):
                wx = i - 200 + off
                y = base - amp * (0.55 + 0.45 * math.sin(wx * 0.004 + layer * 2.0) * math.sin(wx * 0.0017 + 1.3))
                ctx.line_to(i - 200, y)
            ctx.line_to(1300, 1300)
            ctx.close_path()
            ctx.set_source_rgb(*mix(hex_rgb(col0), hex_rgb(col1), kk))
            ctx.fill()

    def draw_ground(self, ctx, t, k, x):
        kk = ease_out(k, 1.6) ** 1.3
        ctx.set_source(lin(0, 1180, 0, H, ((0, mix(hex_rgb("#7CC25A"), hex_rgb("#9A8A48"), 0.8 * kk)),
                                           (1, mix(hex_rgb("#2C6A30"), hex_rgb("#3A2E22"), 0.8 * kk)))))
        ctx.rectangle(-200, 1180, W + 400, H - 1000)
        ctx.fill()
        # telegraph poles (parallax), behind the track
        sp, par = 520.0, 0.62
        first = math.floor((x * par - 300) / sp)
        for i in range(first, first + 4):
            px_ = i * sp - x * par + 120
            if -60 < px_ < W + 60:
                ctx.rectangle(px_ - 6, 1010, 12, 330)
                ctx.set_source(lin(px_ - 6, 0, px_ + 6, 0, ((0, hex_rgb("#5A3A22")), (0.4, hex_rgb("#9A6A40")),
                                                           (1, hex_rgb("#4A2E1A")))))
                ctx.fill()
                ctx.rectangle(px_ - 34, 1030, 68, 9)
                ctx.set_source_rgb(*hex_rgb("#4A2E1A"))
                ctx.fill()
        ctx.set_line_width(2)                                   # wires
        ctx.set_source_rgba(0.1, 0.1, 0.12, 0.5)
        for dy in (1032, 1040):
            ctx.move_to(-100, dy + 6)
            ctx.line_to(W + 100, dy + 6)
        ctx.stroke()
        # foreground grass tufts and stones (parallax, faster than the track)
        sp, par = 150.0, 1.35
        first = math.floor((x * par - 200) / sp)
        for i in range(first, first + 11):
            gx = i * sp - x * par
            if gx > self.stop_x - x + 90:
                break
            h1 = hsh(i, 2.7)
            gy = 1600 + 230 * h1
            sc = 0.8 + 0.6 * h1
            if i % 3 == 0:
                ctx.save()
                ctx.translate(gx, gy)
                ctx.scale(34 * sc, 16 * sc)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.set_source(lin(0, gy - 16 * sc, 0, gy + 16 * sc, ((0, hex_rgb("#B8B0A6")), (1, hex_rgb("#5E5650")))))
                ctx.fill_preserve()
                ink(ctx, 3, 0.6)
            else:
                for j in range(5):
                    a_ = -0.8 + 0.4 * j
                    ctx.move_to(gx + 8 * (j - 2) * sc, gy)
                    ctx.curve_to(gx + 14 * (j - 2) * sc, gy - 30 * sc, gx + 14 * (j - 2) * sc, gy - 30 * sc, gx + 60 * math.sin(a_) * sc, gy - 70 * sc * math.cos(a_))
                ctx.set_source_rgb(*mix(hex_rgb("#2E7A32"), hex_rgb("#5A5A2A"), 0.7 * kk))
                ctx.set_line_width(7 * sc)
                ctx.stroke()
        # ballast bed
        ctx.move_to(-200, RAIL_FAR - 22)
        ctx.line_to(W + 200, RAIL_FAR - 22)
        ctx.line_to(W + 200, RAIL + 44)
        ctx.line_to(-200, RAIL + 44)
        ctx.close_path()
        ctx.set_source(lin(0, RAIL_FAR - 22, 0, RAIL + 44, ((0, hex_rgb("#9C928A")), (0.6, hex_rgb("#7E746C")),
                                                            (1, hex_rgb("#5A524C")))))
        ctx.fill()
        ctx.rectangle(-200, RAIL + 44, W + 400, 10)
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.fill()
        # sleepers
        sp = 46.0
        first = math.floor((x - 300) / sp)
        end_screen = self.stop_x - x + 40
        for i in range(first, first + 34):
            sx = i * sp - x
            if sx > end_screen:
                break
            ctx.move_to(sx + 12, RAIL_FAR - 12)
            ctx.line_to(sx + 34, RAIL_FAR - 12)
            ctx.line_to(sx + 22, RAIL + 30)
            ctx.line_to(sx - 4, RAIL + 30)
            ctx.close_path()
            ctx.set_source(lin(0, RAIL_FAR, 0, RAIL + 30, ((0, hex_rgb("#6A4A30")), (1, hex_rgb("#3E2A1A")))))
            ctx.fill()
        # rails
        x_end = min(W + 200, end_screen)
        for ry in (RAIL_FAR, RAIL):
            ctx.rectangle(-200, ry - 4, x_end + 200, 12)
            ctx.set_source(lin(0, ry - 4, 0, ry + 8, ((0, hex_rgb("#E8ECF2")), (0.3, hex_rgb("#9AA2AE")),
                                                      (1, hex_rgb("#4A505A")))))
            ctx.fill()

    def draw_end(self, ctx, t, x):
        """Buffer stop at the end of the line, then the cliff edge."""
        bx = self.stop_x - x
        if bx > W + 300:
            return
        # cliff: ground ends 95 px past the buffer stop face
        cx = bx + 95
        ctx.move_to(cx, 1180)
        ctx.line_to(W + 400, 1180)
        ctx.line_to(W + 400, H + 200)
        ctx.line_to(cx + 30, H + 200)
        for j in range(12):
            yy = H + 200 - j * (H + 200 - RAIL_FAR + 30) / 11
            ctx.line_to(cx + 14 * math.sin(j * 2.3) + (8 if j % 2 else -4), yy)
        ctx.close_path()
        ctx.set_source(lin(0, 1180, 0, H, ((0, hex_rgb("#9FC6E8")), (0.5, hex_rgb("#4A6A9A")),
                                           (1, hex_rgb("#1A2440")))))
        ctx.fill()
        ctx.move_to(cx - 4, RAIL_FAR - 22)
        for j in range(10):
            ctx.line_to(cx + 8 * math.sin(j * 1.7) - 6 * (j % 2), RAIL_FAR - 22 + j * 62)
        ctx.set_source_rgb(*hex_rgb("#3A2E26"))
        ctx.set_line_width(10)
        ctx.stroke()
        # buffer stop: timber block with a red and white beam at buffer height
        y0 = RAIL - 190
        ctx.move_to(bx + 10, RAIL + 30)
        ctx.line_to(bx + 70, y0 + 40)
        ctx.line_to(bx + 84, y0 + 40)
        ctx.line_to(bx + 84, RAIL + 30)
        ctx.close_path()
        ctx.set_source(lin(bx, 0, bx + 84, 0, ((0, hex_rgb("#6A4A30")), (1, hex_rgb("#3E2A1A")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        rrect(ctx, bx, y0, 30, 120, 6)
        ctx.set_source(lin(0, y0, 0, y0 + 120, ((0, hex_rgb("#FFFFFF")), (1, hex_rgb("#C8C8D0")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        ctx.save()
        rrect(ctx, bx, y0, 30, 120, 6)
        ctx.clip()
        for j in range(-1, 6):
            ctx.move_to(bx - 10, y0 + j * 30)
            ctx.line_to(bx + 40, y0 + j * 30 + 25)
            ctx.line_to(bx + 40, y0 + j * 30 + 40)
            ctx.line_to(bx - 10, y0 + j * 30 + 15)
            ctx.close_path()
        ctx.set_source_rgb(*hex_rgb("#E23A30"))
        ctx.fill()
        ctx.restore()
        # warning sign on a pole: red lamp and a triangle
        ctx.rectangle(bx + 52, RAIL - 390, 10, 240)
        ctx.set_source_rgb(*hex_rgb("#44484E"))
        ctx.fill()
        sx, sy = bx + 57, RAIL - 430
        ctx.move_to(sx, sy - 52)
        ctx.line_to(sx + 52, sy + 36)
        ctx.line_to(sx - 52, sy + 36)
        ctx.close_path()
        ctx.set_source_rgb(*hex_rgb("#FFD23A"))
        ctx.fill_preserve()
        ink(ctx, 6)
        ctx.rectangle(sx - 5, sy - 22, 10, 34)
        ctx.arc(sx, sy + 24, 6, 0, TAU)
        ctx.set_source_rgb(*INK)
        ctx.fill()
        blink = 0.5 + 0.5 * math.sin(t * 12.0)
        ctx.arc(sx, RAIL - 365, 14, 0, TAU)
        ctx.set_source_rgb(*mix(hex_rgb("#7A1A14"), hex_rgb("#FF4A3A"), blink))
        ctx.fill_preserve()
        ink(ctx, 3)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, sx, RAIL - 365, 60, (1.0, 0.3, 0.2), 0.5 * blink)
        ctx.restore()

    # ------------------------------------------------------------ bands
    def post(self, ctx, px_, base, h, w):
        ctx.rectangle(px_ - w / 2, base - h, w, h)
        ctx.set_source(lin(px_ - w / 2, 0, px_ + w / 2, 0, ((0, hex_rgb("#5E3C22")), (0.35, hex_rgb("#B07A48")),
                                                            (1, hex_rgb("#4A2E1A")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        ctx.rectangle(px_ - w / 2 - 3, base - h - 6, w + 6, 10)
        ctx.set_source_rgb(*hex_rgb("#8A8E96"))
        ctx.fill_preserve()
        ink(ctx, 2.5)

    def draw_bands(self, ctx, t, x, far):
        ax, ay = APEX
        for b in self.bundles:
            px_ = b["x"] - x + ax                    # near post screen x
            if px_ < -80 or px_ > W + 80:
                continue
            disp = ax - px_                          # how far the buffer has pushed past the posts
            fx, fy = px_ + 24, RAIL_FAR - 196        # far post top (tall post behind the track)
            nx, ny = px_, RAIL - 30                  # near stake top (short stake in front)
            snapped = t >= b["ts"]
            age = t - b["ts"]
            col = RUBBER[1 + b["col"] % 4]
            if far:
                self.post(ctx, fx, RAIL_FAR - 18, 182, 15)
            n = b["n"]
            for s in range(n):
                o = (s - (n - 1) / 2) * 6.0
                c = RUBBER[1 + (b["col"] + s) % 4] if (s % 2 or b["dense"]) else col
                if far:
                    p0, p1 = (fx, fy + o), None
                else:
                    p0, p1 = (nx, ny + o), None
                if disp <= 0:                        # waiting: straight across the track (draw half each pass)
                    mxp, myp = lerp(fx, nx, 0.5), lerp(fy, ny, 0.5) + o
                    pts = [p0, (mxp, myp)]
                elif not snapped:                    # stretched into a V around the buffer
                    stretch = clamp(disp / SNAP_PX)
                    pts = [p0, (ax + 2, ay + o * 0.6 + (8 if not far else -8))]
                    ctx.set_line_width(max(2.0, (5.0 - 2.5 * stretch)))
                else:                                # snapped: the two halves whip back and dangle
                    if age > 0.9:
                        continue
                    L = 40 + 60 * math.exp(-age / 0.12)
                    ang = (-0.9 if far else 0.9) + 0.9 * math.sin(age * 30 + s) * math.exp(-age / 0.15)
                    pts = [p0, (p0[0] + L * math.cos(ang + math.pi / 2) * 0.4, p0[1] + L * 0.7)]
                    if far:
                        pts = [p0, (p0[0] + 12 * math.sin(age * 25 + s), p0[1] + 30 + 20 * (1 - math.exp(-age / 0.1)))]
                    else:
                        pts = [p0, (p0[0] + 10 * math.sin(age * 25 + s), p0[1] + 34 + 24 * (1 - math.exp(-age / 0.1)))]
                ctx.move_to(*pts[0])
                ctx.line_to(*pts[1])
                lw = 9.5 if disp <= 0 else (max(5.0, 10.5 - 4.5 * clamp(disp / SNAP_PX)) if not snapped else 8.0)
                ctx.set_source_rgb(*INK)
                ctx.set_line_width(lw + 4)
                ctx.stroke_preserve()
                ctx.set_source_rgb(*c)
                ctx.set_line_width(lw)
                ctx.stroke()
            if not far:
                self.post(ctx, nx, RAIL + 34, 68, 18)
                if snapped and age < 0.22:           # snap flash at the buffer
                    a = 1.0 - age / 0.22
                    ctx.save()
                    ctx.set_operator(cairo.OPERATOR_ADD)
                    glow(ctx, ax + 4, ay, 90 + 40 * n / 7, (1.0, 0.85, 0.6), 0.75 * a)
                    ctx.restore()
                    for j in range(5):
                        an = -1.2 + 2.4 * hsh(b["t"], j)
                        r0, r1 = 14 + 80 * age / 0.22, 40 + 110 * age / 0.22
                        ctx.move_to(ax + 8 + r0 * math.cos(an), ay + r0 * math.sin(an))
                        ctx.line_to(ax + 8 + r1 * math.cos(an), ay + r1 * math.sin(an))
                    ctx.set_source_rgba(1, 1, 1, a)
                    ctx.set_line_width(6)
                    ctx.stroke()

    # ------------------------------------------------------------ smoke and sparks
    def draw_smoke(self, ctx, t, x, k):
        cx_local = -120.0
        for te, xe in self.puffs:
            age = t - te
            if age < 0 or age > 2.4:
                continue
            wx = xe + FRONT_X + TS * cx_local
            sx = wx - x - 14 * age
            sy = RAIL - 530 * TS - 190 * age ** 0.7
            r = 26 + 64 * age ** 0.6
            a = 0.72 * (1 - age / 2.4) ** 1.4
            g = cairo.RadialGradient(sx - r * 0.3, sy - r * 0.35, 0, sx, sy, r)
            hi = mix((0.97, 0.97, 0.97), (0.55, 0.52, 0.55), 0.6 * k)
            lo = mix((0.72, 0.74, 0.78), (0.30, 0.28, 0.32), 0.6 * k)
            g.add_color_stop_rgba(0, *hi, a)
            g.add_color_stop_rgba(0.7, *lo, a * 0.8)
            g.add_color_stop_rgba(1, *lo, 0.0)
            ctx.set_source(g)
            ctx.arc(sx, sy, r, 0, TAU)
            ctx.fill()
        for te in self.jolts + [self.T_REV]:         # a big dark puff belches out and stalls over the cab
            age = t - te
            if age < 0 or age > 2.0:
                continue
            big = 1.0 + (0.8 if te == self.T_REV else 0.6 * clamp(te / self.T_REV))
            sx = FRONT_X + TS * cx_local + 60 * (1 - math.exp(-age / 0.15)) - 40 * age
            sy = RAIL - 540 * TS - 120 * (1 - math.exp(-age / 0.25)) - 20 * age
            for j in range(3):
                r = (40 + 70 * (1 - math.exp(-age / 0.2))) * big * (0.8 + 0.2 * j)
                a = 0.75 * (1 - age / 2.0) ** 1.5
                ox = (j - 1) * 46 * big
                g = cairo.RadialGradient(sx + ox - r * 0.3, sy - r * 0.3, 0, sx + ox, sy - j * 10, r)
                g.add_color_stop_rgba(0, 0.45, 0.43, 0.46, a)
                g.add_color_stop_rgba(0.75, 0.18, 0.17, 0.20, a * 0.85)
                g.add_color_stop_rgba(1, 0.18, 0.17, 0.20, 0.0)
                ctx.set_source(g)
                ctx.arc(sx + ox, sy - j * 10, r, 0, TAU)
                ctx.fill()

    def draw_sparks(self, ctx, t, x):
        for te in self.jolts + [self.T_REV]:
            age = t - te
            if age < 0 or age > 0.6:
                continue
            a = 1.0 - age / 0.6
            for w_ in (-580, -400, -220):
                for j in range(14):
                    h1, h2 = hsh(te, w_, j), hsh(j, te, 3.1)
                    vx, vy = -(250 + 450 * h1), -(180 + 380 * h2)
                    sx = FRONT_X + TS * w_ + vx * age
                    sy = RAIL - 2 + vy * age + 900 * age * age
                    ctx.move_to(sx, sy)
                    ctx.line_to(sx - vx * 0.03, sy - (vy + 1800 * age) * 0.03)
                    ctx.set_source_rgba(1.0, 0.75 + 0.25 * h2, 0.3, a)
                    ctx.set_line_width(4)
                    ctx.stroke()
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, FRONT_X + TS * w_, RAIL - 4, 90, (1.0, 0.6, 0.2), 0.7 * a)
                ctx.restore()

    # ------------------------------------------------------------ the locomotive
    def draw_train(self, ctx, t, x, dip, shud, k, d):
        ang = x / 88.0                                # driving wheels roll with the track
        ctx.save()
        ctx.translate(FRONT_X, RAIL)
        ctx.scale(TS, TS)
        ctx.save()                                    # soft shadow on the ballast
        ctx.translate(-360, 16)
        ctx.scale(430, 18)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0, 0, 0, 0.30)
        ctx.fill()
        # wheels first (they do not pitch)
        self.wheels(ctx, ang, k)
        # body pitches about the rear driver contact: nose dips on a jolt
        ctx.translate(-580, 0)
        ctx.rotate(0.034 * dip)
        ctx.translate(580, 0)
        ctx.translate(0.0, 0.25 * shud)
        lw = 4.0
        red, red_hi, red_lo = hex_rgb("#B8322A"), hex_rgb("#F0605A"), hex_rgb("#6A1612")
        grn, grn_hi, grn_lo = hex_rgb("#1E4A38"), hex_rgb("#5A9A78"), hex_rgb("#0C2018")
        brass_hi, brass, brass_lo = hex_rgb("#FFE8A0"), hex_rgb("#D8A840"), hex_rgb("#7A5418")
        # frame and running board
        ctx.rectangle(-700, -150, 690, 40)
        ctx.set_source_rgb(*hex_rgb("#1A1C22"))
        ctx.fill()
        rrect(ctx, -760, -186, 770, 34, 6)
        ctx.set_source(lin(0, -186, 0, -152, ((0, red_hi), (0.35, red), (1, red_lo))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # cylinder and piston rod
        rrect(ctx, -160, -150, 130, 58, 12)
        ctx.set_source(lin(0, -150, 0, -92, ((0, hex_rgb("#C8CCD4")), (0.4, hex_rgb("#7A808A")),
                                             (1, hex_rgb("#3A3E46")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        cr = 38.0
        mid = (-400 + cr * math.cos(ang), -88 + cr * math.sin(ang))
        cross = (-200 + 0 * math.cos(ang), -120)
        ctx.move_to(-160, -121)
        ctx.line_to(mid[0] + 150, -121)
        ink(ctx, 9)
        ctx.move_to(-160, -121)
        ctx.line_to(mid[0] + 150, -121)
        ctx.set_source_rgb(*hex_rgb("#D8DCE4"))
        ctx.set_line_width(5)
        ctx.stroke()
        # boiler
        rrect(ctx, -510, -390, 470, 212, 40)
        ctx.set_source(lin(0, -390, 0, -178, ((0, grn_lo), (0.18, grn_hi), (0.4, grn), (1, grn_lo))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for bx_ in (-430, -320, -210):
            ctx.rectangle(bx_, -390, 12, 212)
            ctx.set_source(lin(0, -390, 0, -178, ((0, brass_lo), (0.2, brass_hi), (0.5, brass), (1, brass_lo))))
            ctx.fill()
        # smokebox
        rrect(ctx, -120, -398, 86, 228, 22)
        ctx.set_source(lin(0, -398, 0, -170, ((0, hex_rgb("#101216")), (0.2, hex_rgb("#5A5E68")),
                                              (0.45, hex_rgb("#24262C")), (1, hex_rgb("#0A0B0E")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for ry in (-372, -196):
            ctx.arc(-50, ry, 5, 0, TAU)
            ctx.set_source_rgb(*hex_rgb("#9AA0AA"))
            ctx.fill()
        # chimney
        ctx.move_to(-148, -392)
        ctx.line_to(-142, -500)
        ctx.line_to(-160, -505)
        ctx.line_to(-160, -530)
        ctx.line_to(-80, -530)
        ctx.line_to(-80, -505)
        ctx.line_to(-98, -500)
        ctx.line_to(-92, -392)
        ctx.close_path()
        ctx.set_source(lin(-160, 0, -80, 0, ((0, hex_rgb("#0C0D10")), (0.35, hex_rgb("#6A6E78")),
                                             (0.6, hex_rgb("#22242A")), (1, hex_rgb("#08090B")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # steam dome and whistle
        ctx.move_to(-345, -386)
        ctx.curve_to(-345, -450, -235, -450, -235, -386)
        ctx.close_path()
        ctx.set_source(rad(-300, -420, 70, ((0, brass_hi), (0.5, brass), (1, brass_lo)), -14, -10))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.rectangle(-498, -440, 16, 50)
        ctx.set_source(lin(-498, 0, -482, 0, ((0, brass_lo), (0.4, brass_hi), (1, brass_lo))))
        ctx.fill_preserve()
        ink(ctx, 3)
        if t < 1.2 or 16.6 < t < 17.6:              # whistle steam
            u = (t % 16.6) if t > 2 else t
            for j in range(4):
                r = 12 + 26 * j * (0.4 + u)
                ctx.arc(-490 - 18 * j * (1 + u), -470 - 22 * j * (1 + u), r, 0, TAU)
                ctx.set_source_rgba(1, 1, 1, 0.55 * (1 - j / 4) * (1 - u))
                ctx.fill()
        # headlamp
        rrect(ctx, -82, -446, 52, 48, 8)
        ctx.set_source(lin(0, -446, 0, -398, ((0, hex_rgb("#3A3E46")), (1, hex_rgb("#15171B")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        ctx.arc(-34, -422, 15, 0, TAU)
        ctx.set_source_rgb(1.0, 0.95, 0.7)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, -20, -422, 120, (1.0, 0.9, 0.55), 0.35 + 0.25 * k)
        ctx.restore()
        # cab
        rrect(ctx, -740, -560, 240, 380, 10)
        ctx.set_source(lin(-740, 0, -500, 0, ((0, red_lo), (0.3, red_hi), (0.55, red), (1, red_lo))))
        ctx.fill_preserve()
        ink(ctx, lw)
        rrect(ctx, -762, -592, 284, 38, 12)
        ctx.set_source(lin(0, -592, 0, -554, ((0, hex_rgb("#4A4E58")), (1, hex_rgb("#16181C")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        rrect(ctx, -700, -520, 150, 120, 18)
        ctx.set_source(lin(-700, -520, -550, -400, ((0, hex_rgb("#CDEBFF")), (0.45, hex_rgb("#7AA8D0")),
                                                    (1, hex_rgb("#2A4868")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(-688, -470)
        ctx.line_to(-640, -510)
        ctx.set_source_rgba(1, 1, 1, 0.55)
        ctx.set_line_width(8)
        ctx.stroke()
        # gauge on the cab side: needle follows the speed, kicks back on every big bundle
        gx, gy, gr = -620, -300, 46
        ctx.arc(gx, gy, gr + 8, 0, TAU)
        ctx.set_source(rad(gx, gy, gr + 8, ((0, brass_hi), (0.7, brass), (1, brass_lo)), -10, -12))
        ctx.fill_preserve()
        ink(ctx, 3)
        ctx.arc(gx, gy, gr, 0, TAU)
        ctx.set_source_rgb(0.97, 0.95, 0.88)
        ctx.fill()
        for j in range(9):
            a_ = math.pi * (0.8 + 1.4 * j / 8)
            ctx.move_to(gx + 0.72 * gr * math.cos(a_), gy + 0.72 * gr * math.sin(a_))
            ctx.line_to(gx + 0.92 * gr * math.cos(a_), gy + 0.92 * gr * math.sin(a_))
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.arc(gx, gy, 0.82 * gr, math.pi * 0.8, math.pi * 1.15)
        ctx.set_source_rgb(0.9, 0.2, 0.2)
        ctx.set_line_width(5)
        ctx.stroke()
        frac = clamp(self.speed(min(t, self.T_REV)) - 0.22 * dip + 0.01 * math.sin(t * 40))
        a_ = math.pi * (0.8 + 1.4 * frac)
        ctx.move_to(gx, gy)
        ctx.line_to(gx + 0.85 * gr * math.cos(a_), gy + 0.85 * gr * math.sin(a_))
        ctx.set_source_rgb(0.85, 0.1, 0.1)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.arc(gx, gy, 7, 0, TAU)
        ctx.set_source_rgb(*INK)
        ctx.fill()
        font = self._resources()["font"]
        font.draw(ctx, "20 MPH", gx, gy + 34, 17, INK, anchor="c")
        rrect(ctx, -692, -238, 144, 44, 8)                    # weight plate
        ctx.set_source(lin(0, -238, 0, -194, ((0, brass_hi), (0.5, brass), (1, brass_lo))))
        ctx.fill_preserve()
        ink(ctx, 3)
        font.draw(ctx, "50 TONS", -620, -202, 30, INK, anchor="c")
        # buffer beam, buffer and pilot
        ctx.move_to(-30, -112)
        ctx.line_to(40, -112)
        ctx.line_to(36, -14)
        ctx.line_to(-30, -14)
        ctx.close_path()
        ctx.set_source(lin(-30, 0, 40, 0, ((0, hex_rgb("#2A2C32")), (1, hex_rgb("#5A5E68")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        for j in range(4):
            ctx.move_to(-20 + 18 * j, -108)
            ctx.line_to(-20 + 16 * j, -18)
        ink(ctx, 3, 0.7)
        rrect(ctx, -14, -200, 34, 92, 6)
        ctx.set_source(lin(0, -200, 0, -108, ((0, red_hi), (0.4, red), (1, red_lo))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.rectangle(20, -162, 34, 30)
        ctx.set_source(lin(0, -162, 0, -132, ((0, hex_rgb("#E0E4EA")), (0.5, hex_rgb("#8A909A")),
                                              (1, hex_rgb("#3A3E46")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        rrect(ctx, 52, -176, 12, 58, 4)
        ctx.set_source(lin(0, -176, 0, -118, ((0, hex_rgb("#F0F2F6")), (1, hex_rgb("#5A606A")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        if d > 0:                                     # steam hiss from the cylinder when it stops
            for j in range(6):
                u = clamp(d / (0.8 + 0.2 * j))
                ctx.arc(-110 - 70 * u * (1 + 0.3 * j), -110 - 40 * u * j + 20 * math.sin(j), 18 + 50 * u, 0, TAU)
                ctx.set_source_rgba(1, 1, 1, 0.5 * (1 - u))
                ctx.fill()
        ctx.restore()

    def wheels(self, ctx, ang, k):
        cr = 38.0
        pins = []
        for wx in (-580, -400, -220):
            r = 88.0
            ctx.arc(wx, -r, r, 0, TAU)
            ctx.set_source(rad(wx, -r, r, ((0, hex_rgb("#C03A30")), (0.8, hex_rgb("#8A1E18")), (0.86, hex_rgb("#D8DCE2")),
                                           (1, hex_rgb("#5A5E66")))))
            ctx.fill_preserve()
            ink(ctx, 4)
            for j in range(12):
                a_ = ang + TAU * j / 12
                ctx.move_to(wx + 16 * math.cos(a_), -r + 16 * math.sin(a_))
                ctx.line_to(wx + 74 * math.cos(a_), -r + 74 * math.sin(a_))
            ink(ctx, 7, 0.85)
            ctx.arc(wx, -r, 76, ang + 2.4, ang + 3.9)            # counterweight
            ctx.arc_negative(wx, -r, 40, ang + 3.9, ang + 2.4)
            ctx.close_path()
            ctx.set_source_rgb(*hex_rgb("#6A1410"))
            ctx.fill()
            ctx.arc(wx, -r, 18, 0, TAU)
            ctx.set_source(rad(wx, -r, 18, ((0, hex_rgb("#F0F2F6")), (1, hex_rgb("#6A6E78"))), -5, -5))
            ctx.fill_preserve()
            ink(ctx, 3)
            pins.append((wx + cr * math.cos(ang), -r + cr * math.sin(ang)))
        ctx.arc(-70, -46, 46, 0, TAU)                             # leading wheel
        ctx.set_source(rad(-70, -46, 46, ((0, hex_rgb("#C03A30")), (0.75, hex_rgb("#8A1E18")),
                                          (0.82, hex_rgb("#D8DCE2")), (1, hex_rgb("#5A5E66")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        for j in range(8):
            a_ = ang * 1.9 + TAU * j / 8
            ctx.move_to(-70 + 10 * math.cos(a_), -46 + 10 * math.sin(a_))
            ctx.line_to(-70 + 38 * math.cos(a_), -46 + 38 * math.sin(a_))
        ink(ctx, 5, 0.85)
        # coupling rod and connecting rod
        for col, w_ in ((INK, 20), (hex_rgb("#C8CCD4"), 12)):
            ctx.move_to(*pins[0])
            ctx.line_to(*pins[2])
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w_)
            ctx.stroke()
        for col, w_ in ((INK, 18), (hex_rgb("#E0E4EA"), 10)):
            ctx.move_to(*pins[1])
            ctx.line_to(-170, -121)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w_)
            ctx.stroke()
        for p in pins:
            ctx.arc(p[0], p[1], 9, 0, TAU)
            ctx.set_source_rgb(*hex_rgb("#F0F2F6"))
            ctx.fill_preserve()
            ink(ctx, 3)

    # ------------------------------------------------------------ text
    QY = 262.0
    TX = 520.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.50, self.T_TOTAL - 0.36)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 860.0, 84.0)
            font.draw(ctx, self.QUESTION[0], self.TX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 860.0, 76.0)
            ctx.save()
            ctx.translate(self.TX, self.QY)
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
            pop += (0.05 + 0.08 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, hex_rgb("#FF9A3D"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(self.TX, 420)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 300, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 136, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 60, 44, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    @staticmethod
    def whistle(dur):
        a = au.glide(560, 600, dur, decay=None, harm=0.5)
        b = au.glide(700, 745, dur, decay=None, harm=0.4)
        n = min(len(a), len(b))
        env = np.minimum(1.0, np.arange(n) / (0.05 * au.SR)) * np.minimum(1.0, (n - np.arange(n)) / (0.15 * au.SR))
        return (a[:n] + 0.8 * b[:n]) * env

    def audio(self):
        rng = np.random.default_rng(self.seed + 9)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=23, gain=0.5)
        au.place(fx, self.whistle(0.9), 0.0, 0.16, -0.3)
        au.place(fx, self.whistle(0.8), 16.7, 0.20, -0.3)
        for te, _ in self.puffs:                                       # steam chuffs
            if 0 <= te < self.T_REV:
                k = self.progress(te)
                ch = au.noise(rng, 0.14, 500, 3500) * np.exp(-np.arange(int(0.14 * sr)) / sr / 0.045)
                au.place(fx, ch, te, 0.05 + 0.04 * k, -0.2)
        for i, b in enumerate(self.bundles[:-1]):                      # twang as it catches, crack as it snaps
            k = self.progress(b["t"])
            f = 160 * 2 ** (0.9 * k + 0.2 * rng.random())
            au.place(fx, au.glide(f, f * 2.1, 0.16, decay=0.09, harm=0.7), max(0.0, b["t"] - 0.05),
                     0.06 + 0.10 * k, 0.2)
            if b["ts"] < self.T_REV:
                cr = au.noise(rng, 0.05, 1800, 9000) * np.exp(-np.arange(int(0.05 * sr)) / sr / 0.012)
                au.place(fx, cr, b["ts"], 0.12 + 0.14 * k, 0.3)
            if i and i % 2 == 0:
                au.place(fx, au.marimba(au.hz(self.ROOT + 24 + (0, 3, 7, 10, 12)[i // 2 % 5]), 0.18), b["t"],
                         0.04 + 0.05 * k, -0.1)
        for te in self.jolts:                                          # clank, wheel squeal
            k = self.progress(te)
            au.place(fx, au.glide(2600, 2300, 0.42, decay=0.22, harm=0.15), te + 0.03, 0.04 + 0.06 * k, -0.2)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 90.0, 40.0), T, 0.30)
        hiss = au.noise(rng, 1.1, 2500, 9000) * np.exp(-np.arange(int(1.1 * sr)) / sr / 0.4)
        au.place(fx, hiss, T + 0.05, 0.16, -0.2)
        au.place(fx, au.glide(140, 95, 0.6, decay=0.3, harm=0.8), T + 0.02, 0.14)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.0), T + 0.04 * j, 0.16, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.3), self.T_TOTAL - 0.5 + 0.1 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=0.9, wet=0.12) + bed
        duck = np.ones(len(mix_))                                      # a breath before every jolt so the clank hits
        for te in self.jolts:
            i0, i1, i2 = int((te - 0.12) * sr), int(te * sr), int((te + 0.02) * sr)
            duck[i0:i1] = np.minimum(duck[i0:i1], np.linspace(1.0, 0.12, i1 - i0))
            duck[i1:i2] = np.minimum(duck[i1:i2], 0.12)
        hit = np.zeros((len(mix_), 2))
        for te in self.jolts:
            k = self.progress(te)
            au.place(hit, au.boom(rng, 0.45, 200.0, 95.0), te + 0.02, 0.30 + 0.30 * k, 0.0)
            au.place(hit, au.bell(1250 + 200 * rng.random(), 0.5), te + 0.03, 0.10 + 0.08 * k, 0.1)
        mix_ = mix_ * duck[:, None] + hit
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Rubber Bands vs a 50-Ton Steam Train\u2026 When Does It Stop? \U0001F682"
        assert len(title) <= 70
        desc = (
            "How many office rubber bands does it take to stop a 50-ton steam train? Comment your number \U0001F447\n"
            "A moving train carries kinetic energy, half its mass times its speed squared. This one weighs 50 metric tons "
            "(110,000 lb) and rolls at 20 mph. A rubber band takes energy out only by being "
            "stretched: a standard #64 office band (3.5 in long) stretches about 22 in before it snaps, and its pull "
            "climbs to about 10 lb (45 N) at the break. Each band soaks up the area under that pull curve. The bands "
            "come in bundles that get bigger along the track, every bundle before the last one stretches and snaps, "
            "and the train keeps only the energy that is left. Worst case: no brakes and no rolling resistance, both "
            "would only help. The bands are drawn across the track and their stretch is drawn about twice as long, so "
            "you can see it on a phone. Playback is slowed down. The track shows a sample of each bundle, the counter "
            "has every band. The buffer stop at the end is there for show, the bands keep coming until the train "
            "stops.\n"
            "Made by Predixel: my favorite part is the cab gauge needle kicking back on every big bundle. I drew the "
            "engine and built the whistle and the snaps from plain math, with no footage, samples or stock media.\n"
            "New How Many? every day.\n"
            "#simulation #physics #satisfying #train")
        pinned = "Before the end: more or less than 10,000 bands? \U0001F682"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(self.answer) not in txt and f"{self.answer:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["rubber bands", "steam train", "train", "locomotive", "how many rubber bands", "kinetic energy",
                  "elastic energy", "physics", "physics simulation", "prediction", "satisfying", "made with code",
                  "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of a generic steam engine and rubber bands, "
                                              "nothing realistic that could be mistaken for real footage or events.",
            answer=self.answer, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "generic steam tank locomotive, 50,000 kg (110,000 lb), rolling at 20 mph (8.94 m/s): KE = 1/2 m v^2",
                "#64 office rubber band (3.5 x 1/4 in): about 0.55 m of stretch to break, pull rising to about 45 N",
                "force curve F(s) = 45 N x (0.35 (1 - e^(-8u)) + 0.65 u^3), u = s / 0.55 m, integrated numerically: "
                f"{E_BAND:.2f} J per band",
                f"bands = {KE:,.0f} J / {E_BAND:.2f} J = {EXACT:,.1f}, the train stops inside the last bundle",
                "no brakes, no rolling resistance (worst case), every band in a bundle stretched to its break",
            ],
        )
