"""FINGER BALL (SCALE family, resonance): how many one-finger pushes until a 3-ton wrecking ball reaches the glass?

A site worker pushes a hanging 3,000 kg steel ball with one finger, once per swing, always just as it starts to move
away. The first push swings it about 5 cm. Because every push lands in time with the swing, the swings add up.
The ball comes back further each time (the worker has to keep stepping back) until it touches a pane of glass.

Physics (a real pendulum integrated step by step, nothing on screen is tuned to the answer):
  * steel ball 3,000 kg at 7,850 kg/m3 -> radius 0.450 m, hung on a 25 m cable (period about 10 s);
  * theta'' = -(g/L) sin(theta) - 2 c theta' + F/(m L): semi-implicit Euler, 1 ms steps;
  * one push = 50 N (about 5 kg of force, 11 lbf) for 2 s, starting when the ball turns at the worker's side;
  * losses: each full swing keeps 99% of its size (air and cable friction, assumed);
  * the glass stands 0.91 m beyond the ball's resting edge and counts as broken at the first touch (very fragile).
ANSWER = number of pushes made when the ball's edge first reaches the glass. Playback is a time-lapse.
Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G, M, L = 9.81, 3000.0, 25.0
R = (3.0 * M / (4.0 * math.pi * 7850.0)) ** (1.0 / 3.0)
F_PUSH, T_PUSH, KEEP, GAP = 50.0, 2.0, 0.99, 0.91
PERIOD = TAU * math.sqrt(L / G)
DAMP = -math.log(KEEP) / PERIOD
DT = 0.001
SAVE = 20                                  # keep every 20th step (0.02 s)


def simulate(after=3.0):
    """Returns (x samples every 0.02 s, push start times, time of contact, speed at contact, right-hand peaks)."""
    th, om, t = 0.0, 0.0, 0.0
    xs, pushes, peaks = [], [0.0], []
    hit = vhit = None
    i = 0
    while True:
        if i % SAVE == 0:
            xs.append(L * math.sin(th))
        f = F_PUSH / (M * L) if t - pushes[-1] < T_PUSH and hit is None else 0.0
        om0 = om
        om += DT * (-(G / L) * math.sin(th) - 2.0 * DAMP * om + f)
        th += DT * om
        t += DT
        i += 1
        if hit is None:
            if om0 < 0.0 <= om and th < 0:                 # turned round at the worker's side: next push
                pushes.append(t)
            if om0 > 0.0 >= om and th > 0:
                peaks.append(L * math.sin(th))
            if L * math.sin(th) >= GAP:
                hit, vhit = t, L * om
        elif t > hit + after:
            return np.array(xs), pushes, hit, vhit, peaks
        assert t < 5000


XS, PUSHES, T_HIT, V_HIT, PEAKS = simulate()
ANSWER = len(PUSHES)

T_REVEAL = 23.0
T_TOTAL = 24.35
HX = 540.0

S = 250.0                                  # px per metre
GY = 1500.0                                # ground line
X0 = 2.40                                  # resting ball centre (m from the left edge)
YB = 1.32                                  # ball centre height above the ground
XG = X0 + R + GAP                          # glass plane
GLASS_H, GLASS_D = 2.15, (0.34, 0.20)      # pane height, oblique depth offset (m)


def _clock():
    """Time-lapse: slow at first, fast in the middle, slow again for the last swings. Returns sim time per 1/300 s."""
    n = int(T_REVEAL * 300)
    u = (np.arange(n) + 0.5) / n
    up = np.clip(u / 0.5, 0, 1)
    dn = np.clip((u - 0.82) / 0.18, 0, 1)
    rate = 0.5 + 0.5 * up * up * (3 - 2 * up) - 0.62 * dn * dn * (3 - 2 * dn)
    cum = np.concatenate([[0.0], np.cumsum(rate)])
    return cum * (T_HIT / cum[-1])


CLOCK = _clock()


def tau(t):
    """Simulated time at video time t."""
    if t >= T_REVEAL:
        return T_HIT + 1.4 * (t - T_REVEAL)
    return float(np.interp(t * 300.0, np.arange(len(CLOCK)), CLOCK))


def video_time(tt):
    return float(np.interp(tt, CLOCK, np.arange(len(CLOCK)))) / 300.0


def ball_x(tt):
    return float(np.interp(tt / (DT * SAVE), np.arange(len(XS)), XS))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        (g.add_color_stop_rgba if len(c) == 4 else g.add_color_stop_rgb)(o, *c)
    return g


def sx(x):
    return x * S


def sy(y):
    return GY - y * S


class Scene(ScaleScene):
    QUESTION = ("HOW MANY PUSHES TO REACH THE GLASS?",)
    UNIT = ("PUSH", "PUSHES")
    WHY = ("SMALL PUSHES IN TIME ADD UP",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.40, 0.05)
    ROOT = 40
    EQ = ((50, -14.0), (120, -9.0), (250, -5.0), (500, 0.0), (900, 0.5), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t = [video_time(p) for p in PUSHES]
        self.ev_c = list(range(1, ANSWER + 1))
        rng = np.random.default_rng(21)
        self.sky = [(i * 90 - 240, 120 + 300 * rng.random(), 96 + 40 * rng.random(), int(rng.integers(0, 1 << 30)))
                    for i in range(20)]
        # left-hand turning points: where the finger waits before each push
        self.left = [ball_x(p) for p in PUSHES]
        # shards: jittered grid on the pane, split in triangles; u = depth 0..1, v = height 0..1
        nu, nv = 6, 13
        gu = np.linspace(0, 1, nu)[None, :].repeat(nv, 0)
        gv = np.linspace(0, 1, nv)[:, None].repeat(nu, 1)
        gu, gv = gu.copy(), gv.copy()
        gu[:, 1:-1] += rng.uniform(-0.07, 0.07, (nv, nu - 2))
        gv[1:-1, :] += rng.uniform(-0.03, 0.03, (nv - 2, nu))
        self.shards = []
        vc = YB / GLASS_H
        for a in range(nv - 1):
            for b in range(nu - 1):
                q = [(gu[a, b], gv[a, b]), (gu[a, b + 1], gv[a, b + 1]), (gu[a + 1, b + 1], gv[a + 1, b + 1]),
                     (gu[a + 1, b], gv[a + 1, b])]
                for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                    cu = sum(p[0] for p in tri) / 3
                    cv = sum(p[1] for p in tri) / 3
                    dd = math.hypot((cu - 0.5) * 0.6, (cv - vc) * GLASS_H)
                    k = math.exp(-dd / 0.6)
                    self.shards.append(dict(tri=tri, c=(cu, cv), t0=0.10 * dd,
                                            v=(0.15 + 1.3 * k * rng.uniform(0.5, 1.2) - 0.35 * rng.random(),
                                               (cv - vc) * 1.6 * k + rng.uniform(-0.2, 0.6)),
                                            w=rng.uniform(-6, 6), sh=rng.uniform(0.5, 1.0)))
        self.stats = self.base_drama(
            ball_kg=M, ball_radius_m=round(R, 3), cable_m=L, period_s=round(PERIOD, 2), push_n=F_PUSH,
            push_s=T_PUSH, swing_kept=KEEP, gap_m=GAP, real_time_to_contact_s=round(T_HIT, 1),
            contact_speed_ms=round(V_HIT, 3), first_peaks_m=[round(p, 4) for p in PEAKS[:3]],
            last_peaks_m=[round(p, 4) for p in PEAKS[-3:]],
            note="pendulum integrated at 1 ms, answer = pushes made when the ball's edge reaches the glass")

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        tt = tau(t)
        x = ball_x(tt)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        intro = 1.0 - ease_out(clamp(t / 1.2), 2)
        fin = ease_in_out(clamp((t - 19.2) / 1.6))                       # push in on the gap for the last swings
        z0 = lerp(0.86, 1.15, intro)
        ox0 = lerp(35.0, -220.0, intro)                                 # screen x = world px * zoom + offset
        zoom = lerp(z0, 2.0, fin)
        ox = lerp(ox0, 755.0 - sx(XG) * 2.0, fin)
        yc = 1180.0
        shake = 13.0 * math.exp(-d / 0.18) if d > 0 else 0.0
        ctx.save()
        ctx.translate(ox + shake * math.sin(t * 97.0), yc + shake * math.cos(t * 83.0))
        ctx.scale(zoom, zoom)
        fx, fy = 0.0, yc
        ctx.translate(-fx, -fy)
        self.draw_back(ctx, t, k)
        self.draw_marks(ctx, tt)
        self.draw_glass(ctx, t, d, back=True)
        self.draw_ball(ctx, x, k, res["font"])
        self.draw_glass(ctx, t, d, back=False)
        self.draw_worker(ctx, tt, x, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.13)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, 755, sy(YB), 800, (0.85, 1.0, 1.0), 0.45 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_back(self, ctx, t, k):
        ctx.set_source(lin(0, -100, 0, GY, ((0, mix(hex_rgb("#2B4C8C"), hex_rgb("#4A1E5C"), k)),
                                            (0.6, mix(hex_rgb("#7FC3E0"), hex_rgb("#E0567A"), k)),
                                            (1, mix(hex_rgb("#FFE9C4"), hex_rgb("#FFB056"), k)))))
        ctx.rectangle(-400, -400, W + 800, GY + 400)
        ctx.fill()
        for j, (bx, bh, bw, sd) in enumerate(self.sky):                 # skyline
            c = mix(mix(hex_rgb("#8FB4CC"), hex_rgb("#8A3F6E"), k), (1, 1, 1), 0.08 * (j % 3))
            ctx.rectangle(bx, GY - bh, bw, bh)
            ctx.set_source_rgb(*c)
            ctx.fill()
            ctx.set_source_rgba(1.0, 0.9, 0.6, 0.12 + 0.5 * k)
            for q in range(int(bh // 34)):
                for p in range(3):
                    if (sd >> ((q * 3 + p) % 29)) & 1:
                        ctx.rectangle(bx + 12 + p * (bw - 20) / 3, GY - bh + 14 + q * 34, 10, 14)
            ctx.fill()
        ctx.set_source(lin(0, GY, 0, H, ((0, mix(hex_rgb("#C9A77C"), hex_rgb("#9A6A5A"), k)), (1, hex_rgb("#4A3230")))))
        ctx.rectangle(-400, GY, W + 800, H - GY + 400)
        ctx.fill()
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.rectangle(-400, GY, W + 800, 4)
        ctx.fill()
        for j in range(26):                                             # gravel
            ctx.new_sub_path()
            ctx.arc((j * 173) % 1080, GY + 60 + (j * 97) % 380, 4 + j % 5, 0, TAU)
        ctx.set_source_rgba(0, 0, 0, 0.16)
        ctx.fill()

    def draw_marks(self, ctx, tt):
        """Paint dabs on the ground under the furthest point of every swing so far: they creep to the glass."""
        n = sum(1 for i, p in enumerate(PUSHES) if p + 0.5 * PERIOD < tt and i < len(PEAKS))
        for i in range(n):
            px = sx(X0 + R + PEAKS[i])
            new = i == n - 1
            ctx.save()
            ctx.translate(px, GY + 30)
            ctx.scale(1.0, 0.45)
            ctx.arc(0, 0, 17 if new else 10, 0, TAU)
            ctx.restore()
            ctx.set_source_rgba(*(GOLD if new else (1, 1, 1)), 1.0 if new else 0.6)
            ctx.fill()

    def glass_pt(self, u, v):
        return sx(XG + GLASS_D[0] * u) + 7.5, sy(GLASS_H * v + GLASS_D[1] * (u - 0.5) + 0.10)

    def draw_glass(self, ctx, t, d, back):
        """Pane seen at an angle, receding to the right: its left edge is the contact plane, nothing sits left of it."""
        frame = hex_rgb("#F4F7FA")
        if back:
            ctx.save()                                                  # shadow and feet
            ctx.translate(sx(XG + GLASS_D[0] / 2), GY + 12)
            ctx.scale(1.0, 0.25)
            ctx.arc(0, 0, 75, 0, TAU)
            ctx.restore()
            ctx.set_source_rgba(0, 0, 0, 0.3)
            ctx.fill()
        if d < 0 and back:
            u0, u1 = 0.0, 1.0
            pts = [self.glass_pt(u0, 0), self.glass_pt(u1, 0), self.glass_pt(u1, 1), self.glass_pt(u0, 1)]
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
            ctx.close_path()
            ctx.set_source(lin(pts[0][0], sy(GLASS_H), pts[1][0], GY, (
                (0, (0.80, 1.0, 1.0, 0.62)), (0.35, (0.50, 0.90, 0.95, 0.38)), (0.5, (0.95, 1.0, 1.0, 0.70)),
                (0.65, (0.45, 0.88, 0.95, 0.38)), (1, (0.75, 1.0, 1.0, 0.55)))))
            ctx.fill()
            segs = [(self.glass_pt(u0, 0), self.glass_pt(u1, 0)), (self.glass_pt(u0, 1), self.glass_pt(u1, 1)),
                    (self.glass_pt(0, 0), self.glass_pt(0, 1)),
                    (self.glass_pt(1, 0), self.glass_pt(1, 1))]
            for w_, c in ((15, INK), (8, frame)):
                for a, b in segs:
                    ctx.move_to(*a)
                    ctx.line_to(*b)
                ctx.set_source_rgb(*c)
                ctx.set_line_width(w_)
                ctx.stroke()
        elif d >= 0 and not back:
            for sh in self.shards:
                u = max(0.0, d - sh["t0"]) * 0.85
                cx, cy = self.glass_pt(*sh["c"])
                px = cx + sh["v"][0] * u * S
                py = min(GY + 40 + 60 * sh["c"][0], cy - (sh["v"][1] * u - 0.5 * G * u * u) * S)
                a = sh["w"] * u
                ca, sa = math.cos(a), math.sin(a)
                for j, p in enumerate(sh["tri"]):
                    qx, qy = self.glass_pt(*p)
                    qx, qy = (qx - cx) * (1 + 0.5 * min(1, u * 4)), qy - cy
                    (ctx.line_to if j else ctx.move_to)(px + ca * qx - sa * qy, py + sa * qx + ca * qy)
                ctx.close_path()
                ctx.set_source_rgba(0.75 * sh["sh"] + 0.2, 1.0, 1.0, 0.55 + 0.3 * sh["sh"])
                ctx.fill_preserve()
                ctx.set_source_rgba(1, 1, 1, 0.95)
                ctx.set_line_width(2)
                ctx.stroke()
        if back:
            for u in (0.0, 1.0):
                x, y = self.glass_pt(u, 0)
                rounded_rect(ctx, x - 7.5, y - 4, 56, 22, 6)
                ctx.set_source_rgb(0.25, 0.27, 0.32)
                ctx.fill_preserve()
                ctx.set_source_rgb(*INK)
                ctx.set_line_width(4)
                ctx.stroke()

    def draw_ball(self, ctx, x, k, font):
        bx, by = sx(X0 + x), sy(YB)
        r = R * S
        ctx.save()                                                      # ground shadow
        ctx.translate(bx, GY + 14)
        ctx.scale(1.0, 0.16)
        ctx.arc(0, 0, r * 1.05, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0, 0, 0, 0.38)
        ctx.fill()
        ang = math.asin(x / L)
        ctx.save()
        ctx.translate(bx, by)
        ctx.rotate(ang)                                                  # cable runs to a pivot 25 m up
        top = -r - 62
        for w_, c in ((20, INK), (12, (0.62, 0.65, 0.70))):
            ctx.move_to(0, top)
            ctx.line_to(0, -2400)
            ctx.set_source_rgb(*c)
            ctx.set_line_width(w_)
            ctx.stroke()
        ctx.set_source_rgba(0.15, 0.16, 0.2, 0.8)
        ctx.set_line_width(3)
        y = top
        while y > -1700:
            ctx.move_to(-5, y)
            ctx.line_to(5, y - 10)
            y -= 22
        ctx.stroke()
        rounded_rect(ctx, -26, -r - 74, 52, 46, 10)                      # socket and shackle
        ctx.set_source_rgb(0.95, 0.35, 0.2)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        ctx.arc(0, -r - 10, 22, math.pi, TAU)
        ctx.set_line_width(18)
        ctx.stroke()
        ctx.arc(0, 0, r, 0, TAU)
        g = cairo.RadialGradient(-r * 0.35, -r * 0.4, r * 0.05, 0, 0, r * 1.05)
        g.add_color_stop_rgb(0, *hex_rgb("#AEB9CC"))
        g.add_color_stop_rgb(0.35, *hex_rgb("#56627A"))
        g.add_color_stop_rgb(1, *hex_rgb("#161B2A"))
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        ctx.rectangle(-r, -r * 0.30, 2 * r, r * 0.60)
        ctx.set_source(lin(-r, 0, r, 0, ((0, hex_rgb("#E89A10")), (0.35, hex_rgb("#FFD24A")), (1, hex_rgb("#A86206")))))
        ctx.fill()
        ctx.restore()
        ctx.arc(0, 0, r - 3.5, 0, TAU)                                   # outline stays inside the true edge
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(7)
        ctx.stroke()
        font.draw(ctx, "3 TONS", 0, 19, 52, INK, anchor="c")
        ctx.restore()

    def worker_state(self, tt):
        """Finger target (m, relative to X0 - R) and how hard it is pushing."""
        i = max(0, int(np.searchsorted(PUSHES, tt, side="right")) - 1)
        u = tt - PUSHES[i]
        nxt = self.left[min(i + 1, len(self.left) - 1)]
        if u < T_PUSH:
            return ball_x(tt), 1.0, self.left[i]
        rel = ball_x(PUSHES[i] + T_PUSH)
        a = ease_in_out(clamp((u - T_PUSH) / (0.45 * PERIOD)))
        return lerp(rel, nxt - 0.03 * math.sin(math.pi * a), a), 0.0, lerp(self.left[i], nxt, a)

    def draw_worker(self, ctx, tt, x, d):
        fx, push, base = self.worker_state(min(tt, T_HIT))
        tipx, tipy = sx(X0 - R + fx), sy(YB)
        bx = sx(X0 - R + base - 0.78)                                    # between the feet
        reach = clamp((tipx - bx) / S - 0.78, 0.0, 0.7)
        lean = 0.30 * reach + 0.05 * push
        hipx, hipy = bx + 26 * reach * 2, sy(0.88)
        shx, shy = hipx + 135 * math.sin(lean + 0.06), hipy - 135 * math.cos(lean)
        blue, skin, vest = hex_rgb("#2E4A9E"), hex_rgb("#E8AE82"), hex_rgb("#FF6A1F")

        def limb(pts, w_, c):
            for ww, cc in ((w_ + 10, INK), (w_, c)):
                ctx.move_to(*pts[0])
                for p in pts[1:]:
                    ctx.line_to(*p)
                ctx.set_source_rgb(*cc)
                ctx.set_line_width(ww)
                ctx.stroke()
        ctx.save()
        ctx.translate(bx, GY + 10)
        ctx.scale(1, 0.2)
        ctx.arc(0, 0, 85, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0, 0, 0, 0.3)
        ctx.fill()
        back, front = bx - 44, bx + 40 + 90 * reach
        limb([(hipx, hipy), ((hipx + back) / 2 + 12, (hipy + GY) / 2), (back, GY - 32)], 36, mix(blue, (0, 0, 0), 0.25))
        limb([(hipx, hipy), ((hipx + front) / 2 + 14, (hipy + GY) / 2), (front, GY - 32)], 38, blue)
        for q in (back, front):
            rounded_rect(ctx, q - 22, GY - 26, 62, 28, 10)
            ctx.set_source_rgb(0.45, 0.28, 0.15)
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5)
            ctx.stroke()
        limb([(shx - 6, shy + 14), (shx - 44, shy + 66), (hipx - 14, hipy - 22)], 24, mix(vest, (0, 0, 0), 0.2))
        limb([(hipx, hipy - 4), (shx, shy + 8)], 66, vest)
        ctx.move_to(hipx - 30, hipy - 50)
        ctx.line_to(hipx + 34, hipy - 50)
        ctx.set_source_rgb(0.95, 1.0, 0.5)
        ctx.set_line_width(13)
        ctx.stroke()
        hx, hy = shx + 12 + 10 * lean, shy - 60
        ctx.arc(hx, hy, 40, 0, TAU)
        ctx.set_source_rgb(*skin)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        ctx.arc(hx + 19, hy - 1, 6 if d < 0 else 9, 0, TAU)              # eye, mouth
        ctx.set_source_rgb(*INK)
        ctx.fill()
        if d < 0:
            ctx.move_to(hx + 14, hy + 20)
            ctx.line_to(hx + 30, hy + 18)
            ctx.set_line_width(5)
            ctx.stroke()
        else:
            ctx.arc(hx + 22, hy + 20, 8, 0, TAU)
            ctx.fill()
        ctx.arc(hx, hy - 10, 44, math.pi, TAU)                           # hard hat
        ctx.close_path()
        ctx.set_source_rgb(1.0, 0.82, 0.15)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        ctx.move_to(hx - 46, hy - 10)
        ctx.line_to(hx + 64, hy - 10)
        ctx.set_line_width(11)
        ctx.stroke()
        # pushing arm (two-bone reach), fist, one straight finger
        wx, wy = tipx - 52, tipy
        ax, ay = shx + 4, shy + 18
        D = math.hypot(wx - ax, wy - ay)
        seg = max(74.0, D / 2 + 0.5)
        hgt = math.sqrt(max(0.0, seg * seg - D * D / 4))
        ex = (ax + wx) / 2 - hgt * (wy - ay) / max(D, 1) * 0.0
        ey = (ay + wy) / 2 + hgt
        limb([(ax, ay), (ex, ey), (wx - 8, wy)], 25, mix(vest, (1, 1, 1), 0.12))
        limb([(wx + 8, wy - 6), (tipx - 9, tipy)], 13, skin)
        ctx.arc(wx, wy, 21, 0, TAU)
        ctx.set_source_rgb(*skin)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        if push > 0 and d < 0:                                           # contact ticks
            for a in (-0.9, 0.0, 0.9):
                if a == 0.0:
                    continue
                ctx.move_to(tipx + 4 - 14 * math.cos(a), tipy + 26 * math.sin(a))
                ctx.line_to(tipx + 4 - 30 * math.cos(a), tipy + 52 * math.sin(a))
            ctx.set_source_rgb(*CREAM)
            ctx.set_line_width(6)
            ctx.stroke()

    # ------------------------------------------------------------ text
    QY = 392.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.50, self.T_TOTAL - 0.39)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            font.draw(ctx, self.QUESTION[0], HX, self.QY, self._fit(font, self.QUESTION, 820.0, 84.0), CREAM,
                      anchor="c", alpha=aq, stroke=INK, stroke_w=13, shadow=7)
        if d > 0.0:
            font.draw(ctx, self.WHY[0], HX, self.QY, self._fit(font, self.WHY, 820.0, 80.0), GOLD, anchor="c",
                      alpha=ramp(d, 0.0, 0.10) * self.tail(t), stroke=INK, stroke_w=12, shadow=6)

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0 + ((0.08 + 0.08 * k) * math.exp(-age / 0.08) if e > 0 and d < 0 else 0.0)
        col = mix(CREAM, GOLD, ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(250, 640)
        ctx.scale(pop, pop)
        font.draw(ctx, f"{n:,}", 0, 0, 170, col, anchor="c", alpha=ta, stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 66, 50, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 5)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=17, gain=0.5)
        scale = (0, 2, 4, 7, 9)
        for i, te in enumerate(self.ev_t):
            k = self.progress(te)
            if te > T_REVEAL - 0.3:
                continue
            deg = int(i * 0.45)                                          # the note climbs with the swings
            au.place(fx, au.marimba(au.hz(self.ROOT + 12 + 12 * (deg // 5) + scale[deg % 5]), 0.35), te,
                     0.16 + 0.10 * k, -0.35)
            au.place(fx, au.boom(rng, 0.25, 180.0, 90.0), te, 0.10 + 0.12 * k, -0.3)
            tn = self.ev_t[i + 1] if i + 1 < len(self.ev_t) else T_REVEAL
            half = 0.5 * (tn - te)
            wh = au.swept_noise(rng, max(0.16, half), 250 + 250 * k, 700 + 1100 * k)      # air rush to the right
            wh = wh * np.hanning(len(wh))
            au.place(fx, wh, te + 0.1 * half, 0.05 + 0.30 * k ** 1.5, 0.3)
            au.place(fx, au.glide(190 + 60 * rng.random(), 150, 0.3, decay=0.16, harm=0.95), te + half,
                     0.05 + 0.11 * k, 0.1)                                # cable groans at the far turn
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.0, 90.0, 40.0), T, 0.34)
        au.place(fx, au.noise(rng, 0.5, 2500, 11000) * np.exp(-np.arange(int(0.5 * sr)) / sr / 0.10), T, 0.5)
        for j in range(34):                                              # glass tinkles
            td = T + 0.02 + 0.8 * rng.random() ** 1.4
            au.place(fx, au.bell(2200 + 3800 * rng.random(), 0.25), td, 0.05 + 0.06 * rng.random(), rng.uniform(-0.2, 0.8))
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + off), 1.0), T + 0.05 + 0.04 * j, 0.13, 0.2 * (j - 2))
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (3.0 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "One Finger vs a 3-Ton Wrecking Ball… When Does It Hit?"
        desc = (
            "Comment your number before the ball gets there \U0001F447\n"
            "One push is 50 N (about 11 lbf) for two seconds, and the first one swings this 3,000 kg (6,600 lb) ball "
            "only about 5 cm (2 in). The trick is timing: the ball hangs on a 25 m (82 ft) cable and takes about 10 "
            "seconds per swing, and every push lands just as it starts to move away. The swings add up. This is "
            "resonance, the same way you get a playground swing going. The simulation lets each swing lose 1% to "
            "friction, and the glass stands 91 cm (3 ft) from the resting ball. In this model the pane is very "
            "fragile and counts as broken at the first touch. Playback is a time-lapse.\n"
            "Made by Predixel: my favorite part is the worker having to back away from their own pushes. I coded the "
            "pendulum and drew every frame in Python, no filmed footage.\n"
            "New How Many? every day.\n"
            "#physics #simulation #satisfying")
        pinned = "Under or over 50 pushes? \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt
        return dict(
            title=title, description=desc,
            tags=["wrecking ball", "resonance", "pendulum", "one finger", "how many pushes", "physics",
                  "physics simulation", "prediction", "satisfying", "glass break", "simulation", "made with code"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon, nothing that could be mistaken for real "
                                              "people, places or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                f"solid steel ball 3,000 kg at 7,850 kg/m3, radius {R:.3f} m, on a 25 m cable (point pendulum)",
                "one push = constant 50 N for 2 s, starting as the ball turns at the worker's side",
                "each full swing keeps 99% of its size (assumed air and cable losses)",
                "glass 0.91 m beyond the ball's resting edge, modeled as very fragile: it counts as broken at the first touch",
                f"contact after {T_HIT:.0f} s of real time, shown as a time-lapse",
            ],
        )
