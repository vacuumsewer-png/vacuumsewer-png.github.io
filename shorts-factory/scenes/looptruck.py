"""LOOP TRUCK (TRIES family, loop the loop): how high must an ice cream truck start to loop and keep its scoops?

Side view at an evening fair. An empty ice cream truck with three loose scoops in the cone on its roof rolls, engine off,
down a steep ramp into a 40 ft loop. The start goes up 10 ft per try. Try 1 and 2 fall off the loop (try 2 starts level
with the top of the loop). Try 3 gets around and the scoops rain down. Try 4 loses the top one. Try 5 keeps all three.

Physics (constants stated here and in the description, nothing is tuned):
  * rigid truck on two axles following the track, no engine, no brakes: mass 3,500 kg, wheelbase 3.2 m, center of mass
    1.15 m above the track, body 5.2 x 2.5 m (the turning energy of the body is included);
  * track: 72 deg ramp, 7 m radius bend, 2 m flat, loop radius 20 ft (6.10 m), so the loop is 40 ft tall;
  * losses: rolling resistance 0.012 x track force, air drag with Cd 0.7 and 5.2 m2;
  * the truck leaves the track when the track would have to pull on it (track force reaches zero). After that it is a
    free rigid body bouncing inside the circle (restitution 0.2, friction 0.4);
  * scoops are loose: centers 2.15, 2.57 and 2.99 m above the center of mass. A scoop leaves when the cone would have to
    pull on it (apparent gravity along the cone reaches zero), then it is a free projectile. A tiny hop that lands
    back on its seat, less than 0.25 m to the side, stays on. They ride closer to the
    middle of the loop than the truck does, so they need more speed than the truck to stay pinned;
  * start height = height of the wheels above the ground, raised in 10 ft steps.
The wheel spin energy (about 1%), the cone's weight and ice cream stickiness are left out. Deterministic, the seed changes
nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G, FT = 9.81, 0.3048
R = 20 * FT
WB, HC, BL, BH = 3.2, 1.15, 5.2, 2.5
M, K2 = 3500.0, (BL ** 2 + BH ** 2) / 12
CRR, CDA, RHO = 0.012, 0.7 * 5.2, 1.2
ANG, RB, FLAT = math.radians(72), 7.0, 2.0
DS = 0.01
TRIES = (30, 40, 50, 60, 70)
SEAT = 0.25                                 # a hop that lands this close to the seat stays on, m
UPS = (2.15, 2.57, 2.99)                    # scoop centers above the center of mass, m
SKIP = (0.80, 0.10, 0.10, 0.10, 0.0)        # try 1 is cut in with the truck already rolling
AFTER = 0.55                               # shown after the main impact
HZ = 240

S = 44.0                                   # px per metre
GY = 1480.0
LX = 332.0                                 # loop bottom on screen, the track is mirrored: ramp on the right
HX = 520.0
MINT = (hex_rgb("#D6FFF0"), hex_rgb("#5FD9B8"), hex_rgb("#1F8C78"))
STEEL = (hex_rgb("#F4F7FF"), hex_rgb("#9FB0CC"), hex_rgb("#4A5878"))
SCOOPS = (hex_rgb("#7A4A2E"), hex_rgb("#A8E6A1"), hex_rgb("#FF5C74"))
RED = hex_rgb("#FF4B3E")


def track(h_top):
    n1 = int(((h_top - RB * (1 - math.cos(ANG))) / math.sin(ANG) + WB) / DS)
    n2, n3, n4, n5 = int(RB * ANG / DS), int(FLAT / DS), int(TAU * R / DS), int(30 / DS)
    th = np.concatenate([np.full(n1, -ANG), np.linspace(-ANG, 0, n2), np.zeros(n3), np.linspace(0, TAU, n4),
                         np.full(n5, TAU)])
    x = np.concatenate([[0], np.cumsum(np.cos(th)) * DS])[:-1]
    y = np.concatenate([[0], np.cumsum(np.sin(th)) * DS])[:-1]
    j = n1 + n2 + n3
    return x - x[j], y - y[j], n1, j


def smooth(a):
    k = np.hanning(41)
    return np.convolve(np.pad(a, 20, mode="edge"), k / k.sum(), "valid")


def simulate(h_ft, dt=5e-4, tail=2.6):
    """One run. Returns arrays at HZ (t, cx, cy, th, v, load in g, s) and events."""
    h = h_ft * FT
    x, y, n1, j = track(h)
    w = int(WB / 2 / DS)
    ix = np.arange(w, len(x) - w)
    th = np.unwrap(np.arctan2(y[ix + w] - y[ix - w], x[ix + w] - x[ix - w]))
    my = (y[ix + w] + y[ix - w]) / 2
    cx = (x[ix + w] + x[ix - w]) / 2 - HC * np.sin(th)
    cy = my + HC * np.cos(th)
    d = lambda a: np.gradient(a, DS)
    ax_, ay_, at_ = smooth(d(cx)), smooth(d(cy)), smooth(d(th))
    bx_, by_ = smooth(d(ax_)), smooth(d(ay_))
    gg = ax_ ** 2 + ay_ ** 2 + K2 * at_ ** 2
    dg = d(gg)
    s = float(np.argmin(np.abs(my[:n1] - h))) * DS
    v = t = N = 0.0
    out, every, n = [], round(1 / HZ / dt), 0
    ev = dict(h=h_ft, off=None, top=None, min_load=9.0, impacts=[])
    while True:                                                     # on the track
        i = int(s / DS)
        if i >= len(ix) - 2:
            break
        q = math.hypot(ax_[i], ay_[i])
        f = (-M * G * ay_[i] - 0.5 * RHO * CDA * (q * v) * abs(q * v) * q - CRR * max(N, 0.0) * np.sign(v)
             - 0.5 * M * dg[i] * v * v)
        a = f / (M * gg[i])
        N = M * ((bx_[i] * v * v + ax_[i] * a) * -math.sin(th[i]) + (by_[i] * v * v + ay_[i] * a + G) * math.cos(th[i]))
        if n % every == 0:
            out.append((t, cx[i], cy[i], th[i], q * v, N / M / G, s))
        if 0.5 < th[i] < TAU - 0.3:
            ev["min_load"] = min(ev["min_load"], N / M / G)
            if ev["top"] is None and th[i] >= math.pi:
                ev["top"] = (t, q * v)
            if N <= 0 or v < 0:
                ev["off"] = (t, math.degrees(th[i]), q * v)
                break
        v += a * dt
        s += v * dt
        t += dt
        n += 1
    if ev["off"]:                                                   # free rigid body inside the circle
        p = np.array([cx[i], cy[i]])
        vel = np.array([ax_[i], ay_[i]]) * v
        om, an = at_[i] * v, th[i]
        pts = np.array([(-1.6, -1.15), (1.6, -1.15), (-2.6, -0.7), (2.6, -0.7), (-2.5, 1.35), (2.5, 1.35)])
        c0 = np.array([0.0, R])
        t_off = t
        while t < t_off + 6.0:
            vel = vel + np.array([0, -G]) * dt
            p = p + vel * dt
            an += om * dt
            c, sn = math.cos(an), math.sin(an)
            for q_ in pts:
                r = np.array([q_[0] * c - q_[1] * sn, q_[0] * sn + q_[1] * c])
                e = p + r - c0
                dist = math.hypot(*e)
                if dist > R:
                    nn = -e / dist
                    tt = np.array([-nn[1], nn[0]])
                    vp = vel + om * np.array([-r[1], r[0]])
                    vn = vp @ nn
                    if vn < 0:
                        rn, rt = r[0] * nn[1] - r[1] * nn[0], r[0] * tt[1] - r[1] * tt[0]
                        jn = -(1 + (0.2 if vn < -0.5 else 0.0)) * vn / (1 + rn * rn / K2)
                        jt = clamp(-(vp @ tt) / (1 + rt * rt / K2), -0.4 * jn, 0.4 * jn)
                        vel = vel + jn * nn + jt * tt
                        om += (jn * rn + jt * rt) / K2
                        if vn < -1.5 and t > t_off + 0.15:
                            ev["impacts"].append((t, -vn, float((p + r)[0]), float((p + r)[1])))
                    p = p + nn * (dist - R) * 0.5
            if n % every == 0:
                out.append((t, p[0], p[1], an, math.hypot(*vel), 0.0, s))
            t += dt
            n += 1
    return np.array(out), ev


def scoop_drops(a, e):
    """For each scoop: None if it stays on, else (run time it leaves, free path at HZ, where it hits the truck or None).

    A scoop lifts when the apparent gravity along the cone reaches zero and then flies free. If it comes straight back
    down onto its seat (less than SEAT to the side) it has only hopped and stays. A scoop cannot stay above a lost one."""
    t, th = a[:, 0], a[:, 3]
    t_end = e["off"][0] if e["off"] else 1e9
    out = []
    for up in UPS:
        x, y = a[:, 1] - up * np.sin(th), a[:, 2] + up * np.cos(th)
        vx, vy = np.gradient(x, t), np.gradient(y, t)
        n = np.gradient(vx, t) * -np.sin(th) + (np.gradient(vy, t) + G) * np.cos(th)
        bad = np.where((n <= 0) & (th > 1.0) & (th < TAU - 1.0) & (t < t_end - 0.02))[0]
        if e["off"]:
            bad = np.append(bad, int(np.searchsorted(t, t_end)) - 3)
        lost, free_until = None, -1.0
        for k in bad:
            if t[k] < free_until:
                continue
            p, v, path, back, hit = np.array([x[k], y[k]]), np.array([vx[k], vy[k]]), [], None, None
            while math.hypot(p[0], p[1] - R) < R - 0.25 or len(path) < 3:
                path.append(p.copy())
                v = v + np.array([0, -G]) / HZ
                p = p + v / HZ
                q = t[k] + len(path) / HZ
                an, X0, Y0 = (float(np.interp(q, t, c)) for c in (th, x, y))
                dx, dy = p[0] - X0, p[1] - Y0
                if len(path) > 4 and q < t_end and -dx * math.sin(an) + dy * math.cos(an) <= 0:
                    if back is None:
                        back = abs(dx * math.cos(an) + dy * math.sin(an)) < SEAT
                    if back:
                        free_until = q
                        break
                cx, cy = (float(np.interp(q, t, a[:, c])) for c in (1, 2))
                lat = (p[0] - cx) * math.cos(an) + (p[1] - cy) * math.sin(an)
                high = -(p[0] - cx) * math.sin(an) + (p[1] - cy) * math.cos(an)
                top = float(np.interp(lat, (-2.6, 1.65, 2.05, 2.6), (1.35, 1.35, 0.20, 0.05)))   # roof, windshield, hood
                if len(path) > 30 and abs(lat) < BL / 2 and -HC < high < top + 0.25:
                    hit = (lat, min(high, top - 0.04))                    # it lands on the truck itself
                    break
            if not back:
                lost = (float(t[k]), np.array(path), hit)
                break
        out.append(lost)
    for m in (1, 2):
        if out[m - 1] and not out[m]:
            raise ValueError("a scoop left from under another one")
    return out


def keeps(h_ft):
    a, e = simulate(h_ft)
    return e["off"] is None and all(d is None for d in scoop_drops(a, e))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=TRIES[-1])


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


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def X(m):
    return LX - m * S


def Y(m):
    return GY - m * S


def ramp_xy(h):
    """Track point on the straight ramp at height h (m)."""
    h0 = RB * (1 - math.cos(ANG))
    return -(FLAT + RB * math.sin(ANG) + (h - h0) / math.tan(ANG)), h


class Scene(ScaleScene):
    QUESTION = ("HOW HIGH TO LOOP", "AND KEEP THE SCOOPS?")
    WHY = ("UPSIDE DOWN,", "ONLY SPEED HOLDS THEM IN")
    ROOT = 45
    XFADE = (0.36, 0.05)
    EQ = ((50, -14.0), (120, -9.0), (250, -4.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        self.runs, self.evs = [], []
        for h in TRIES:
            a, e = simulate(h)
            self.runs.append(a)
            self.evs.append(e)
        self.drops = [scoop_drops(a, e) for a, e in zip(self.runs, self.evs)]
        lost = [sum(q is not None for q in d) for d in self.drops]
        assert [e["off"] is None for e in self.evs] == [False, False, True, True, True], self.evs
        assert lost[0] == lost[1] == 3 and lost[3] >= 1 and lost[4] == 0, lost
        lo, hi = 60.0, 70.0                                         # exact threshold, for the notes
        for _ in range(9):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if keeps(mid) else (mid, hi)
        self.exact, self.lost = hi, lost
        self.t0, self.cut, t = [], [], 0.0
        for i, e in enumerate(self.evs[:-1]):                       # t0 = video time of run time 0
            self.t0.append(t - SKIP[i])
            splat = [q[0] + len(q[1]) / HZ + (0.55 if q[2] else 0) for q in self.drops[i] if q]
            e["splat"] = splat
            if e["off"]:
                big = max(e["impacts"][:12], key=lambda q: q[1])
                e["hit"] = big
                last = big[0] + AFTER
            else:
                e["hit"] = None
                last = max(splat) + 0.45
            t = self.t0[i] + last
            self.cut.append(t)
        self.t0.append(t - SKIP[-1])
        a = self.runs[-1]
        past = float(a[np.searchsorted(a[:, 3], math.radians(235)), 0])
        self.T_REV = round((self.t0[-1] + past) * 30) / 30
        self.T_TOTAL = round((self.T_REV + 1.45) * 30) / 30
        self.cut.append(self.T_TOTAL + 1)
        super().__init__(seed, TRIES[-1])
        self.top_mph = self.evs[-1]["top"][1] / 0.44704
        ts = np.arange(0, self.T_TOTAL + 0.5, 1 / 60)               # smoothed camera focus
        px = np.array([self.pose(t)[:2] for t in ts])
        k = np.hanning(55)
        k /= k.sum()
        self.cam = np.stack([np.convolve(np.pad(px[:, c], 27, mode="edge"), k, "valid") for c in (0, 1)], 1)
        falls = [round(self.t0[i] + e["off"][0], 2) for i, e in enumerate(self.evs[:2])]
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner=f"{TRIES[-1]} ft", answer=TRIES[-1], reveal_s=self.T_REV,
            tries_ft=list(TRIES), exact_threshold_ft=round(self.exact, 2), loop_ft=40, scoops_lost=lost,
            scoop_leaves_s=[[round(self.t0[i] + q[0], 2) for q in d if q] for i, d in enumerate(self.drops)],
            leaves_track_deg=[round(e["off"][1], 1) for e in self.evs[:2]],
            speed_leaving_mph=[round(e["off"][2] / 0.44704, 1) for e in self.evs[:2]],
            top_speed_mph=round(self.top_mph, 2), min_load_g_final=round(self.evs[-1]["min_load"], 4),
            max_load_g=[round(float(a[:, 5].max()), 2) for a in self.runs],
            falls_at_s=falls, impacts_at_s=[round(self.t0[i] + e["hit"][0], 2) for i, e in enumerate(self.evs[:2])],
            cuts_at_s=[round(c, 2) for c in self.cut[:-1]],
            note="answer = first 10 ft step whose run keeps the track force and all three scoop forces above zero all the way "
                 "around, or any lifted scoop lands back within 0.25 m of its seat")

    # ------------------------------------------------------------ timeline
    def which(self, t):
        for i, c in enumerate(self.cut):
            if t < c:
                return i
        return len(self.cut) - 1

    def pose(self, t, i=None):
        """x, y (m), heading, speed, load g, distance rolled, run index, run time"""
        i = self.which(t) if i is None else i
        a = self.runs[i]
        u = t - self.t0[i]
        q = clamp(u, 0, a[-1, 0])
        v = [float(np.interp(q, a[:, 0], a[:, c])) for c in range(1, 7)]
        return (*v, i, u)

    def flex(self, t):
        """(angle around the loop, outward push of the band in m) under the truck."""
        x, y, th, v, load, s, i, u = self.pose(t)
        if load <= 0 or x < -4 or th < 0.05:
            return 0.0, 0.0
        return th, 0.045 * load * clamp(th / 0.3) * clamp((TAU - th) / 0.3)

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        font = res["font"]
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        i = self.which(t)
        zoom = 1.05 + 0.05 * k + 0.30 * (1 - ease_out(clamp(t / 0.8), 2))
        j = min(len(self.cam) - 1, t * 60)
        j0 = int(j)
        fx, fy = lerp(self.cam[j0], self.cam[min(j0 + 1, len(self.cam) - 1)], j - j0)
        cx, cy = X(fx), Y(fy)
        shake = 0.0
        for m, e in enumerate(self.evs[:2]):
            q = t - self.t0[m] - e["hit"][0]
            if 0 <= q < 0.8 and t < self.cut[m] + 0.4:
                shake = 15 * math.exp(-q / 0.13)
        shake += 0.45 * max(0.0, self.pose(t)[4] - 1.5)
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 61), cy + shake * math.cos(t * 47))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_back(ctx, t, k)
        self.draw_ramp(ctx, t, i, font)
        self.draw_loop(ctx, t)
        q = t - (self.cut[i - 1] if i else -9)
        if i and q < 0.22:                                          # the wreck fades as the next run is already rolling
            self.draw_truck(ctx, self.pose(t, i - 1), i - 1, font, t, 1 - q / 0.22)
        self.draw_truck(ctx, self.pose(t), i, font, t, 1.0 if not i else clamp(q / 0.10))
        self.draw_splats(ctx, t, font)
        self.draw_fx(ctx, t, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, X(0), Y(2 * R), 800, (1.0, 0.95, 0.8), 0.45 * a)
                ctx.restore()
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d, i)

    def draw_back(self, ctx, t, k):
        ctx.set_source(lin(0, 0, 0, GY, ((0, mix(hex_rgb("#16407A"), hex_rgb("#1B1446"), k)),
                                         (0.55, mix(hex_rgb("#3F8FC4"), hex_rgb("#5A3A8C"), k)),
                                         (1, mix(hex_rgb("#FFD9A0"), hex_rgb("#FF8A5C"), k)))))
        ctx.rectangle(-300, -300, W + 600, GY + 310)
        ctx.fill()
        for q in range(40):                                         # stars come out
            h1, h2 = (q * 0.618034) % 1, (q * 0.754877) % 1
            ell(ctx, 1080 * h1, 60 + 760 * h2, 2.2, 2.2)
            ctx.set_source_rgba(1, 1, 1, k * (0.4 + 0.4 * math.sin(t * 3 + q)))
            ctx.fill()
        wx, wy, wr = 800.0, 1215.0, 165.0                           # ferris wheel, far away
        col = mix(hex_rgb("#5A86B0"), hex_rgb("#4A2F78"), k)
        ctx.set_source_rgb(*col)
        ctx.set_line_width(7)
        for sx in (-70, 70):
            ctx.move_to(wx, wy)
            ctx.line_to(wx + sx, GY - 20)
        ctx.stroke()
        ell(ctx, wx, wy, wr, wr)
        ctx.set_line_width(6)
        ctx.stroke()
        for q in range(12):
            a = q * TAU / 12 + 0.12 * t
            ctx.move_to(wx, wy)
            ctx.line_to(wx + wr * math.cos(a), wy + wr * math.sin(a))
            ctx.set_source_rgb(*col)
            ctx.set_line_width(2.5)
            ctx.stroke()
            ell(ctx, wx + wr * math.cos(a), wy + wr * math.sin(a), 11, 11)
            ctx.set_source_rgb(*mix(col, (hex_rgb("#FFD75A"), hex_rgb("#7FF0D0"), hex_rgb("#FF8A6A"))[q % 3], 0.35 + 0.5 * k))
            ctx.fill()
        for q in range(9):                                          # tents
            x0 = -140 + q * 150
            hh = 90 + 45 * ((q * 0.618) % 1)
            for m in range(4):
                ctx.move_to(x0 + 70, GY - 26 - hh)
                ctx.line_to(x0 + m * 35, GY - 48)
                ctx.line_to(x0 + (m + 1) * 35, GY - 48)
                ctx.close_path()
                c = hex_rgb("#F3EAD6") if m % 2 else (hex_rgb("#3AA6A0"), hex_rgb("#E0703A"), hex_rgb("#3D6FC0"))[q % 3]
                ctx.set_source_rgb(*mix(c, hex_rgb("#3A2560"), 0.25 + 0.35 * k))
                ctx.fill()
                ctx.rectangle(x0 + m * 35, GY - 48, 35.5, 50)
                ctx.set_source_rgb(*mix(c, hex_rgb("#2A1A4C"), 0.38 + 0.35 * k))
                ctx.fill()
        ctx.set_source(lin(0, GY, 0, H, ((0, mix(hex_rgb("#4E9A5A"), hex_rgb("#3A5A58"), k)),
                                         (0.35, mix(hex_rgb("#2F7048"), hex_rgb("#223C48"), k)),
                                         (1, hex_rgb("#101C2C")))))
        ctx.rectangle(-300, GY, W + 600, H - GY + 300)
        ctx.fill()
        for q in range(60):                                         # grass tufts
            h1, h2 = (q * 0.618034) % 1, (q * 0.754877) % 1
            x, y = -80 + 1240 * h1, GY + 30 + 400 * h2
            for m in (-1, 0, 1):
                ctx.move_to(x, y)
                ctx.line_to(x + m * 7, y - 12 - 8 * h2)
            ctx.set_source_rgba(0.75, 1, 0.7, 0.16)
            ctx.set_line_width(3)
            ctx.stroke()
        for row, y0 in ((0, GY + 150),):                            # string lights in the foreground
            ctx.move_to(-60, y0)
            for q in range(7):
                ctx.curve_to(-60 + q * 200 + 60, y0 + 46, -60 + q * 200 + 140, y0 + 46, -60 + (q + 1) * 200, y0)
            ctx.set_source_rgba(0, 0, 0, 0.5)
            ctx.set_line_width(4)
            ctx.stroke()
            for q in range(7):
                ctx.rectangle(-64 + q * 200, y0 - 6, 8, 120)
                ctx.set_source_rgb(*hex_rgb("#1C2438"))
                ctx.fill()
                for m in range(1, 6):
                    u = m / 6
                    x, y = -60 + (q + u) * 200, y0 + 46 * 3 * u * (1 - u) + 8
                    c = (hex_rgb("#FFD75A"), hex_rgb("#7FF0D0"), hex_rgb("#FF8A6A"))[(q * 5 + m) % 3]
                    on = 0.6 + 0.4 * math.sin(t * 6 + m + q)
                    ell(ctx, x, y, 8, 10)
                    ctx.set_source_rgb(*mix(c, INK, 0.45 * (1 - on)))
                    ctx.fill()
                    ctx.save()
                    ctx.set_operator(cairo.OPERATOR_ADD)
                    glow(ctx, x, y, 34, c, 0.35 * on)
                    ctx.restore()

    def band(self, ctx, path, w):
        for ww, c in ((w + 8, INK), (w, STEEL[2]), (w * 0.62, MINT[1]), (w * 0.2, MINT[0])):
            path()
            ctx.set_source_rgb(*c)
            ctx.set_line_width(ww)
            ctx.stroke()

    def ramp_top(self, t, i):
        """Built height of the ramp in feet: the next section slides on while the wreck settles."""
        h = TRIES[i]
        if i + 1 < len(TRIES):
            h = lerp(h, TRIES[i + 1], ease_out(clamp((t - self.cut[i] + 0.34) / 0.30), 2))
        return h

    def draw_ramp(self, ctx, t, i, font):
        top = self.ramp_top(t, i) * FT + 1.7
        x1, y1 = ramp_xy(top)
        off = 6.0                                                   # the band is drawn under the wheels
        # scaffold
        ctx.set_source_rgba(*hex_rgb("#22304E"), 0.95)
        ctx.set_line_width(7)
        xb = X(x1) + 34
        for x in (X(x1) + 8, xb + 44):
            ctx.move_to(x, Y(y1) + (8 if x < xb else 60))
            ctx.line_to(x, GY)
        y = GY
        while y - 88 > Y(y1) + 40:
            ctx.move_to(X(x1) + 8, y)
            ctx.line_to(xb + 44, y - 88)
            ctx.move_to(X(x1) + 8, y - 88)
            ctx.line_to(xb + 44, y - 88)
            y -= 88
        ctx.stroke()
        for h in (5.5, 9.0, 12.5, 16.0):
            if h < top - 1:
                x, yy = ramp_xy(h)
                ctx.move_to(X(x), Y(yy))
                ctx.line_to(X(x1) + 8, Y(yy))
        ctx.stroke()

        def path():
            ctx.move_to(X(x1) + off, Y(y1) + 3)
            xs, ys = ramp_xy(RB * (1 - math.cos(ANG)))
            ctx.line_to(X(xs) + off, Y(ys) + 3)
            for q in range(1, 25):
                a = ANG * (1 - q / 24)
                ctx.line_to(X(-FLAT - RB * math.sin(a)) + off * math.sin(a), Y(RB * (1 - math.cos(a))) + off * math.cos(a))
            ctx.line_to(X(0), GY + off)
            ctx.line_to(X(20), GY + off)
        self.band(ctx, path, 13)
        # loop height line across to the ramp
        yl = Y(2 * R)
        ctx.set_dash([16, 12])
        ctx.move_to(X(0) + 40, yl - 7)
        ctx.line_to(X(ramp_xy(2 * R)[0]) - 8, yl - 7)
        ctx.set_source_rgba(1, 1, 1, 0.75)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.set_dash([])
        font.draw(ctx, "LOOP 40 FT", X(0) + 120, yl - 22, 36, CREAM, anchor="l", stroke=INK, stroke_w=7)
        # failed starts stay marked on the ramp
        for m in range(i):
            x, yy = ramp_xy(TRIES[m] * FT)
            px, py = X(x) + 34, Y(yy)
            for w, c in ((13, INK), (7, RED)):
                for sg in (-1, 1):
                    ctx.move_to(px - 11, py - 11 * sg)
                    ctx.line_to(px + 11, py + 11 * sg)
                ctx.set_source_rgb(*c)
                ctx.set_line_width(w)
                ctx.stroke()

    def draw_loop(self, ctx, t):
        for sg in (-1, 1):                                          # side towers
            xa = X(0) + sg * (R * S + 16)
            for dx in (0, 0):
                ctx.move_to(xa, Y(R * 1.25))
                ctx.line_to(xa + 0, GY)
            ctx.move_to(xa, Y(R * 1.0))
            ctx.line_to(xa - sg * 110, GY)
        ctx.set_source_rgba(*hex_rgb("#22304E"), 0.95)
        ctx.set_line_width(9)
        ctx.stroke()
        a0, push = self.flex(t)

        def path():
            for q in range(121):
                a = q * TAU / 120
                dd = (a - a0 + math.pi) % TAU - math.pi
                r = R * S + 7 + push * S * math.exp(-(dd / 0.45) ** 2)
                (ctx.line_to if q else ctx.move_to)(X(0) - r * math.sin(a), Y(R) + r * math.cos(a))
        self.band(ctx, path, 13)
        for q in range(24):                                         # bulbs around the loop
            a = q * TAU / 24
            dd = (a - a0 + math.pi) % TAU - math.pi
            r = R * S + 7 + push * S * math.exp(-(dd / 0.45) ** 2)
            on = (q + int(t * 7)) % 3 == 0
            ell(ctx, X(0) - r * math.sin(a), Y(R) + r * math.cos(a), 5, 5)
            ctx.set_source_rgb(*(GOLD if on else hex_rgb("#8A6A2A")))
            ctx.fill()

    def draw_splats(self, ctx, t, font):
        for i, n, (tl, pth, hit) in [(i, n, q) for i, d in enumerate(self.drops) for n, q in enumerate(d) if q]:
            u = t - self.t0[i] - tl
            if u < 0 or i > self.which(t):
                continue
            c = SCOOPS[n]
            k = int(u * HZ)
            if k < len(pth):
                p = pth[k]
                ell(ctx, X(p[0]), Y(p[1]), 0.42 * S, 0.40 * S)
                ctx.set_source_rgb(*c)
                ctx.fill_preserve()
                ink(ctx, 3.5)
                if n == 2:                                          # the cherry goes with the top scoop
                    ell(ctx, X(p[0]) + 6, Y(p[1]) - 0.44 * S, 0.15 * S, 0.15 * S)
                    ctx.set_source_rgb(*hex_rgb("#C8102E"))
                    ctx.fill_preserve()
                    ink(ctx, 2.5)
                continue
            if hit:
                continue
            p = pth[-1]
            q = u - len(pth) / HZ
            a = math.atan2(p[1] - R, p[0])
            ctx.save()
            ctx.translate(X(math.cos(a) * R), Y(R + math.sin(a) * R))
            ctx.rotate(math.atan2(math.cos(a), -math.sin(a)))
            g = ease_out(clamp(q / 0.12), 2)
            self.blob(ctx, c, g, math.sin(a) > 0)
            ctx.restore()

    @staticmethod
    def blob(ctx, c, g, flip, z=S):
        """A splat, drawn at the origin with z px (or units) per metre, stretched along x."""
        blobs = ((-0.62, 0.20, 0.10), (-0.34, 0.30, 0.20), (0.0, 0.38, 0.30), (0.36, 0.28, 0.18), (0.66, 0.18, 0.09))
        for grow, col in ((3.0 / S, INK), (0.0, c)):
            for dx, w, hh in blobs:
                ell(ctx, dx * z * g, 0, (w * g + grow) * z, (hh + grow) * z)
                ctx.set_source_rgb(*col)
                ctx.fill()
        ell(ctx, -0.08 * z, (-0.16 if flip else 0.16) * z, 0.12 * z, 0.05 * z)
        ctx.set_source_rgba(1, 1, 1, 0.45)
        ctx.fill()

    # ------------------------------------------------------------ truck: local metres, faces left, y down, origin = CM
    def draw_truck(self, ctx, pose, i, font, t, alpha):
        x, y, th, v, load, s, _, u = pose
        if alpha <= 0:
            return
        n = 0                                                       # scoops still on the cone
        while n < 3 and not (self.drops[i][n] and u >= self.drops[i][n][0]):
            n += 1
        x0, x1 = -BL / 2, BL / 2
        roof, floor = -1.35, 0.72
        lw = 3.4 / S
        ctx.push_group()
        ctx.save()
        ctx.translate(X(x), Y(y))
        ctx.rotate(th)
        ctx.scale(S, S)
        a0, push = self.flex(t) if i == self.which(t) else (0, 0)
        ctx.translate(0, push * 0.8 + 0.012 * math.sin(t * 70) * min(1, v / 8))
        sq = 1 - 0.018 * clamp(load - 1, 0, 6)                      # springs squash under the g load
        ctx.translate(0, HC)
        ctx.scale(1, sq)
        ctx.translate(0, -HC)
        # cone and scoops on the roof
        sway = 0.10 * math.sin(t * 9) * min(1, v / 12)
        ctx.save()
        ctx.translate(0.0, roof)
        ctx.rotate(sway * 0.5)
        ctx.move_to(-0.16, 0.02)
        ctx.line_to(0.16, 0.02)
        ctx.line_to(0.46, -0.72)
        ctx.line_to(-0.46, -0.72)
        ctx.close_path()
        ctx.set_source(lin(-0.4, 0, 0.4, 0, ((0, hex_rgb("#FFD08A")), (1, hex_rgb("#C07A30")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for m in range(1, 4):
            yy = -0.18 * m
            ctx.move_to(-0.16 - 0.07 * m, yy)
            ctx.line_to(0.16 + 0.07 * m - 0.1, yy - 0.18)
        ctx.set_source_rgba(0.45, 0.24, 0.05, 0.7)
        ctx.set_line_width(lw * 0.7)
        ctx.stroke()
        for m in range(n):
            yy = -(UPS[m] + roof)
            sx = sway * 0.35 * m
            c = SCOOPS[m]
            ell(ctx, sx, yy, 0.50 - 0.02 * m, 0.40)
            ctx.set_source(rad(sx, yy, 0.55, ((0, mix(c, (1, 1, 1), 0.35)), (0.6, c), (1, mix(c, INK, 0.25))), -0.15, -0.15))
            ctx.fill_preserve()
            ink(ctx, lw)
        if n == 3:
            sx, yy = sway * 0.35 * (n - 1), -(UPS[n - 1] + roof) - 0.44
            ell(ctx, sx, yy, 0.15, 0.15)
            ctx.set_source_rgb(*hex_rgb("#C8102E"))
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
        ctx.restore()
        # body: box with a sloped nose on the left
        def body():
            ctx.move_to(x0, floor)
            ctx.line_to(x0, -0.05)
            ctx.line_to(x0 + 0.55, -0.20)
            ctx.line_to(x0 + 0.95, roof + 0.12)
            ctx.curve_to(x0 + 1.0, roof, x0 + 1.1, roof, x0 + 1.2, roof)
            ctx.line_to(x1 - 0.15, roof)
            ctx.curve_to(x1, roof, x1, roof, x1, roof + 0.15)
            ctx.line_to(x1, floor)
            ctx.close_path()
        body()
        ctx.set_source(lin(0, roof, 0, floor, ((0, hex_rgb("#FFFFFF")), (0.55, hex_rgb("#FFF3DC")), (1, hex_rgb("#E3CDA8")))))
        ctx.fill()
        ctx.save()
        body()
        ctx.clip()
        ctx.rectangle(x0, 0.22, BL, 0.6)
        ctx.set_source(lin(0, 0.22, 0, 0.75, ((0, MINT[1]), (1, MINT[2]))))
        ctx.fill()
        ctx.restore()
        body()
        ink(ctx, lw * 1.2)
        ctx.move_to(x0 + 0.66, -0.22)                               # windshield side
        ctx.line_to(x0 + 0.98, roof + 0.25)
        ctx.line_to(x0 + 1.55, roof + 0.25)
        ctx.line_to(x0 + 1.55, -0.22)
        ctx.close_path()
        ctx.set_source(lin(x0, roof, x0 + 1.5, 0, ((0, hex_rgb("#E9FAFF")), (1, hex_rgb("#4C8FC4")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        wx0, wx1 = x0 + 2.05, x1 - 0.55                             # serving window and awning
        ctx.rectangle(wx0, -0.78, wx1 - wx0, 0.66)
        ctx.set_source_rgb(*hex_rgb("#3B2A4A"))
        ctx.fill_preserve()
        ink(ctx, lw)
        for m in range(8):
            q0 = lerp(wx0 - 0.12, wx1 + 0.12, m / 8)
            q1 = lerp(wx0 - 0.12, wx1 + 0.12, (m + 1) / 8)
            ctx.move_to(q0, -1.10)
            ctx.line_to(q1, -1.10)
            ctx.line_to(q1, -0.72)
            ctx.arc((q0 + q1) / 2, -0.72, (q1 - q0) / 2, 0, math.pi)
            ctx.close_path()
            ctx.set_source_rgb(*(hex_rgb("#FF6B4A") if m % 2 else (1, 1, 1)))
            ctx.fill_preserve()
            ink(ctx, lw * 0.6)
        font.draw(ctx, "ICE CREAM", 0.0, 0.56, 0.43, CREAM, anchor="c", stroke=INK, stroke_w=0.10)
        ell(ctx, x0 + 0.08, 0.10, 0.10, 0.16)                       # headlight
        ctx.set_source_rgb(1, 0.95, 0.6)
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ctx.rectangle(x0 - 0.10, 0.52, 0.5, 0.22)                   # bumper
        ctx.set_source_rgb(*STEEL[1])
        ctx.fill_preserve()
        ink(ctx, lw)
        for m, (px, py, r) in enumerate(((x1 - 0.35, 0.02, 0.5), (x0 + 1.8, 0.05, -0.4), (x1 - 0.5, -1.16, 0.2),
                                         (x0 + 0.42, 0.16, 0.9))[:i]):   # one patch per crash
            for q in (0.785, -0.785):
                ctx.save()
                ctx.translate(px, py)
                ctx.rotate(r + q)
                ctx.rectangle(-0.32, -0.09, 0.64, 0.18)
                ctx.set_source_rgb(*hex_rgb("#E8B27C"))
                ctx.fill_preserve()
                ink(ctx, lw * 0.7)
                ctx.restore()
        for m, q in enumerate(self.drops[i]):                       # a scoop that landed on the truck rides along
            if q and q[2] and u >= q[0] + len(q[1]) / HZ:
                ctx.save()
                ctx.translate(-q[2][0], -q[2][1])
                if q[2][0] > 1.65:                                  # flat against the windshield
                    ctx.rotate(-1.24)
                    ctx.scale(0.62, 0.62)
                self.blob(ctx, SCOOPS[m], ease_out(clamp((u - q[0] - len(q[1]) / HZ) / 0.12), 2), True, 1.0)
                ctx.restore()
        for wx in (-WB / 2, WB / 2):                                # wheels touch the track at y = HC
            r = 0.46
            ell(ctx, wx, HC - r, r + 0.08, r + 0.08)
            ctx.set_source_rgb(*hex_rgb("#20303A"))
            ctx.fill()
            ell(ctx, wx, HC - r, r, r)
            ctx.set_source_rgb(*hex_rgb("#24262E"))
            ctx.fill_preserve()
            ink(ctx, lw)
            ell(ctx, wx, HC - r, r * 0.55, r * 0.55)
            ctx.set_source_rgb(*STEEL[0])
            ctx.fill()
            for m in range(5):
                a = -s / r + m * TAU / 5
                ell(ctx, wx + 0.15 * math.cos(a), HC - r + 0.15 * math.sin(a), 0.05, 0.05)
                ctx.set_source_rgb(*INK)
                ctx.fill()
        ctx.restore()
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(alpha)

    def draw_fx(self, ctx, t, d):
        x, y, th, v, load, s, i, u = self.pose(t)
        if load > 1.8 and v > 5:                                    # sparks where the track takes the load
            for q in range(10):
                h1 = ((q * 0.618 + int(t * 30) * 0.37) % 1)
                a = th - 0.10 - 0.25 * h1
                r = R - 0.1 - 1.3 * h1 * ((q * 0.754) % 1)
                if th > 0.1:
                    px, py = X(r * math.sin(a)), Y(R - r * math.cos(a))
                else:
                    px, py = X(x) + 60 + 70 * h1, Y(0) - 40 * h1 * ((q * 0.754) % 1)
                ell(ctx, px, py, 3.5, 3.5)
                ctx.set_source_rgba(1, 0.85, 0.4, clamp((load - 1.8) / 3))
                ctx.fill()
        for m, e in enumerate(self.evs[:2]):                        # dust and stars at the crash
            q = t - self.t0[m] - e["hit"][0]
            if 0 <= q < 0.9:
                hx_, hy_ = X(e["hit"][2]), Y(e["hit"][3])
                uu = q / 0.9
                for z in range(14):
                    a = z * TAU / 14 + m
                    h1 = (z * 0.618) % 1
                    rr = (50 + 150 * h1) * ease_out(uu, 2)
                    ell(ctx, hx_ + rr * math.cos(a), hy_ - 20 + rr * 0.6 * math.sin(a), 20 + 40 * uu, 16 + 32 * uu)
                    ctx.set_source_rgba(0.95, 0.92, 0.86, 0.5 * (1 - uu))
                    ctx.fill()
                for z in range(8):
                    a = -math.pi * (z + 0.5) / 8
                    rr = 60 + 330 * ease_out(uu, 2)
                    ell(ctx, hx_ + rr * math.cos(a), hy_ + rr * math.sin(a) + 260 * uu * uu, 7, 7)
                    ctx.set_source_rgba(1, 0.85, 0.35, 1 - uu)
                    ctx.fill()
        if d > 0:                                                   # sprinkles from the top of the loop
            for z in range(70):
                h1, h2 = (z * 0.618034) % 1, (z * 0.754877) % 1
                a = TAU * h1
                px = X(0) + (90 + 620 * h2) * ease_out(clamp(d / 0.8), 2) * math.cos(a)
                py = Y(2 * R) + (60 + 380 * h2) * ease_out(clamp(d / 0.8), 2) * math.sin(a) + 260 * d * d
                ctx.move_to(px, py)
                ctx.line_to(px + 14 * math.cos(z + 6 * d), py + 14 * math.sin(z + 6 * d))
                ctx.set_source_rgb(*(SCOOPS + (MINT[1], GOLD))[z % 5])
                ctx.set_line_width(7)
                ctx.stroke()

    # ------------------------------------------------------------ text
    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.34, self.T_TOTAL - 0.14)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            for m, line in enumerate(self.QUESTION):
                font.draw(ctx, line, HX, 236 + 100 * m, 92, (CREAM, GOLD)[m], anchor="c", alpha=aq, stroke=INK,
                          stroke_w=14, shadow=7)
        if d > 0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            ctx.save()
            ctx.translate(HX, 290)
            ctx.scale(sc, sc)
            for m, line in enumerate(self.WHY):
                font.draw(ctx, line, 0, -54 + 100 * m, 84, (CREAM, GOLD)[m], anchor="c", alpha=a, stroke=INK, stroke_w=13,
                          shadow=6)
            ctx.restore()

    def draw_count(self, ctx, font, t, d, i):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        age = t - (self.cut[i - 1] if i else -9)
        pop = 1 + 0.22 * math.exp(-age / 0.12)
        col = mix(CREAM, hex_rgb("#FFC23D"), i / 5)
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(HX, 494)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{TRIES[i]} FT", 0, 0, 130, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, f"TRY {i + 1}", 0, 58, 44, CREAM, anchor="c", alpha=ta, stroke=INK, stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 9)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=29, gain=0.5)
        tt = np.arange(n) / sr
        ps = [self.pose(q) for q in np.arange(0, self.dur, 1 / 60)]  # wheels roar with speed and track load
        tq = np.arange(len(ps)) / 60
        v = np.interp(tt, tq, [p[3] for p in ps])
        load = np.interp(tt, tq, [clamp(p[4], 0, 6) for p in ps])
        roll = au.noise(rng, self.dur, 160, 1400)[:n] * np.clip(load, 0, 5) ** 0.5 * (v / 18) ** 1.5
        hum = np.sin(TAU * np.cumsum(90 + 16 * v) / sr) + 0.5 * np.sin(TAU * 2 * np.cumsum(90 + 16 * v) / sr)
        fx[:n] += (0.030 * roll + 0.014 * hum * np.clip(load, 0, 3) / 3 * (v / 18))[:, None]
        chime = (0, 7, 4, 9, 7, 12, 9, 7)                            # own little chime figure, a note every 0.24 s
        q, z = 0.0, 0
        while q < self.T_REV - 0.5:
            if self.pose(q)[4] > 0:
                au.place(fx, au.marimba(au.hz(self.ROOT + 31 + chime[z % 8]), 0.35), q, 0.15, 0.3)
            q += 0.24
            z += 1
        hits = np.zeros((n + tail, 2))
        duck, marks = np.ones(n + tail), []
        for i, e in enumerate(self.evs[:-1]):
            k = 0.6 + 0.12 * i
            for tl, pth, _ in [q for q in self.drops[i] if q]:          # pop off the cone, whistle, splat
                to, ts = self.t0[i] + tl, self.t0[i] + tl + len(pth) / HZ
                au.place(fx, au.glide(300, 900, 0.12, decay=0.06), to, 0.14)
                au.place(fx, au.glide(1100 + 90 * i, 360, max(0.25, ts - to), harm=0.25), to, 0.07, -0.2)
                au.place(hits, au.noise(rng, 0.2, 300, 2200) * np.exp(-np.arange(int(0.2 * sr)) / sr / 0.045), ts, 0.5, -0.3)
                au.place(hits, au.boom(rng, 0.25, 190, 90), ts, 0.32, -0.3)
                marks.append(ts)
            if e["hit"]:
                th = self.t0[i] + e["hit"][0]
                marks.append(th)
                au.place(hits, au.boom(rng, 0.7, 150, 50), th, 0.85 * k)
                au.place(hits, au.noise(rng, 0.35, 900, 6000) * np.exp(-np.arange(int(0.35 * sr)) / sr / 0.07), th, 0.45 * k)
                for m, f in enumerate((523, 811, 1240)):
                    au.place(hits, au.bell(f, 0.6), th + 0.03 * m, 0.10 * k, 0.4 * (m - 1))
                for im in e["impacts"][:12]:
                    if im[1] > 2.5 and abs(im[0] - e["hit"][0]) > 0.08 and self.t0[i] + im[0] < self.cut[i]:
                        au.place(hits, au.boom(rng, 0.3, 180, 80), self.t0[i] + im[0], 0.25)
            for m in range(4):                                       # the ramp section ratchets up
                au.place(fx, au.tick(1300 + 160 * m), self.cut[i] - 0.32 + 0.075 * m, 0.22, 0.6)
        for i in range(len(TRIES)):                                  # the truck bangs into the loop, and drops in at the top
            a = self.runs[i]
            tb = self.t0[i] + float(a[np.searchsorted(a[:, 3], 0.12), 0])
            au.place(hits, au.boom(rng, 0.4, 170, 70), tb, 0.45 + 0.12 * i, -0.1)
            au.place(hits, au.noise(rng, 0.12, 1200, 6000) * np.exp(-np.arange(int(0.12 * sr)) / sr / 0.03), tb,
                     0.35 + 0.10 * i, -0.1)
            marks.append(tb)
            if i:
                au.place(hits, au.boom(rng, 0.3, 200, 100), self.cut[i - 1], 0.35, 0.5)
                marks.append(self.cut[i - 1])
        for m in marks:                                              # a short dip so each hit stands out
            i0, i1, i2 = int((m - 0.12) * sr), int(m * sr), int((m + 0.25) * sr)
            if i0 > 0 and i2 < len(duck):
                duck[i0:i1] = np.minimum(duck[i0:i1], 0.25 + 0.75 * np.cos(np.linspace(0, np.pi / 2, i1 - i0)) ** 2)
                duck[i1:i2] = np.minimum(duck[i1:i2], np.linspace(0.25, 1.0, i2 - i1))
        T = self.T_REV
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.17, 0.2 * (j - 2))
        for j, off in enumerate((12, 16, 19, 24, 19, 24)):
            au.place(fx, au.bell(au.hz(self.ROOT + 24 + off), 0.7), T + 0.15 + 0.13 * j, 0.10, 0.2)
        mix_ = (au.reverb(fx, rng, decay=1.0, wet=0.12) + 1.5 * bed) * duck[:, None] + au.reverb(hits, rng, decay=0.5, wet=0.06)
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (2.6 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "The Truck Makes the Loop\u2026 But Can It Keep the Scoops? \U0001F366"
        desc = (
            "How many feet up does it need to start? Comment your number \U0001F447\n"
            "The loop is 40 ft tall, so is rolling down from 40 ft enough? The truck still has "
            "to be moving at the top. The scoops are even fussier: they sit closer to the middle of the loop, so they need "
            "more speed than the truck does. I could have tied them down, but then nobody would worry about them.\n"
            "Rules: nobody is on board, the engine is off, the scoops are loose, and the start goes up 10 ft per try. The "
            "first try that gets around with all three scoops is the answer. The "
            "cone is refilled after every try, and a scoop that lands on the truck still counts as lost. Every try is a "
            "full run of the same model, and the first one opens with the truck already rolling.\n"
            "Model: 3,500 kg (7,700 lb) truck, 3.2 m wheelbase, center of mass 1.15 m above the track, a 72 degree ramp, "
            "loop radius 20 ft, rolling resistance 0.012, air drag with Cd 0.7 and 5.2 m\u00b2. A scoop lifts off "
            "when nothing presses it into the cone, and it is lost unless it drops straight back onto its spot. Height is measured at the wheels. The weight of the cone, the spin of the "
            "wheels and the stickiness of ice cream are left out, and scoops do not bump each other.\n"
            "Made by Predixel: a coded simulation. The fair, the truck and the chimes are drawn and synthesized from "
            "plain math, with no footage, samples or stock media.\n"
            "#simulation #physics #icecream")
        pinned = "Which flavor was the bravest: chocolate, pistachio or strawberry? \U0001F366"
        for txt in (title, desc, pinned):
            assert ";" not in txt and "70" not in txt.replace("7,700", "") and "60" not in txt
        assert len(title) <= 62
        return dict(
            title=title, description=desc,
            tags=["ice cream truck", "loop the loop", "how high", "physics", "physics simulation", "prediction",
                  "stunt", "satisfying", "made with code", "simulation", "gravity"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon simulation, nothing realistic.",
            answer=TRIES[-1], seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "3,500 kg ice cream truck, wheelbase 3.2 m, center of mass 1.15 m above the track, body 5.2 x 2.5 m",
                "72 deg ramp, 7 m bend radius, 2 m flat, loop radius 20 ft = 6.10 m (40 ft tall), smooth track",
                "rolling resistance 0.012 x track force, drag Cd 0.7 x 5.2 m2, air 1.2 kg/m3",
                "truck leaves the track when total track force reaches zero, then free rigid body in the circle "
                "(restitution 0.2, friction 0.4)",
                f"scoop centers {UPS} m above the center of mass, each lifts when the cone stops pressing on it and is lost unless it lands back within 0.25 m of its seat",
                f"exact threshold {self.exact:.2f} ft, first 10 ft step that works = {TRIES[-1]} ft",
                "wheel spin energy and cone weight left out, ice cream stickiness left out",
            ],
        )
