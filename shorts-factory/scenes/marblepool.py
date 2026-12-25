"""MARBLE POOL (SCALE family, new object): how many marbles to fill a swimming pool?

Glass marbles pour into an empty above-ground pool in escalating batches. The counter climbs, a person stands beside
the pool for scale, and the water-blue tiled pool fills from the floor only near the end. The pool reaches its rim
at the reveal.

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * marble: 16 mm glass marble, a sphere of diameter 0.016 m -> volume 2.14 mL;
  * pool: 25 m x 3 m x 2 m inside, so 150 cubic metres of space;
  * random close packing: spheres fill about 64% of the space they are poured into;
  * marbles needed = ceil(150 m3 x 0.64 / 2.14 mL) = 44.8 million (exact value in ANSWER).
  * the fill level is honest too: h = N x marble volume / (0.64 x 25 m x 3 m), so the pool is full at ANSWER.
The seed only changes cosmetics (marble colors, drop positions). Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, hex_rgb, darken, lighten
from engine.scale import ScaleScene

# ---------------------------------------------------------------------- physics
D_M = 0.016                 # m, glass marble
V_M = math.pi / 6 * D_M ** 3
PACK = 0.64                 # random close packing of spheres
PL, PW, PD = 25.0, 3.0, 2.0  # m, pool length, width, depth (inside)
POOL_VOL = PL * PW * PD
ANSWER = int(math.ceil(POOL_VOL * PACK / V_M))

# ---------------------------------------------------------------------- look / layout (metres)
WALL = 0.14
CELL = 0.04
R_DRAW = 0.0185
DROP_Y = 2.85
DROP_T = 0.7
COLORS = [hex_rgb(c) for c in ("#E63946", "#F4A261", "#2A9D8F", "#457B9D", "#E9C46A", "#8E5BD0", "#F28482",
                               "#94D2BD", "#FFFFFF", "#1D3557")]
CONCRETE = hex_rgb("#C5CAD2")
TILE = hex_rgb("#2B8FD6")
PERSON_X = PW / 2 + 0.9


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def draw_person(ctx, x):
    ctx.save()
    ctx.translate(x, 0)
    ctx.set_source_rgb(0.16, 0.19, 0.27)
    for lx in (-0.11, 0.03):
        ctx.rectangle(lx, 0.0, 0.10, 0.86)
    ctx.fill()
    g = cairo.LinearGradient(-0.22, 0, 0.22, 0)
    g.add_color_stop_rgb(0, 0.95, 0.55, 0.20)
    g.add_color_stop_rgb(1, 0.70, 0.30, 0.10)
    ctx.set_source(g)
    ctx.move_to(-0.21, 0.84)
    ctx.line_to(0.21, 0.84)
    ctx.line_to(0.23, 1.43)
    ctx.curve_to(0.1, 1.48, -0.1, 1.48, -0.23, 1.43)
    ctx.close_path()
    ctx.fill()
    ctx.set_line_width(0.09)
    ctx.set_source_rgb(0.80, 0.45, 0.15)
    ctx.move_to(-0.24, 1.40)
    ctx.line_to(-0.30, 0.92)
    ctx.move_to(0.24, 1.40)
    ctx.line_to(0.30, 1.00)
    ctx.stroke()
    ctx.set_source_rgb(0.88, 0.70, 0.55)
    ctx.arc(0.0, 1.60, 0.12, 0, TAU)
    ctx.fill()
    ctx.set_source_rgb(0.20, 0.14, 0.10)
    ctx.arc(0.0, 1.65, 0.12, 0.1, math.pi - 0.1)
    ctx.fill()
    ctx.restore()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY MARBLES", "TO FILL THIS POOL?")
    UNIT = ("MARBLE", "MARBLES")
    WHY = ("Each marble is 2.1 mL", f"150 m3 x 64% = {ANSWER / 1e6:.1f} million")
    ROOT = 45
    S0, DRIFT = 240.0, 0.012      # the pool is about a quarter of the frame height from frame 0
    INTRO_ZOOM = 0.04
    GY = 1480.0
    AX = 480.0

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        rng = np.random.default_rng(seed * 11 + 5)
        self.ncol = int(round(PW / CELL))
        self.nrow = int(round(PD / CELL))
        self.cell_col = rng.integers(0, len(COLORS), (self.ncol, self.nrow))
        self.drop_col = rng.integers(0, len(COLORS), 4000)
        self.stats = self.base_drama(marble_diameter_mm=16, marble_ml=round(V_M * 1e6, 3), pool_m3=POOL_VOL,
                                     packing=PACK, answer_marbles=ANSWER)

    # ------------------------------------------------------------ state over time
    def level(self, t):
        """Fill height in metres: honest, marble volume over packed area."""
        return min(PD, self.count_f(t) * V_M / (PACK * PL * PW))

    def world_height(self, t):
        return 3.0

    # ------------------------------------------------------------ drawing
    def draw_ground(self, ctx, t, s):
        gy = self.GY
        g = cairo.LinearGradient(0, gy, 0, self.H)
        g.add_color_stop_rgb(0, 0.66, 0.68, 0.72)
        g.add_color_stop_rgb(1, 0.40, 0.42, 0.46)
        ctx.set_source(g)
        ctx.rectangle(0, gy, self.W, self.H - gy)
        ctx.fill()
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.rectangle(0, gy, self.W, 2)
        ctx.fill()

    def draw_world(self, ctx, t, s, res):
        h = self.level(t)
        ctx.save()
        self.world_ctx(ctx, s)
        # reference person beside the pool
        draw_person(ctx, PERSON_X)
        # concrete shell (above ground, sits on the deck)
        ctx.set_source_rgb(*darken(CONCRETE, 0.85))
        ctx.rectangle(-PW / 2 - WALL, -0.10, PW + 2 * WALL, 0.10)
        ctx.fill()
        ctx.rectangle(-PW / 2 - WALL, 0, WALL, PD + 0.10)
        ctx.rectangle(PW / 2, 0, WALL, PD + 0.10)
        g = cairo.LinearGradient(-PW / 2 - WALL, 0, PW / 2 + WALL, 0)
        g.add_color_stop_rgb(0, *lighten(CONCRETE, 0.10))
        g.add_color_stop_rgb(0.5, *CONCRETE)
        g.add_color_stop_rgb(1, *darken(CONCRETE, 0.7))
        ctx.set_source(g)
        ctx.fill()
        # tiled interior (blue), then the marble fill
        g = cairo.LinearGradient(0, 0, 0, PD)
        g.add_color_stop_rgb(0, *lighten(TILE, 0.30))
        g.add_color_stop_rgb(1, *TILE)
        ctx.set_source(g)
        ctx.rectangle(-PW / 2, 0, PW, PD)
        ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.22)
        ctx.set_line_width(0.012)
        for k in range(1, 12):
            y = PD * k / 12
            ctx.move_to(-PW / 2, y)
            ctx.line_to(PW / 2, y)
        ctx.stroke()
        if h > 0.002:
            for c in range(self.ncol):
                x = -PW / 2 + (c + 0.5) * CELL
                for r in range(self.nrow):
                    y = (r + 0.5) * CELL
                    if y - CELL / 2 >= h:
                        break
                    ctx.set_source_rgb(*COLORS[self.cell_col[c, r]])
                    ctx.arc(x, y, R_DRAW, 0, TAU)
                    ctx.fill()
            g = cairo.LinearGradient(0, 0, 0, h)
            g.add_color_stop_rgba(0, 0, 0, 0, 0.0)
            g.add_color_stop_rgba(1, 0.05, 0.10, 0.20, 0.30)
            ctx.set_source(g)
            ctx.rectangle(-PW / 2, 0, PW, h)
            ctx.fill()
        # marbles in the air: each batch drops from above and lands on the fill
        e = self.event_index(t)
        for ei in (e, e - 1):
            if ei < 1 or ei >= len(self.ev_t) - 1:
                continue
            age = t - self.ev_t[ei]
            if age < 0 or age > DROP_T:
                continue
            n_new = self.ev_c[ei] - self.ev_c[ei - 1]
            n_drop = min(9, 2 + int(2.5 * math.log10(n_new + 1)))
            land = self.level(self.ev_t[ei])
            p = clamp(age / DROP_T)
            for j in range(n_drop):
                hx = hash1(ei * 31 + j, 1.0)
                x = (hx - 0.5) * (PW - 0.3)
                y = land + 0.04 + (DROP_Y - land - 0.04) * (1 - p) ** 2
                ctx.set_source_rgb(*COLORS[self.drop_col[(ei * 37 + j) % len(self.drop_col)]])
                ctx.arc(x + 0.06 * hash1(j, ei), y, R_DRAW, 0, TAU)
                ctx.fill()
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """A glassy clatter: a few quick clicks per batch, pitch rising with the build."""
        f0 = 2300.0 * 2 ** (0.8 * k) * (1 + 0.05 * hash1(i, 3.0))
        n_new = self.ev_c[i] - self.ev_c[i - 1]
        out = []
        for j in range(min(4, 1 + n_new)):
            out.append((au.tick(f0 * (1 + 0.12 * j), 0.03), 0.12 + 0.03 * k, 0.6 * (hash1(i, j + 2) - 0.5),
                        0.03 * j))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        thud = au.glide(120.0, 55.0, 0.6, decay=0.25, harm=0.3)
        au.place(fx, thud, T, 0.45, 0.0)
        for j, m_ in enumerate((69, 74, 78, 81)):
            au.place(fx, au.bell(au.hz(m_), 1.6), T + 0.45 + 0.05 * j, 0.10)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Marbles to Fill a Pool? \U0001F535"
        assert len(title) <= 60
        return dict(
            title=title,
            description=(
                "Over or under 10 million marbles? Comment your guess \U0001F447\n"
                "Glass marbles pour into an empty swimming pool in bigger and bigger batches. The counter shows every "
                "marble poured in, and the pool reaches the rim only at the end.\n"
                "The physics: a 16 mm marble holds 2.1 mL. The pool is 25 m x 3 m x 2 m, so it holds 150 cubic metres. "
                "Randomly poured spheres fill only about 64% of any space, and the rest is gaps between them.\n"
                "Made by Predixel: I picked the marble, the pool and the packing rule. A coded 2D animation of a physics "
                "calculation. No footage, samples or stock media.\n"
                "#simulation #satisfying #physics"),
            tags=["marbles", "how many marbles", "fill a pool", "swimming pool", "marble pool", "scale",
                  "physics simulation", "exponential growth", "prediction", "satisfying", "made with code",
                  "simulation", "physics"],
            pinned_comment="Over or under 10 million marbles? \U0001F447 Exact number gets a ✅",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of glass marbles and a cartoon person; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
