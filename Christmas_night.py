import time

import numpy as np

COLS, ROWS = 128, 64
CELL_W, CELL_H = 8, 12
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
FPS = 30
CHARS = " .,:;-~=+*oxO#%@"

TREE_X = 0.45 * WIDTH
TREE_TOP = 0.19 * HEIGHT
TREE_BOTTOM = 0.82 * HEIGHT
TREE_WIDTH = 0.22 * WIDTH
TIERS = 5
HORIZON = 0.80 * HEIGHT
GIFTS_Y = 0.925 * HEIGHT
SNOWMAN_X = 0.80 * WIDTH
SNOWMAN_Y = 0.93 * HEIGHT

# координаты центров клеток в пикселях
X = ((np.arange(COLS) + 0.5) * CELL_W)[None, :].astype(np.float32)
Y = ((np.arange(ROWS) + 0.5) * CELL_H)[:, None].astype(np.float32)

LIGHT_COLORS = np.array([(1.0, 0.20, 0.20), (1.0, 0.85, 0.20), (0.30, 0.60, 1.0),
                         (1.0, 0.40, 0.90), (0.90, 1.0, 1.0), (0.30, 1.0, 0.50)], np.float32)
BALL_COLORS = np.array([(0.95, 0.10, 0.10), (1.0, 0.75, 0.20),
                        (0.20, 0.45, 1.0), (0.90, 0.90, 0.95)], np.float32)
FIREWORK_COLORS = np.array([(1.0, 0.25, 0.20), (0.40, 0.80, 1.0), (1.0, 0.80, 0.30),
                            (0.30, 1.0, 0.90), (1.0, 0.50, 0.15), (0.80, 0.50, 1.0),
                            (0.60, 1.0, 0.40)], np.float32)

# смещение от центра ёлки, ширина, высота, цвет коробки, цвет ленты
GIFTS = [(-175, 92, 62, (0.85, 0.10, 0.12), (1.0, 0.80, 0.25)),
         (-92, 66, 84, (0.95, 0.72, 0.12), (0.85, 0.10, 0.12)),
         (25, 56, 44, (0.10, 0.68, 0.58), (0.90, 0.15, 0.20)),
         (95, 84, 56, (0.20, 0.38, 0.95), (0.95, 0.95, 1.0)),
         (178, 62, 72, (0.78, 0.20, 0.62), (1.0, 0.80, 0.25))]


def fill(img, mask, color, shade=1.0):
    shade = np.broadcast_to(shade, mask.shape)
    img[mask] = np.array(color, np.float32) * shade[mask][:, None]


def draw_sphere(img, cx, cy, radius, color):
    dx = (X - cx) / radius
    dy = (Y - cy) / radius
    d2 = dx * dx + dy * dy
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    light = np.clip(-0.5 * dx - 0.55 * dy + 0.65 * nz, 0, 1)
    fill(img, d2 < 1, color, 0.62 + 0.55 * light)


def draw_disc(img, cx, cy, radius, color):
    fill(img, (X - cx) ** 2 + (Y - cy) ** 2 < radius ** 2, color)


def add_shadow(img, x, y, rx, ry, strength, ground):
    d = ((X - x) / rx) ** 2 + ((Y - y) / ry) ** 2
    img *= (1 - strength * np.exp(-d) * ground)[..., None]


def tree_shape(y):
    # возвращает положение по высоте (0..1), положение внутри яруса и полуширину ёлки
    t = (y - TREE_TOP) / (TREE_BOTTOM - TREE_TOP)
    clipped = np.clip(t, 0, 1)
    tier = np.clip(np.floor(clipped * TIERS), 0, TIERS - 1)
    inside_tier = clipped * TIERS - tier
    half = TREE_WIDTH * (tier + 1.5) / (TIERS + 0.5) * (0.45 + 0.55 * inside_tier)
    half = half * np.clip(clipped * 9, 0, 1) ** 0.6 + 3 * np.sin(y * 0.35 + tier * 1.7)
    return t, inside_tier, half


def forest_profile(count, min_height, max_height, slope, seed):
    # высота леса для каждого пикселя по горизонтали
    rng = np.random.default_rng(seed)
    centers = np.linspace(-10, WIDTH + 10, count) + rng.uniform(-14, 14, count)
    heights = rng.uniform(min_height, max_height, count)
    x = np.arange(WIDTH)
    profile = np.zeros(WIDTH)
    for center, height in zip(centers, heights):
        tree = height * (1 - np.abs(x - center) * slope / height)
        tree -= 0.10 * height * ((tree / height * 4) % 1)
        profile = np.maximum(profile, tree)
    return np.maximum(profile, 0)


def splat(flat, x, y, color, power):
    # добавляет светящиеся точки, каждая делится между 4 ближайшими клетками
    x = np.asarray(x, np.float64) / CELL_W - 0.5
    y = np.asarray(y, np.float64) / CELL_H - 0.5
    count = len(x)
    color = np.broadcast_to(np.asarray(color, np.float32), (count, 3))
    power = np.broadcast_to(np.asarray(power, np.float32), (count,))
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            cx, cy = x0 + dx, y0 + dy
            ok = (cx >= 0) & (cx < COLS) & (cy >= 0) & (cy < ROWS)
            if not ok.any():
                continue
            weight = (wx * wy * power)[ok]
            index = cy[ok] * COLS + cx[ok]
            for channel in range(3):
                flat[:, channel] += np.bincount(index, weights=weight * color[ok, channel],
                                                minlength=ROWS * COLS)


class Burst:
    # салют: вращающийся шар из светящихся точек
    def __init__(self, start, x, y, rng):
        self.start, self.x, self.y = start, x, y
        self.color = FIREWORK_COLORS[rng.integers(len(FIREWORK_COLORS))]
        count = 300
        points = rng.normal(size=(count, 3))
        points /= np.linalg.norm(points, axis=1)[:, None]
        inside = rng.random(count) < 0.5
        points[inside] *= rng.random(inside.sum())[:, None] ** (1 / 3)
        self.points = points
        self.size = rng.uniform(60, 100)
        self.life = rng.uniform(2.4, 3.2)
        self.turn = rng.uniform(-1.5, 1.5)

    def alive(self, t):
        return t - self.start < self.life

    def fade(self, t):
        age = t - self.start
        fade = max(0.0, 1 - age / self.life) ** 1.2
        return fade * 1.6 if age < 0.18 else fade

    def radius(self, t):
        age = t - self.start
        grow = 1 - (1 - min(age / 0.9, 1)) ** 3
        return self.size * (0.12 + 0.88 * grow) + age * 4

    def project(self, t):
        # поворачиваем шар вокруг вертикальной оси, дальние точки слабее
        age = t - self.start
        angle = age * self.turn
        px, py, pz = self.points.T
        x = px * np.cos(angle) + pz * np.sin(angle)
        z = pz * np.cos(angle) - px * np.sin(angle)
        scale = self.radius(t) * (1 + 0.25 * z)
        screen_x = self.x + x * scale
        screen_y = self.y + py * scale + 10 * age * age
        brightness = 0.45 + 0.55 * (z * 0.5 + 0.5)
        return screen_x, screen_y, brightness


class Scene:
    def __init__(self, atlas, seed=7):
        self.rng = np.random.default_rng(seed)
        self.atlas = atlas
        self.t = 0.0
        self.spin = 0.0
        self.auto = True
        self.next_launch = 0.4
        self.bursts = []
        self.noise = self.rng.random((ROWS, COLS)).astype(np.float32)
        self.flicker = self.rng.random((ROWS, COLS)).astype(np.float32)
        self.make_background()
        self.make_decorations()
        self.make_snow()

    def make_background(self):
        rng = self.rng

        # небо и свечение вокруг ёлки
        top = np.array([0.02, 0.03, 0.12], np.float32)
        bottom = np.array([0.04, 0.08, 0.24], np.float32)
        blend = np.clip(Y / HORIZON, 0, 1) ** 1.6
        self.sky = np.zeros((ROWS, COLS, 3), np.float32)
        self.sky[:] = top + (bottom - top) * blend[..., None]
        glow = np.exp(-((X - TREE_X) ** 2 / (2 * 210 ** 2) + (Y - 0.62 * HEIGHT) ** 2 / (2 * 230 ** 2)))
        self.sky += glow[..., None] * np.array([0.20, 0.16, 0.05], np.float32)

        # звёзды, за ёлкой их не рисуем
        x = rng.uniform(0, WIDTH, 220)
        y = rng.uniform(0, 0.60 * HEIGHT, 220)
        half = tree_shape(y)[2]
        visible = np.abs(x - TREE_X) > half + 14
        self.star_x, self.star_y = x[visible], y[visible]
        self.star_phase = rng.uniform(0, 6.28, visible.sum())
        self.star_speed = rng.uniform(0.8, 2.5, visible.sum())

        # снежная земля
        self.ground_mask = np.broadcast_to(Y > HORIZON, (ROWS, COLS))
        shade = 0.82 + 0.12 * self.noise + 0.35 * np.clip((Y - HORIZON) / (HEIGHT - HORIZON), 0, 1)
        self.ground = np.zeros((ROWS, COLS, 3), np.float32)
        fill(self.ground, self.ground_mask, (0.10, 0.22, 0.52), shade)

        # два слоя леса: основание, высота по горизонтали, цвет, глубина
        self.forests = [(HORIZON - 4, forest_profile(26, 45, 95, 1.7, 3), (0.09, 0.22, 0.55), 0.3),
                        (HORIZON + 2, forest_profile(20, 28, 62, 1.6, 7), (0.13, 0.32, 0.75), 0.55)]

    def make_decorations(self):
        rng = self.rng
        height = TREE_BOTTOM - TREE_TOP

        # гирлянда по спирали и случайные огоньки
        s = np.linspace(0, 1, 130)
        self.light_y = np.concatenate([TREE_TOP + (0.10 + 0.86 * s) * height,
                                       TREE_TOP + rng.uniform(0.12, 0.97, 70) * height])
        self.light_angle = np.concatenate([s * 2 * np.pi * 5.5, rng.uniform(0, 2 * np.pi, 70)])
        self.light_radius = tree_shape(self.light_y)[2] * 0.93
        self.light_phase = rng.uniform(0, 6.28, 200)
        self.light_color = rng.integers(0, len(LIGHT_COLORS), 200)

        # шары
        self.ball_y = TREE_TOP + rng.uniform(0.22, 0.96, 24) * height
        self.ball_angle = rng.uniform(0, 2 * np.pi, 24)
        self.ball_radius = tree_shape(self.ball_y)[2] * 0.88
        self.ball_color = BALL_COLORS[rng.integers(0, len(BALL_COLORS), 24)]
        self.ball_phase = rng.uniform(0, 6.28, 24)

    def make_snow(self):
        rng = self.rng
        count = 480
        self.snow_x = rng.uniform(0, WIDTH, count)
        self.snow_y = rng.uniform(0, HEIGHT, count)
        self.snow_depth = rng.uniform(0.2, 1.0, count)
        self.snow_phase = rng.uniform(0, 6.28, count)

    def launch(self, x=None, y=None):
        rng = self.rng
        if x is None:
            if rng.random() < 0.5:
                x = rng.uniform(0.08, 0.30) * WIDTH
            else:
                x = rng.uniform(0.62, 0.92) * WIDTH
            y = rng.uniform(0.12, 0.42) * HEIGHT
        self.bursts.append(Burst(self.t, x, y, rng))
        if len(self.bursts) > 8:
            self.bursts.pop(0)

    def step(self, dt):
        self.t += dt
        self.spin += dt * 0.35

        # снег: чем ближе снежинка, тем быстрее она падает
        self.snow_y += (20 + 75 * self.snow_depth) * dt
        self.snow_x += (10 + 16 * self.snow_depth * np.sin(self.t * 0.7 + self.snow_phase)) * dt
        fallen = self.snow_y > HEIGHT
        self.snow_y[fallen] -= HEIGHT
        self.snow_x[fallen] = self.rng.uniform(0, WIDTH, fallen.sum())
        self.snow_x %= WIDTH

        if self.auto and self.t >= self.next_launch:
            self.launch()
            self.next_launch = self.t + self.rng.uniform(0.9, 2.0)
        self.bursts = [b for b in self.bursts if b.alive(self.t)]

        # часть символов меняется случайно
        changed = self.rng.random((ROWS, COLS)) < 0.02
        self.flicker[changed] = self.rng.random(changed.sum())

    def draw(self):
        # камера медленно покачивается, ближние предметы смещаются сильнее дальних
        cam = 16 * np.sin(self.t * 0.3)
        img = np.zeros((ROWS, COLS, 3), np.float32)

        self.draw_sky(img, -0.1 * cam)
        self.draw_forest(img, cam)
        np.copyto(img, self.ground, where=self.ground_mask[..., None])
        self.draw_shadows(img, -cam)
        self.draw_tree(img, -cam)
        self.draw_gifts(img, -1.1 * cam)
        self.draw_snowman(img, -1.2 * cam)
        self.draw_lights(img, -cam)
        self.draw_star(img, -cam)
        self.draw_sparkles(img)
        self.draw_fireworks(img, -0.15 * cam)
        self.draw_snow(img, cam)
        return self.to_image(img)

    def draw_sky(self, img, shift):
        img[:] = self.sky
        twinkle = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(self.t * self.star_speed + self.star_phase))
        splat(img.reshape(-1, 3), self.star_x + shift, self.star_y, (0.8, 0.9, 1.0), twinkle * 0.42)

    def draw_forest(self, img, cam):
        for base, profile, color, depth in self.forests:
            column = np.clip((X[0] + cam * depth).astype(int), 0, WIDTH - 1)
            top = base - profile[column]
            fill(img, Y > top[None, :], color, 0.75 + 0.35 * self.noise)

    def draw_shadows(self, img, shift):
        ground = self.ground_mask
        add_shadow(img, TREE_X + shift + 40, TREE_BOTTOM + 24, 190, 26, 0.55, ground)
        for offset, width, height, _, _ in GIFTS:
            add_shadow(img, TREE_X + offset + shift * 1.1 + width * 0.25, GIFTS_Y + 2,
                       width * 0.75, 10, 0.5, ground)
        add_shadow(img, SNOWMAN_X + shift * 1.2 + 25, SNOWMAN_Y + 2, 55, 12, 0.5, ground)

    def draw_tree(self, img, shift):
        t, inside_tier, half = tree_shape(Y)
        dx = X - TREE_X - shift
        inside = (t >= 0) & (t <= 1) & (np.abs(dx) < half)

        # положение вокруг ствола: слева -90 градусов, по центру 0, справа 90
        angle = np.arcsin(np.clip(dx / np.maximum(half, 1), -1, 1))
        needles = 0.5 + 0.5 * np.sin(7 * (angle + self.spin) + 2.5 * np.sin(0.7 * Y))
        # свет падает слева сверху, правая сторона в тени
        light = np.clip(-0.47 * np.sin(angle) + 0.21 + 0.61 * np.cos(angle), 0, 1)
        shade = ((0.62 + 0.50 * light) * (0.62 + 0.38 * inside_tier)
                 * (0.78 + 0.22 * needles) * (0.88 + 0.24 * self.noise))
        fill(img, inside, (0.15, 0.95, 0.30), shade)

        trunk = (np.abs(dx) < 13) & (Y >= TREE_BOTTOM) & (Y < TREE_BOTTOM + 34)
        fill(img, trunk, (0.35, 0.20, 0.08))

    def draw_gifts(self, img, shift):
        depth, slant = 16, 12
        for offset, width, height, box, ribbon in GIFTS:
            x = TREE_X + offset + shift
            top_y = GIFTS_Y - height

            front = (np.abs(X - x) < width / 2) & (Y > top_y) & (Y <= GIFTS_Y)
            fill(img, front, box, 0.78 + 0.30 * (X - (x - width / 2)) / width)

            # верхняя грань
            up = top_y - Y
            top = (up > 0) & (up <= depth) & (np.abs(X - x - slant * up / depth) < width / 2)
            fill(img, top, box, 1.25)

            # правая грань
            into = np.clip((X - (x + width / 2)) / slant, 0, 1)
            right = ((X > x + width / 2) & (X <= x + width / 2 + slant)
                     & (Y > top_y - into * depth) & (Y <= GIFTS_Y - into * depth))
            fill(img, right, box, 0.55)

            # лента и бант
            stripe = np.abs(X - x) < max(5, width * 0.09)
            band = np.abs(Y - (GIFTS_Y - height / 2)) < max(6, height * 0.09)
            fill(img, (front & (stripe | band)) | (top & (np.abs(X - x - slant * up / depth) < max(5, width * 0.09))),
                 ribbon, 0.95)
            bow = ((X - x) ** 2 / 11 ** 2 + (Y - (top_y - depth / 2 - 4)) ** 2 / 8 ** 2) < 1
            fill(img, bow, ribbon)

    def draw_snowman(self, img, shift):
        x = SNOWMAN_X + shift
        y = SNOWMAN_Y
        white = (0.92, 0.96, 1.0)
        dark = (0.02, 0.02, 0.05)
        red = (0.60, 0.10, 0.12)

        draw_sphere(img, x, y - 38, 38, white)
        draw_sphere(img, x, y - 93, 28, white)
        draw_sphere(img, x, y - 134, 20, white)
        fill(img, (np.abs(Y - (y - 116)) < 7) & (np.abs(X - x) < 24), (0.90, 0.12, 0.15))
        draw_disc(img, x - 8, y - 140, 5, dark)
        draw_disc(img, x + 8, y - 140, 5, dark)
        draw_disc(img, x + 14, y - 132, 5, (1.0, 0.50, 0.10))
        draw_disc(img, x, y - 100, 5, dark)
        draw_disc(img, x, y - 82, 5, dark)
        fill(img, (np.abs(X - x) < 15) & (Y > y - 176) & (Y < y - 154), red)
        fill(img, (np.abs(X - x) < 24) & (Y > y - 156) & (Y < y - 150), red)

    def draw_lights(self, img, shift):
        flat = img.reshape(-1, 3)
        t = self.t

        # огоньки вращаются вокруг ёлки, те что сзади не видно
        angle = self.light_angle + self.spin
        depth = np.cos(angle)
        show = depth > 0.05
        x = TREE_X + shift + self.light_radius * np.sin(angle)
        colors = LIGHT_COLORS[(self.light_color + int(t * 1.4)) % len(LIGHT_COLORS)]
        twinkle = 0.5 + 0.5 * np.sin(t * 3.0 + self.light_phase) ** 2
        power = twinkle * (0.5 + 0.5 * depth) * 2.2
        x, y, colors, power = x[show], self.light_y[show], colors[show], power[show]
        splat(flat, x, y, colors, power)
        for dx, dy in ((CELL_W, 0), (-CELL_W, 0), (0, CELL_H), (0, -CELL_H)):
            splat(flat, x + dx, y + dy, colors, power * 0.18)

        # шары с бликом
        angle = self.ball_angle + self.spin
        depth = np.cos(angle)
        show = depth > 0.1
        x = TREE_X + shift + self.ball_radius * np.sin(angle)
        power = (1.2 + 0.3 * np.sin(t * 1.3 + self.ball_phase)) * (0.5 + 0.5 * depth)
        x, y, colors, power = x[show], self.ball_y[show], self.ball_color[show], power[show]
        splat(flat, x, y, colors, power)
        splat(flat, x - CELL_W * 0.35, y - CELL_H * 0.35, (1.0, 1.0, 1.0), power * 0.4)

    def draw_star(self, img, shift):
        # звезда поворачивается вокруг вертикальной оси
        turn = self.t * 1.1
        squeeze = 0.3 + 0.7 * abs(np.cos(turn))
        dx = X - TREE_X - shift
        dy = Y - (TREE_TOP + 4)
        r = np.hypot(dx / squeeze, dy)
        angle = np.arctan2(dy, dx / squeeze) + np.pi / 2
        outline = 34 * (0.42 + 0.58 * np.abs(np.cos(2.5 * angle)) ** 1.6)
        fill(img, r < outline, (1.0, 0.82, 0.28), 0.75 + 0.25 * squeeze)

        pulse = 0.8 + 0.2 * np.sin(self.t * 2.0)
        glow = pulse * 0.55 * np.exp(-(dx ** 2 + dy ** 2) / (2 * 42 ** 2))
        img += glow[..., None] * np.array([1.0, 0.80, 0.30], np.float32)

    def draw_sparkles(self, img):
        # блестки на снегу
        count = 40
        splat(img.reshape(-1, 3), self.rng.uniform(0, WIDTH, count),
              self.rng.uniform(HORIZON, HEIGHT, count),
              (0.7, 0.85, 1.0), self.rng.uniform(0.2, 0.6, count))

    def draw_fireworks(self, img, shift):
        flat = img.reshape(-1, 3)
        for burst in self.bursts:
            x, y, brightness = burst.project(self.t)
            fade = burst.fade(self.t)
            flicker = 0.55 + 0.45 * self.rng.random(len(x))
            splat(flat, x + shift, y, burst.color, fade * brightness * flicker * 1.8)

            age = self.t - burst.start
            d2 = (X - burst.x - shift) ** 2 + (Y - burst.y - 5 * age * age) ** 2
            glow = fade * 0.22 * np.exp(-d2 / (2 * (0.5 * burst.radius(self.t) + 12) ** 2))
            img += glow[..., None] * burst.color

    def draw_snow(self, img, cam):
        flat = img.reshape(-1, 3)
        depth = self.snow_depth
        x = (self.snow_x - cam * depth) % WIDTH
        power = 0.12 + 0.45 * depth
        splat(flat, x, self.snow_y, (0.9, 0.95, 1.0), power)

        # близкие снежинки крупнее
        near = depth > 0.8
        for dx, dy in ((CELL_W, 0), (-CELL_W, 0), (0, CELL_H), (0, -CELL_H)):
            splat(flat, x[near] + dx, self.snow_y[near] + dy, (0.9, 0.95, 1.0), power[near] * 0.2)

    def to_image(self, img):
        # яркость клетки выбирает символ, цвет клетки красит его
        brightness = np.clip(img.max(axis=2), 0, 1)
        jitter = (self.flicker - 0.5) * 1.5 * np.clip(brightness * 1.6, 0, 1)
        index = np.clip(brightness * 0.95 * (len(CHARS) - 1) + jitter, 0, len(CHARS) - 1).astype(np.intp)
        color = np.clip(img * 1.12, 0, 1) * 255
        glyphs = self.atlas[index] + 0.09
        pixels = glyphs[..., None] * color[:, :, None, None, :]
        pixels = pixels.transpose(0, 2, 1, 3, 4).reshape(HEIGHT, WIDTH, 3)
        return np.clip(pixels, 0, 255).astype(np.uint8)


def build_atlas(pygame):
    # рисуем каждый символ в клетку CELL_W x CELL_H
    pygame.font.init()
    names = "consolas,dejavusansmono,liberationmono,couriernew,monospace"
    font = pygame.font.SysFont(names, 10, bold=True)
    for size in range(8, 32):
        bigger = pygame.font.SysFont(names, size, bold=True)
        if bigger.size("M")[0] > CELL_W:
            break
        font = bigger
    atlas = np.zeros((len(CHARS), CELL_H, CELL_W), np.float32)
    for i, char in enumerate(CHARS):
        if char == " ":
            continue
        glyph = font.render(char, True, (255, 255, 255))
        cell = pygame.Surface((CELL_W, CELL_H))
        cell.fill((0, 0, 0))
        cell.blit(glyph, ((CELL_W - glyph.get_width()) // 2, (CELL_H - glyph.get_height()) // 2))
        atlas[i] = pygame.surfarray.array3d(cell)[:, :, 0].T / 255
    return atlas ** 0.8


def main():
    import pygame
    pygame.init()
    atlas = build_atlas(pygame)
    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED | pygame.RESIZABLE)
    except pygame.error:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Winter Night")

    scene = Scene(atlas)
    clock = pygame.time.Clock()
    running = True
    while running:
        dt = clock.tick(FPS) / 1000
        save_shot = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_f:
                    scene.auto = not scene.auto
                elif event.key == pygame.K_s:
                    save_shot = True
            elif event.type == pygame.MOUSEBUTTONDOWN:
                scene.launch(*event.pos)

        scene.step(min(dt, 0.1))
        frame = pygame.image.frombuffer(scene.draw().tobytes(), (WIDTH, HEIGHT), "RGB")
        screen.blit(frame, (0, 0))
        pygame.display.flip()

        if save_shot:
            name = time.strftime("winter_night_%H%M%S.png")
            pygame.image.save(frame, name)
            print("Сохранено:", name)
    pygame.quit()


if __name__ == "__main__":
    main()
