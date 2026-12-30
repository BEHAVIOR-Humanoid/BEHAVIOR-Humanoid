"""A skippable ANSI title screen. Time and terminal I/O belong to the caller."""
from __future__ import annotations

from functools import lru_cache
from math import cos, hypot, pi, sin, sqrt

INK = "09161e"
MINT = "71f6d0"
DIM = "94afbc"
CREAM = "fbf6de"
RULE = "365260"


@lru_cache(None)
def _color(rgb, truecolor):
    channels = [int(rgb[i:i + 2], 16) for i in (0, 2, 4)]
    if truecolor:
        return "2;" + ";".join(map(str, channels))
    # Compare the closest xterm color cube entry and grayscale ramp entry.
    levels = (0, 95, 135, 175, 215, 255)
    r, g, b = [min(range(6), key=lambda j: abs(levels[j] - c)) for c in channels]
    gray = min(23, max(0, round((sum(channels) / 3 - 8) / 10)))
    cube_error = sum((c - levels[j]) ** 2 for c, j in zip(channels, (r, g, b)))
    if sum((c - (8 + 10 * gray)) ** 2 for c in channels) < cube_error:
        return f"5;{232 + gray}"
    return f"5;{16 + r * 36 + g * 6 + b}"


def fg(rgb: str, truecolor=True) -> str:
    return f"\033[38;{_color(rgb, truecolor)}m"


def bg(rgb: str, truecolor=True) -> str:
    return f"\033[48;{_color(rgb, truecolor)}m"


# Closed outlines on the 16 × 10 pixel grid of the wide terminal wordmark.
# The I uses six pixels across. Each path traces an edge or a counter.
_LETTERS = {
    "B": [
        [(0, 0), (13, 0), (15, 2), (15, 3), (14, 4), (14, 5), (15, 6), (15, 7), (13, 9), (0, 9)],
        [(5, 2), (10, 2)], [(5, 7), (10, 7)],
    ],
    "E": [[(0, 0), (15, 0), (15, 2), (5, 2), (5, 4), (13, 4),
           (13, 5), (5, 5), (5, 7), (15, 7), (15, 9), (0, 9)]],
    "H": [[(0, 0), (4, 0), (4, 3), (11, 3), (11, 0), (15, 0),
           (15, 9), (11, 9), (11, 6), (4, 6), (4, 9), (0, 9)]],
    "A": [
        [(0, 9), (0, 8), (4, 1), (4, 0), (11, 0), (11, 1), (15, 8),
         (15, 9), (11, 9), (11, 8), (10, 7), (5, 7), (4, 8), (4, 9)],
        [(5, 5), (7, 3), (8, 3), (10, 5)],
    ],
    "V": [[(0, 0), (4, 0), (4, 1), (5, 2), (5, 3), (7, 5), (8, 5), (10, 3), (10, 2),
           (11, 1), (11, 0), (15, 0), (15, 1), (11, 8), (11, 9), (4, 9), (4, 8), (0, 1)]],
    "I": [[(0, 0), (5, 0), (5, 9), (0, 9)]],
    "O": [
        [(2, 0), (13, 0), (14, 1), (15, 1), (15, 8), (13, 9), (2, 9), (0, 8), (0, 1), (1, 1)],
        [(5, 2), (10, 2), (11, 3), (11, 6), (10, 7), (5, 7), (4, 6), (4, 3)],
    ],
    "R": [
        [(0, 0), (12, 0), (15, 2), (15, 4), (14, 5), (13, 5), (11, 6),
         (13, 7), (15, 9), (10, 9), (7, 7), (5, 7), (5, 9), (0, 9)],
        [(5, 2), (9, 2), (10, 3), (9, 4), (5, 4)],
    ],
    "U": [[(0, 0), (5, 0), (5, 6), (6, 7), (10, 7), (11, 6), (11, 0),
           (15, 0), (15, 8), (13, 9), (2, 9), (0, 8)]],
    "M": [[(0, 0), (4, 0), (7, 3), (8, 3), (11, 0), (15, 0), (15, 9), (11, 9),
           (11, 6), (10, 5), (8, 7), (7, 7), (5, 5), (4, 6), (4, 9), (0, 9)]],
    "N": [[(0, 0), (5, 0), (9, 4), (10, 4), (11, 3), (11, 0), (15, 0), (15, 9),
           (10, 9), (6, 5), (5, 5), (4, 6), (4, 9), (0, 9)]],
    "D": [
        [(0, 0), (12, 0), (15, 2), (15, 7), (12, 9), (0, 9)],
        [(6, 2), (9, 2), (10, 3), (10, 6), (9, 7), (6, 7), (5, 6), (5, 3)],
    ],
}


@lru_cache(maxsize=128)
def _glyph(letter, width, height):
    """Trace the contours at the target size, then pack 2 × 2 pixels into a cell."""
    columns = round(width * 3 / 8) if letter == "I" else width
    rows = [[0] * columns for _ in range(height)]
    for outline in _LETTERS[letter]:
        points = [(round(x * (2 * columns - 1) / (5 if letter == "I" else 15)),
                   round(y * (2 * height - 1) / 9)) for x, y in outline]
        for (x, y), (u, v) in zip(points, points[1:] + points[:1]):
            steps = max(abs(u - x), abs(v - y), 1)
            for i in range(steps + 1):
                a, b = round(x + (u - x) * i / steps), round(y + (v - y) * i / steps)
                rows[b // 2][a // 2] |= 1 << (a % 2 + 2 * (b % 2))
    blocks = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"
    return ["".join(blocks[bits] for bits in row) for row in rows]


def _logo(width, height, progress, truecolor):
    # Keep room for the robot below the title even on short screens.
    split = 66 <= width < 135 and height >= 24
    # Seven wide characters, a narrow I, and the spaces between them.
    room = width if split else (width - 3) // 2
    row_limit = max(5, (height - 5) // 4) if split else height - 13
    for size in range(13, 5, -1):
        rows = int(size * 5 / 8 + .5)
        length = 7 * size + round(size * 3 / 8) + 7
        if length <= room and rows <= row_limit:
            break
    else:
        rows, length = 1, 15

    def word(text, y, offset):
        result = []
        last = None
        shades = ("ffffff", "e2e9ee", "a7bacb") if not offset else ("b0ffe0", MINT, "41b79d")
        ink = shades[0 if y == 0 else 2 if y == rows - 1 else 1]
        for i, letter in enumerate(text):
            age = progress - .1 - (i + offset) * .031
            shade = "223c48" if age < 0 else "ffffff" if age < .046 else ink
            glyph = _glyph(letter, size, rows)[y] if rows > 1 else letter
            result.append((fg(shade, truecolor) if shade != last else "") + glyph)
            last = shade
        return " ".join(result)

    behavior = [word("BEHAVIOR", y, 0) for y in range(rows)]
    humanoid = [word("HUMANOID", y, 8) for y in range(rows)]
    if split:
        lines = behavior + [" " * length] + humanoid
    else:
        lines = [a + "   " + b for a, b in zip(behavior, humanoid)]
        length = 2 * length + 3
    left = (width - length) // 2
    return [" " * left + row + " " * (width - length - left) for row in lines]


def _scanlines(pixels, truecolor):
    """Combine pairs of square pixels into one terminal row."""
    for top, bottom in zip(pixels[::2], pixels[1::2]):
        row = []
        front = None
        back = INK
        for a, b in zip(top, bottom):
            if a != b and a != front:
                row.append(fg(a, truecolor))
                front = a
            if b != back:
                row.append(bg(b, truecolor))
                back = b
            row.append(" " if a == b else "▀")
        if back != INK:
            row.append(bg(INK, truecolor))
        yield "".join(row)


def _ease(t):
    t = max(0., min(t, 1.))
    return t * t * (3 - 2 * t)


def _robot(pixels, end, floor, height, progress):
    """Pose a 32-pixel G1, then project it onto the two-pixels-per-cell grid."""
    scale = (height - 1) / 31
    stride = 10 * scale
    steps = max(0, min(5, int((end - 5 * scale) / stride)))
    start = end - stride * steps
    t = max(0., min(1., (progress - .05) / .67)) * (steps + 1)
    step = int(t)
    phase = t - step
    turn = _ease((progress - .72) / .16)
    side = 1 - turn
    root = start + stride * max(0, min(steps, t - .5))
    sway = min(1, t, steps + 1 - t) * cos(pi * t)
    hip_y = 16 + sway ** 2
    top = floor - height + 1

    def dot(x, y, color):
        px, py = round(x * scale + root), round(y * scale + top)
        if 0 <= px < len(pixels[0]) and 0 <= py <= floor:
            pixels[py][px] = color

    def tube(x, y, end_x, end_y, radius, far):
        length = hypot(end_x - x, end_y - y)
        dx, dy = (end_x - x) / length, (end_y - y) / length
        shades = ("5f758a", "a5b6c8", "8195a9", "415161") if far else ("8195a9", "f4f8ff", "c5d4e3", "6885a3")
        n = max(1, round(length * 2))
        for i in range(n + 1):
            r = radius * (1 - .35 * i / n)
            for j, shade in enumerate(shades):
                v = r * (j / 1.5 - 1)
                dot(x + (end_x - x) * i / n + v * dy, y + (end_y - y) * i / n - v * dx, shade)

    def joint(x, y, far):
        for i, j in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            dot(x + i * .81, y + j * .81, "415161" if far else "8195a9")
        dot(x, y, "151f2a")

    def leg(f):
        # Only the swinging foot interpolates. Its partner stays in world coordinates.
        far = f > 0
        active = step <= steps and f == (-1 if step % 2 == 0 else 1)
        pivot = max(0., min(1., (progress - (.80 if far else .72)) / .08))
        moved = min(step, steps)
        lift = sin(pi * pivot)
        pitch = 0.
        if active:
            a, b = max(0, step - 1), min(steps, step + 1)
            moved = a + (b - a) * _ease((phase - .1) / .8)
            lift = 2.3 * sin(pi * phase) ** 2
            pitch = .36 * sin(2 * pi * phase)
            lift += max(3 * pitch, -pitch)
        x = (start + moved * stride - root) / scale + f * 2.5 * _ease(pivot)
        y = 30 - lift
        hip_x = f * (.25 + 2.25 * turn)
        dx, dy = x - hip_x, y - hip_y
        distance = hypot(dx, dy)
        # Two equal length segments, always choosing the forward knee solution.
        bend = sqrt(max(0., 7.3 ** 2 - distance ** 2 / 4)) * side
        knee = (x + hip_x) / 2 + bend * dy / distance
        ky = (y + hip_y) / 2 - bend * dx / distance
        tube(hip_x, hip_y, knee, ky, 1.18, far)
        tube(knee, ky, x, y, .76, far)
        joint(knee, ky, far)
        for j in range(-2, 7 - round(4 * _ease(pivot))):
            dot(x + j / 2, y + 1 + j / 2 * pitch, "5f758a" if far else "a5b6c8")
            dot(x + j / 2, y + j / 2 * pitch, "273543")
        joint(x, y, far)

    def arm(f):
        far = f > 0
        swing = -f * sway
        sx, sy = f * (3.7 - 3.1 * side) + side, hip_y - 8.8
        upper = side * (-.19 + .57 * swing)
        lower = side * (.31 + .64 * swing)
        ex, ey = sx + f * .6 * turn + 5 * sin(upper), sy + 5 * cos(upper)
        wx, wy = ex + .3 * f * turn + 4.4 * sin(lower), ey + 4.4 * cos(lower)
        tube(sx, sy, ex, ey, .8, far)
        tube(ex, ey, wx, wy, .68, far)
        joint(ex, ey, far)
        joint(sx, sy, far)
        dot(sx, sy - .63, "c5d4e3")
        dot(wx, wy, "415161")
        for i in (-.57, .57):
            dot(wx + i, wy + .5, "273543")
            dot(wx + i, wy + 1, "273543")
            dot(wx + i + .5 * sin(lower), wy + 1.5, "415161")
            dot(wx + i + sin(lower), wy + 2, "5f758a")

    leg(1)
    arm(1)
    leg(-1)
    chest = (
        "  RRR  ",
        " LWWLG ",
        "SGGLWW ",
        "RSGGGL ",
        " SRRRS ",
        " SRRRG ",
        " SRRRS ",
        "  RRR  ",
        "  GSS  ",
        " RLLSR ",
        "  RRR  ",
    )
    palette = {"R": "415161", "S": "8195a9", "G": "a5b6c8", "L": "cedae7", "W": "f4f8ff",
               "b": "070e16", "r": "21354c", "c": "74ddff", "d": "55728c"}

    def stamp(sprite, x, y, w, h):
        # Sample backward so widening the robot never leaves holes in its armor.
        for j in range(h):
            row = sprite[round(j * (len(sprite) - 1) / max(1, h - 1))]
            for i in range(w):
                ch = row[round(i * (len(row) - 1) / (w - 1))]
                if ch != " ":
                    pixels[y + j][x + i] = palette[ch]

    base = round(top + (hip_y - 16) * scale)
    neck = base + max(5, round(6 * scale))
    body_width = round(3 * scale)
    stamp(chest, round(root + .4 * side) - body_width, neck,
          2 * body_width + 1, round(top + (hip_y + 1) * scale) - neck)
    arm(-1)
    if side > .5:
        head = (" RdS ", " LGG ", "SGrrR", "Rrbcc", " RbbR", "  RR ")
    else:
        head = ("SrGrS", " GGG ", "SrrrS", "RcccR", " RbR ", "  R  ")
    if neck - base == 5:
        head = head[:5]  # Retain the visor and both lenses in a short terminal.
    face_width = 2 if scale < 1.25 else 3
    stamp(head, round(root + side * scale) - face_width, base, 2 * face_width + 1, neck - base)


@lru_cache(None)
def portrait(truecolor=True) -> list[str]:
    pixels = [[INK] * 10 for _ in range(22)]
    _robot(pixels, 5, 21, 22, 1)
    return [bg(INK, truecolor) + row + "\033[0m" for row in _scanlines(pixels, truecolor)]


def _landscape(width, rows, progress, truecolor):
    pixels = [[INK] * width for _ in range(2 * rows)]
    floor = 2 * rows - (1 if rows <= 11 else 5)

    def rect(x, y, w, h, color):
        for row in pixels[y:y + h]:
            row[x:x + w] = [color] * min(w, width - x)

    for i, x in enumerate(range(0, width, 7)):
        h = 3 + (-i) % max(4, (floor - 3) * 2 // 5)
        rect(x, floor - h, 6, h, "142c38")
        for j in range(floor - h + 1, floor - 1, 3):
            rect(x + 1, j, 1, 1, "244857")
            rect(x + 3, j, 1, 1, "244857" if (i + j) % 5 else "577885")
    rect(0, floor, width, 1, "365968")
    rect(0, floor + 2, width, 1, "142c38")
    for x in range(2, width, 13):
        rect(x, floor + 4, 6, 1, "244857")
    for i in range(width // 8):
        x, y = 3 + i * 31 % (width - 6), 2 + i * 17 % (floor // 3)
        if (i + int(progress * 12)) % 10 == 0:
            rect(x - 1, y, 3, 1, "42bca9")
            rect(x, y - 1, 1, 3, "42bca9")
        else:
            rect(x, y, 1, 1, "577885")
    x, table = width - 12, max(11, floor - round(floor / 3))
    rect(x - 7, table, 16, 2, "42bca9")
    for dx in (-6, 7):
        rect(x + dx, table + 2, 2, floor - table - 2, "365968")
    rect(x - 2, table - 5, 5, 5, CREAM)
    rect(x + 3, table - 4, 3, 3, CREAM)
    rect(x + 3, table - 3, 2, 1, INK)
    rect(x - 2, table - 5, 5, 1, "f7ce83")
    rect(x - 2, table - 1, 5, 1, "87a4ac")
    for i in range(3):
        for j in (-1, 2):
            rect(x + j + round(cos(progress * 19 + i)), table - 7 - i * 2, 1, 1, "87a4ac")
    _robot(pixels, width - 21 - floor * .2, floor - 1, floor, progress)
    return _scanlines(pixels, truecolor)


def frame(width: int, height: int, progress: float, scene_count=None, task_count=None, truecolor=True) -> list[str]:
    """Return full-width rows with independent ANSI state for differential redraws."""
    def color(rgb):
        return fg(rgb, truecolor)

    def padded(line):
        return bg(INK, truecolor) + line + "\033[0m"

    if width < 39 or height < 20:
        text = ["BEHAVIOR HUMANOID", "", "Enter Skip"][:height]
        text = [""] * ((height - len(text)) // 2) + text
        return [padded(color(MINT) + row[:width].center(width)) for row in text]
    w = min(width - 4, 210)
    left = " " * ((width - w) // 2)
    right = " " * (width - w - len(left))
    blank = " " * w
    rule = color(RULE) + "─" * w
    title = "./bh"[:int(progress * 32)] + ("▎" if progress < .14 else "")
    header = color(MINT) + "$ " + color(CREAM) + title + color(DIM) + "TELEOPERATION".rjust(w - 2 - len(title))
    counts = "" if scene_count is None or task_count is None else f"{scene_count} SCENES · {task_count} TASKS"
    footer = color(MINT) + "Enter" + color(DIM) + " Skip" + counts.rjust(w - 10)
    logo = _logo(w, height, progress, truecolor)
    rules = [rule]
    if height < 27 and len(logo) > 8:
        # A two-line title and the skyline share all but two rows at 80 × 24.
        header, rules = blank, []
    body = min(height - 3 - 2 * len(rules) - len(logo), max(13, round(w * .15) + 2), 25)
    pad = height - 2 - 2 * len(rules) - len(logo) - body
    margin = pad // 5
    rows = [blank] * margin + [header] + rules + [blank] * (pad // 4)
    rows += logo + [blank]
    rows.extend(_landscape(w, body, progress, truecolor))
    gap = height - 1 - len(rules) - margin - len(rows)
    if progress > .62 and gap >= 2:
        rows += [blank, color(MINT) + "WHOLE-BODY TELEOPERATION".center(w)]
        gap -= 2
    rows += [blank] * gap + rules + [footer] + [blank] * margin
    return [padded(left + row + right) for row in rows]
