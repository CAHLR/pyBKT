"""Generate the pyBKT logo files in this directory.

Run ``python docs/logo/build.py``, then ``docs/logo/render.sh`` to refresh the
PNG and ICO exports. The mark is computed from a few numbers, so it is
generated, not hand-drawn. See README.md for what the mark means and how to
use it.
"""

import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

COLORS = {
    "berkeley-blue": "#002676",
    "california-gold": "#FDB515",
    "paper": "#F6F2E9",
    "black": "#111111",
    "white": "#FFFFFF",
}
BLUE, GOLD, PAPER = COLORS["berkeley-blue"], COLORS["california-gold"], COLORS["paper"]

# Field color, core color and wordmark color for each variant.
VARIANTS = {
    "": (BLUE, GOLD, BLUE),  # for white and light backgrounds
    "-dark": (PAPER, GOLD, COLORS["white"]),  # for Berkeley Blue and dark backgrounds
    "-black": (COLORS["black"],) * 3,  # one ink, on light
    "-white": (COLORS["white"],) * 3,  # one ink, on dark
}

# Braille dot numbers for each letter. A cell is two columns of three dots,
# numbered 1 to 3 down the left and 4 to 6 down the right.
BRAILLE = {"b": "12", "k": "13", "t": "2345"}

# The full logo's grid.
FULL = {"cols": 10, "rows": 9, "pitch": 17, "core": 56, "radius": 84}


def braille_holes(first_row, first_col):
    """Grid positions, as (row, column), of the raised dots of b, k and t.

    The first cell's dot 1 is at ``first_row``, ``first_col``. Each cell is two
    columns wide, with one column between cells.
    """
    holes = set()
    for i, letter in enumerate("bkt"):
        for number in BRAILLE[letter]:
            n = int(number) - 1
            holes.add((first_row + n % 3, first_col + i * 3 + n // 3))
    return holes


def first_cell(cols, rows):
    """Row and column of dot 1 of the first braille cell, which centers the three cells."""
    return rows // 2 - 1, cols // 2 - 4


def mark(field, core_color, cols, rows, pitch, core, radius):
    """The mark in a 200x200 box.

    A disc of dots on a square grid. Dots within ``core`` of the center are
    the core color and grow toward the middle; the rest are small field dots.
    The raised dots of the braille cells for b, k and t are left out.
    """
    holes = braille_holes(*first_cell(cols, rows))
    largest, smallest = pitch * 0.45, pitch * 0.15
    out = []
    for row in range(rows):
        for col in range(cols):
            x = 100 + (col - (cols - 1) / 2) * pitch
            y = 100 + (row - (rows - 1) / 2) * pitch
            d = math.hypot(x - 100, y - 100)
            if d > radius or (row, col) in holes:
                continue
            if d < core:
                r = min(largest, smallest * 1.3 + (core - d) * pitch / 84)
                out.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:.1f}" fill="{core_color}"/>')
            else:
                out.append(f'<circle cx="{x:g}" cy="{y:g}" r="{smallest:.1f}" fill="{field}"/>')
    return "\n".join(out)


def small_mark(field, core_color):
    """The cut for 32px and below, in a 200x200 box.

    Eight dots across, the fewest that fit three braille cells, and drawn
    edge to edge. There is no size gradient: the top and bottom rows are
    field dots, everything between is a full-size core dot, and the same
    eight braille dots are left out.
    """
    cols, rows, pitch = 8, 7, 24
    holes = braille_holes(2, 0)
    out = []
    for row in range(rows):
        for col in range(cols):
            x = 100 + (col - (cols - 1) / 2) * pitch
            y = 100 + (row - (rows - 1) / 2) * pitch
            if math.hypot(x - 100, y - 100) > 100 or (row, col) in holes:
                continue
            edge = row in (0, rows - 1)
            out.append(
                f'<circle cx="{x:g}" cy="{y:g}" r="{8.6 if edge else 10.6}" '
                f'fill="{field if edge else core_color}"/>'
            )
    return "\n".join(out)


# "pyBKT" set in Inter Bold (SIL Open Font License) and converted to outlines,
# so the files need no installed font. 100 units per em, baseline at y=0,
# 328 wide, capitals 72.75 tall.
WORDMARK_WIDTH, CAP_HEIGHT = 328.1, 72.75
WORDMARK = (
    "M6.2 20.4H20.9V-8.7H21.3C23.4 -4.3 27.9 0.9 36.8 0.9C49.4 0.9 59 -9 59 -27.2C59 "
    "-45.8 49 -55.3 36.9 -55.3C27.6 -55.3 23.3 -49.8 21.3 -45.4H20.7V-54.6H6.2ZM32.3 "
    "-10.8C24.9 -10.8 20.6 -17.4 20.6 -27.2C20.6 -37.2 24.8 -43.6 32.3 -43.6C40 -43.6 44 "
    "-36.8 44 -27.2C44 -17.6 39.9 -10.8 32.3 -10.8Z M68.9 19.3C71 20.2 74.6 20.8 78.5 "
    "20.8C89.4 20.8 95.2 15.3 98.5 6.4L121.7 -54.6H106.3L96.7 -26.3C95.2 -21.6 93.9 -16.9 "
    "92.8 -12C91.7 -16.8 90.8 -21.5 89.3 -26.3L80.1 -54.6H64.6L85.1 0.1L84.7 3.1C84 8.5 "
    "80 10.4 74.1 8.7L72.3 8.3Z M129.8 0H160.5C177 0 185.5 -8.5 185.5 -20.1C185.5 -30.9 "
    "177.8 -37.3 169.6 -37.7V-38.4C177.1 -40.1 182.7 -45.4 182.7 -54.1C182.7 -64.9 174.7 "
    "-72.8 158.7 -72.8H129.8ZM144.7 -12.3V-32H158C165.5 -32 170.2 -27.6 170.2 -21.5C170.2 "
    "-16 166.4 -12.3 157.6 -12.3ZM144.7 -42.2V-60.6H156.8C163.8 -60.6 167.6 -57 167.6 "
    "-51.7C167.6 -45.8 162.9 -42.2 156.5 -42.2Z M196 0H210.9V-20.8L220.6 -31.4L241.2 "
    "0H258.8L230.9 -41.3L258.1 -72.8H239.8L222 -51.9C217.2 -46 213.8 -41.4 210.6 "
    "-36.3L210.9 -52.9V-72.8H196Z M265 -60.4H287.3V0H302.2V-60.4H324.4V-72.8H265Z "
)


def wordmark(x, baseline, scale, fill):
    return (
        f'<path transform="translate({x:g} {baseline:g}) scale({scale:g})" '
        f'fill="{fill}" d="{WORDMARK.strip()}"/>'
    )


def moved(body, x, y, scale):
    return f'<g transform="translate({x:g} {y:g}) scale({scale:g})">\n{body}\n</g>'


def svg(body, width, height, title="pyBKT"):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">\n'
        f"<title>{title}</title>\n{body}\n</svg>\n"
    )


def horizontal(field, core_color, text):
    # Mark on the left, wordmark centered on it vertically.
    scale = 0.84
    body = mark(field, core_color, **FULL) + "\n"
    body += wordmark(196, 100 + CAP_HEIGHT * scale / 2, scale, text)
    return svg(body, 490, 200)


def stacked(field, core_color, text):
    # Mark on top, wordmark centered below.
    scale = 0.62
    body = moved(mark(field, core_color, **FULL), 20, 0, 1) + "\n"
    body += wordmark(120 - WORDMARK_WIDTH * scale / 2, 232, scale, text)
    return svg(body, 240, 262)


def avatar():
    # Square tile for GitHub, PyPI and app icons: the dark mark on Berkeley Blue.
    body = f'<rect width="400" height="400" fill="{BLUE}"/>\n'
    body += moved(mark(PAPER, GOLD, **FULL), 10, 10, 1.9)
    return svg(body, 400, 400)


def favicon():
    # The small cut. It switches to the dark colors when the browser is dark.
    light = small_mark("currentColor", GOLD)
    style = (
        f"<style>svg{{color:{BLUE}}}"
        f"@media (prefers-color-scheme:dark){{svg{{color:{PAPER}}}}}</style>"
    )
    return svg(style + "\n" + light, 200, 200)


def social_preview():
    # 1280x640 card for the GitHub repository's social preview.
    body = f'<rect width="1280" height="640" fill="{BLUE}"/>\n'
    body += moved(mark(PAPER, GOLD, **FULL), 130, 130, 1.9) + "\n"
    body += wordmark(560, 345, 1.9, COLORS["white"])
    body += (
        '\n<text x="566" y="446" font-family="Inter, Helvetica, Arial, sans-serif" '
        'font-size="34" fill="#C9D3E6">Bayesian Knowledge Tracing in Python</text>'
    )
    return svg(body, 1280, 640)


FIRST_ROW, FIRST_COL = first_cell(FULL["cols"], FULL["rows"])


def full_xy(row, col):
    """Center of a grid position in the full mark."""
    x = 100 + (col - (FULL["cols"] - 1) / 2) * FULL["pitch"]
    y = 100 + (row - (FULL["rows"] - 1) / 2) * FULL["pitch"]
    return x, y


def gap_rings():
    """A dashed ring around each of the eight left-out dots."""
    out = []
    for row, col in sorted(braille_holes(FIRST_ROW, FIRST_COL)):
        x, y = full_xy(row, col)
        out.append(
            f'<circle cx="{x:g}" cy="{y:g}" r="6.2" fill="none" stroke="{BLUE}" '
            'stroke-width="1.6" stroke-dasharray="3 2.4"/>'
        )
    return "\n".join(out)


def cell_boxes():
    """A box around each braille cell: two dots wide, three tall."""
    pad = FULL["pitch"] / 2 + 1
    out = []
    for i in range(3):
        x, y = full_xy(FIRST_ROW, FIRST_COL + i * 3)
        out.append(
            f'<rect x="{x - pad:g}" y="{y - pad:g}" width="{FULL["pitch"] + 2 * pad:g}" '
            f'height="{2 * FULL["pitch"] + 2 * pad:g}" rx="7" fill="none" stroke="{BLUE}" '
            'stroke-width="1.4"/>'
        )
    return "\n".join(out)


# Each cell's letter in the wordmark: its place in "pyBKT" and the left and
# right edges of its outline, in wordmark units.
CELL_LETTERS = [(2, 129.8, 185.5), (3, 196, 258.8), (4, 265, 324.4)]


def cell_labels(baseline, cap_height):
    """B, K and T from the wordmark's outlines, one centered under each braille cell."""
    scale = cap_height / CAP_HEIGHT
    glyphs = WORDMARK.strip().split(" M")
    out = []
    for i, (place, left, right) in enumerate(CELL_LETTERS):
        center = full_xy(FIRST_ROW, FIRST_COL + i * 3)[0] + FULL["pitch"] / 2
        x = center - (left + right) / 2 * scale
        out.append(
            f'<path transform="translate({x:g} {baseline:g}) scale({scale:g})" '
            f'fill="{BLUE}" d="M{glyphs[place]}"/>'
        )
    return "\n".join(out)


def figure(overlay, title, height=200):
    """The mark with an overlay, for the README's explainer.

    It has its own white ground, so the blue dots show on a dark page.
    """
    ground = f'<rect width="200" height="{height}" rx="12" fill="{COLORS["white"]}"/>'
    return svg("\n".join([ground, mark(BLUE, GOLD, **FULL), overlay]), 200, height, title)


def tokens_css():
    lines = [f"  --pybkt-{name}: {value};" for name, value in COLORS.items()]
    return ":root {\n" + "\n".join(lines) + "\n}\n"


def nested(document, x, y, width, height):
    """Place a whole SVG document inside another one, scaled to fit."""
    return re.sub(
        r'width="\d+" height="\d+"',
        f'x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}"',
        document,
        count=1,
    )


def overview(files):
    """Every form on one sheet, for the README."""
    font = 'font-family="Inter, Helvetica, Arial, sans-serif"'
    tiles = [  # file, label, background, x, y, tile width, tile height, image width
        ("pybkt-mark.svg", "Mark", "#FFFFFF", 0, 0, 240, 240, 200),
        ("pybkt-mark-dark.svg", "Mark, dark", BLUE, 260, 0, 240, 240, 200),
        ("pybkt-mark-black.svg", "Mark, black", "#FFFFFF", 520, 0, 240, 240, 200),
        ("pybkt-mark-white.svg", "Mark, white", "#111111", 780, 0, 240, 240, 200),
        ("pybkt-logo-horizontal.svg", "Horizontal logo", "#FFFFFF", 0, 300, 500, 240, 440),
        ("pybkt-logo-horizontal-dark.svg", "Horizontal logo, dark", BLUE, 520, 300, 500, 240, 440),
        ("pybkt-logo-stacked.svg", "Stacked logo", "#FFFFFF", 0, 600, 240, 280, 210),
        ("pybkt-logo-stacked-dark.svg", "Stacked logo, dark", BLUE, 260, 600, 240, 280, 210),
        ("pybkt-avatar.svg", "Avatar", "#EEF1F5", 520, 600, 240, 280, 200),
        ("pybkt-mark-small.svg", "Small mark", "#FFFFFF", 780, 600, 240, 280, 150),
    ]
    out = ['<rect width="1100" height="1170" fill="#EEF1F5"/>']
    for name, label, ground, x, y, w, h, size in tiles:
        x, y = x + 40, y + 40
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{ground}"/>')
        out.append(nested(files[name], x + (w - size) / 2, y, size, h))
        out.append(
            f'<text x="{x}" y="{y + h + 24}" {font} font-size="16" font-weight="600" '
            f'fill="{BLUE}">{label}</text>'
        )
    # The small mark at the sizes it is for.
    for i, size in enumerate((48, 32, 16)):
        left = 1000 - i * 12 - sum((48, 32, 16)[: i + 1])
        out.append(nested(files["pybkt-mark-small.svg"], left, 906 - size, size, size))
    # The palette.
    for i, (name, value) in enumerate(COLORS.items()):
        x = 40 + i * 208
        out.append(
            f'<rect x="{x}" y="1000" width="188" height="90" rx="8" fill="{value}" '
            'stroke="#D6DCEB"/>'
        )
        label = name.replace("-", " ").capitalize()
        out.append(
            f'<text x="{x}" y="1114" {font} font-size="16" font-weight="600" '
            f'fill="{BLUE}">{label}</text>'
        )
        out.append(f'<text x="{x}" y="1136" {font} font-size="14" fill="#5B6472">{value}</text>')
    return svg("\n".join(out), 1100, 1170, "pyBKT logo forms and palette")


def main():
    files = {
        "pybkt-avatar.svg": avatar(),
        "favicon.svg": favicon(),
        "social-preview.svg": social_preview(),
        "explainer-gaps.svg": figure(gap_rings(), "The pyBKT mark with its eight gaps circled"),
        "explainer-cells.svg": figure(
            "\n".join([gap_rings(), cell_boxes(), cell_labels(208, 18)]),
            "The pyBKT mark with its three braille cells boxed and labeled B, K and T",
            height=222,
        ),
        "tokens.css": tokens_css(),
        "tokens.json": json.dumps({"color": COLORS}, indent=2) + "\n",
    }
    for suffix, (field, core_color, text) in VARIANTS.items():
        files[f"pybkt-mark{suffix}.svg"] = svg(mark(field, core_color, **FULL), 200, 200)
        files[f"pybkt-mark-small{suffix}.svg"] = svg(small_mark(field, core_color), 200, 200)
        files[f"pybkt-logo-horizontal{suffix}.svg"] = horizontal(field, core_color, text)
        files[f"pybkt-logo-stacked{suffix}.svg"] = stacked(field, core_color, text)
    files["overview.svg"] = overview(files)
    for name, text in files.items():
        with open(os.path.join(HERE, name), "w") as out:
            out.write(text)


if __name__ == "__main__":
    main()
