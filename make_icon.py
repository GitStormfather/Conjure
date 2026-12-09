#!/usr/bin/env python3
"""
make_icon.py - draws conjure.ico: the Conjure symbol (nodes joined by lines, a wand with sparkles) on its purple-to-blue
background, drawn separately at every icon size so the small sizes stay sharp instead of being a shrunken picture.

Run it again after changing the design below:  venv\\Scripts\\python.exe make_icon.py
"""
import os
from PIL import Image, ImageDraw

# the design, in a 400 x 400 square (measured from the original artwork)
NODES = [(119, 137), (38, 214), (119, 217), (208, 229), (162, 278), (105, 329), (206, 329)]
LINES = [(0, 2), (1, 2), (2, 4), (4, 3), (4, 5), (3, 6)]
WAND = ((208, 229), (367, 80))
TICK = ((131, 292), (145, 304))          # the small mark across the lower-left line
DOTS = [(274, 79), (316, 85), (297, 86), (284, 106), (298, 108), (254, 120), (377, 120), (272, 134), (347, 135),
        (325, 144), (380, 161), (344, 163), (316, 165), (350, 182), (302, 183)]
TOP_LEFT, BOTTOM_RIGHT = (110, 52, 198), (52, 66, 192)
NODE_R, LINE_W, DOT_R = 19, 9, 4.3
SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]


def render(size):
    ss = 8                                                      # drawn 8x larger, then smoothed down
    big = size * ss
    # small icons get thicker strokes: a 9 px line in 400 is under 1 pixel at 32
    view = 400                                                  # the symbol spans x 19-384, y 60-348: centred on it
    k = big / view
    cx, cy = 201.5, 204
    line_w = max(LINE_W * k, {16: 1.0, 20: 1.1, 24: 1.25, 32: 1.4, 40: 1.6, 48: 1.8}.get(size, 0) * ss)
    node_r = max(NODE_R * k, {16: 1.25, 20: 1.4, 24: 1.6, 32: 1.95, 40: 2.25, 48: 2.6}.get(size, 0) * ss)
    p = lambda pt: ((pt[0] - cx) * k + big / 2, (pt[1] - cy) * k + big / 2)

    img = Image.new("RGB", (big, big))
    px = img.load()
    for y in range(big):                                        # diagonal gradient
        for x in range(big):
            t = (x + y) / (2.0 * (big - 1))
            px[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(TOP_LEFT, BOTTOM_RIGHT))
    d = ImageDraw.Draw(img)
    white = (255, 255, 255)

    def line(a, b, w):
        d.line([p(a), p(b)], fill=white, width=max(1, round(w)))
        for q in (a, b):                                        # round ends
            x, y = p(q); r = w / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=white)

    for i, j in LINES:
        line(NODES[i], NODES[j], line_w)
    line(WAND[0], WAND[1], line_w * 1.05)
    if size >= 40:
        line(TICK[0], TICK[1], line_w * 0.8)
    for x, y in (p(n) for n in NODES):
        d.ellipse([x - node_r, y - node_r, x + node_r, y + node_r], fill=white)
    # sparkles: all of them where there is room; a few, bigger, where there is not
    dots = DOTS if size >= 48 else [DOTS[i] for i in (1, 5, 8, 10, 13)] if size >= 24 else [DOTS[i] for i in (1, 8, 13)]
    dot_r = max(DOT_R * k, (0.75 if size < 24 else 0.8 if size < 48 else 0) * ss)
    for x, y in (p(q) for q in dots):
        d.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=white)
    return img.resize((size, size), Image.LANCZOS)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    frames = [render(s) for s in SIZES]
    frames[-1].save(os.path.join(here, "conjure.ico"), sizes=[(s, s) for s in SIZES],
                    append_images=frames[:-1])
    print("wrote conjure.ico (%s px)" % ", ".join(map(str, SIZES)))


if __name__ == "__main__":
    main()
