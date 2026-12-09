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
SIZES = [16, 20, 24, 30, 32, 36, 40, 48, 64, 128, 256]
# small sizes are drawn on whole pixels: (node width, line width) in pixels, chosen by eye at each size
PIXEL = {16: (2, 1), 20: (3, 1), 24: (3, 1), 30: (4, 2), 32: (4, 2), 36: (4, 2)}


def render(size):
    ss = 8                                                      # drawn 8x larger, then averaged down
    big = size * ss
    cx, cy = 201.5, 204                                         # the symbol spans x 19-384, y 60-348: centred on it
    k = size / 400.0
    if size in PIXEL:
        node_d, line_w = PIXEL[size]
        half = 0.0 if node_d % 2 == 0 else 0.5                  # even widths sit on pixel edges, odd ones on centres

        def p(pt):
            x, y = (pt[0] - cx) * k + size / 2, (pt[1] - cy) * k + size / 2
            return ((round(x - half) + half) * ss, (round(y - half) + half) * ss)
        node_r, line_w = node_d * ss / 2.0, line_w * ss
        dot_r = (1 if size < 30 else 2) * ss / 2.0
    else:
        p = lambda pt: ((pt[0] - cx) * k * ss + big / 2, (pt[1] - cy) * k * ss + big / 2)
        node_r, line_w, dot_r = NODE_R * k * ss, LINE_W * k * ss, DOT_R * k * ss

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
        if size not in PIXEL:                                   # round ends (on whole pixels, square ends stay sharp)
            for q in (a, b):
                x, y = p(q); r = w / 2
                d.ellipse([x - r, y - r, x + r, y + r], fill=white)

    for i, j in LINES:
        line(NODES[i], NODES[j], line_w)
    line(WAND[0], WAND[1], line_w)
    if size >= 40:
        line(TICK[0], TICK[1], line_w * 0.8)
    for x, y in (p(n) for n in NODES):
        d.ellipse([x - node_r, y - node_r, x + node_r, y + node_r], fill=white)
    # sparkles: all of them where there is room; a few where there is not
    dots = DOTS if size >= 48 else [DOTS[i] for i in (1, 5, 8, 10, 13)] if size >= 24 else [DOTS[i] for i in (1, 8, 13)]
    for q in dots:
        x, y = p(q)
        if size in PIXEL:                                       # a whole-pixel square: a 1-2 px dot cannot be round
            r = dot_r
            off = 0.5 * ss if (2 * r / ss) % 2 == 1 else 0
            x, y = x - off + (0.5 * ss if node_r * 2 / ss % 2 == 1 else 0), y - off + (0.5 * ss if node_r * 2 / ss % 2 == 1 else 0)
            x, y = round(x / ss) * ss + off, round(y / ss) * ss + off
            d.rectangle([x - r, y - r, x + r - 1, y + r - 1], fill=white)
        else:
            d.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=white)
    return img.resize((size, size), Image.BOX)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    frames = [render(s) for s in SIZES]
    frames[-1].save(os.path.join(here, "conjure.ico"), sizes=[(s, s) for s in SIZES],
                    append_images=frames[:-1])
    print("wrote conjure.ico (%s px)" % ", ".join(map(str, SIZES)))


if __name__ == "__main__":
    main()
