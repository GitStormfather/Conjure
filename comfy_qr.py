#!/usr/bin/env python3
"""
comfy_qr.py - a small QR code maker (standard library only), for the phone page's link in Settings.

Byte mode, error correction level L, versions 1-6 (up to 134 bytes - a web address with its key is about 60).
make(text) returns the code as rows of booleans (True = dark), without the quiet border around it.
Follows the QR code standard (ISO/IEC 18004) as laid out in Project Nayuki's reference implementation.
"""

# level L: (data codewords per block, number of blocks, error correction codewords per block), versions 1-6
_L = {1: (19, 1, 7), 2: (34, 1, 10), 3: (55, 1, 15), 4: (80, 1, 20), 5: (108, 1, 26), 6: (68, 2, 18)}
_ALIGN = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34]}


def _mul(x, y):
    """Multiply in GF(2^8) with the QR polynomial 0x11D."""
    z = 0
    for i in range(7, -1, -1):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z & 0xFF


def _rs_divisor(degree):
    result = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(degree):
            result[j] = _mul(result[j], root)
            if j + 1 < degree:
                result[j] ^= result[j + 1]
        root = _mul(root, 0x02)
    return result


def _rs_remainder(data, divisor):
    result = [0] * len(divisor)
    for b in data:
        factor = b ^ result.pop(0)
        result.append(0)
        for i, d in enumerate(divisor):
            result[i] ^= _mul(d, factor)
    return result


def _codewords(data, version):
    per, blocks, ec = _L[version]
    capacity = per * blocks
    bits = [0, 1, 0, 0]                                   # byte mode
    bits += [(len(data) >> i) & 1 for i in range(7, -1, -1)]
    for b in data:
        bits += [(b >> i) & 1 for i in range(7, -1, -1)]
    bits += [0] * min(4, capacity * 8 - len(bits))        # terminator
    bits += [0] * (-len(bits) % 8)
    words = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(words) < capacity:
        words.append(pad)
        pad ^= 0xEC ^ 0x11
    div = _rs_divisor(ec)
    data_blocks = [words[i * per:(i + 1) * per] for i in range(blocks)]
    ec_blocks = [_rs_remainder(b, div) for b in data_blocks]
    out = []
    for i in range(per):                                  # interleave: data codewords, then error correction
        out += [b[i] for b in data_blocks]
    for i in range(ec):
        out += [b[i] for b in ec_blocks]
    return out


def _format_bits(mask):
    data = (1 << 3) | mask                                # level L = 01
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    return ((data << 10) | (rem & 0x3FF)) ^ 0x5412


_MASKS = [lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
          lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
          lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
          lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0]


def _build(version, words, mask):
    size = version * 4 + 17
    m = [[False] * size for _ in range(size)]
    fn = [[False] * size for _ in range(size)]

    def put(x, y, dark):
        m[y][x] = dark
        fn[y][x] = True

    for i in range(size):                                 # timing patterns
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    for cx, cy in ((3, 3), (size - 4, 3), (3, size - 4)):  # finders with their separators
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                x, y = cx + dx, cy + dy
                if 0 <= x < size and 0 <= y < size:
                    put(x, y, max(abs(dx), abs(dy)) not in (2, 4))
    pos = _ALIGN[version]
    for i, ax in enumerate(pos):
        for j, ay in enumerate(pos):
            if (i, j) in ((0, 0), (0, len(pos) - 1), (len(pos) - 1, 0)):
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    put(ax + dx, ay + dy, max(abs(dx), abs(dy)) != 1)
    f = _format_bits(mask)
    bit = lambda i: (f >> i) & 1 == 1
    for i in range(6):
        put(8, i, bit(i))
    put(8, 7, bit(6))
    put(8, 8, bit(7))
    put(7, 8, bit(8))
    for i in range(9, 15):
        put(14 - i, 8, bit(i))
    for i in range(8):
        put(size - 1 - i, 8, bit(i))
    for i in range(8, 15):
        put(8, size - 15 + i, bit(i))
    put(8, size - 8, True)                                # the dark module
    i, right = 0, size - 1
    total = len(words) * 8
    while right >= 1:                                     # data, in the zigzag order
        if right == 6:
            right = 5
        for vert in range(size):
            for j in range(2):
                x = right - j
                up = ((right + 1) & 2) == 0
                y = size - 1 - vert if up else vert
                if not fn[y][x]:
                    if i < total:
                        m[y][x] = (words[i >> 3] >> (7 - (i & 7))) & 1 == 1
                        i += 1
                    if _MASKS[mask](x, y):
                        m[y][x] = not m[y][x]
        right -= 2
    return m


def _penalty(m):
    """The standard's score for patterns that are hard to read (lower is better)."""
    size, p = len(m), 0
    for lines in (m, [list(c) for c in zip(*m)]):
        for row in lines:
            run, prev = 0, None
            for v in row:
                if v == prev:
                    run += 1
                else:
                    if run >= 5:
                        p += run - 2
                    run, prev = 1, v
            if run >= 5:
                p += run - 2
            s = "".join("1" if v else "0" for v in row)
            p += 40 * (s.count("1011101") and (s.count("10111010000") + s.count("00001011101")))
    for y in range(size - 1):
        for x in range(size - 1):
            if m[y][x] == m[y][x + 1] == m[y + 1][x] == m[y + 1][x + 1]:
                p += 3
    dark = sum(sum(r) for r in m)
    p += 10 * (abs(dark * 20 - size * size * 10) // (size * size))
    return p


def make(text):
    data = text.encode("utf-8")
    for version in range(1, 7):
        if len(data) <= _L[version][0] * _L[version][1] - 2:
            break
    else:
        raise ValueError("too long for a small QR code (%d bytes)" % len(data))
    words = _codewords(data, version)
    return min((_build(version, words, k) for k in range(8)), key=_penalty)


if __name__ == "__main__":
    import sys
    for row in make(sys.argv[1] if len(sys.argv) > 1 else "https://example.com"):
        print("".join("##" if v else "  " for v in row))
