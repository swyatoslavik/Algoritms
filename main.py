from collections import Counter
from math import log2, inf, gcd
import heapq
import random
from struct import pack
import hashlib
import numpy as np


def calculate_frequency(data):
    return Counter(data)


def H(data):
    freq = calculate_frequency(data)
    length = len(data)
    return -sum((count / length) * log2(count / length) for count in freq.values())


class TreeNode:
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None

    def build_codes(self, code="", codes=None):
        if codes is None:
            codes = {}
        if self.left is None and self.right is None:
            if code == "":
                code = "0"
            codes[self.value] = code
        else:
            self.left.build_codes(code + "0", codes)
            self.right.build_codes(code + "1", codes)
        return codes


def build_huffman_tree(freq):
    heap = []
    num = 0
    for key, count in freq.items():
        heapq.heappush(heap, (count, num, TreeNode(key)))
        num += 1

    while len(heap) > 1:
        first_min = heapq.heappop(heap)
        second_min = heapq.heappop(heap)
        node = TreeNode(value=None)
        node.left = first_min[2]
        node.right = second_min[2]
        heapq.heappush(heap, (first_min[0] + second_min[0], num, node))
        num += 1

    return heap[0][2]


def build_huffman_codes(freq: Counter):
    return build_huffman_tree(freq).build_codes()


def find_split(items):
    total = sum(count for symbol, count in items)
    best_i = 1
    best_diff = inf
    left = 0
    for i in range(1, len(items)):
        left += items[i - 1][1]
        diff = abs(total - 2 * left)
        if diff < best_diff:
            best_diff = diff
            best_i = i
    return best_i


def split_data(items, prefix, codes):
    if len(items) == 1:
        if prefix == "":
            prefix = "0"
        codes[items[0][0]] = prefix
        return

    i = find_split(items)
    split_data(items[:i], prefix + "0", codes)
    split_data(items[i:], prefix + "1", codes)


def build_shannon_fano_codes(freq: Counter):
    items = freq.most_common()
    codes = {}
    split_data(items, "", codes)
    return codes


def encoded_length(freq, codes):
    return sum(count * len(codes[symbol]) for symbol, count in freq.items())


def encode(data, codes):
    return "".join(codes[symbol] for symbol in data)


def decode(bits, codes):
    reverse = {code: symbol for symbol, code in codes.items()}
    result = []
    current = ""
    for bit in bits:
        current += bit
        if current in reverse:
            result.append(reverse[current])
            current = ""
    return result


def rle_encode(data):
    pairs = []
    for symbol in data:
        if pairs and pairs[-1][0] == symbol and pairs[-1][1] < 255:
            pairs[-1][1] += 1
        else:
            pairs.append([symbol, 1])
    return pairs


def rle_decode(pairs):
    result = []
    for symbol, count in pairs:
        result.extend([symbol] * count)
    return result


def rle_length(pairs):
    return len(pairs) * 16


def change_bmp(px, n_bits=1, fraction=1.0, seed=0, from_low=True):
    rng = np.random.default_rng(seed)
    count = px.size
    random_bytes = rng.integers(0, 256, count, dtype=np.uint8)
    if from_low:
        mask = (1 << n_bits) - 1
    else:
        mask = 0xFF ^ ((1 << (8 - n_bits)) - 1)

    chosen = rng.random(count) < fraction
    out = px.copy()
    kept_high = out[chosen] & (0xFF ^ mask)
    new_low = random_bytes[chosen] & mask
    out[chosen] = kept_high | new_low
    return out


def huffman_k(data):
    freq = calculate_frequency(data)
    return len(data) * 8 / encoded_length(freq, build_huffman_codes(freq))


def bits_to_bytes(bits):
    result = bytearray()
    for i in range(0, len(bits), 8):
        value = 0
        for b in bits[i:i + 8]:
            value = value * 2 + b
        result.append(value)
    return bytes(result)


def bernoulli_bits(count, p):
    return [1 if random.random() < p else 0 for _ in range(count)]


def bmp_gray(pixels, width, height):
    row_bytes = width
    # pad_bytes is the remainder of bytes to fill in for each "row"
    # this is non-zero when the number of bytes in row_bytes is not a multiple of 4
    pad_bytes = (4 - row_bytes) % 4

    # the bitmap file header is always 14 bytes
    file_header_size = 14
    # the type of bitmap we're drawing - BITMAPINFOHEADER - is 40 bytes long,
    # without any "extra bit masks" used
    dib_header_size = 40
    color_table_size = 256 * 4
    image_size = (row_bytes + pad_bytes) * height
    file_size = file_header_size + dib_header_size + color_table_size + image_size

    header = b""
    # bitmap file header - 14 bytes https://en.wikipedia.org/wiki/BMP_file_format#Bitmap_file_header
    header += pack("<B", ord("B"))  # literal 'B'   - 1 byte
    header += pack("<B", ord("M"))  # literal 'M'   - 1 byte
    header += pack("<L", file_size)
    header += pack("<H", 0)  # application specific - 2 bytes
    header += pack("<H", 0)  # application specific - 2 bytes
    header += pack(
        "<L", file_header_size + dib_header_size + color_table_size
    )  # image data address  - 4 bytes

    # DIB information header https://en.wikipedia.org/wiki/BMP_file_format#DIB_header_(bitmap_information_header)
    # this is a BITMAPINFOHEADER
    header += pack("<L", dib_header_size)  # size of the header - 4 bytes
    header += pack("<L", width)  # width in pixels          - 4 bytes
    header += pack("<L", height)  # height in pixels        - 4 bytes
    header += pack("<H", 1)  # color planes                     - 2 bytes
    header += pack("<H", 8)  # color depth         - 2 bytes
    header += pack("<L", 0)  # compression (none)               - 4 bytes
    header += pack("<L", image_size)  # image size                       - 4 bytes
    header += pack("<L", 2835)  # horizontal resolution            - 4 bytes
    header += pack("<L", 2835)  # vertical resolution              - 4 bytes
    header += pack("<L", 256)  # palette                          - 4 bytes
    header += pack("<L", 0)  # important colors                 - 4 bytes

    # "In most cases, each entry in the color table occupies 4 bytes, in the order blue, green, red"
    color_table = b""
    for g in range(256):
        color_table += pack("<BBBB", g, g, g, 0)

    pixel_data = b""
    for y in range(height - 1, -1, -1):
        pixel_data += pixels[y * width:(y + 1) * width]
        for _ in range(pad_bytes):
            pixel_data += pack("<B", 0)

    return header + color_table + pixel_data


def bmp_color(pixels, width, height):
    row_bytes = 3 * width
    # pad_bytes is the remainder of bytes to fill in for each "row"
    # this is non-zero when the number of bytes in row_bytes is not a multiple of 4
    pad_bytes = (4 - row_bytes) % 4

    # the bitmap file header is always 14 bytes
    file_header_size = 14
    # the type of bitmap we're drawing - BITMAPINFOHEADER - is 40 bytes long,
    # without any "extra bit masks" used
    dib_header_size = 40
    image_size = (row_bytes + pad_bytes) * height
    file_size = file_header_size + dib_header_size + image_size

    header = b""
    # bitmap file header - 14 bytes https://en.wikipedia.org/wiki/BMP_file_format#Bitmap_file_header
    header += pack("<B", ord("B"))  # literal 'B'   - 1 byte
    header += pack("<B", ord("M"))  # literal 'M'   - 1 byte
    header += pack("<L", file_size)
    header += pack("<H", 0)  # application specific - 2 bytes
    header += pack("<H", 0)  # application specific - 2 bytes
    header += pack(
        "<L", file_header_size + dib_header_size
    )  # image data address  - 4 bytes

    # DIB information header https://en.wikipedia.org/wiki/BMP_file_format#DIB_header_(bitmap_information_header)
    # this is a BITMAPINFOHEADER
    header += pack("<L", dib_header_size)  # size of the header - 4 bytes
    header += pack("<L", width)  # width in pixels          - 4 bytes
    header += pack("<L", height)  # height in pixels        - 4 bytes
    header += pack("<H", 1)  # color planes                     - 2 bytes
    header += pack("<H", 24)  # color depth         - 2 bytes
    header += pack("<L", 0)  # compression (none)               - 4 bytes
    header += pack("<L", image_size)  # image size                       - 4 bytes
    header += pack("<L", 2835)  # horizontal resolution            - 4 bytes
    header += pack("<L", 2835)  # vertical resolution              - 4 bytes
    header += pack("<L", 0)  # palette                          - 4 bytes
    header += pack("<L", 0)  # important colors                 - 4 bytes

    pixel_data = b""
    for y in range(height - 1, -1, -1):
        pixel_data += pixels[y * row_bytes:(y + 1) * row_bytes]
        for _ in range(pad_bytes):
            pixel_data += pack("<B", 0)

    return header + pixel_data


def hash_bytes(count):
    result = bytearray()
    i = 1
    while len(result) < count:
        result += hashlib.sha256(str(i).encode()).digest()
        i += 1
    return bytes(result[:count])


DELTA = 0x9E3779B9
MASK = 0xFFFFFFFF


def tea_encrypt(y, z, key, rounds=32):
    s = 0
    for _ in range(rounds):
        s = (s + DELTA) & MASK
        y = (y + ((((z << 4) & MASK) + key[0]) ^ (z + s) ^ ((z >> 5) + key[1]))) & MASK
        z = (z + ((((y << 4) & MASK) + key[2]) ^ (y + s) ^ ((y >> 5) + key[3]))) & MASK
    return y, z


def tea_bytes(count, key, rounds=32):
    result = bytearray()
    i = 0
    while len(result) < count:
        y, z = tea_encrypt(i, 0, key, rounds)
        result += y.to_bytes(4, "big") + z.to_bytes(4, "big")
        i += 1
    return bytes(result[:count])


def rc4_init(key, n=8):
    size = 2 ** n
    S = list(range(size))
    j = 0
    for i in range(size):
        j = (j + S[i] + key[i % len(key)]) % size
        S[i], S[j] = S[j], S[i]
    return S


def rc4_numbers(count, key, n=8):
    size = 2 ** n
    S = rc4_init(key, n)
    i = j = 0
    result = []
    for _ in range(count):
        i = (i + 1) % size
        j = (j + S[i]) % size
        S[i], S[j] = S[j], S[i]
        t = (S[i] + S[j]) % size
        result.append(S[t])
    return result


def rc4_bytes(count, key):
    return bytes(rc4_numbers(count, key, 8))


def lcg(a, c, m, x0, count):
    result = []
    x = x0
    for _ in range(count):
        x = (a * x + c) % m
        result.append(x)
    return result


def lcg_period(a, c, m, x0):
    seen = {}
    x = x0
    i = 0
    while x not in seen:
        seen[x] = i
        x = (a * x + c) % m
        i += 1
    return i - seen[x], seen[x]


def prime_factors(m):
    factors = []
    d = 2
    while d * d <= m:
        if m % d == 0:
            factors.append(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        factors.append(m)
    return factors


def hull_dobell(a, c, m):
    first = gcd(c, m) == 1
    second = all((a - 1) % p == 0 for p in prime_factors(m))
    third = m % 4 != 0 or (a - 1) % 4 == 0
    return first, second, third
