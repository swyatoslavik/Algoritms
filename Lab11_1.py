import random
from math import ceil
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from main import bits_to_bytes, bernoulli_bits, bmp_gray, bmp_color, H, huffman_k

random.seed(42)

W, Hgt = 512, 512

ps = [i / 100 for i in range(0, 100, 5)]

COLS = 5
ROWS = ceil(len(ps) / COLS)

fig_gray, axes_gray = plt.subplots(ROWS, COLS, figsize=(14, 10))
fig_color, axes_color = plt.subplots(ROWS, COLS, figsize=(14, 10))
fig_gray.suptitle("Чёрно-белые, 8 бит на пиксель")
fig_color.suptitle("Цветные, 24 бита на пиксель")

for ax in list(axes_gray.flat) + list(axes_color.flat):
    ax.axis("off")

print(f"{'p':<8}{'H ч/б':>10}{'K ч/б':>10}{'H цвет':>10}{'K цвет':>10}")
for i, p in enumerate(ps):
    gray = bits_to_bytes(bernoulli_bits(8 * W * Hgt, p))
    color = bits_to_bytes(bernoulli_bits(3 * 8 * W * Hgt, p))

    h_gray, k_gray = H(gray), huffman_k(gray)
    h_color, k_color = H(color), huffman_k(color)

    gray_img = Image.open(BytesIO(bmp_gray(gray, W, Hgt)))
    color_img = Image.open(BytesIO(bmp_color(color, W, Hgt)))

    ax = axes_gray.flat[i]
    ax.imshow(gray_img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(f"p = {p}\nH = {h_gray:.3f}, K = {k_gray:.3f}", fontsize=9)

    ax = axes_color.flat[i]
    ax.imshow(color_img, interpolation="nearest")
    ax.set_title(f"p = {p}\nH = {h_color:.3f}, K = {k_color:.3f}", fontsize=9)

    print(f"{p:<8}{h_gray:>10.3f}{k_gray:>10.3f}{h_color:>10.3f}{k_color:>10.3f}")

fig_gray.tight_layout()
fig_color.tight_layout()
plt.show()