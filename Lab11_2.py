from math import ceil
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from main import hash_bytes, tea_bytes, rc4_bytes, bmp_gray, H, huffman_k

W, Hgt = 512, 512
KEY = [0x01234567, 0x89ABCDEF, 0xFEDCBA98, 0x76543210]


def show(ax, data, title, h, k):
    img = Image.open(BytesIO(bmp_gray(data, W, Hgt)))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(f"{title}\nH = {h:.4f}, K = {k:.4f}", fontsize=10)
    ax.axis("off")


sources = {
    "Хеш SHA-256": hash_bytes(W * Hgt),
    "Блочный TEA": tea_bytes(W * Hgt, KEY),
    "Поточный RC4": rc4_bytes(W * Hgt, [1, 2, 3, 4, 5]),
}

fig_gen, axes_gen = plt.subplots(1, len(sources), figsize=(15, 5.5))
fig_gen.suptitle("Криптографические генераторы")

print(f"{'Генератор':<20}{'H':>10}{'Макс. H':>10}{'K':>10}")
for i, (title, data) in enumerate(sources.items()):
    h, k = H(data), huffman_k(data)
    show(axes_gen[i], data, title, h, k)
    print(f"{title:<20}{h:>10.4f}{8:>10}{k:>10.4f}")

rounds_list = [1, 2, 3, 4, 8, 32]
COLS = 3
ROWS = ceil(len(rounds_list) / COLS)

fig_tea, axes_tea = plt.subplots(ROWS, COLS, figsize=(15, 10))
fig_tea.suptitle("TEA: зависимость от числа раундов")
for ax in axes_tea.flat:
    ax.axis("off")

print(f"\n{'Раунды TEA':<20}{'H':>10}{'K':>10}")
for i, rounds in enumerate(rounds_list):
    data = tea_bytes(W * Hgt, KEY, rounds)
    h, k = H(data), huffman_k(data)
    show(axes_tea.flat[i], data, f"TEA, раундов: {rounds}", h, k)
    print(f"{rounds:<20}{h:>10.4f}{k:>10.4f}")

fig_gen.tight_layout()
fig_tea.tight_layout()
plt.show()
