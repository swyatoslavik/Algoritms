from main import lcg, lcg_period, hull_dobell

cases = {
    "Период 1-2": [(1, 0, 100, 7), (0, 5, 100, 3), (99, 0, 100, 7)],
    "Большой период, но меньше M": [(3, 1, 1024, 0), (11, 7, 1000, 0), (2, 0, 101, 1)],
    "Период равен M": [(5, 1, 1024, 0), (21, 3, 100, 0), (4097, 12345, 65536, 0)],
}

print(f"{'A':>6}{'C':>7}{'M':>7}{'X0':>4}{'Период':>9}{'Предпериод':>12}{'Х-Д':>6}   Начало последовательности")
for title, params in cases.items():
    print(f"\n{title}")
    for a, c, m, x0 in params:
        period, pre = lcg_period(a, c, m, x0)
        conds = "".join("+" if ok else "-" for ok in hull_dobell(a, c, m))
        print(f"{a:>6}{c:>7}{m:>7}{x0:>4}{period:>9}{pre:>12}{conds:>6}   {[x0] + lcg(a, c, m, x0, 6)}")
