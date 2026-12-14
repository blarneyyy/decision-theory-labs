import os
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

SCORES_TEXT = """
 1 10  4  1  5 10  8  4  5  9  2  9
 3  8  8  4  7  5  6  3  6  4  4  9
 1  6 10 10  5  4  5  6  4 10 10  5
 1  3  1  4  2  7 10  4  8  4  3  2
 3  1  5  3  4 10  8  6  8  6  7  9
 6  7  7 10  2  6  5  8  5  7  8  5
 9  5  6  4  4  8  6  4  3  2  3  7
 5  6  8  6  6  8  5  4  1  9  4  7
 3  9  5 10  9 10  2  8  7  7  7  6
 5  5  6  1  3  9  4  6  3  6  6 10
 6  6  7  8 10  6  5  9  9  2  8  1
 6  7  4  2  3  7  9  5  6  3  3  5
 6 10 10  2  9  2  4  3  2  1  2  3
 2  9  3  5  9  7  7  8  2  1  3  4
 3 10  1  4  8  2  3  1  5  2  3  7
"""
WEIGHTS = [6, 1, 5, 10, 8, 7, 2, 5, 2, 4, 9, 9]
C_THRESHOLD = 0.630
D_THRESHOLD = 0.370
C_GRID = np.round(np.arange(0.50, 1.0001, 0.05), 2)
D_GRID = np.round(np.arange(0.05, 0.5001, 0.05), 2)
EPS = 1e-9


def load_data():
    scores = np.array([[int(v) for v in line.split()]
                       for line in SCORES_TEXT.strip().split("\n")])
    weights = np.array(WEIGHTS)
    if scores.shape != (15, 12) or weights.shape != (12,):
        raise ValueError("Очікується 15 альтернатив і 12 критеріїв")
    return scores, weights


def concordance_matrix(scores, weights):
    not_worse = scores[:, None, :] >= scores[None, :, :]
    C = (not_worse * weights).sum(axis=2) / weights.sum()
    np.fill_diagonal(C, 0.0)
    return C


def discordance_matrix(scores, weights):
    n = len(scores)
    ranges = scores.max(axis=0) - scores.min(axis=0)
    D = np.ones((n, n))
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            worse = scores[a] < scores[b]
            if not worse.any():
                D[a, b] = 0.0
            else:
                loss = weights[worse] * (scores[b, worse] - scores[a, worse])
                D[a, b] = loss.max() / (weights[worse] * ranges[worse]).max()
    return D


def build_relation(C, D, c, d):
    return ((C >= c - EPS) & (D <= d + EPS)).astype(int)


def has_cycle(R):
    n = len(R)
    state = [0] * n

    def visit(u):
        state[u] = 1
        for v in np.flatnonzero(R[u]):
            if state[v] == 1 or (state[v] == 0 and visit(v)):
                return True
        state[u] = 2
        return False

    return any(state[u] == 0 and visit(u) for u in range(n))


def upper_cut(R, x):
    return set(np.flatnonzero(R[:, x]).tolist())


def neumann_morgenstern(R):
    n = len(R)
    cuts = [upper_cut(R, x) for x in range(n)]
    S = [{x for x in range(n) if not cuts[x]}]
    Q = [set(S[0])]
    while True:
        new = {x for x in range(n) if x not in S[-1] and cuts[x] <= S[-1]}
        if not new:
            break
        S.append(S[-1] | new)
        Q.append(Q[-1] | {x for x in new if not cuts[x] & Q[-1]})
    return S, Q


def check_stability(R, kernel):
    kernel = sorted(kernel)
    rest = [x for x in range(len(R)) if x not in kernel]
    internal = not R[np.ix_(kernel, kernel)].any()
    external = bool(R[np.ix_(kernel, rest)].any(axis=0).all()) if rest else True
    return internal, external


def find_kernels(R):
    if not has_cycle(R):
        return [frozenset(neumann_morgenstern(R)[1][-1])]
    n = len(R)
    kernels = []
    for mask in range(1, 1 << n):
        kernel = [i for i in range(n) if mask >> i & 1]
        if all(check_stability(R, kernel)):
            kernels.append(frozenset(kernel))
    return kernels


def study_thresholds(C, D):
    results = {}
    for d in D_GRID:
        for c in C_GRID:
            R = build_relation(C, D, c, d)
            results[(c, d)] = (find_kernels(R), has_cycle(R), int(R.sum()))
    return results


def group_kernels(results):
    regions = {}
    for point, (kernels, _, _) in results.items():
        for kernel in kernels:
            regions.setdefault(kernel, []).append(point)
    order = sorted(regions, key=lambda k: (len(k), sorted(k)))
    return [(k, sorted(regions[k])) for k in order]


def value_ranges(values, grid):
    idx = sorted(int(np.argmin(np.abs(grid - v))) for v in values)
    parts, start = [], idx[0]
    for prev, cur in zip(idx, idx[1:] + [None]):
        if cur != prev + 1:
            parts.append((grid[start], grid[prev]))
            start = cur
    return tuple(parts)


def describe_region(points):
    by_c = {}
    for c, d in points:
        by_c.setdefault(c, []).append(d)
    rows = []
    for c in sorted(by_c):
        d_parts = value_ranges(by_c[c], D_GRID)
        if rows and rows[-1][1] == d_parts and value_ranges([rows[-1][0][1], c], C_GRID) == ((rows[-1][0][1], c),):
            rows[-1] = ((rows[-1][0][0], c), d_parts)
        else:
            rows.append(((c, c), d_parts))
    span = lambda lo, hi: f"{lo:.2f}" if lo == hi else f"{lo:.2f}–{hi:.2f}"
    return "; ".join(f"c = {span(*cs)}, d = " + ", ".join(span(*p) for p in ds)
                     for cs, ds in rows)


def plot_regions_map(groups, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    number = {k: i + 1 for i, (k, _) in enumerate(groups)}
    sizes = np.zeros((len(D_GRID), len(C_GRID)))
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=200)
    for j, c in enumerate(C_GRID):
        for i, d in enumerate(D_GRID):
            kernels = results[(c, d)][0]
            sizes[i, j] = max(len(k) for k in kernels) if kernels else 0
    from matplotlib.colors import LinearSegmentedColormap
    pink = LinearSegmentedColormap.from_list("pastel_pink", ["#fff4f7", "#f7c6d4", "#e494ad"])
    im = ax.imshow(sizes, origin="lower", cmap=pink, vmin=0, vmax=15,
                   extent=(0.475, 1.025, 0.025, 0.525), aspect="auto")
    for j, c in enumerate(C_GRID):
        for i, d in enumerate(D_GRID):
            kernels = results[(c, d)][0]
            label = "/".join(str(number[k]) for k in kernels) or "–"
            ax.text(c, d, label, ha="center", va="center", fontsize=7, color="#3a2a30")
    for x in np.arange(0.475, 1.03, 0.05):
        ax.axvline(x, color="white", lw=1.2)
    for y in np.arange(0.025, 0.53, 0.05):
        ax.axhline(y, color="white", lw=1.2)
    ax.set_xticks(C_GRID)
    ax.set_yticks(D_GRID)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("поріг узгодження c")
    ax.set_ylabel("поріг неузгодження d")
    fig.colorbar(im, ax=ax, label="розмір ядра")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fmt_set(items):
    return "{" + ", ".join(f"A{v + 1}" for v in sorted(items)) + "}" if items else "∅"


def print_matrix(M, fmt):
    n = M.shape[1]
    width = len(fmt.format(0.0)) if "f" in fmt else 2
    print("     " + " ".join(f"{j + 1:>{width}}" for j in range(n)))
    for i, row in enumerate(M):
        print(f"  {i + 1:>2} " + " ".join(fmt.format(v) for v in row))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    scores, weights = load_data()
    C = concordance_matrix(scores, weights)
    D = discordance_matrix(scores, weights)
    print("Матриця індексів узгодження C:")
    print_matrix(C, "{:5.3f}")
    print("\nМатриця індексів неузгодження D:")
    print_matrix(D, "{:5.3f}")
    R = build_relation(C, D, C_THRESHOLD, D_THRESHOLD)
    print(f"\nВідношення R (c = {C_THRESHOLD:.3f}, d = {D_THRESHOLD:.3f}):")
    print_matrix(R, "{:>2}")
    print(f"Кількість пар у R: {R.sum()}, цикли: {'є' if has_cycle(R) else 'немає'}")
    S, Q = neumann_morgenstern(R)
    print("\nПобудова ядра:")
    for i, (s, q) in enumerate(zip(S, Q)):
        print(f"S{i} = {fmt_set(s)}")
        print(f"Q{i} = {fmt_set(q)}")
    kernel = Q[-1]
    internal, external = check_stability(R, kernel)
    print(f"Ядро X* = {fmt_set(kernel)}")
    print(f"Внутрішня стійкість: {internal}")
    print(f"Зовнішня стійкість:  {external}")
    results = study_thresholds(C, D)
    groups = group_kernels(results)
    number = {k: i + 1 for i, (k, _) in enumerate(groups)}
    print("\nДослідження: номери ядер для кожної пари (c, d), * - є цикли")
    print("   d \\ c " + " ".join(f"{c:>6.2f}" for c in C_GRID))
    for d in reversed(D_GRID):
        cells = []
        for c in C_GRID:
            kernels, cyclic, _ = results[(c, d)]
            label = "/".join(str(number[k]) for k in kernels) or "-"
            cells.append(f"{label + ('*' if cyclic else ''):>6}")
        print(f"   {d:4.2f}  " + " ".join(cells))
    print("\nЯдра:")
    for i, (k, points) in enumerate(groups, start=1):
        print(f"{i:>2}. {fmt_set(k)}: {describe_region(points)}")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_regions_map(groups, results, os.path.join(PLOTS_DIR, "regions_map.png"))
    print("\nГрафік збережено у файл plots/regions_map.png")


if __name__ == "__main__":
    main()
