import sys
import numpy as np

SCORES_TEXT = """
 9  9  8  1  1  4  7  4  7
 8  9  1  6  1 10 10  2  7
 4 10  5  6  9 10  7  3  4
10  8  3  5  6  2 10  2 10
10  3 10  8  7  7  9  4  7
 9  7  6  6  1  8 10  6  1
 7  7  3  8  7  3  8  6  5
 4 10  9  2 10  9  6  6  1
 3  6  2  4  4  7 10 10  4
 5  1  8 10  5  7 10  3  3
 2  8  7  6 10  1 10  3  1
 2  4  7 10  7  1  3 10  8
 4  1  6  4  4  6  3  7  2
 8  6  9  1  5  7  2 10  8
 6  3  8  1 10  9  5  8  1
"""
WEIGHTS = [0.07, 0.17, 0.17, 0.18, 0.07, 0.08, 0.03, 0.11, 0.12]


def load_data():
    scores = np.array([[float(v) for v in line.split()]
                       for line in SCORES_TEXT.strip().split("\n")])
    weights = np.array(WEIGHTS)
    if scores.shape != (15, 9) or weights.shape != (9,):
        raise ValueError("Очікується 15 альтернатив і 9 критеріїв")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Сума вагових коефіцієнтів має дорівнювати 1")
    return scores, weights


def normalize(scores):
    return scores / np.sqrt((scores ** 2).sum(axis=0))


def weighted(normalized, weights):
    return normalized * weights


def ideal_points(weighted_scores):
    return weighted_scores.max(axis=0), weighted_scores.min(axis=0)


def distances(weighted_scores, point):
    return np.sqrt(((weighted_scores - point) ** 2).sum(axis=1))


def closeness(d_pis, d_nis):
    return d_nis / (d_pis + d_nis)


def ranking(scores_c):
    return [int(k) for k in np.argsort(-scores_c, kind="stable")]


def print_matrix(M, title):
    print(title)
    print("       " + " ".join(f"{'k' + str(j + 1):>7}" for j in range(M.shape[1])))
    for i, row in enumerate(M):
        print(f"  A{i + 1:<3}" + " ".join(f"{v:7.4f}" for v in row))


def print_point(name, point):
    print(f"{name:<4}" + " ".join(f"{v:7.4f}" for v in point))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    scores, weights = load_data()
    R = normalize(scores)
    V = weighted(R, weights)
    pis, nis = ideal_points(V)
    d_pis = distances(V, pis)
    d_nis = distances(V, nis)
    C = closeness(d_pis, d_nis)
    order = ranking(C)
    print_matrix(R, "Нормалізовані оцінки r:")
    print()
    print_matrix(V, "Зважені нормалізовані оцінки v:")
    print("\nУтопічна та антиутопічна точки:")
    print("       " + " ".join(f"{'k' + str(j + 1):>7}" for j in range(len(pis))))
    print_point("PIS", pis)
    print_point("NIS", nis)
    print("\nВідстані та ступінь наближеності:")
    print("          D*       D-       C*   ранг")
    place = {k: i + 1 for i, k in enumerate(order)}
    for k in range(len(C)):
        print(f"  A{k + 1:<3} {d_pis[k]:7.4f}  {d_nis[k]:7.4f}  {C[k]:7.4f}  {place[k]:>4}")
    print("\nРанжування: " + " ≻ ".join(f"A{k + 1}" for k in order))
    best = order[0]
    print(f"Найкраща альтернатива: A{best + 1} (C* = {C[best]:.4f})")


if __name__ == "__main__":
    main()
