import os
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RELATIONS_FILE = "Var102-ШнайдерДарина.txt"

SCORES_TEXT = """
 6  4  5  5  8  1  1  1 10  5 10  1
 3  4  5  1  8  1  1  1  3  1  5  1
 6 10  5  9  8  6 10 10 10  5 10  7
 6  8  4  1  6  6  3  5  2  3  9  7
 6  8  5  5  8  6  6 10 10  5 10  8
 7 10  7  5  8  9  6 10 10  6 10  8
 7 10  7 10  8  9  8 10 10  6 10  8
10 10  7 10  8  9  8 10 10  6 10  8
10 10  8 10  8  9 10 10 10  6 10  8
10 10  8 10  8  9 10 10 10  7 10  8
 6  5  7  6  8  6  1  5  9  6  8  8
 6  7  9  9  8 10  4  5  9  6  8  8
 6  4  1  7  3  5  4  3  7  6  8  3
 6  6 10  7  8  5 10  5  7  8 10  3
 3  1  7  3  8  5  6  4  1  2  6  3
 3  1  7  3  8  5  3  1  1  1  5  3
 3  1  4  3  8  5  3  1  1  1  5  3
 3  1  4  3  8  5  3  1  1  1  5  3
10 10  8 10  8  9 10 10 10  6 10  9
 5  2  8  4  7  7  6 10  6  6  5  9
"""

STRICT_ORDER_V1 = [5, 9, 1, 11, 12, 10, 8, 2, 7, 4, 6, 3]
QUASI_ORDER_V2 = [[1, 3, 9, 12], [4, 5, 7, 10], [2, 6, 8, 11]]


def load_scores():
    scores = np.array([[int(v) for v in line.split()]
                       for line in SCORES_TEXT.strip().split("\n")])
    if scores.shape != (20, 12):
        raise ValueError(f"Очікується (20, 12), отримано {scores.shape}")
    return scores


def build_sign_matrix(scores):
    return np.sign(scores[:, None, :] - scores[None, :, :]).astype(int)


def pareto_parts(signs):
    better = np.all(signs >= 0, axis=2) & np.any(signs > 0, axis=2)
    equal = np.all(signs == 0, axis=2)
    return better, equal


def pareto_relation(signs):
    return pareto_parts(signs)[0].astype(int)


def majority_relation(signs):
    return (signs.sum(axis=2) > 0).astype(int)


def lexicographic_relation(signs, order):
    ordered = signs[:, :, [k - 1 for k in order]]
    nonzero = ordered != 0
    first = np.take_along_axis(ordered, nonzero.argmax(axis=2)[:, :, None], axis=2)[:, :, 0]
    return (nonzero.any(axis=2) & (first > 0)).astype(int)


def berezovsky_relation(signs, classes):
    better = equal = None
    for j, criteria in enumerate(classes):
        class_better, class_equal = pareto_parts(signs[:, :, [k - 1 for k in criteria]])
        if j == 0:
            better, equal = class_better, class_equal
        else:
            better, equal = ((class_better & ~better.T) | (class_equal & better),
                             class_equal & equal)
        out_steps(j + 1, criteria, better, equal)
    return better.astype(int)


def sorted_scores(scores):
    return -np.sort(-scores, axis=1)


def podinovsky_relation(scores):
    return pareto_relation(build_sign_matrix(sorted_scores(scores)))


def find_optimal(relation):
    return [int(j) + 1 for j in np.flatnonzero(~relation.any(axis=0))]


def fmt_set(items):
    return "{" + ", ".join(str(v) for v in items) + "}" if items else "∅"


def out_steps(j, criteria, better, equal):
    incomparable = ~(better | better.T | equal)
    np.fill_diagonal(incomparable, False)
    print(f"  крок {j}, клас {fmt_set(criteria)}: |P| = {int(better.sum())}, "
          f"|I| = {int(equal.sum())}, |N| = {int(incomparable.sum())}")


def print_matrix(matrix):
    print("     " + " ".join(f"{j + 1:>2}" for j in range(matrix.shape[1])))
    for i, row in enumerate(matrix):
        print(f"  {i + 1:>2} " + " ".join(f"{int(v):>2}" for v in row))


def save_relations(relations):
    lines = []
    for number, matrix in enumerate(relations, start=1):
        lines.append(f"{number:>2} ")
        lines += ["".join(f"{int(v):>2} " for v in row) for row in matrix]
    with open(os.path.join(BASE_DIR, RELATIONS_FILE), "w", encoding="ascii", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    scores = load_scores()
    signs = build_sign_matrix(scores)
    names = ["Парето", "Мажоритарне", "Лексикографічне (V1)",
             "Березовського (V2)", "Подиновського"]
    relations = [pareto_relation(signs), majority_relation(signs),
                 lexicographic_relation(signs, STRICT_ORDER_V1)]
    print("Березовський, проміжні кроки:")
    relations.append(berezovsky_relation(signs, QUASI_ORDER_V2))
    print("\nПодиновський, відсортовані оцінки Ψ(x):")
    print_matrix(sorted_scores(scores))
    relations.append(podinovsky_relation(scores))
    for number, (name, matrix) in enumerate(zip(names, relations), start=1):
        print(f"\n{number}) {name}")
        print_matrix(matrix)
        print(f"Оптимальні альтернативи: {fmt_set(find_optimal(matrix))}")
    save_relations(relations)
    print(f"\nВідношення збережено у файл {RELATIONS_FILE}")


if __name__ == "__main__":
    main()
