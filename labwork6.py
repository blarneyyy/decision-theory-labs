import os
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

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
V_MAIN = 0.5
V_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 1)
DIGITS = 12


def load_data():
    scores = np.array([[float(v) for v in line.split()]
                       for line in SCORES_TEXT.strip().split("\n")])
    weights = np.array(WEIGHTS)
    if scores.shape != (15, 9) or weights.shape != (9,):
        raise ValueError("Очікується 15 альтернатив і 9 критеріїв")
    return scores, weights / weights.sum()


def best_worst(scores):
    return scores.max(axis=0), scores.min(axis=0)


def regret_terms(scores, weights, f_best, f_worst):
    return weights * (f_best - scores) / (f_best - f_worst)


def s_r_values(terms):
    return terms.sum(axis=1), terms.max(axis=1)


def normalized(values):
    return (values - values.min()) / (values.max() - values.min())


def q_values(S, R, v):
    return v * normalized(S) + (1 - v) * normalized(R)


def rank_by(values):
    keys = np.round(values, DIGITS)
    return [int(k) for k in np.lexsort((np.arange(len(values)), keys))]


def compromise(S, R, Q):
    order = rank_by(Q)
    first, second = order[0], order[1]
    dq = 1 / (len(Q) - 1)
    advantage = Q[second] - Q[first]
    c1 = round(advantage, DIGITS) >= round(dq, DIGITS)
    c2 = (round(S[first], DIGITS) == round(S.min(), DIGITS)
          or round(R[first], DIGITS) == round(R.min(), DIGITS))
    if c1 and c2:
        solution = [first]
    elif c1:
        solution = [first, second]
    else:
        solution = [k for k in order if round(Q[k] - Q[first], DIGITS) < round(dq, DIGITS)]
    return order, advantage, dq, c1, c2, solution


def topsis_closeness(scores, weights):
    V = weights * scores / np.sqrt((scores ** 2).sum(axis=0))
    d_pis = np.sqrt(((V - V.max(axis=0)) ** 2).sum(axis=1))
    d_nis = np.sqrt(((V - V.min(axis=0)) ** 2).sum(axis=1))
    return d_nis / (d_pis + d_nis)


def spearman(order_a, order_b):
    n = len(order_a)
    pos_a = {k: i for i, k in enumerate(order_a)}
    pos_b = {k: i for i, k in enumerate(order_b)}
    d2 = sum((pos_a[k] - pos_b[k]) ** 2 for k in pos_a)
    return 1 - 6 * d2 / (n * (n * n - 1))


def plot_q_lines(S, R, path, alternatives):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = [("#c2185b", "-"), ("#e57399", "--"), ("#7b3f61", "-."), ("#d48aa6", ":")]
    vs = np.linspace(0, 1, 101)
    Sn, Rn = normalized(S), normalized(R)
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    for (color, ls), k in zip(styles, alternatives):
        ax.plot(vs, vs * Sn[k] + (1 - vs) * Rn[k], color=color, ls=ls, lw=2.2, label=f"A{k + 1}")
    ax.axvline(V_MAIN, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("параметр v")
    ax.set_ylabel("Q")
    ax.set_xticks(V_GRID)
    ax.grid(color="#f3dbe3", lw=0.8)
    ax.legend(fontsize=9, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def alts(ks):
    return ", ".join(f"A{k + 1}" for k in ks)


def print_terms(terms):
    print("       " + " ".join(f"{'k' + str(j + 1):>7}" for j in range(terms.shape[1])))
    for k, row in enumerate(terms):
        print(f"  A{k + 1:<3}" + " ".join(f"{v:7.4f}" for v in row))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    scores, weights = load_data()
    f_best, f_worst = best_worst(scores)
    terms = regret_terms(scores, weights, f_best, f_worst)
    S, R = s_r_values(terms)
    print("Найкращі та найгірші значення критеріїв:")
    print("      " + " ".join(f"{'k' + str(j + 1):>4}" for j in range(len(f_best))))
    print("f*    " + " ".join(f"{v:4.0f}" for v in f_best))
    print("f-    " + " ".join(f"{v:4.0f}" for v in f_worst))
    print("\nЗважені нормалізовані інтервали:")
    print_terms(terms)
    Q = q_values(S, R, V_MAIN)
    order, adv, dq, c1, c2, sol = compromise(S, R, Q)
    print(f"\nS* = {S.min():.4f}, S- = {S.max():.4f}, R* = {R.min():.4f}, R- = {R.max():.4f}")
    print(f"          S        R        Q (v = {V_MAIN})")
    for k in range(len(Q)):
        print(f"  A{k + 1:<3} {S[k]:7.4f}  {R[k]:7.4f}  {Q[k]:7.4f}")
    print("\nРанжування за S: " + " ≻ ".join(f"A{k + 1}" for k in rank_by(S)))
    print("Ранжування за R: " + " ≻ ".join(f"A{k + 1}" for k in rank_by(R)))
    print("Ранжування за Q: " + " ≻ ".join(f"A{k + 1}" for k in order))
    print(f"DQ = {dq:.4f}, Q(a'') - Q(a') = {adv:.4f}")
    print(f"C1: {'виконується' if c1 else 'не виконується'}, C2: {'виконується' if c2 else 'не виконується'}")
    print(f"Компромісний розв'язок: {{{alts(sol)}}}")
    print("\nДослідження параметра v:")
    print("   v   Q(a'')-Q(a')  C1   C2   розв'язок        ранжування за Q")
    for v in V_GRID:
        Qv = q_values(S, R, v)
        o, a, _, c1v, c2v, s = compromise(S, R, Qv)
        print(f"  {v:.1f}     {a:.4f}     {'+' if c1v else '-'}    {'+' if c2v else '-'}   "
              f"{'{' + alts(s) + '}':<16} " + ", ".join(f"A{k + 1}" for k in o))
    c_topsis = topsis_closeness(scores, weights)
    order_topsis = rank_by(-c_topsis)
    print("\nПорівняння з TOPSIS:")
    print("TOPSIS:          " + " ≻ ".join(f"A{k + 1}" for k in order_topsis))
    print("VIKOR (v = 0.5): " + " ≻ ".join(f"A{k + 1}" for k in order))
    print(f"Коефіцієнт Спірмена: {spearman(order_topsis, order):.4f}")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_q_lines(S, R, os.path.join(PLOTS_DIR, "q_vs_v.png"), order[:4])
    print("\nГрафік збережено у файл plots/q_vs_v.png")


if __name__ == "__main__":
    main()
