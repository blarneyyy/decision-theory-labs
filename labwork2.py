import os
import sys
import numpy as np

OUTPUT_FILE = "results.txt"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

R1_8_TEXT = """
R1
1 0 1 1 0 1 0 0
1 0 1 0 1 1 0 1
1 0 1 1 0 1 0 0
0 1 0 0 0 0 0 0
0 1 1 1 1 0 0 0
1 0 0 0 1 1 0 1
1 0 0 1 0 0 1 1
1 0 1 0 0 1 0 1
R2
0 0 0 0 1 0 0 0
1 0 0 0 1 0 0 0
1 1 0 0 1 1 1 0
1 1 1 0 1 1 1 0
0 0 0 0 0 0 0 0
1 1 0 0 1 0 0 0
1 1 0 0 1 1 0 0
1 1 1 1 1 1 1 0
R3
0 1 1 1 0 0 1 0
0 1 0 0 1 1 1 0
0 0 0 1 1 1 0 1
0 0 0 0 1 0 0 0
0 0 0 1 1 1 1 0
0 1 0 0 1 1 1 0
0 0 0 0 1 0 0 0
0 0 1 0 0 0 0 0
R4
0 0 0 1 1 0 1 0
0 0 0 1 1 0 1 0
1 1 0 1 1 0 1 1
0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0
1 1 0 1 1 0 1 1
0 0 0 0 0 0 0 0
0 0 0 1 1 0 1 0
R5
1 1 0 0 1 0 1 0
1 1 0 0 1 0 1 0
1 1 1 1 1 1 1 1
1 1 1 1 1 1 1 1
1 1 0 0 1 0 1 0
1 1 0 0 1 1 1 0
1 1 0 0 1 0 1 0
1 1 1 1 1 1 1 1
R6
1 1 1 1 1 1 1 1
0 1 0 1 0 1 1 1
0 1 1 1 1 1 1 1
0 0 0 1 0 1 1 1
0 1 0 1 1 1 1 1
0 0 0 0 0 1 0 0
0 0 0 0 0 1 1 1
0 0 0 0 0 1 0 1
R7
1 0 0 0 0 0 0 0
0 1 0 0 1 0 0 1
0 0 1 1 0 1 1 0
0 0 1 1 0 1 1 0
0 1 0 0 1 0 0 1
0 0 1 1 0 1 1 0
0 0 1 1 0 1 1 0
0 1 0 0 1 0 0 1
R8
1 1 1 0 0 1 0 0
1 1 1 0 0 1 0 0
1 1 1 0 0 1 0 0
1 1 1 1 1 1 1 1
1 1 1 1 1 1 1 1
1 1 1 0 0 1 0 0
1 1 1 1 1 1 1 1
1 1 1 0 0 1 0 1
"""

R1_10_TEXT = """
R1
0 1 0 0 0 0 1 0 1 1 0 0 0 1 1
0 0 0 1 0 0 1 1 0 1 0 0 0 0 0
0 1 0 1 1 0 1 0 1 1 0 1 0 0 0
0 0 0 0 1 1 1 0 0 1 1 1 1 1 0
0 0 0 0 0 1 1 0 0 1 0 1 0 1 1
0 0 0 0 0 0 1 1 1 1 1 0 1 0 1
0 0 0 0 0 0 0 0 1 0 1 0 1 0 1
0 0 0 0 0 0 0 0 0 1 0 0 1 1 1
0 0 0 0 0 0 0 0 0 1 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 1 1 1 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
R2
0 0 0 0 1 1 0 1 0 0 0 1 1 1 0
0 0 1 0 0 0 1 0 0 0 0 1 1 1 1
1 0 0 1 1 0 1 1 0 1 0 1 0 1 0
0 0 0 0 1 1 0 0 0 0 1 0 0 0 0
0 0 0 0 0 1 0 1 1 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 0 1 1 1 0 1
1 0 0 0 0 1 0 1 1 1 0 1 1 1 0
0 0 0 0 0 0 0 0 0 1 0 0 0 0 1
0 0 0 0 0 0 0 0 0 1 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 1 1 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 1 0 0
0 0 0 0 0 0 0 0 0 0 1 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
R3
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 0 1 1 1 1 1 0 0 1 0 0 0 0
1 1 0 1 1 1 1 1 0 0 1 1 0 0 0
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
R4
0 0 1 1 0 0 0 0 1 0 1 1 1 1 0
1 0 0 1 0 1 1 0 0 1 0 0 1 0 1
0 0 0 1 1 0 1 1 1 1 0 0 0 0 1
0 0 0 0 1 1 1 0 0 1 1 0 0 0 1
0 0 0 0 0 1 0 0 1 0 0 1 0 1 0
0 0 0 0 0 0 0 1 1 1 0 0 1 1 1
0 0 0 0 0 0 0 1 1 1 1 1 1 0 1
0 0 0 0 0 0 0 0 1 1 0 1 0 0 1
0 0 0 0 0 0 0 0 0 1 1 1 0 0 0
0 0 0 0 0 0 0 0 0 0 1 0 1 1 1
0 0 0 0 0 0 0 0 0 0 0 1 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 1 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 1 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
R5
0 0 1 1 0 0 1 0 0 0 1 0 0 1 0
1 0 1 0 0 1 1 0 1 0 1 1 0 1 0
0 0 0 1 0 1 1 0 1 1 1 0 1 1 0
0 1 0 0 0 1 0 1 0 0 0 1 1 0 0
1 1 1 1 0 1 0 0 0 0 0 1 0 0 1
1 0 0 0 0 0 1 0 0 0 1 1 1 0 1
0 0 0 1 1 0 0 1 1 1 1 0 1 0 1
1 1 1 0 1 1 0 0 0 1 1 1 1 0 0
1 0 0 1 1 1 0 1 0 1 1 0 0 0 0
1 1 0 1 1 1 0 0 0 0 0 0 0 1 0
0 0 0 1 1 0 0 0 0 1 0 0 0 0 1
1 0 1 0 0 0 1 0 1 1 1 0 0 0 0
1 1 0 0 1 0 0 0 1 1 1 1 0 1 0
0 0 0 1 1 1 1 1 1 0 1 1 0 0 1
1 1 1 1 0 0 0 1 1 1 0 1 1 0 0
R6
1 0 0 0 0 1 0 0 1 0 0 1 0 0 1
1 0 0 1 1 1 1 0 1 1 0 1 0 1 1
0 0 0 0 0 0 0 1 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 1 0 0 0 0 0
1 0 0 0 0 1 0 0 1 0 0 1 0 0 1
0 0 0 1 0 0 0 0 0 0 0 0 0 0 0
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 0 0 1 0 0 1 0 0 1 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 1 1 1 1 0 1 1 0 1 0 1 1
1 0 0 0 0 1 0 0 1 0 0 1 0 0 1
1 0 0 1 1 1 1 0 1 1 0 1 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 0 0 1 0 0 1 0 0 1 0 0 1
R7
0 0 0 1 0 1 0 0 0 1 1 1 0 0 1
1 0 0 1 1 1 0 1 0 0 0 0 0 1 0
0 0 0 1 0 0 1 0 1 1 0 0 1 0 0
0 0 0 0 0 0 0 1 0 0 0 1 1 0 1
0 0 1 0 0 1 1 1 1 1 0 0 0 1 0
0 0 0 0 0 0 1 1 1 1 0 1 1 1 0
0 0 0 0 0 0 0 0 0 0 0 0 1 0 0
0 0 0 0 0 0 1 0 1 1 1 0 1 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 1 0 1 0 0 1 1 1 0
0 0 0 0 0 0 0 0 1 0 0 1 1 0 1
0 0 0 0 0 0 0 0 0 0 0 0 1 1 1
0 0 0 0 0 0 0 0 1 0 0 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 0 0 0 0 1 0
R8
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
1 0 1 0 1 0 0 1 1 0 1 1 1 0 1
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 0 1 0 1 0 0 1 1 0 1 0 1 0 1
R9
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 1 1 1 1 1 0 1 0 0 0 1 1 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 1 1 1 1 1 0 1 0 0 0 1 1 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 1 1 1 1 1 0 1 0 0 0 1 1 0 0
1 1 1 1 1 1 0 1 0 0 0 1 1 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 1 1 1 1 1 0 1 0 0 0 1 1 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
R10
0 1 1 0 1 1 1 0 1 0 0 0 1 1 0
0 0 1 1 0 0 1 0 1 0 1 1 1 0 0
0 0 0 0 1 0 0 0 0 1 0 1 1 1 1
0 0 0 0 0 1 1 1 0 1 1 1 1 1 1
0 0 0 0 0 1 0 0 0 1 0 0 1 0 0
0 0 0 0 0 0 1 1 0 0 0 1 0 1 0
0 0 0 0 0 0 0 0 1 1 0 0 0 0 1
0 0 0 0 0 0 1 0 0 0 1 0 1 1 0
0 0 0 0 0 0 0 0 0 0 1 1 1 0 1
0 0 0 0 0 0 0 0 0 0 1 0 1 1 0
0 0 0 0 0 0 0 0 0 0 0 1 1 1 1
0 0 0 0 0 0 0 0 0 0 0 0 1 1 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 1 0
"""


def parse_relations(text, size):
    lines = [ln.strip() for ln in text.split("\n")]
    relations = {}
    i = 0
    while i < len(lines):
        if lines[i].startswith("R"):
            idx = int(lines[i].split()[0][1:])
            rows = []
            for r in range(size):
                i += 1
                row = [int(v) for v in lines[i].split()]
                if len(row) != size:
                    raise ValueError(f"R{idx}, рядок {r + 1}: очікується {size} "
                                     f"чисел, а отримано {len(row)}")
                rows.append(row)
            relations[idx] = np.array(rows, dtype=int)
        i += 1
    return relations


def clear_results_file():
    open(os.path.join(BASE_DIR, OUTPUT_FILE), "w", encoding="utf-8").close()


def out(data="", end="\n"):
    print(data, end=end)
    with open(os.path.join(BASE_DIR, OUTPUT_FILE), "a", encoding="utf-8") as f:
        f.write(str(data) + end)


def fmt_set(s, base=1):
    if not s:
        return "∅"
    return "{" + ", ".join(str(x + base) for x in sorted(s)) + "}"


def lower_cut(M: np.ndarray, x: int) -> set:
    return set(np.nonzero(M[x, :] == 1)[0].tolist())


def upper_cut(M: np.ndarray, x: int) -> set:
    return set(np.nonzero(M[:, x] == 1)[0].tolist())


def is_asymmetric(M: np.ndarray) -> bool:
    n = len(M)
    return not np.any((M == 1) & (M.T == 1))


def domination_blocking(M: np.ndarray) -> dict:
    n = len(M)
    omega = set(range(n))
    asym = is_asymmetric(M)
    res = {"asymmetric": asym}
    if asym:
        res["X*_P"] = {x for x in range(n) if lower_cut(M, x) == omega - {x}}
        res["X0_P"] = {x for x in range(n) if upper_cut(M, x) == set()}
    else:
        res["X*_R"] = {x for x in range(n) if lower_cut(M, x) == omega}
        res["X**_R"] = {x for x in range(n)
                        if lower_cut(M, x) == omega and upper_cut(M, x) == {x}}
        res["X0_R"] = {x for x in range(n) if upper_cut(M, x) <= lower_cut(M, x)}
        res["X00_R"] = {x for x in range(n) if upper_cut(M, x) <= {x}}
    return res


def print_domination_blocking(M, idx):
    res = domination_blocking(M)
    out(f"R{idx}: асиметричне={res['asymmetric']}")
    if res["asymmetric"]:
        out(f"  X*_P  = {fmt_set(res['X*_P'])}")
        out(f"  X0_P  = {fmt_set(res['X0_P'])}")
    else:
        out(f"  X*_R  = {fmt_set(res['X*_R'])}")
        out(f"  X**_R = {fmt_set(res['X**_R'])}")
        out(f"  X0_R  = {fmt_set(res['X0_R'])}")
        out(f"  X00_R = {fmt_set(res['X00_R'])}")
    out()
    return res


def has_cycle(M: np.ndarray) -> bool:
    n = len(M)
    state = [0] * n

    def dfs(v):
        state[v] = 1
        for u in range(n):
            if M[v][u] == 1:
                if state[u] == 1:
                    return True
                if state[u] == 0 and dfs(u):
                    return True
        state[v] = 2
        return False

    return any(state[v] == 0 and dfs(v) for v in range(n))


def find_a_cycle(M: np.ndarray):
    n = len(M)
    state = [0] * n
    path = []

    def dfs(v):
        state[v] = 1
        path.append(v)
        for u in range(n):
            if M[v][u] == 1:
                if state[u] == 1:
                    j = path.index(u)
                    return path[j:] + [u]
                if state[u] == 0:
                    found = dfs(u)
                    if found is not None:
                        return found
        state[v] = 2
        path.pop()
        return None

    for v in range(n):
        if state[v] == 0:
            found = dfs(v)
            if found is not None:
                return found
    return None


def neumann_morgenstern(M: np.ndarray) -> dict:
    n = len(M)
    omega = set(range(n))

    S = [{x for x in range(n) if upper_cut(M, x) == set()}]
    while len(S[-1]) < n:
        cur = S[-1]
        nxt = cur | {x for x in range(n) if upper_cut(M, x) <= cur}
        if nxt == cur:
            break
        S.append(nxt)

    Q = [set(S[0])]
    for i in range(1, len(S)):
        diff = S[i] - S[i - 1]
        add = {x for x in diff if upper_cut(M, x) & Q[-1] == set()}
        Q.append(Q[-1] | add)

    solution = Q[-1]
    internal = not np.any(M[np.ix_(list(solution), list(solution))] == 1) \
        if solution else True
    external = all(
        any(M[a][b] == 1 for a in solution) for b in (omega - solution)
    ) if solution != omega else True

    return {"S": S, "Q": Q, "solution": solution,
            "internal_stable": internal, "external_stable": external}


def print_nm(M, idx):
    nm = neumann_morgenstern(M)
    w = max(len(fmt_set(s)) for s in nm["S"])
    for i, (s, q) in enumerate(zip(nm["S"], nm["Q"])):
        out(f"  S{i:<2} = {fmt_set(s):<{w}}   Q{i:<2} = {fmt_set(q)}")
    out(f"  Розв'язок Неймана-Моргенштерна: {fmt_set(nm['solution'])}")
    out(f"  Внутрішня стійкість: {nm['internal_stable']}")
    out(f"  Зовнішня стійкість:  {nm['external_stable']}")
    out()
    return nm


def pin_type(M: np.ndarray, x: int, y: int) -> str:
    a, b = M[x][y], M[y][x]
    if a == 1 and b == 0:
        return "P"
    if a == 1 and b == 1:
        return "I"
    if a == 0 and b == 0:
        return "N"
    return "."


def s_k_sets(M: np.ndarray) -> dict:
    n = len(M)
    Hp = [set() for _ in range(n)]
    Hi = [set() for _ in range(n)]
    Hn = [set() for _ in range(n)]
    for x in range(n):
        for y in range(n):
            t = pin_type(M, x, y)
            if t == "P":
                Hp[x].add(y)
            elif t == "I":
                Hi[x].add(y)
            elif t == "N":
                Hn[x].add(y)
    return {
        1: [Hp[x] | Hi[x] | Hn[x] for x in range(n)],
        2: [Hp[x] | Hn[x] for x in range(n)],
        3: [Hp[x] | Hi[x] for x in range(n)],
        4: [Hp[x] for x in range(n)],
    }


def k_optimization(M: np.ndarray) -> dict:
    n = len(M)
    omega = set(range(n))
    Sk = s_k_sets(M)
    result = {"S": Sk}
    for k in (1, 2, 3, 4):
        sets_ = Sk[k]
        kmax = {x for x in range(n)
                if all(sets_[y] <= sets_[x] for y in range(n) if y != x)}
        kopt = {x for x in range(n) if sets_[x] == omega}
        result[f"k{k}_max"] = kmax
        result[f"k{k}_opt"] = kopt
    return result


def print_k_optimization(M, idx):
    ko = k_optimization(M)
    for k in (1, 2, 3, 4):
        out(f"  k{k}-max = {fmt_set(ko[f'k{k}_max'])}   "
            f"k{k}-opt = {fmt_set(ko[f'k{k}_opt'])}")
    out()
    return ko


def print_matrix(M):
    n = len(M)
    out("     " + " ".join(f"{j + 1:>2}" for j in range(n)))
    for i in range(n):
        out(f"  {i + 1:>2} " + " ".join(f"{int(v):>2}" for v in M[i]))
    out()


def draw_relation_graph(M, name, graphs_dir=None):
    try:
        import math
        import graphviz
        graphs_dir = graphs_dir or os.path.join(BASE_DIR, "graphs")
        os.makedirs(graphs_dir, exist_ok=True)
        n = len(M)
        dot = graphviz.Digraph(name=f"R{name}", format="png", engine="neato")
        dot.attr(dpi="160", splines="line", overlap="false")
        for i in range(n):
            a = math.pi / 2 - 2 * math.pi * i / n
            dot.node(str(i + 1), shape="circle", fontname="DejaVu Sans",
                     fontsize="11", width="0.32", fixedsize="true",
                     pos=f"{3 * math.cos(a):.3f},{3 * math.sin(a):.3f}!")
        for i in range(n):
            for j in range(n):
                if M[i][j] == 1:
                    dot.edge(str(i + 1), str(j + 1), arrowsize="0.5",
                             penwidth="0.7")
        dot.render(os.path.join(graphs_dir, f"relation_{name}"), cleanup=True)
        out(f"  Граф збережено у graphs/relation_{name}.png")
    except Exception:
        pass


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    clear_results_file()
    out("=" * 70)
    out("КОМП'ЮТЕРНИЙ ПРАКТИКУМ №2. Варіант №102")
    out("=" * 70)
    out()

    out("ЗАВДАННЯ 1. Домінування і блокування (R1-R8, Omega = {1..8})")
    out("-" * 70)
    dom_results = {}
    relations1 = parse_relations(R1_8_TEXT, 8)
    for k in sorted(relations1):
        dom_results[k] = print_domination_blocking(relations1[k], k)

    out("ЗАВДАННЯ 2. Ациклічність / Нейман-Моргенштерн / k-оптимізація")
    out("            (R1-R10, Omega = {1..15})")
    out("-" * 70)
    relations2 = parse_relations(R1_10_TEXT, 15)
    for k in sorted(relations2):
        M = relations2[k]
        out(f"R{k}:")
        print_matrix(M)
        if has_cycle(M):
            cyc = find_a_cycle(M)
            out(f"  ЦИКЛІЧНЕ. Приклад циклу: "
                f"{' -> '.join(str(v + 1) for v in cyc)}")
            out("  Застосовано k-оптимізацію (k=1,2,3,4):")
            print_k_optimization(M, k)
        else:
            out("  АЦИКЛІЧНЕ. Застосовано метод Неймана-Моргенштерна:")
            print_nm(M, k)
        draw_relation_graph(M, k)


if __name__ == "__main__":
    main()