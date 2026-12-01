#!/usr/bin/env python3
"""Exhaustive check of Theorem 2 in
"Complete bipartite signed graphs attaining the nullity bound" (A. Curtis).

For every K_{p,q} with 1 <= p <= q and pq <= 20, and every one of its 2^{pq}
signings, compare
  (a) the definition: eta(K_{p,q}, sigma) == p + q - 2k - 2, with
      eta = p + q - 2 rank B, and
  (b) the conditions (i)-(iii) of Theorem 2.
All ranks are computed exactly over Q by fraction-free (Bareiss) elimination
on integer matrices. The bound eta >= p + q - 2k - 2 is asserted as well.

Usage: python3 signed_kpq_check.py [--workers N]
"""
import argparse
import multiprocessing as mp


def rank(rows):
    """Exact rank of an integer matrix given as a list of row lists."""
    m = [list(r) for r in rows if any(r)]
    if not m:
        return 0
    ncols = len(m[0])
    r = 0
    prev = 1
    for c in range(ncols):
        piv = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        pr = m[r]
        a = pr[c]
        for i in range(r + 1, len(m)):
            row = m[i]
            b = row[c]
            m[i] = [(a * row[j] - b * pr[j]) // prev for j in range(ncols)]
        prev = a
        r += 1
        if r == len(m):
            break
    return r


def check_block(args):
    p, q, lo, hi = args
    eq_count = mismatches = 0
    ones_p = [1] * p
    for bits in range(lo, hi):
        # N[i][j] = 1 iff edge u_i v_j is negative
        N = [[(bits >> (i * q + j)) & 1 for j in range(q)] for i in range(p)]
        B = [[1 - 2 * x for x in row] for row in N]
        eta = p + q - 2 * rank(B)

        R = [i for i in range(p) if any(N[i])]
        C = [j for j in range(q) if any(N[i][j] for i in range(p))]
        r, s = len(R), len(C)
        k = min(r, s)
        bound = p + q - 2 * k - 2
        assert eta >= bound, (p, q, bits)
        equality = eta == bound

        # X = N[R, C]; rank X = rank N
        rx = rank(N)
        cond = rx == k
        if cond and r == p:   # (ii): 1_p not in col(X) = col(N)
            cond = rank([row + [1] for row in N]) > rx
        if cond and s == q:   # (iii): 1_q not in row(X) = row(N)
            cond = rank(N + [[1] * q]) > rx

        eq_count += equality
        mismatches += cond != equality
    return p, q, hi - lo, eq_count, mismatches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    args = ap.parse_args()

    shapes = [(p, q) for p in range(1, 21) for q in range(p, 21) if p * q <= 20]
    chunk = 1 << 14
    tasks = []
    for p, q in shapes:
        n = 1 << (p * q)
        tasks += [(p, q, lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]

    per_shape = {s: [0, 0, 0] for s in shapes}
    with mp.Pool(args.workers) as pool:
        for p, q, n, e, m in pool.imap_unordered(check_block, tasks):
            t = per_shape[(p, q)]
            t[0] += n
            t[1] += e
            t[2] += m

    total = sum(t[0] for t in per_shape.values())
    bad = sum(t[2] for t in per_shape.values())
    print(f"{'p':>2} {'q':>2} {'signings':>10} {'equality':>9} {'mismatch':>8}")
    for (p, q) in shapes:
        n, e, m = per_shape[(p, q)]
        print(f"{p:>2} {q:>2} {n:>10} {e:>9} {m:>8}")
    print(f"total signed graphs: {total}, mismatches: {bad}")


if __name__ == "__main__":
    main()
