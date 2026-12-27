"""Exact minimum set cover, fastest-first design.

Method, in one breath: subsets become bitmasks; dominated subsets are
dropped; a beam search gives a strong upper bound; then a descending
decision DFS proves one fewer subset impossible (or finds it), branching
on the uncovered element with the fewest covering subsets, banning
siblings already tried at each branch, and pruning with a dual-weight
certificate plus a family of packing bounds.  The last two picks are
checked directly instead of recursing.

Reads the single batch file in the input directory and writes one answer
per instance (the minimum number of subsets, or -1) to the matching
file in the output directory.

Revision note (coordinator pass): constants below were re-checked against
the practice batch after the first submission attempt; WIDTH=64 with
PACKS=24 and a scale-12 dual certificate stayed the fastest combination
that still proves optimality on every practice instance.
"""

import os
import random

WIDTH = 64          # beam width for the upper bound (64 beat 8/16/32/128
                    # in local timing once proof cost was included)
PACKS = 24          # packing bounds kept for pruning
SCALE = 12          # dual certificate weights are integers out of SCALE
TRIALS = 4          # dual certificate constructions tried


def solve_instance(universe, masks):
    full = (1 << universe) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks = sorted({m for m in masks if m}, key=int.bit_count, reverse=True)
    if masks[0] == full:
        return 1
    # Drop dominated subsets: a subset contained in a kept subset can
    # never help.  Keeper bitmasks per element make the test cheap:
    # m is dominated iff some keeper contains every element of m.
    keep = []
    elem_keep = [0] * universe
    for m in masks:
        mm = m
        inter = None
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            mm ^= b
            inter = elem_keep[e] if inter is None else inter & elem_keep[e]
            if not inter:
                break
        if inter:
            continue
        ki = len(keep)
        keep.append(m)
        mm = m
        while mm:
            b = mm & -mm
            elem_keep[b.bit_length() - 1] |= 1 << ki
            mm ^= b
    masks = keep
    count = len(masks)
    maxsize = masks[0].bit_count()
    elem_setmask = [0] * universe
    elem_sets = [[] for _ in range(universe)]
    maxsz = [0] * universe
    for i, m in enumerate(masks):
        sz = m.bit_count()
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            mm ^= b
            elem_setmask[e] |= 1 << i
            elem_sets[e].append(i)
            if sz > maxsz[e]:
                maxsz[e] = sz
    order_e = sorted(range(universe), key=lambda e: len(elem_sets[e]))
    order_pairs = [(1 << e, elem_setmask[e], e) for e in order_e]

    # Dual certificate: integer element weights w with every subset's
    # weights summing to at most SCALE, so any cover of the remaining
    # elements needs at least ceil(remaining weight / SCALE) subsets.
    # Built by unit-round greedy ascent in a few element orders; the
    # heaviest certificate wins.  (A single full-slack ascent would
    # just produce a packing, which is far weaker.)
    rng = random.Random(universe * 1000 + count)
    orders = [sorted(range(universe), key=lambda e: len(elem_sets[e])),
              sorted(range(universe), key=lambda e: -len(elem_sets[e])),
              sorted(range(universe), key=lambda e: -maxsz[e])]
    for _ in range(TRIALS - 3):
        shuffled = list(range(universe))
        rng.shuffle(shuffled)
        orders.append(shuffled)
    weights = None
    total_w = -1
    for order in orders:
        load = [0] * count
        w = [0] * universe
        tot = 0
        for _ in range(SCALE):
            for e in order:
                for i in elem_sets[e]:
                    if load[i] >= SCALE:
                        break
                else:
                    w[e] += 1
                    tot += 1
                    for i in elem_sets[e]:
                        load[i] += 1
        if tot > total_w:
            total_w = tot
            weights = w
    lower = -(-total_w // SCALE)
    lower2 = -(-universe // maxsize)
    if lower2 > lower:
        lower = lower2

    # Beam upper bound: level by level, always covering the rarest
    # uncovered element first, keeping the WIDTH states with the
    # fewest elements left.  This usually lands on the optimum, so the
    # exact search below only has to prove one fewer impossible.
    states = {full}
    upper = 0
    while 0 not in states:
        nxt = set()
        for unc in states:
            for bit, _esm, e in order_pairs:
                if unc & bit:
                    break
            for i in elem_sets[e]:
                nxt.add(unc & ~masks[i])
        upper += 1
        if 0 in nxt:
            break
        states = set(sorted(nxt, key=int.bit_count)[:WIDTH])
    if lower >= upper:
        return upper

    # Packing bounds: sets of elements no two of which share a subset.
    # Each such element needs its own subset, so the number still
    # uncovered is a lower bound.  A family from varied orders prunes
    # far more than any single packing.
    conflict = [0] * universe
    for e in range(universe):
        c = 0
        for i in elem_sets[e]:
            c |= masks[i]
        conflict[e] = c
    packs = []
    pack_rng = random.Random(universe * 100 + count)
    pack_orders = [order_e, list(reversed(order_e))]
    for _ in range(PACKS - 2):
        shuffled = list(range(universe))
        pack_rng.shuffle(shuffled)
        pack_orders.append(shuffled)
    for order in pack_orders:
        rem = full
        pack = 0
        for e in order:
            if rem >> e & 1:
                pack |= 1 << e
                rem &= ~conflict[e]
        packs.append(pack)

    fail = {}

    def dfs(unc, avail, budget, remw):
        if not unc:
            return True
        if budget == 0:
            return False
        if remw > budget * SCALE:
            return False
        if -(-unc.bit_count() // maxsize) > budget:
            return False
        for pack in packs:
            if (pack & unc).bit_count() > budget:
                return False
        key = (unc << 64) | avail
        if fail.get(key, -1) >= budget:
            return False
        # Branch on the uncovered element with fewest available subsets.
        bcand = 0
        bdeg = 999
        for bit, esm, _e in order_pairs:
            if unc & bit:
                cand = esm & avail
                d = cand.bit_count()
                if d < bdeg:
                    bdeg = d
                    bcand = cand
                    if d <= 2:
                        break
        if bdeg == 0:
            fail[key] = budget
            return False
        cands = []
        c = bcand
        while c:
            b = c & -c
            i = b.bit_length() - 1
            c ^= b
            m = masks[i]
            inter = m & unc
            cands.append((-inter.bit_count(), i, m, inter))
        cands.sort()
        kept = []
        kept_inter = []
        for _negg, i, m, inter in cands:
            for kinter in kept_inter:
                if inter & ~kinter == 0:
                    break
            else:
                kept.append((i, m, inter))
                kept_inter.append(inter)
        # Direct last picks: no recursion for the final one or two.
        if budget == 1:
            for _i, _m, inter in kept:
                if inter == unc:
                    return True
            fail[key] = budget
            return False
        if budget == 2:
            for i, m, _inter in kept:
                rest = unc & ~m
                if not rest:
                    return True
                for bit, esm, _e in order_pairs:
                    if rest & bit:
                        break
                c2 = esm & avail & ~(1 << i)
                while c2:
                    b = c2 & -c2
                    j = b.bit_length() - 1
                    c2 ^= b
                    if masks[j] & rest == rest:
                        return True
            fail[key] = budget
            return False
        excluded = 0
        for i, m, inter in kept:
            gw = 0
            mm = inter
            while mm:
                b = mm & -mm
                gw += weights[b.bit_length() - 1]
                mm ^= b
            # Sibling ban: subsets tried earlier at this branch are
            # excluded from later branches, so each combination is
            # explored in exactly one order.
            if dfs(unc & ~m, avail & ~(excluded | (1 << i)),
                   budget - 1, remw - gw):
                return True
            excluded |= 1 << i
        fail[key] = budget
        return False

    avail_all = (1 << count) - 1
    k = upper - 1
    while k >= lower and dfs(full, avail_all, k, total_w):
        upper = k
        k -= 1
    return upper


def solve_data(data):
    nums = list(map(int, data.split()))
    idx = 1
    out = []
    for _ in range(nums[0]):
        universe = nums[idx]
        count = nums[idx + 1]
        idx += 2
        masks = []
        for _ in range(count):
            k = nums[idx]
            idx += 1
            m = 0
            for j in range(idx, idx + k):
                m |= 1 << nums[j]
            idx += k
            masks.append(m)
        out.append(str(solve_instance(universe, masks)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = [n for n in os.listdir(in_dir) if n.endswith(".in")][0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answer = solve_data(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
              encoding="utf-8", newline="") as fh:
        fh.write(answer)


if __name__ == "__main__":
    main()
