import random
import time
import math
import copy
import itertools
import heapq
from collections import deque
import numpy as np


def solve_fssp(n_jobs, n_machines, processing_times):
    """
    Hybrid Prefix-Guided LNS with Priority Seeding and Lightweight Anneal
    Returns a permutation list of job indices [0..n_jobs-1]. Deterministic seed 42.
    """
    random.seed(42)
    np.random.seed(42)

    # trivial cases
    if n_jobs == 0:
        return []
    if n_jobs == 1 or n_machines == 0:
        return list(range(n_jobs))

    P = np.asarray(processing_times, dtype=float).reshape((n_jobs, n_machines))

    # ---------------- makespan evaluator with bounded LRU-like cache ----------------
    # Implement a small custom LRU using dict+deque for tuples
    MAKESPAN_CACHE_MAX = 65536
    makespan_cache = {}
    cache_order = deque()

    def makespan_of(seq):
        key = tuple(seq)
        if key in makespan_cache:
            return makespan_cache[key]
        fin = [0.0] * n_machines
        for job in seq:
            # machine 0
            s0 = fin[0]
            f0 = s0 + float(P[job, 0])
            fin[0] = f0
            prev = f0
            for k in range(1, n_machines):
                st = fin[k] if fin[k] > prev else prev
                ft = st + float(P[job, k])
                fin[k] = ft
                prev = ft
        val = fin[-1]
        makespan_cache[key] = val
        cache_order.append(key)
        if len(cache_order) > MAKESPAN_CACHE_MAX:
            old = cache_order.popleft()
            makespan_cache.pop(old, None)
        return val

    # fast incremental prefix completion simulator used in beams
    def prefix_machine_ct(prefix):
        mct = [0.0] * n_machines
        for job in prefix:
            mct[0] += float(P[job, 0])
            prev = mct[0]
            for k in range(1, n_machines):
                st = mct[k] if mct[k] > prev else prev
                ft = st + float(P[job, k])
                mct[k] = ft
                prev = ft
        return mct

    def optimistic_lb(mct, remaining):
        # optimistic bound: sum per machine + longest job chain heuristic
        if not remaining:
            return mct[-1]
        sums = [0.0] * n_machines
        totals = []
        for j in remaining:
            row = P[j]
            totals.append(float(row.sum()))
            for k in range(n_machines):
                sums[k] += float(row[k])
        lb_per_machine = [mct[k] + sums[k] for k in range(n_machines)]
        chain = max(mct[0] + t for t in totals)
        return max(max(lb_per_machine), chain, mct[-1])

    # ---------------- priority seeding: sampled pairwise comparator + total time ----------------
    totals = [float(P[j].sum()) for j in range(n_jobs)]

    def two_job_diff(i, j):
        # difference in makespan when ordering i before j vs j before i for two jobs
        # compute makespan([i,j]) and makespan([j,i]) and return mk_ji - mk_ij
        f_i = float(P[i, 0])
        f_j = f_i + float(P[j, 0])
        for k in range(1, n_machines):
            f_i = f_i + float(P[i, k])
            start_j = f_i if f_i > f_j else f_j
            f_j = start_j + float(P[j, k])
        mk_ij = f_j

        f_j = float(P[j, 0])
        f_i = f_j + float(P[i, 0])
        for k in range(1, n_machines):
            f_j = f_j + float(P[j, k])
            start_i = f_j if f_j > f_i else f_i
            f_i = start_i + float(P[i, k])
        mk_ji = f_i
        return mk_ji - mk_ij

    pair_score = [0.0] * n_jobs
    if n_jobs <= 200:
        for a, b in itertools.combinations(range(n_jobs), 2):
            d = two_job_diff(a, b)
            pair_score[a] += d
            pair_score[b] -= d
    else:
        per_job = max(20, min(80, n_jobs // 4))
        jobs_list = list(range(n_jobs))
        for i in range(n_jobs):
            opp = random.sample([x for x in jobs_list if x != i], per_job)
            s = 0.0
            for j in opp:
                s += two_job_diff(i, j)
            pair_score[i] = s * (n_jobs - 1) / max(1, len(opp))

    max_pair = max((abs(x) for x in pair_score), default=1.0)
    max_tot = max(totals) if totals else 1.0
    priority = [0.65 * (pair_score[j] / (max_pair + 1e-12)) + 0.35 * (totals[j] / (max_tot + 1e-12)) for j in range(n_jobs)]
    tie = [random.random() for _ in range(n_jobs)]
    jobs_by_priority = list(range(n_jobs))
    jobs_by_priority.sort(key=lambda x: (-priority[x], tie[x]))

    # ---------------- focused insertion seed (NEH-style with windowed insertion) ----------------
    top_k = min(n_jobs, max(4, int(0.12 * n_jobs)))

    def focused_seed():
        seq = []
        top_jobs = jobs_by_priority[:top_k]
        top_jobs.sort(key=lambda j: (-totals[j], j))
        for job in top_jobs:
            best_val = None
            best_pos = 0
            for pos in range(len(seq) + 1):
                trial = seq[:pos] + [job] + seq[pos:]
                v = makespan_of(trial)
                if best_val is None or v < best_val:
                    best_val = v
                    best_pos = pos
            seq = seq[:best_pos] + [job] + seq[best_pos:]
        # remaining jobs inserted using a limited window near tail and small fronts
        for job in jobs_by_priority:
            if job in seq:
                continue
            n = len(seq)
            if n <= 20:
                pos_range = range(0, n + 1)
            else:
                window = min(n, 6 + int(0.02 * n_jobs))
                tail = list(range(max(0, n - window), n + 1))
                front = list(range(0, min(3, n + 1)))
                pos_range = tail + front
            best_val = None
            best_pos = 0
            for pos in pos_range:
                trial = seq[:pos] + [job] + seq[pos:]
                v = makespan_of(trial)
                if best_val is None or v < best_val:
                    best_val = v
                    best_pos = pos
            seq = seq[:best_pos] + [job] + seq[best_pos:]
        return seq

    seed = focused_seed()

    # additional simple seeds
    spt0 = sorted(range(n_jobs), key=lambda j: (P[j, 0], j))
    sptlast = sorted(range(n_jobs), key=lambda j: (P[j, -1], j))
    total_desc = sorted(range(n_jobs), key=lambda j: (-totals[j], j))

    # pool initialization (bounded)
    pool = []  # list of (seq, makespan)
    seen = set()

    def add_pool(s):
        t = tuple(s)
        if t in seen:
            return
        seen.add(t)
        heapq.heappush(pool, (makespan_of(s), s))
        # maintain pool as min-heap but cap later when extracting

    add_pool(seed)
    add_pool(spt0)
    add_pool(sptlast)
    add_pool(total_desc)

    # create small perturbations
    base = seed[:]
    for _ in range(6):
        s = base[:]
        if n_jobs >= 4:
            i = random.randrange(n_jobs)
            j = random.randrange(n_jobs)
            if i < j:
                j = min(j, i + 6)
                block = s[i:j]
                del s[i:j]
                pos = random.randrange(len(s) + 1)
                s[pos:pos] = block
            else:
                s[i], s[j] = s[j], s[i]
        add_pool(s)

    # normalize pool into a sorted list small size
    pool = sorted(pool, key=lambda x: x[0])[:16]
    seen = set(tuple(p[1]) for p in pool)
    best_seq, best_val = pool[0][1][:], pool[0][0]

    # ---------------- light neighborhood moves and repairs ----------------
    def adjacent_descent(seq, max_checks=30):
        s = seq[:]
        n = len(s)
        checks = 0
        improved = True
        while improved and checks < max_checks:
            improved = False
            checks += 1
            for i in range(n - 1):
                s2 = s[:]
                s2[i], s2[i + 1] = s2[i + 1], s2[i]
                if makespan_of(s2) + 1e-12 < makespan_of(s):
                    s = s2
                    improved = True
                    break
        return s

    def forward_backward_repair(seq, attempts=60):
        curr = seq[:]
        curr_mk = makespan_of(curr)
        n = len(curr)
        it = 0
        improved = True
        while improved and it < attempts:
            improved = False
            it += 1
            for i in range(1, n):
                job = curr[i]
                lo = max(0, i - 6)
                best_pos = i
                best_val = curr_mk
                for pos in range(lo, i):
                    cand = curr[:pos] + [job] + curr[pos:i] + curr[i+1:]
                    mk = makespan_of(cand)
                    if mk + 1e-12 < best_val:
                        best_val = mk
                        best_pos = pos
                if best_pos != i:
                    curr.pop(i)
                    curr.insert(best_pos, job)
                    curr_mk = best_val
                    improved = True
                    break
            if improved:
                continue
            for i in range(n - 1):
                job = curr[i]
                hi = min(n, i + 7)
                best_pos = i
                best_val = curr_mk
                for pos in range(i + 1, hi):
                    cand = curr[:i] + curr[i+1:pos + 1] + [job] + curr[pos + 1:]
                    mk = makespan_of(cand)
                    if mk + 1e-12 < best_val:
                        best_val = mk
                        best_pos = pos
                if best_pos != i:
                    curr.pop(i)
                    curr.insert(best_pos, job)
                    curr_mk = best_val
                    improved = True
                    break
        return curr

    def best_insertion_pass(seq):
        s = seq[:]
        cur_val = makespan_of(s)
        n = len(s)
        improved = False
        for i in range(n):
            job = s.pop(i)
            best_pos = 0
            best_m = None
            for pos in range(n):
                cand = s[:pos] + [job] + s[pos:]
                v = makespan_of(cand)
                if best_m is None or v < best_m:
                    best_m = v
                    best_pos = pos
            s = s[:best_pos] + [job] + s[best_pos:]
            if best_m + 1e-12 < cur_val:
                cur_val = best_m
                improved = True
        return s, cur_val, improved

    def k_opt_first_improve(seq, max_iters=80):
        curr = seq[:]
        curr_mk = makespan_of(curr)
        n = len(curr)
        iters = 0
        improved = True
        while improved and iters < max_iters:
            improved = False
            iters += 1
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = curr[:]
                    cand[i], cand[j] = cand[j], cand[i]
                    mk = makespan_of(cand)
                    if mk + 1e-12 < curr_mk:
                        curr = cand
                        curr_mk = mk
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue
            # small block relocations
            max_L = min(3, n)
            for L in range(1, max_L + 1):
                for i in range(0, n - L + 1):
                    block = curr[i:i+L]
                    rem = curr[:i] + curr[i+L:]
                    for pos in range(0, len(rem) + 1):
                        if pos == i:
                            continue
                        cand = rem[:pos] + block + rem[pos:]
                        mk = makespan_of(cand)
                        if mk + 1e-12 < curr_mk:
                            curr = cand
                            curr_mk = mk
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
        return curr

    # prefix-preserving crossover: take short prefix from better parent
    def prefix_preserving_crossover(a, b):
        n = len(a)
        if n <= 2:
            return a[:]
        lam = 0.22
        r = random.random()
        prefix_len = min(n - 1, max(1, int(-math.log(max(1e-9, 1 - r)) / (1.0 / max(1, n // 6)))))
        prefer_a = makespan_of(a) <= makespan_of(b)
        donor = a if prefer_a else b
        prefix = donor[:prefix_len]
        child = prefix[:]
        for job in (b if prefer_a else a):
            if job not in child:
                child.append(job)
        return child

    # PBX-like positional crossover used occasionally
    def positional_block_crossover(a, b):
        n = len(a)
        if n <= 2:
            return a[:]
        keep_count = max(1, int(0.18 * n))
        idxs = random.sample(range(n), keep_count)
        keep = set(a[i] for i in idxs)
        child = [-1] * n
        for i in range(n):
            if a[i] in keep:
                child[i] = a[i]
        ptr = 0
        for gene in b:
            if gene in keep:
                continue
            while ptr < n and child[ptr] != -1:
                ptr += 1
            if ptr < n:
                child[ptr] = gene
        missing = [g for g in range(n) if g not in child]
        for i in range(n):
            if child[i] == -1:
                child[i] = missing.pop()
        return child

    # lightweight annealed improve used selectively
    def annealed_improve(seq, init_temp=1.0, cooling=0.93, steps=120):
        cur = seq[:]
        cur_val = makespan_of(cur)
        temp = init_temp
        for _ in range(steps):
            s = cur[:]
            if random.random() < 0.6 and len(s) >= 2:
                i, j = random.sample(range(len(s)), 2)
                s[i], s[j] = s[j], s[i]
            else:
                i = random.randrange(len(s))
                job = s.pop(i)
                pos = random.randrange(len(s) + 1)
                s.insert(pos, job)
            v = makespan_of(s)
            if v + 1e-12 < cur_val or random.random() < math.exp((cur_val - v) / max(1e-12, temp)):
                cur = s
                cur_val = v
            temp *= cooling
            if temp < 1e-4:
                break
        return cur

    # ---------------- guided large neighborhood search combining pool seeds ----------------
    ITER = max(80, min(420, 28 + n_jobs * 2))
    stagn = 0
    pool_size_limit = 16

    # reformat pool as list of (mk, seq) sorted
    pool = sorted(pool, key=lambda x: x[0])
    for it in range(ITER):
        # pick base from pool with bias towards better
        idx = int((random.random() ** 1.8) * len(pool))
        base_seq = pool[idx][1][:]

        # perturbation strength grows with stagnation
        strength = 1 + (stagn // 30)
        strength = min(strength, max(1, n_jobs // 5))

        s = base_seq[:]
        for _ in range(strength):
            if random.random() < 0.66 and n_jobs >= 2:
                i = random.randrange(n_jobs)
                job = s.pop(i)
                pos = random.randrange(len(s) + 1)
                s.insert(pos, job)
            else:
                i = random.randrange(n_jobs)
                j = random.randrange(n_jobs)
                if i > j:
                    i, j = j, i
                j = min(j, i + max(0, min(7, n_jobs // 5)))
                block = s[i:j+1]
                del s[i:j+1]
                pos = random.randrange(len(s) + 1)
                s[pos:pos] = block

        # quick local repair chain: one-swap scan, forward-backward, small k-opt
        curr = s[:]
        curr_mk = makespan_of(curr)
        found = False
        n = len(curr)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = curr[:]
                cand[i], cand[j] = cand[j], cand[i]
                mk = makespan_of(cand)
                if mk + 1e-12 < curr_mk:
                    curr = cand
                    curr_mk = mk
                    found = True
                    break
            if found:
                break
        # repairs
        curr = forward_backward_repair(curr, attempts=30)
        curr = k_opt_first_improve(curr, max_iters=40)

        # occasional crossover with best
        if random.random() < 0.14:
            child = positional_block_crossover(curr, best_seq)
            child = forward_backward_repair(child, attempts=20)
            child = k_opt_first_improve(child, max_iters=30)
            curr = child

        curr_mk = makespan_of(curr)
        if curr_mk + 1e-12 < best_val:
            best_val = curr_mk
            best_seq = curr[:]
            stagn = 0
        else:
            stagn += 1

        add_pool(curr)
        # rebuild pool sorted and capped
        pool = sorted(list({tuple(s): mk for mk, s in pool + [(makespan_of(curr), curr)]}.items()), key=lambda x: x[1])
        # the above line produced (tuple, mk) pairs so rebuild properly
        # convert back to (mk, seq)
        new_pool = []
        for t, mk in pool:
            new_pool.append((mk, list(t)))
        pool = sorted(new_pool, key=lambda x: x[0])[:pool_size_limit]

        # periodic intensification of best
        if it % 36 == 0:
            b2 = forward_backward_repair(best_seq[:], attempts=80)
            b2 = k_opt_first_improve(b2, max_iters=120)
            b2 = annealed_improve(b2, init_temp=1.2, cooling=0.94, steps=180)
            b2_mk = makespan_of(b2)
            if b2_mk + 1e-12 < best_val:
                best_val = b2_mk
                best_seq = b2[:]
                add_pool(b2)
                pool = sorted(pool + [(makespan_of(b2), b2)], key=lambda x: x[0])[:pool_size_limit]

    # final polishing: targeted anneal + best-insertion passes + light k-opt
    best_seq = annealed_improve(best_seq, init_temp=1.4, cooling=0.93, steps=280)
    for _ in range(3):
        best_seq, v, imp = best_insertion_pass(best_seq)
        if not imp:
            break
    best_seq = k_opt_first_improve(best_seq, max_iters=300)

    # safety check
    if sorted(best_seq) != list(range(n_jobs)):
        return list(range(n_jobs))
    return [int(x) for x in best_seq]