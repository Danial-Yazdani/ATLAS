import numpy as np
import random
import itertools
import time
import math
from collections import deque


def solve_qap(flow_matrix, distance_matrix):
    """
    Hierarchical Spectral-Memetic QAP Solver
    Deterministic randomness: random.seed(42), np.random.seed(42)
    """
    random.seed(42)
    np.random.seed(42)

    F = np.asarray(flow_matrix, dtype=float)
    D = np.asarray(distance_matrix, dtype=float)
    if F.ndim != 2 or D.ndim != 2 or F.shape != D.shape or F.shape[0] != F.shape[1]:
        raise ValueError("flow_matrix and distance_matrix must be same square shape")
    n = F.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    # exact enumeration for very small n
    if n <= 8:
        best = None
        best_c = float('inf')
        for perm in itertools.permutations(range(n)):
            p = list(perm)
            idx = np.ix_(p, p)
            c = float(np.sum(F * D[idx]))
            if c < best_c:
                best_c = c
                best = p
        return best

    # helpers
    def perm_cost(p):
        p = list(p)
        idx = np.ix_(p, p)
        return float(np.sum(F * D[idx]))

    # compute top-k normalized eigen features
    def top_features(M, k):
        if M.shape[0] == 1:
            return np.array([[1.0]])
        M = (M + M.T) / 2.0
        try:
            w, v = np.linalg.eigh(M)
        except Exception:
            w, v = np.linalg.eig(M)
        idx = np.argsort(-np.abs(w))[:k]
        vecs = v[:, idx]
        scales = np.sqrt(np.maximum(np.abs(w[idx]), 1e-12))
        feat = vecs * scales[np.newaxis, :]
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return feat / norms

    # fast Hungarian (stable) returning list: facility -> location
    def hungarian(C):
        C = np.asarray(C, dtype=float)
        n_h = C.shape[0]
        if n_h == 0:
            return []
        u = np.zeros(n_h + 1)
        v = np.zeros(n_h + 1)
        p = np.zeros(n_h + 1, dtype=int)
        way = np.zeros(n_h + 1, dtype=int)
        for i in range(1, n_h + 1):
            p[0] = i
            j0 = 0
            minv = np.full(n_h + 1, np.inf)
            used = np.zeros(n_h + 1, dtype=bool)
            while True:
                used[j0] = True
                i0 = p[j0]
                cur = C[i0 - 1, :] - u[i0] - v[1:]
                for j in range(1, n_h + 1):
                    if not used[j] and cur[j - 1] < minv[j]:
                        minv[j] = cur[j - 1]
                        way[j] = j0
                j1 = 0
                delta = np.inf
                for j in range(1, n_h + 1):
                    if not used[j] and minv[j] < delta:
                        delta = minv[j]
                        j1 = j
                for j in range(0, n_h + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break
        assign = [-1] * n_h
        for j in range(1, n_h + 1):
            assign[p[j] - 1] = j - 1
        return assign

    # greedy by spectral affinity (facility-features dot location-features)
    kfeat = min(18, max(3, n // 5))
    featF = top_features(F, kfeat)
    featD = top_features(D, kfeat)
    S = featF.dot(featD.T)

    def greedy_match_from_score(score):
        nloc = score.shape[0]
        assigned = [-1] * nloc
        used = [False] * nloc
        flat = [(score[i, j], i, j) for i in range(nloc) for j in range(nloc)]
        flat.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _, i, j in flat:
            if assigned[i] == -1 and not used[j]:
                assigned[i] = j
                used[j] = True
        free = [j for j, u in enumerate(used) if not u]
        for i in range(nloc):
            if assigned[i] == -1:
                assigned[i] = free.pop()
        return assigned

    seed_spec = greedy_match_from_score(S)

    # short Frank-Wolfe style relaxation to expose fractional structure
    def short_fw(seed_perm, iters=56, produce_every=7):
        X = np.zeros((n, n), dtype=float)
        for i, j in enumerate(seed_perm):
            X[i, j] = 1.0
        X = X + 0.05 * np.random.rand(n, n)
        X /= X.sum(axis=1, keepdims=True)
        seeds = []
        for it in range(iters):
            G = 2.0 * (F.dot(X).dot(D))
            Yperm = hungarian(G)
            Y = np.zeros_like(X)
            for i, j in enumerate(Yperm):
                Y[i, j] = 1.0
            Sdir = Y - X
            alpha = 0.38 if it < 8 else 0.26
            X = X + alpha * Sdir
            X = np.maximum(X, 0.0)
            rs = X.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1.0
            X /= rs
            if it % produce_every == 0 or it == iters - 1:
                perm = hungarian(-X)
                seeds.append(list(perm))
        return seeds

    seeds = [seed_spec]
    # add few random and greedy permutations
    flow_sums = np.sum(F, axis=1)
    dist_sums = np.sum(D, axis=1)
    fac_rank = list(np.argsort(-flow_sums))
    loc_rank = list(np.argsort(dist_sums))
    greedy = [-1] * n
    for i, f in enumerate(fac_rank):
        greedy[f] = loc_rank[i]
    greedy_rev = [-1] * n
    for i, f in enumerate(fac_rank):
        greedy_rev[f] = loc_rank[-1 - i]
    seeds.append(greedy)
    seeds.append(greedy_rev)

    # produce FW seeds seeded from a couple base permutations
    base_perms = [greedy, greedy_rev, list(range(n))]
    for _ in range(5):
        r = list(range(n))
        random.shuffle(r)
        base_perms.append(r)
    for bp in base_perms[:5]:
        seeds.extend(short_fw(bp, iters=48, produce_every=8))

    # deduplicate seeds and keep best few by true cost
    uniq = {}
    for s in seeds:
        t = tuple(s)
        if t not in uniq:
            uniq[t] = perm_cost(s)
    seed_list = sorted([(c, list(p)) for p, c in uniq.items()], key=lambda x: x[0])
    seeds = [p for c, p in seed_list[:36]]

    # population initialization: compact population balancing concentration and diversity
    pop_size = max(48, min(320, 12 * int(math.sqrt(n))))
    population = []
    # include top seeds
    for p in seeds[:10]:
        population.append(list(p))
    # neighborhood around best seed (block-shuffle to keep structural building blocks)
    if seeds:
        best_seed = list(seeds[0])
        block = max(2, n // 10)
        for _ in range(min(16, pop_size // 5)):
            q = list(best_seed)
            # randomly shuffle few contiguous blocks
            for _b in range(1 + random.randrange(4)):
                a = random.randrange(0, n)
                b = min(n - 1, a + random.randrange(1, block + 1))
                sub = q[a:b + 1]
                random.shuffle(sub)
                q[a:b + 1] = sub
            population.append(q)
    # fill rest with perturbed greedy and random
    while len(population) < pop_size:
        if random.random() < 0.45:
            q = list(greedy)
            for _ in range(max(1, n // 10)):
                i, j = random.randrange(n), random.randrange(n)
                q[i], q[j] = q[j], q[i]
            population.append(q)
        else:
            r = list(range(n))
            random.shuffle(r)
            population.append(r)

    costs = [perm_cost(p) for p in population]
    best_idx = int(np.argmin(costs))
    best_perm = list(population[best_idx])
    best_cost = costs[best_idx]

    # Precompute rows of F for fast dot products
    F_rows = [F[i, :].copy() for i in range(n)]

    # incremental swap delta using vectorized operations
    def swap_delta(p_arr, i, j):
        if i == j:
            return 0.0
        pi = p_arr[i]
        pj = p_arr[j]
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        mask[j] = False
        ks = np.nonzero(mask)[0]
        if ks.size == 0:
            return float(F[i, j] * (D[pj, pi] - D[pi, pj]))
        pk = p_arr[ks]
        D_pi_pk = D[pi, pk]
        D_pj_pk = D[pj, pk]
        Fi = F_rows[i][ks]
        Fj = F_rows[j][ks]
        delta_others = float(np.dot(Fi, (D_pj_pk - D_pi_pk)) + np.dot(Fj, (D_pi_pk - D_pj_pk)))
        delta_pair = float(F[i, j] * (D[pj, pi] - D[pi, pj]))
        return delta_others + delta_pair

    # 3-cycle delta (rotation a<-c, b<-a, c<-b)
    def three_cycle_delta(p_arr, a, b, c):
        pa, pb, pc = p_arr[a], p_arr[b], p_arr[c]
        involved = (a, b, c)
        others = [i for i in range(n) if i not in involved]
        total = 0.0
        if others:
            pks = p_arr[others]
            Fi_a = F_rows[a][others]
            Fi_b = F_rows[b][others]
            Fi_c = F_rows[c][others]
            # old interactions
            old_a = np.dot(Fi_a, D[pa, pks])
            old_b = np.dot(Fi_b, D[pb, pks])
            old_c = np.dot(Fi_c, D[pc, pks])
            # new interactions (a gets pc, b gets pa, c gets pb)
            new_a = np.dot(Fi_a, D[pc, pks])
            new_b = np.dot(Fi_b, D[pa, pks])
            new_c = np.dot(Fi_c, D[pb, pks])
            total += float((new_a - old_a) + (new_b - old_b) + (new_c - old_c))
        # pairwise among involved (include symmetric contributions)
        pairs = [(a, b), (a, c), (b, c)]
        for (i, j) in pairs:
            li_old = p_arr[i]
            lj_old = p_arr[j]
            if i == a:
                li_new = pc
            elif i == b:
                li_new = pa
            else:
                li_new = pb
            if j == a:
                lj_new = pc
            elif j == b:
                lj_new = pa
            else:
                lj_new = pb
            total += F[i, j] * (D[li_new, lj_new] - D[li_old, lj_old])
            total += F[j, i] * (D[lj_new, li_new] - D[lj_old, li_old])
        return float(total)

    # first-improvement swap local search with small tabu
    def local_search_swaps(p, max_iters=400, tabu_len=12):
        p = list(p)
        p_arr = np.array(p, dtype=int)
        it = 0
        improved = True
        tabu = deque(maxlen=tabu_len)
        while improved and it < max_iters:
            it += 1
            improved = False
            order = list(range(n))
            random.shuffle(order)
            for a in order:
                for b in range(a + 1, n):
                    if (a, b) in tabu:
                        continue
                    d = swap_delta(p_arr, a, b)
                    if d < -1e-12:
                        p[a], p[b] = p[b], p[a]
                        p_arr[a], p_arr[b] = p_arr[b], p_arr[a]
                        tabu.append((a, b))
                        improved = True
                        break
                if improved:
                    break
        return p

    # targeted short 3-cycle tabu microsearch for diversification
    def three_cycle_tabu(p, budget=120, tenure=None):
        if tenure is None:
            tenure = max(5, n // 7)
        current = list(p)
        current_cost = perm_cost(current)
        best_local = list(current)
        best_local_cost = current_cost
        tabu = set()
        expiry = []
        for it in range(budget):
            # choose candidate triple biased by per-facility contribution magnitude
            M = D[np.array(current)][:, np.array(current)]
            contrib = np.abs(np.sum(F * M, axis=1)) + 1e-9
            probs = contrib / contrib.sum()
            a = np.random.choice(n, p=probs)
            others = [i for i in range(n) if i != a]
            if len(others) < 2:
                break
            probs_others = probs[others] / probs[others].sum()
            b, c = list(np.random.choice(others, size=2, replace=False, p=probs_others))
            trip = tuple(sorted((a, b, c)))
            d = three_cycle_delta(np.array(current, dtype=int), a, b, c)
            cand_cost = current_cost + d
            is_tabu = trip in tabu
            accept = False
            if d < -1e-12:
                accept = True
            else:
                if (not is_tabu) and random.random() < 0.035:
                    accept = True
            if is_tabu and cand_cost < best_local_cost:
                accept = True
            if accept:
                new = list(current)
                la, lb, lc = current[a], current[b], current[c]
                new[a], new[b], new[c] = lc, la, lb
                current = new
                current_cost = cand_cost
                best_local, best_local_cost = (list(current), current_cost) if current_cost < best_local_cost else (best_local, best_local_cost)
                tabu.add(trip)
                expiry.append((it + tenure, trip))
            # expire
            while expiry and expiry[0][0] <= it:
                _, ttrip = expiry.pop(0)
                tabu.discard(ttrip)
        return best_local, best_local_cost

    # PMX crossover (standard but implemented for speed)
    def pmx(p1, p2):
        a = random.randrange(0, n)
        b = random.randrange(0, n)
        if a > b:
            a, b = b, a
        child = [None] * n
        child[a:b + 1] = p1[a:b + 1]
        for i in range(a, b + 1):
            val = p2[i]
            if val in child:
                continue
            pos = i
            mapped = val
            while True:
                mapped_in_p1 = p1[pos]
                pos = p2.index(mapped_in_p1)
                if child[pos] is None:
                    child[pos] = val
                    break
        for i in range(n):
            if child[i] is None:
                child[i] = p2[i]
        return child

    # memetic evolution with adaptive mutation and hierarchical intensification
    generations = max(120, min(1200, 18 * int(math.log(n + 12))))
    start_time = time.time()
    time_limit = 16.0 + 0.08 * (n ** 2)
    T0 = max(0.8, 0.03 * best_cost)
    T = T0

    for gen in range(generations):
        if time.time() - start_time > time_limit:
            break
        # sort population
        idxs = sorted(range(len(population)), key=lambda i: costs[i])
        population = [population[i] for i in idxs]
        costs = [costs[i] for i in idxs]
        if costs[0] < best_cost:
            best_cost = costs[0]
            best_perm = list(population[0])
        elite_k = max(1, int(0.12 * pop_size))
        new_pop = [list(population[i]) for i in range(elite_k)]
        new_costs = [costs[i] for i in range(elite_k)]
        # diversity sampling
        sample_k = min(36, len(population))
        sample = random.sample(range(len(population)), sample_k)
        div_sum = 0.0
        pairs = 0
        for a in range(sample_k):
            for b in range(a + 1, sample_k):
                pa = population[sample[a]]
                pb = population[sample[b]]
                diff = sum(1 for i in range(n) if pa[i] != pb[i])
                div_sum += diff
                pairs += 1
        diversity = (div_sum / pairs) if pairs > 0 else n
        mut_base = 0.18
        mut_prob = mut_base * (1.0 + (0.6 - diversity / n))
        mut_prob = max(0.02, min(0.65, mut_prob))

        def tournament_select(k=3):
            choices = random.sample(range(len(population)), min(k, len(population)))
            best_choice = choices[0]
            for c in choices[1:]:
                if costs[c] < costs[best_choice]:
                    best_choice = c
            return population[best_choice]

        # small cache to avoid revisiting recently seen permutations
        recent = deque(maxlen=128)
        recent_set = set()

        while len(new_pop) < pop_size:
            p1 = tournament_select()
            p2 = tournament_select()
            child = pmx(p1, p2)
            # adaptive mutation
            if random.random() < mut_prob:
                if random.random() < 0.68:
                    i, j = random.sample(range(n), 2)
                    child[i], child[j] = child[j], child[i]
                else:
                    a = random.randrange(0, n)
                    b = random.randrange(0, n)
                    if a > b:
                        a, b = b, a
                    if b - a > 1:
                        sub = child[a:b + 1]
                        random.shuffle(sub)
                        child[a:b + 1] = sub
            # intensify with quick swaps
            child = local_search_swaps(child, max_iters=220, tabu_len=12)
            ccost = perm_cost(child)
            # occasional 3-cycle microsearch for diversification
            if random.random() < 0.28:
                c2, c2cost = three_cycle_tabu(child, budget=48, tenure=max(5, n // 10))
                if c2cost < ccost:
                    child = c2
                    ccost = c2cost
            key = tuple(child)
            accept = False
            # accept if improvement or via SA-like criterion
            if ccost <= best_cost or random.random() < math.exp(min(0, (best_cost - ccost) / max(1e-9, T))):
                accept = True
            else:
                if len(new_pop) < pop_size and random.random() < 0.045:
                    accept = True
            if accept and key not in recent_set:
                new_pop.append(child)
                new_costs.append(ccost)
                recent.append(key)
                recent_set.add(key)
                if len(recent) == recent.maxlen:
                    # trim set to match deque
                    while len(recent_set) > len(recent):
                        recent_set.pop()
            if ccost < best_cost:
                best_cost = ccost
                best_perm = list(child)
        population = new_pop
        costs = new_costs
        T *= 0.991

    # Final polishing: stronger swap search then longer 3-cycle tabu
    polished = local_search_swaps(best_perm, max_iters=1600, tabu_len=20)
    polished_cost = perm_cost(polished)
    if polished_cost < best_cost:
        best_perm = polished
        best_cost = polished_cost
    best2, best2cost = three_cycle_tabu(best_perm, budget=600, tenure=max(8, n // 6))
    if best2cost < best_cost:
        best_perm = best2
        best_cost = best2cost

    final_perm = [int(x) for x in best_perm]
    if sorted(final_perm) != list(range(n)):
        # repair if needed
        used = set()
        missing = [i for i in range(n) if i not in final_perm]
        repaired = []
        for v in final_perm:
            if v in used or v < 0 or v >= n:
                repaired.append(missing.pop())
            else:
                repaired.append(v)
                used.add(v)
        final_perm = repaired

    return final_perm


# quick smoke test when script run directly
if __name__ == '__main__':
    F = np.array([[0.0, 5.0, 8.0], [5.0, 0.0, 3.0], [8.0, 3.0, 0.0]])
    D = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, 3.0], [4.0, 3.0, 0.0]])
    sol = solve_qap(F, D)
    print('assignment =', sol)
    A = np.ix_(sol, sol)
    print('cost =', np.sum(F * D[A]))