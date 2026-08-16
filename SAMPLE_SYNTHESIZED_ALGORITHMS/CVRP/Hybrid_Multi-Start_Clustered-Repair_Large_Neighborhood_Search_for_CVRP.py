import math
import random
import copy
import time
import heapq
from collections import deque


def solve_cvrp(depot_coords, customer_coords, customer_demands, vehicle_capacity):
    """
    Hybrid Multi-Start Clustered-Repair LNS with Regret Insertion and Savings Merging

    Returns: list of routes (each a list of customer indices). Depot is implicit.
    """
    random.seed(42)

    # Basic checks
    n = len(customer_coords)
    if n == 0:
        return []
    if len(customer_demands) != n:
        raise ValueError("customer_coords and customer_demands must have same length")
    for i, d in enumerate(customer_demands):
        if d > vehicle_capacity:
            raise ValueError(f"Customer {i} demand {d} exceeds vehicle capacity {vehicle_capacity}.")

    depot = (float(depot_coords[0]), float(depot_coords[1]))
    customers = [tuple(map(float, c)) for c in customer_coords]

    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Precompute distances
    dist_depot = [dist(depot, customers[i]) for i in range(n)]
    dist_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = dist(customers[i], customers[j])
            dist_mat[i][j] = d
            dist_mat[j][i] = d

    def route_cost(route):
        if not route:
            return 0.0
        c = dist_depot[route[0]]
        for a, b in zip(route, route[1:]):
            c += dist_mat[a][b]
        c += dist_depot[route[-1]]
        return c

    def total_cost(routes):
        return sum(route_cost(r) for r in routes)

    def route_load(route):
        return sum(customer_demands[i] for i in route)

    # ------------------------ Constructive seeds ------------------------
    # 1) Region growing (farthest first, nearest feasible neighbor)
    def region_growing():
        unserved = set(range(n))
        order = sorted(range(n), key=lambda i: -dist_depot[i])
        routes = []
        for seed in order:
            if seed not in unserved:
                continue
            cur = [seed]
            load = customer_demands[seed]
            unserved.remove(seed)
            # greedily extend by nearest feasible neighbor (to last node)
            while True:
                last = cur[-1]
                best = None
                best_d = float('inf')
                # iterate unserved directly
                for j in list(unserved):
                    dj = customer_demands[j]
                    if load + dj > vehicle_capacity:
                        continue
                    d = dist_mat[last][j]
                    if d < best_d:
                        best_d = d
                        best = j
                if best is None:
                    break
                cur.append(best)
                load += customer_demands[best]
                unserved.remove(best)
            routes.append(cur)
        return routes

    # 2) Angular sweep with nearest-insertion inside clusters
    def angular_sweep(num_offsets=36):
        angles = []
        for i, c in enumerate(customers):
            dx = c[0] - depot[0]
            dy = c[1] - depot[1]
            ang = math.atan2(dy, dx)
            angles.append((ang, i))
        best = None
        best_cost = float('inf')
        # sample offsets deterministically using random but seeded
        for s in range(num_offsets):
            offset = (s / num_offsets) * 2.0 * math.pi + (random.random() - 0.5) * (2.0 * math.pi / num_offsets)
            angs = [((ang + offset) % (2 * math.pi), idx) for ang, idx in angles]
            angs.sort()
            ordered = [idx for _, idx in angs]
            clusters = []
            cur = []
            cur_load = 0
            for idx in ordered:
                d = customer_demands[idx]
                if cur and cur_load + d > vehicle_capacity:
                    clusters.append(list(cur))
                    cur = [idx]
                    cur_load = d
                else:
                    cur.append(idx)
                    cur_load += d
            if cur:
                clusters.append(list(cur))
            routes = []
            for cluster in clusters:
                if not cluster:
                    continue
                # start at farthest-from-depot to bias route shape
                start = max(cluster, key=lambda i: dist_depot[i])
                route = [start]
                rem = set(cluster)
                rem.remove(start)
                while rem:
                    # choose insertion minimizing incremental cost across all positions
                    best_incr = None
                    best_node = None
                    best_pos = None
                    L = len(route)
                    # precompute candidate deltas for each node to speed up
                    for node in list(rem):
                        best_node_incr = None
                        best_pos_in_node = 0
                        for pos in range(0, L + 1):
                            if L == 0:
                                incr = 2.0 * dist_depot[node]
                            else:
                                if pos == 0:
                                    nxt = route[0]
                                    incr = dist_depot[node] + dist_mat[node][nxt] - dist_depot[nxt]
                                elif pos == L:
                                    prev = route[-1]
                                    incr = dist_mat[prev][node] + dist_depot[node] - dist_depot[prev]
                                else:
                                    prev = route[pos - 1]
                                    nxt = route[pos]
                                    incr = dist_mat[prev][node] + dist_mat[node][nxt] - dist_mat[prev][nxt]
                            if best_node_incr is None or incr < best_node_incr:
                                best_node_incr = incr
                                best_pos_in_node = pos
                        if best_incr is None or best_node_incr < best_incr:
                            best_incr = best_node_incr
                            best_node = node
                            best_pos = best_pos_in_node
                    route.insert(best_pos, best_node)
                    rem.remove(best_node)
                routes.append(route)
            # verify coverage
            assigned = [c for r in routes for c in r]
            if sorted(assigned) != list(range(n)):
                continue
            cst = total_cost(routes)
            if cst < best_cost:
                best_cost = cst
                best = routes
        return best

    # 3) Savings merge using heap (Clarke-Wright style but conservative and capacity-aware)
    def savings_merge(initial_routes):
        routes = [list(r) for r in initial_routes if r]
        loads = [route_load(r) for r in routes]
        m = len(routes)
        if m <= 1:
            return routes
        # Build mapping from route index to its current id in routes list
        # Precompute potential savings between tail of i and head of j
        # Use a max-heap for savings
        heap = []
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                ri = routes[i]
                rj = routes[j]
                if not ri or not rj:
                    continue
                last_i = ri[-1]
                first_j = rj[0]
                save = dist_depot[last_i] + dist_depot[first_j] - dist_mat[last_i][first_j]
                # negative for max-heap
                heapq.heappush(heap, (-save, i, j))
        alive = [True] * m
        # perform greedy merges while capacity allows and savings positive
        while heap:
            negsave, i, j = heapq.heappop(heap)
            if not alive[i] or not alive[j] or i == j:
                continue
            save = -negsave
            if save <= 1e-6:
                break
            if loads[i] + loads[j] > vehicle_capacity:
                continue
            # Merge i + j
            routes[i] = routes[i] + routes[j]
            loads[i] += loads[j]
            alive[j] = False
            routes[j] = []
            # We do not push new savings entries for the merged route to keep complexity modest.
        result = [r for r in routes if r]
        return result

    # Build pool of seeds
    seeds = []
    rg = region_growing()
    seeds.append(rg)
    # choose a slightly larger sampling for angular sweep to improve diversity
    ang = angular_sweep(num_offsets=max(24, min(72, max(24, n // 2)))) or [[i] for i in range(n)]
    seeds.append(ang)
    # singleton fallback
    seeds.append([[i] for i in range(n)])
    # merged variants
    seeds.append(savings_merge(rg))
    seeds.append(savings_merge(ang))

    # Keep unique seeds (signature based on route composition sorted by first element and length)
    unique = []
    seen = set()
    for s in seeds:
        sig = tuple(tuple(r) for r in s)
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(s)
    unique_seeds = sorted(unique, key=lambda r: total_cost(r))[:16]

    # ------------------------ Improvement: Multi-start LNS ------------------------
    time_start = time.time()
    time_limit = min(max(15.0, 0.12 * n), 120.0)
    overall_best = None
    overall_best_cost = float('inf')

    # helper: compute best insertion delta and pos for a customer into a route
    def cheapest_insertion_pos(c, route):
        if not route:
            return (2.0 * dist_depot[c], 0)
        best_delta = None
        best_pos = 0
        L = len(route)
        for pos in range(0, L + 1):
            if pos == 0:
                delta = dist_depot[c] + dist_mat[c][route[0]] - dist_depot[route[0]]
            elif pos == L:
                delta = dist_mat[route[-1]][c] + dist_depot[c] - dist_depot[route[-1]]
            else:
                prev = route[pos - 1]
                nxt = route[pos]
                delta = dist_mat[prev][c] + dist_mat[c][nxt] - dist_mat[prev][nxt]
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_pos = pos
        return best_delta, best_pos

    # regret-k insertion (k=2) optimized by evaluating insertion deltas once per (cust,route)
    def regret_insertion(removed, curr_routes):
        loads = [route_load(r) for r in curr_routes]
        pending = list(removed)
        # pre-allocate arrays to avoid repeated attribute lookups
        while pending:
            best_score = None
            best_choice = None
            # For each candidate compute two best insertions (including new route)
            for c in pending:
                candidates = []
                # try insertions into existing routes
                for ridx, r in enumerate(curr_routes):
                    if loads[ridx] + customer_demands[c] > vehicle_capacity:
                        continue
                    dlt, pos = cheapest_insertion_pos(c, r)
                    candidates.append((dlt, ridx, pos))
                # consider new route option
                candidates.append((2.0 * dist_depot[c], None, None))
                candidates.sort(key=lambda x: x[0])
                if len(candidates) >= 2:
                    score_val = candidates[1][0] - candidates[0][0]
                else:
                    score_val = 0.0
                # prefer higher regret then lower best delta
                score = (score_val, -candidates[0][0])
                if best_score is None or score > best_score:
                    best_score = score
                    best_choice = (c, candidates[0])
            c, bestcand = best_choice
            dlt, ridx, pos = bestcand
            if ridx is None:
                curr_routes.append([c])
                loads.append(customer_demands[c])
            else:
                curr_routes[ridx] = curr_routes[ridx][:pos] + [c] + curr_routes[ridx][pos:]
                loads[ridx] += customer_demands[c]
            pending.remove(c)
        return curr_routes

    # improved two-opt: only try swaps that can reduce because of triangle inequality gains
    def two_opt(route):
        L = len(route)
        if L < 3:
            return route
        improved = True
        # limit passes for performance
        max_pass = 12
        passes = 0
        while improved and passes < max_pass:
            improved = False
            passes += 1
            for i in range(0, L - 2):
                a = route[i]
                b = route[i + 1]
                for j in range(i + 2, L):
                    c = route[j]
                    d = route[j + 1] if j + 1 < L else None
                    # compute before and after segments
                    if d is None:
                        before = dist_mat[a][b] + dist_depot[c]
                        after = dist_mat[a][c] + dist_depot[b]
                    else:
                        before = dist_mat[a][b] + dist_mat[c][d]
                        after = dist_mat[a][c] + dist_mat[b][d]
                    if after + 1e-9 < before:
                        route = route[:i + 1] + list(reversed(route[i + 1:j + 1])) + route[j + 1:]
                        improved = True
                        break
                if improved:
                    break
        return route

    # Local relocation: single-customer best moves with incremental cost calculation
    def local_relocate(curr_routes, passes=20):
        for _ in range(passes):
            moved = False
            R = len(curr_routes)
            loads = [route_load(r) for r in curr_routes]
            rcosts = [route_cost(r) for r in curr_routes]
            best_move = None
            best_delta = 0.0
            for ai in range(R):
                A = curr_routes[ai]
                if not A:
                    continue
                costA = rcosts[ai]
                for idx_in_A, c in enumerate(A):
                    # compute costA after removal
                    if len(A) == 1:
                        costA_after = 0.0
                    else:
                        if idx_in_A == 0:
                            costA_after = costA - (dist_depot[c] + dist_mat[c][A[1]] - dist_depot[A[1]])
                        elif idx_in_A == len(A) - 1:
                            costA_after = costA - (dist_mat[A[-2]][c] + dist_depot[c] - dist_depot[A[-2]])
                        else:
                            a = A[idx_in_A - 1]
                            b = A[idx_in_A + 1]
                            costA_after = costA - (dist_mat[a][c] + dist_mat[c][b] - dist_mat[a][b])
                    for bi in range(R):
                        if ai == bi:
                            continue
                        B = curr_routes[bi]
                        if loads[bi] + customer_demands[c] > vehicle_capacity:
                            continue
                        # best insertion delta into B
                        best_delta_B = None
                        for pos in range(len(B) + 1):
                            if not B:
                                dlt = 2.0 * dist_depot[c]
                            else:
                                if pos == 0:
                                    dlt = dist_depot[c] + dist_mat[c][B[0]] - dist_depot[B[0]]
                                elif pos == len(B):
                                    dlt = dist_mat[B[-1]][c] + dist_depot[c] - dist_depot[B[-1]]
                                else:
                                    prev = B[pos - 1]
                                    nxt = B[pos]
                                    dlt = dist_mat[prev][c] + dist_mat[c][nxt] - dist_mat[prev][nxt]
                            if best_delta_B is None or dlt < best_delta_B:
                                best_delta_B = dlt
                        total_delta = (costA_after - costA) + best_delta_B
                        if total_delta < best_delta - 1e-9:
                            best_delta = total_delta
                            best_move = (ai, idx_in_A, bi)
            if best_move:
                ai, idx_in_A, bi = best_move
                c = curr_routes[ai][idx_in_A]
                # perform removal
                curr_routes[ai].pop(idx_in_A)
                if not curr_routes[ai]:
                    del curr_routes[ai]
                    if bi > ai:
                        bi -= 1
                # find best insertion into bi
                best_pos = 0
                best_d = None
                B = curr_routes[bi]
                for pos in range(len(B) + 1):
                    if not B:
                        dlt = 2.0 * dist_depot[c]
                    else:
                        if pos == 0:
                            dlt = dist_depot[c] + dist_mat[c][B[0]] - dist_depot[B[0]]
                        elif pos == len(B):
                            dlt = dist_mat[B[-1]][c] + dist_depot[c] - dist_depot[B[-1]]
                        else:
                            prev = B[pos - 1]
                            nxt = B[pos]
                            dlt = dist_mat[prev][c] + dist_mat[c][nxt] - dist_mat[prev][nxt]
                    if best_d is None or dlt < best_d:
                        best_d = dlt
                        best_pos = pos
                curr_routes[bi] = curr_routes[bi][:best_pos] + [c] + curr_routes[bi][best_pos:]
                moved = True
            if not moved:
                break
        return curr_routes

    # LNS core applied to a seed solution
    def improve_with_lns(seed_routes, time_budget):
        current_routes = copy.deepcopy(seed_routes)
        best_routes = copy.deepcopy(current_routes)
        best_cost = total_cost(best_routes)
        current_cost = best_cost
        it = 0
        max_iters = max(5000, 300 * n)
        removal_fraction = 0.28 if n >= 20 else 0.20
        T0 = max(0.5 * best_cost, 1e-3) if best_cost > 0 else 1.0
        Tmin = 1e-4
        start_t = time.time()

        # quick precomputation to avoid expensive operations in loop
        while it < max_iters and (time.time() - start_t) < time_budget:
            it += 1
            frac = it / max(1, max_iters)
            T = max(T0 * (1 - frac), Tmin)
            # choose k to remove
            k = max(1, int(removal_fraction * n))
            # bias removal toward high cost-per-load routes
            weights = []
            for r in current_routes:
                rl = route_load(r)
                w = (route_cost(r) / max(1, rl)) if rl > 0 else 0.0
                weights.append(max(1e-9, w))
            total_w = sum(weights)
            removed = []
            removed_set = set()
            tries = 0
            # pick route indices probabilistically then random node
            while len(removed) < k and tries < 8 * k:
                tries += 1
                if not current_routes:
                    break
                if total_w <= 0:
                    r_idx = random.randrange(len(current_routes))
                else:
                    rnd = random.random() * total_w
                    acc = 0.0
                    r_idx = None
                    for idx, w in enumerate(weights):
                        acc += w
                        if rnd <= acc:
                            r_idx = idx
                            break
                    if r_idx is None:
                        r_idx = random.randrange(len(current_routes))
                if not current_routes[r_idx]:
                    continue
                c = random.choice(current_routes[r_idx])
                if c in removed_set:
                    continue
                removed.append(c)
                removed_set.add(c)
            # if not enough removed, add random ones
            if len(removed) < k:
                all_remaining = [i for i in range(n) if i not in removed_set]
                random.shuffle(all_remaining)
                for c in all_remaining[:(k - len(removed))]:
                    removed.append(c)
                    removed_set.add(c)
            # remove nodes from current_routes
            new_routes = []
            for r in current_routes:
                nr = [c for c in r if c not in removed_set]
                if nr:
                    new_routes.append(nr)
            current_backup = current_routes
            cost_backup = current_cost
            current_routes = new_routes
            # repair with regret insertion
            current_routes = regret_insertion(removed, current_routes)
            # local improvements
            current_routes = local_relocate(current_routes, passes=12)
            # try merging with savings often but not always
            if random.random() < 0.8:
                current_routes = savings_merge(current_routes)
            # intra-route tidy
            for i in range(len(current_routes)):
                current_routes[i] = two_opt(current_routes[i])
            current_cost = total_cost(current_routes)
            delta = current_cost - best_cost
            # acceptance (SA)
            accept = False
            if delta < -1e-9:
                accept = True
            else:
                if T > 0 and math.exp(-delta / T) > random.random():
                    accept = True
            if accept:
                if current_cost < best_cost - 1e-9:
                    best_cost = current_cost
                    best_routes = copy.deepcopy(current_routes)
            else:
                current_routes = current_backup
                current_cost = cost_backup
        return best_routes, best_cost

    # Run multi-start improvement across seeds within overall time limit
    per_seed_time = max(3.0, time_limit / max(1, len(unique_seeds)))
    for seed in unique_seeds:
        rem_time = time_limit - (time.time() - time_start)
        if rem_time <= 0:
            break
        use_time = min(per_seed_time, rem_time)
        improved, cost_impr = improve_with_lns(seed, use_time)
        if cost_impr < overall_best_cost:
            overall_best_cost = cost_impr
            overall_best = improved

    if overall_best is None:
        overall_best = unique_seeds[0]

    # final validation and safety
    final = [r for r in overall_best if r]
    assigned = [c for r in final for c in r]
    if sorted(assigned) != list(range(n)):
        return [[i] for i in range(n)]
    for r in final:
        if route_load(r) > vehicle_capacity + 1e-9:
            return [[i] for i in range(n)]
    return final