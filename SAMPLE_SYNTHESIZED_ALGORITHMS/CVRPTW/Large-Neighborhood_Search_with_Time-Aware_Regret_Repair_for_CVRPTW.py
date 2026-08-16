import math
import random
import time
import copy
import heapq
import numpy as np


def solve_cvrptw(depot_coords,
                 depot_time_window,
                 customer_coords,
                 customer_demands,
                 customer_service_times,
                 customer_time_windows,
                 capacity):
    random.seed(42)

    depot = (float(depot_coords[0]), float(depot_coords[1]))
    depot_open = float(depot_time_window[0])
    depot_close = float(depot_time_window[1])

    n = len(customer_coords)
    customers = [tuple(map(float, c)) for c in customer_coords]
    demands = [int(d) for d in customer_demands]
    service = [float(s) for s in customer_service_times]
    time_windows = [(float(t[0]), float(t[1])) for t in customer_time_windows]

    def euclid(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    pts = customers + [depot]
    N = n + 1
    DEPOT = n
    dist = np.empty((N, N), dtype=float)
    for i in range(N):
        for j in range(N):
            dist[i, j] = euclid(pts[i], pts[j])

    route_cache = {}

    def route_total_demand(route):
        return sum(demands[c] for c in route)

    def simulate_route(route):
        key = tuple(route)
        if key in route_cache:
            return route_cache[key]
        total_d = route_total_demand(route)
        if total_d > capacity:
            route_cache[key] = (False, None, None, None, None)
            return route_cache[key]
        if not route:
            if depot_open <= depot_close:
                route_cache[key] = (True, [], 0.0, depot_open, 0)
            else:
                route_cache[key] = (False, None, None, None, None)
            return route_cache[key]
        t = depot_open
        arrival = []
        total_dist = 0.0
        prev = DEPOT
        for idx, c in enumerate(route):
            travel = float(dist[prev, c])
            total_dist += travel
            t += travel
            tws, twe = time_windows[c]
            if t > twe + 1e-9:
                route_cache[key] = (False, None, None, None, None)
                return route_cache[key]
            if t < tws:
                t = tws
            arrival.append(t)
            t += service[c]
            prev = c
        travel_back = float(dist[prev, DEPOT])
        total_dist += travel_back
        t += travel_back
        if t > depot_close + 1e-9:
            route_cache[key] = (False, None, None, None, None)
            return route_cache[key]
        route_cache[key] = (True, arrival, total_dist, t, total_d)
        return route_cache[key]

    def route_distance(route):
        if not route:
            return 0.0
        d = float(dist[DEPOT, route[0]])
        for i in range(1, len(route)):
            d += float(dist[route[i - 1], route[i]])
        d += float(dist[route[-1], DEPOT])
        return d

    # Initial greedy insertion by earliest deadline
    order = sorted(range(n), key=lambda i: (time_windows[i][1], -demands[i]))
    routes = []
    route_demands = []
    route_dists = []
    for c in order:
        best = None
        best_info = None
        for r_idx, r in enumerate(routes):
            if route_demands[r_idx] + demands[c] > capacity:
                continue
            curr_dist = route_dists[r_idx]
            for pos in range(len(r) + 1):
                cand = r[:pos] + [c] + r[pos:]
                feas, _, new_dist, _, _ = simulate_route(cand)
                if feas:
                    incr = new_dist - curr_dist
                    if best is None or incr < best:
                        best = incr
                        best_info = (r_idx, pos, new_dist)
        if best_info is not None:
            r_idx, pos, new_dist = best_info
            routes[r_idx] = routes[r_idx][:pos] + [c] + routes[r_idx][pos:]
            route_demands[r_idx] += demands[c]
            route_dists[r_idx] = new_dist
            route_cache.pop(tuple(routes[r_idx]), None)
        else:
            feas, _, d_single, _, _ = simulate_route([c])
            routes.append([c])
            route_demands.append(demands[c])
            route_dists.append(d_single if feas and d_single is not None else route_distance([c]))

    # ensure all customers assigned
    assigned = {c for r in routes for c in r}
    for i in range(n):
        if i not in assigned:
            routes.append([i])
            route_demands.append(demands[i])
            feas, _, d_single, _, _ = simulate_route([i])
            route_dists.append(d_single if feas and d_single is not None else route_distance([i]))

    def flatten(rs):
        return [c for r in rs for c in r]

    def all_routes_feasible(rs):
        return all(simulate_route(r)[0] for r in rs)

    def total_cost(rs):
        return sum(route_distance(r) for r in rs)

    best_routes = copy.deepcopy(routes)
    best_cost = total_cost(best_routes)
    best_feasible_flag = all_routes_feasible(best_routes)

    current_routes = copy.deepcopy(routes)
    current_cost = total_cost(current_routes)

    TIME_LIMIT = min(300.0, max(30.0, n * 1.5))
    start_time = time.time()

    ruin_min = max(1, n // 10)
    ruin_max = max(1, n // 3)

    temp = 50.0
    cooling = 0.9992
    it = 0

    tightness = [max(1e-6, time_windows[i][1] - time_windows[i][0]) for i in range(n)]

    def try_local_relocate(rs, limit_moves=200):
        improved = False
        for _ in range(1):
            best_delta = 0.0
            best_move = None
            r_dists = [route_distance(r) for r in rs]
            r_demands = [route_total_demand(r) for r in rs]
            moves = 0
            for from_idx, r in enumerate(rs):
                if not r:
                    continue
                for pos in range(len(r)):
                    c = r[pos]
                    r_removed = r[:pos] + r[pos + 1:]
                    feas_rem, _, dist_rem, _, _ = simulate_route(r_removed)
                    if not feas_rem:
                        continue
                    for to_idx, r2 in enumerate(rs):
                        if to_idx == from_idx:
                            continue
                        if r_demands[to_idx] + demands[c] > capacity:
                            continue
                        curr_dist_to = r_dists[to_idx]
                        for pos2 in range(len(r2) + 1):
                            cand_to = r2[:pos2] + [c] + r2[pos2:]
                            feas_to, _, new_dist_to, _, _ = simulate_route(cand_to)
                            if not feas_to:
                                continue
                            delta = (new_dist_to + dist_rem) - (r_dists[from_idx] + curr_dist_to)
                            if delta < best_delta - 1e-9:
                                best_delta = delta
                                best_move = (from_idx, pos, to_idx, pos2)
                            moves += 1
                            if moves >= limit_moves:
                                break
                        if moves >= limit_moves:
                            break
                    if moves >= limit_moves:
                        break
                if moves >= limit_moves:
                    break
            if best_move is None:
                break
            fidx, fpos, tidx, tpos = best_move
            c = rs[fidx][fpos]
            rs[fidx] = rs[fidx][:fpos] + rs[fidx][fpos + 1:]
            rs[tidx] = rs[tidx][:tpos] + [c] + rs[tidx][tpos:]
            route_cache.pop(tuple(rs[fidx]), None)
            route_cache.pop(tuple(rs[tidx]), None)
            improved = True
        return improved

    def try_route_two_opt(r):
        L = len(r)
        if L < 3:
            return r, False
        best = r
        best_d = route_distance(r)
        idxs = [(i, j) for i in range(0, L - 2) for j in range(i + 2, L)]
        random.shuffle(idxs)
        for i, j in idxs[:80]:
            if i == 0 and j == L - 1:
                continue
            cand = r[:i + 1] + list(reversed(r[i + 1:j + 1])) + r[j + 1:]
            feas, _, d, _, _ = simulate_route(cand)
            if feas and d < best_d - 1e-9:
                return cand, True
        return best, False

    while True:
        it += 1
        if time.time() - start_time > TIME_LIMIT:
            break
        if it > 20000:
            break

        k = random.randint(ruin_min, min(ruin_max, max(1, n)))
        assigned_list = flatten(current_routes)
        if not assigned_list:
            break

        # biased sampling for ruin
        route_index_of = {}
        for ridx, r in enumerate(current_routes):
            for c in r:
                route_index_of[c] = ridx
        weights = []
        for c in assigned_list:
            tw_len = tightness[c]
            route_len = len(current_routes[route_index_of[c]])
            weights.append((1.0 / tw_len) * (1.0 + 0.15 * route_len))
        total_w = sum(weights)
        probs = [w / total_w for w in weights] if total_w > 0 else [1.0 / len(weights)] * len(weights)

        removed = set()
        available = assigned_list[:]
        available_probs = probs[:]
        while len(removed) < k and available:
            c = random.choices(available, weights=available_probs, k=1)[0]
            removed.add(c)
            idx = available.index(c)
            del available[idx]
            del available_probs[idx]
        if not removed:
            removed.add(random.choice(assigned_list))

        new_routes = []
        for r in current_routes:
            nr = [c for c in r if c not in removed]
            if nr:
                new_routes.append(nr)

        removed_list = sorted(removed, key=lambda i: time_windows[i][1])
        new_demands = [route_total_demand(r) for r in new_routes]

        # Regret-2 repair
        while removed_list:
            heap = []
            cand_map = {}
            for c in removed_list:
                cands = []
                for r_idx, r in enumerate(new_routes):
                    if new_demands[r_idx] + demands[c] > capacity:
                        continue
                    curr = route_distance(r)
                    for pos in range(len(r) + 1):
                        cand = r[:pos] + [c] + r[pos:]
                        feas, _, newd, _, _ = simulate_route(cand)
                        if feas:
                            cands.append((newd - curr, r_idx, pos))
                feas_single, _, dist_single, _, _ = simulate_route([c])
                if feas_single and dist_single is not None:
                    cands.append((dist_single, None, None))
                if not cands:
                    cands.append((route_distance([c]), None, None))
                cands.sort(key=lambda x: x[0])
                best1 = cands[0][0]
                best2 = cands[1][0] if len(cands) > 1 else best1
                regret = best2 - best1
                tie = (-time_windows[c][1], -demands[c])
                heapq.heappush(heap, (-regret, tie, c, cands[0]))
                cand_map[c] = cands
            if not heap:
                break
            _, _, pick, best_cand = heapq.heappop(heap)
            incr, r_idx, pos = best_cand
            if r_idx is None:
                new_routes.append([pick])
                new_demands.append(demands[pick])
            else:
                new_routes[r_idx] = new_routes[r_idx][:pos] + [pick] + new_routes[r_idx][pos:]
                new_demands[r_idx] += demands[pick]
                route_cache.pop(tuple(new_routes[r_idx]), None)
            removed_list.remove(pick)

        # quick local improvement
        for _ in range(6):
            if not try_local_relocate(new_routes):
                break
        for i, r in enumerate(new_routes):
            new_r, improved = try_route_two_opt(r)
            if improved:
                new_routes[i] = new_r
                route_cache.pop(tuple(new_routes[i]), None)

        new_cost = total_cost(new_routes)
        new_feasible = all_routes_feasible(new_routes)

        accept = False
        if new_feasible and not best_feasible_flag:
            accept = True
        elif new_feasible == best_feasible_flag:
            delta = new_cost - current_cost
            if delta < -1e-12:
                accept = True
            else:
                prob = math.exp(-max(0.0, delta) / max(1e-6, temp))
                if random.random() < prob:
                    accept = True
        else:
            delta = new_cost - current_cost
            prob = math.exp(-max(0.0, delta) / max(1e-6, temp)) * 0.001
            if random.random() < prob:
                accept = True

        if accept:
            current_routes = new_routes
            current_cost = new_cost
            if new_feasible and (not best_feasible_flag or new_cost < best_cost - 1e-12):
                best_routes = copy.deepcopy(new_routes)
                best_cost = new_cost
                best_feasible_flag = True

        temp *= cooling

        if it % 100 == 0:
            all_assigned = flatten(current_routes)
            if all_assigned:
                c = random.choice(all_assigned)
                new_curr = []
                for r in current_routes:
                    if c in r:
                        r2 = [x for x in r if x != c]
                        if r2:
                            new_curr.append(r2)
                    else:
                        new_curr.append(r)
                new_curr.append([c])
                current_routes = new_curr
                current_cost = total_cost(current_routes)

    final = []
    for r in (best_routes if best_routes else current_routes):
        feas, _, _, _, _ = simulate_route(r)
        if feas:
            final.append(r)
        else:
            for c in r:
                final.append([c])

    assigned = flatten(final)
    if sorted(assigned) != list(range(n)):
        final = [[i] for i in range(n)]

    return final