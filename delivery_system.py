"""Intelligent Delivery and Route Optimization System (DAA end-term project)

Modules : city graph, order management (priority queue), driver assignment (greedy),
          route planning (Dijkstra + TSP), route comparison (benchmark).
"""
import heapq, math, random, time, itertools


# ---------- 1. City graph (road network) ----------
def build_city(n, seed=1):
    """Random points; each connects to its 3 nearest + a chain so graph is connected."""
    rnd = random.Random(seed)
    pts = [(rnd.uniform(0, 100), rnd.uniform(0, 100)) for _ in range(n)]
    dist = lambda a, b: math.dist(pts[a], pts[b])
    adj = {i: {} for i in range(n)}
    for i in range(n):
        near = sorted((j for j in range(n) if j != i), key=lambda j: dist(i, j))[:3]
        for j in near:
            adj[i][j] = adj[j][i] = dist(i, j)
    order = sorted(range(n), key=lambda i: pts[i][0])
    for a, b in zip(order, order[1:]):          # guarantee connectivity
        adj[a][b] = adj[b][a] = dist(a, b)
    return pts, adj


# ---------- 2. Dijkstra (min-heap) : O((V+E) log V) ----------
def dijkstra(adj, src):
    d = {v: math.inf for v in adj}
    d[src] = 0
    heap = [(0, src)]
    while heap:
        du, u = heapq.heappop(heap)
        if du > d[u]:
            continue
        for v, w in adj[u].items():
            if du + w < d[v]:
                d[v] = du + w
                heapq.heappush(heap, (d[v], v))
    return d


def distance_matrix(adj, stops):
    """Road distance between every pair of stops (stops[0] = depot)."""
    full = {s: dijkstra(adj, s) for s in stops}
    return [[full[a][b] for b in stops] for a in stops]


# ---------- 3. Order management: priority queue ----------
class OrderQueue:
    """Urgent first (1 = urgent, 3 = normal); ties broken by earlier arrival."""
    def __init__(self):
        self.h, self.count = [], 0

    def add(self, order_id, node, priority):
        heapq.heappush(self.h, (priority, self.count, order_id, node))
        self.count += 1

    def pop(self):
        p, _, oid, node = heapq.heappop(self.h)
        return oid, node, p

    def __len__(self):
        return len(self.h)


# ---------- 4. Driver assignment: greedy ----------
def assign_orders(adj, depot, queue, n_drivers, capacity):
    """Pop orders by priority; give each to the free driver whose last stop is nearest."""
    drivers = [{"id": i, "last": depot, "orders": []} for i in range(n_drivers)]
    while len(queue):
        oid, node, pr = queue.pop()
        best, best_d = None, math.inf
        for dr in drivers:
            if len(dr["orders"]) >= capacity:
                continue
            dd = dijkstra(adj, dr["last"])[node]
            if dd < best_d:
                best, best_d = dr, dd
        if best is None:
            print(f"  order {oid} unassigned (all drivers full)")
            continue
        best["orders"].append((oid, node, pr))
        best["last"] = node
    return drivers


# ---------- 5. Route planning: TSP solvers ----------
def tour_cost(d, tour):
    return sum(d[a][b] for a, b in zip(tour, tour[1:]))


def tsp_brute(d):                       # O(n!)   exact, tiny n only
    n = len(d)
    best = min(itertools.permutations(range(1, n)),
               key=lambda p: tour_cost(d, [0, *p, 0]))
    return [0, *best, 0]


def tsp_held_karp(d):                   # O(n^2 * 2^n)  exact, dynamic programming
    n = len(d)
    INF = math.inf
    dp = {(1 << j, j): (d[0][j], 0) for j in range(1, n)}
    for size in range(2, n):
        for subset in itertools.combinations(range(1, n), size):
            mask = sum(1 << j for j in subset)
            for j in subset:
                prev = mask ^ (1 << j)
                dp[(mask, j)] = min((dp[(prev, k)][0] + d[k][j], k)
                                    for k in subset if k != j)
    full = (1 << n) - 2
    cost, last = min((dp[(full, j)][0] + d[j][0], j) for j in range(1, n))
    path, mask, j = [], full, last
    while j != 0:                        # rebuild path backwards via parent pointers
        path.append(j)
        mask, j = mask ^ (1 << j), dp[(mask, j)][1]
    return [0] + path[::-1] + [0]


def tsp_nearest_neighbor(d):            # O(n^2)  greedy heuristic
    n, tour, left = len(d), [0], set(range(1, len(d)))
    while left:
        nxt = min(left, key=lambda j: d[tour[-1]][j])
        tour.append(nxt)
        left.remove(nxt)
    return tour + [0]


def tsp_two_opt(d, tour):               # local search: reverse segments that shorten tour
    improved = True
    while improved:
        improved = False
        for i in range(1, len(tour) - 2):
            for j in range(i + 1, len(tour) - 1):
                old = d[tour[i - 1]][tour[i]] + d[tour[j]][tour[j + 1]]
                new = d[tour[i - 1]][tour[j]] + d[tour[i]][tour[j + 1]]
                if new < old - 1e-9:
                    tour[i:j + 1] = reversed(tour[i:j + 1])
                    improved = True
    return tour


# ---------- 6. Route comparison / benchmark ----------
def benchmark(sizes=(5, 10, 50, 100)):
    print(f"{'stops':>5} | {'method':<14} | {'cost':>9} | {'time (s)':>9}")
    print("-" * 46)
    for k in sizes:
        pts, adj = build_city(max(200, k * 3), seed=k)
        stops = [0] + random.Random(k).sample(range(1, len(pts)), k)
        d = distance_matrix(adj, stops)
        runs = []
        if k <= 8:
            runs.append(("brute force", lambda: tsp_brute(d)))
        if k <= 15:
            runs.append(("held-karp DP", lambda: tsp_held_karp(d)))
        runs.append(("nearest nbr", lambda: tsp_nearest_neighbor(d)))
        runs.append(("NN + 2-opt", lambda: tsp_two_opt(d, tsp_nearest_neighbor(d))))
        for name, fn in runs:
            t = time.perf_counter()
            tour = fn()
            el = time.perf_counter() - t
            print(f"{k:>5} | {name:<14} | {tour_cost(d, tour):>9.1f} | {el:>9.4f}")
        print("-" * 46)


# ---------- Demo ----------
if __name__ == "__main__":
    pts, adj = build_city(60, seed=7)
    q = OrderQueue()
    rnd = random.Random(3)
    for oid in range(1, 13):
        q.add(oid, rnd.randrange(1, 60), rnd.choice([1, 2, 3]))
    print("== Driver assignment (priority queue + greedy) ==")
    for dr in assign_orders(adj, 0, q, n_drivers=3, capacity=4):
        stops = [0] + [n for _, n, _ in dr["orders"]]
        d = distance_matrix(adj, stops)
        tour = tsp_two_opt(d, tsp_nearest_neighbor(d))
        print(f"Driver {dr['id']}: orders {[o[0] for o in dr['orders']]} "
              f"route cost {tour_cost(d, tour):.1f}")
    print("\n== Route comparison ==")
    benchmark()
