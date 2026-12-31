import os


def pack(row, width):
    value = 0
    for x in reversed(row):
        value = (value << width) | x
    return value


def read_graph(values, index, groups):
    n, m, k = next(values), next(values), next(values)
    adj = {u: {} for u in range(1, n + 1)}
    for _, u, v, w in zip(range(m), values, values, values):
        adj[u][v] = adj[v][u] = w
    terminals = {next(values) for _ in range(k)}
    fixed = 0
    # Revisit neighbors after each deletion or contraction.
    queue = list(adj)
    for u in queue:
        if len(terminals) == 1:
            return fixed
        row = adj.get(u)
        if not row:
            continue
        if u in terminals:
            # A leaf edge is forced. Between terminals a lightest
            # incident edge can replace the first edge on their path.
            v = min(row, key=row.get)
            if len(row) > 1 and v not in terminals:
                continue
            fixed += row.pop(v)
            terminals.remove(u)
            terminals.add(v)
            extra = 0
        elif len(row) <= 2:
            # An optional vertex needs either both edges or neither.
            v, extra = row.popitem()
        else:
            continue
        del adj[u], adj[v][u]
        queue.extend((v, *row))
        for j, w in row.items():
            del adj[j][u]
            adj[j][v] = adj[v][j] = min(w + extra, adj[v].get(j, 400000))

    # Keep original vertex numbers in the queues and put terminals
    # first only when collecting the distance matrix.
    k = len(terminals)
    order = [*terminals, *(adj.keys() - terminals)]
    edges = [None] * 33
    for v in order:
        edges[v] = list(adj[v].items())
    rows = []
    for source in order:
        dist = [400000] * 33
        dist[source] = 0
        # Only the most recent label for each vertex needs expanding.
        queue = [(source, 0)]
        for u, cost in queue:
            if cost == dist[u]:
                for v, w in edges[u]:
                    if (candidate := cost + w) < dist[v]:
                        dist[v] = candidate
                        queue.append((v, candidate))
        rows.append([dist[v] for v in order])
        # Up to three terminals share one junction, possibly a terminal.
        if len(rows) == k <= 3:
            return fixed + min(map(sum, zip(*rows)))
    groups.setdefault(k, []).append((index, rows))
    return fixed


def solve_group(k, graphs, answers):
    # One lane for each (vertex index, graph). Pad short graphs with
    # duplicates of vertex zero, at distance zero from their original.
    indices, matrices = zip(*graphs)
    n = max(map(len, matrices))
    bound = 0
    for rows in matrices:
        radii = list(map(max, rows))
        # Route both parts of any split through one common center.
        star = min(sum(row[:k-1]) + 2 * r for row, r in zip(rows, radii))
        bound = max(bound, star, 3 * max(radii))
        if padding := n - len(rows):
            for row in rows:
                row += [row[0]] * padding
            rows += [rows[0]] * padding
    bits = bound.bit_length()
    width = bits + 1
    stride = len(graphs) * width
    size = stride * n
    lane = (1 << width) - 1
    flags = ((1 << size) - 1) // lane << bits
    block = (1 << stride) - 1
    wrap = size - stride
    payload = (1 << bits) - 1

    full = (1 << (k - 1)) - 1
    dp = [0] * (full + 2)
    # Pack the same vertex of every graph together for both the
    # distance matrix and the initial terminal states.
    table = []
    for v, rows in enumerate(zip(*matrices)):
        row = [pack(col, width) for col in zip(*rows)]
        if v < k:
            dp[1 << v] = pack(row, stride)
        table.append(row[v + 1:] + row[:v])
    diagonals = [pack(col, stride) for col in zip(*table)]

    for s in range(3, full + 1):
        # Enumerate nonempty halves without the lowest bit.
        half = s & (s - 1)
        if not half:
            continue
        best = flags + dp[half] + dp[s ^ half]
        a = half
        while a := (a - 1) & half:
            diff = best - (dp[a] + dp[s ^ a])
            best -= diff & (((diff & flags) >> bits) * payload)
        if s == full:
            costs = (best ^ flags) + dp[-1]
            break

        # A join cost changes by at most twice the distance (one path
        # per part). Even after earlier relaxations the candidate exceeds
        # best by at most three diameters. Thus the guarded subtraction
        # stays lane-local even when x + diagonal uses the guard bit.
        x = best ^ flags
        for diagonal in diagonals:
            x = (x >> stride) | ((x & block) << wrap)
            diff = best - (x + diagonal)
            if high := diff & flags:
                best -= diff & ((high >> bits) * payload)
        dp[s] = best ^ flags

    for i, index in enumerate(indices):
        answers[index] += min((costs >> (v * stride + i * width)) & lane
                              for v in range(n))


def solve(data):
    values = map(int, data.split())
    groups = {}
    answers = [read_graph(values, i, groups) for i in range(next(values))]
    for k, graphs in groups.items():
        solve_group(k, graphs, answers)
    return '\n'.join(map(str, answers)) + '\n'


if __name__ == '__main__':
    name = os.listdir('/input')[0]
    with open('/input/' + name, 'rb') as source:
        result = solve(source.read())
    with open('/output/' + name[:-3] + '.out', 'w') as target:
        target.write(result)
