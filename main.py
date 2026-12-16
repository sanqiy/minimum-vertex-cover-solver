"""Exact minimum vertex cover size for a batch of small undirected graphs.

Input (from /input/<id>.in, or stdin when no such file exists):
    T, then T graphs, each "N M" followed by M edges "u v".
Output (to /output/<id>.out, or stdout): one integer per graph.

Method, per connected component (isolated vertices never need covering):
  * bipartite component -> Koenig's theorem: min vertex cover = max matching
    (Hopcroft-Karp), which settles trees, grids and every bipartite case;
  * sparse non-bipartite component -> maximum independent set by
    branch-and-reduce (degree-0/1 reductions, component splitting,
    memoisation on the vertex bitmask); cover = n - MIS;
  * denser component -> maximum clique in the complement graph
    (Tomita-style branch and bound with greedy-colouring bounds over
    Python-int bitsets); cover = n - clique.
All arithmetic on adjacency is done with int bitmasks (N <= 40).
Standard library only, no network.
"""
import os
import sys
from collections import deque

sys.setrecursionlimit(10000)


def bipartite_cover(verts, adj):
    """Min vertex cover of a bipartite component, or None if not bipartite.

    verts: list of vertex ids in the component; adj: global bitmask list.
    """
    color = {}
    left = []
    for s in verts:
        if s in color:
            continue
        color[s] = 0
        left.append(s)
        queue = deque([s])
        while queue:
            v = queue.popleft()
            nb = adj[v]
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb ^= lsb
                c = color.get(u)
                if c is None:
                    color[u] = color[v] ^ 1
                    if color[u] == 0:
                        left.append(u)
                    queue.append(u)
                elif c == color[v]:
                    return None
    # Hopcroft-Karp maximum matching, left side -> right side.
    match_l = {v: -1 for v in left}
    match_r = {}
    dist = {}

    def bfs():
        queue = deque()
        for v in left:
            if match_l[v] < 0:
                dist[v] = 0
                queue.append(v)
            else:
                dist[v] = -1
        found = False
        while queue:
            v = queue.popleft()
            nb = adj[v]
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb ^= lsb
                w = match_r.get(u, -1)
                if w < 0:
                    found = True
                elif dist[w] < 0:
                    dist[w] = dist[v] + 1
                    queue.append(w)
        return found

    def dfs(v):
        nb = adj[v]
        while nb:
            lsb = nb & -nb
            u = lsb.bit_length() - 1
            nb ^= lsb
            w = match_r.get(u, -1)
            if w < 0 or (dist[w] == dist[v] + 1 and dfs(w)):
                match_l[v] = u
                match_r[u] = v
                return True
        dist[v] = -1
        return False

    matching = 0
    while bfs():
        for v in left:
            if match_l[v] < 0 and dfs(v):
                matching += 1
    return matching


def mis_branch_reduce(n, adj):
    """Maximum independent set size by branch-and-reduce with memoisation.

    adj is indexed 0..n-1 with bitmask rows restricted to the component.
    """
    memo = {}

    def mis(mask):
        if mask == 0:
            return 0
        got = memo.get(mask)
        if got is not None:
            return got
        offset = 0
        m = mask
        while True:
            # Split off one connected component if the graph is disconnected.
            lsb = m & -m
            seen = lsb
            frontier = lsb
            while frontier:
                nb = 0
                f = frontier
                while f:
                    b = f & -f
                    f ^= b
                    nb |= adj[b.bit_length() - 1]
                frontier = nb & m & ~seen
                seen |= frontier
            if seen != m:
                res = offset + mis(seen) + mis(m & ~seen)
                memo[mask] = res
                return res
            # Scan degrees: apply degree-0 / degree-1 reductions.
            deg1 = -1
            maxd = -1
            bv = -1
            mm = m
            removed = False
            while mm:
                b = mm & -mm
                v = b.bit_length() - 1
                mm ^= b
                d = (adj[v] & m).bit_count()
                if d == 0:  # isolated vertex is always in some MIS
                    offset += 1
                    m &= ~b
                    removed = True
                    break
                if d == 1 and deg1 < 0:
                    deg1 = v
                if d > maxd:
                    maxd = d
                    bv = v
            if removed:
                if m == 0:
                    memo[mask] = offset
                    return offset
                continue
            if deg1 >= 0:  # leaf in MIS, its neighbour out
                u = (adj[deg1] & m).bit_length() - 1
                offset += 1
                m &= ~((1 << deg1) | (1 << u))
                if m == 0:
                    memo[mask] = offset
                    return offset
                continue
            break
        v = bv  # branch on a maximum-degree vertex: in the MIS, or out
        inc = 1 + mis(m & ~((1 << v) | adj[v]))
        exc = mis(m & ~(1 << v))
        res = offset + (inc if inc > exc else exc)
        memo[mask] = res
        return res

    return mis((1 << n) - 1)


def max_clique_complement(n, adj):
    """Maximum clique size of the complement graph (Tomita MCQ, bitsets).

    Vertices are relabelled by ascending original degree so that the
    greedy colouring meets high complement-degree vertices first.
    """
    full = (1 << n) - 1
    order = sorted(range(n), key=lambda x: adj[x].bit_count())
    pos = [0] * n
    for i, v in enumerate(order):
        pos[v] = i
    cadj = [0] * n
    for i, v in enumerate(order):
        nb = full & ~adj[v] & ~(1 << v)
        m = 0
        while nb:
            b = nb & -nb
            nb ^= b
            m |= 1 << pos[b.bit_length() - 1]
        cadj[i] = m

    # Greedy clique lower bounds from a few deterministic starts.
    best = 0
    for start in range(min(n, 8)):
        cand = full & ~((1 << start) - 1)
        c = 0
        while cand:
            lsb = cand & -cand
            c += 1
            cand &= cadj[lsb.bit_length() - 1]
        if c > best:
            best = c

    def expand(depth, p):
        nonlocal best
        # Greedy colouring of the complement: colour classes are cliques
        # of the original graph, so depth + colour bounds any clique here.
        verts = []
        colors = []
        color = 0
        rest = p
        while rest:
            color += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colors.append(color)
                rest &= ~lsb
                avail &= ~lsb
                avail &= ~cadj[v]
        for i in range(len(verts) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = verts[i]
            new_p = p & cadj[v]
            if new_p:
                expand(depth + 1, new_p)
            elif depth + 1 > best:
                best = depth + 1
            p &= ~(1 << v)

    expand(0, full)
    return best


def component_cover(verts, adj):
    """Exact minimum vertex cover size of one connected component."""
    n = len(verts)
    if n == 1:
        return 0
    got = bipartite_cover(verts, adj)
    if got is not None:
        return got
    # Relabel the component to 0..n-1 for the bitmask solvers.
    pos = {v: i for i, v in enumerate(verts)}
    sub = [0] * n
    edges = 0
    for i, v in enumerate(verts):
        nb = adj[v]
        m = 0
        while nb:
            b = nb & -nb
            nb ^= b
            m |= 1 << pos[b.bit_length() - 1]
        sub[i] = m
        edges += m.bit_count()
    avg_deg = edges / n
    if avg_deg < 2.5:
        return n - mis_branch_reduce(n, sub)
    return n - max_clique_complement(n, sub)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    k = 1
    out = []
    for _ in range(t):
        if k + 1 >= len(nums) + 1:
            break
        n, m = nums[k], nums[k + 1]
        k += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[k], nums[k + 1]
            k += 2
            if u != v and 0 <= u < n and 0 <= v < n:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        # Split into connected components; isolated vertices cost nothing.
        seen = 0
        total = 0
        for s in range(n):
            if (seen >> s) & 1 or adj[s] == 0:
                seen |= 1 << s
                continue
            comp = []
            stack = [s]
            seen |= 1 << s
            while stack:
                v = stack.pop()
                comp.append(v)
                nb = adj[v] & ~seen
                while nb:
                    b = nb & -nb
                    nb ^= b
                    seen |= b
                    stack.append(b.bit_length() - 1)
            total += component_cover(comp, adj)
        out.append(str(total))
    return "\n".join(out) + ("\n" if out else "")


def main():
    try:
        names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open("/input/" + name, "rb") as fh:
                result = solve(fh.read())
            with open("/output/" + name[:-3] + ".out", "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
