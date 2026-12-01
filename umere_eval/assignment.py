"""Frozen minimum-cost assignment used for the reported benchmark results."""
import math

def hungarian(matrix):
    """Minimum-cost one-to-one assignment, rectangular; O(min(n,m)^2 max(n,m))."""
    if not matrix:
        return []
    n, m = len(matrix), len(matrix[0])
    if any(len(row) != m for row in matrix):
        raise ValueError('Ragged cost matrix')
    if not m:
        return []
    if any(not math.isfinite(float(x)) for row in matrix for x in row):
        raise ValueError('Nonfinite cost matrix')
    if n > m:
        result = hungarian([list(column) for column in zip(*matrix)])
        return sorted((j, i) for i, j in result)
    u, v = [0.0]*(n+1), [0.0]*(m+1)
    p, way = [0]*(m+1), [0]*(m+1)
    for i in range(1, n+1):
        p[0] = i
        j0 = 0
        minimum, used = [math.inf]*(m+1), [False]*(m+1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], math.inf, 0
            for j in range(1, m+1):
                if not used[j]:
                    cur = float(matrix[i0-1][j-1])-u[i0]-v[j]
                    if cur < minimum[j]:
                        minimum[j], way[j] = cur, j0
                    if minimum[j] < delta:
                        delta, j1 = minimum[j], j
            if not math.isfinite(delta):
                raise ValueError('No finite augmenting assignment')
            for j in range(m+1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return sorted((p[j]-1, j-1) for j in range(1, m+1) if p[j])
