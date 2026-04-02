import math
import random
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
EPS = 1e-9
RNG = random.Random(0)


class Point:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)


def orient(a: Point, b: Point, c: Point) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def dist2(a: Point, b: Point) -> float:
    dx = a.x - b.x
    dy = a.y - b.y
    return dx * dx + dy * dy


def polygon_area(poly: Sequence[Point]) -> float:
    area = 0.0
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        area += poly[i].x * poly[j].y - poly[j].x * poly[i].y
    return area / 2.0


def cycle_area(indices: Sequence[int], pts: Sequence[Point]) -> float:
    area = 0.0
    n = len(indices)
    for i in range(n):
        a = pts[indices[i]]
        b = pts[indices[(i + 1) % n]]
        area += a.x * b.y - b.x * a.y
    return area / 2.0


def ensure_ccw(poly: List[Point]) -> List[Point]:
    if polygon_area(poly) < 0:
        return list(reversed(poly))
    return poly[:]


def ensure_cw(poly: List[Point]) -> List[Point]:
    if polygon_area(poly) > 0:
        return list(reversed(poly))
    return poly[:]


def same_point(a: Point, b: Point) -> bool:
    return abs(a.x - b.x) <= EPS and abs(a.y - b.y) <= EPS


def on_segment(a: Point, b: Point, p: Point) -> bool:
    if abs(orient(a, b, p)) > EPS:
        return False
    return (
        min(a.x, b.x) - EPS <= p.x <= max(a.x, b.x) + EPS and
        min(a.y, b.y) - EPS <= p.y <= max(a.y, b.y) + EPS
    )


def segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    oa = orient(c, d, a)
    ob = orient(c, d, b)
    oc = orient(a, b, c)
    od = orient(a, b, d)

    if ((oa > EPS and ob < -EPS) or (oa < -EPS and ob > EPS)) and ((oc > EPS and od < -EPS) or (oc < -EPS and od > EPS)):
        return True
    if abs(oa) <= EPS and on_segment(c, d, a):
        return True
    if abs(ob) <= EPS and on_segment(c, d, b):
        return True
    if abs(oc) <= EPS and on_segment(a, b, c):
        return True
    if abs(od) <= EPS and on_segment(a, b, d):
        return True
    return False


def strict_segment_intersection(a: Point, b: Point, c: Point, d: Point) -> bool:
    if not segments_intersect(a, b, c, d):
        return False
    for p in (a, b):
        for q in (c, d):
            if same_point(p, q):
                return False
    return True


def point_in_simple_polygon(pt: Point, poly: Sequence[Point]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        if on_segment(a, b, pt):
            return True
        yi = (a.y > pt.y)
        yj = (b.y > pt.y)
        if yi != yj:
            xint = a.x + (pt.y - a.y) * (b.x - a.x) / (b.y - a.y)
            if xint >= pt.x - EPS:
                inside = not inside
    return inside


def point_in_triangle(p: Point, a: Point, b: Point, c: Point) -> bool:
    s1 = orient(a, b, p)
    s2 = orient(b, c, p)
    s3 = orient(c, a, p)
    pos = (s1 >= -EPS and s2 >= -EPS and s3 >= -EPS)
    neg = (s1 <= EPS and s2 <= EPS and s3 <= EPS)
    return pos or neg


def angle_of(u: Point, v: Point) -> float:
    return math.atan2(v.y - u.y, v.x - u.x)


def vertex_above(a: Point, b: Point) -> bool:
    return a.y > b.y + EPS or (abs(a.y - b.y) <= EPS and a.x < b.x - EPS)


def vertex_below(a: Point, b: Point) -> bool:
    return a.y < b.y - EPS or (abs(a.y - b.y) <= EPS and a.x > b.x + EPS)


def edge_intersection_x_at_y(a: Point, b: Point, y: float) -> float:
    if abs(a.y - b.y) <= EPS:
        return min(a.x, b.x)
    t = (y - a.y) / (b.y - a.y)
    return a.x + t * (b.x - a.x)


def normalize_input_polygon(poly: List[Point]) -> List[Point]:
    out = poly.copy()
    if len(out) >= 2 and same_point(out[0], out[-1]):
        out.pop()
    return out


def format_number(x: float) -> str:
    if abs(x - round(x)) <= 1e-9:
        return str(int(round(x)))
    s = f"{x:.10f}".rstrip('0').rstrip('.')
    return '0' if s == '-0' else s


def bridge_visibility(m: Point, p: Point, current_boundary: Sequence[Point], other_holes: Sequence[Sequence[Point]]) -> bool:
    if same_point(m, p):
        return False
    mid = Point((m.x + p.x) / 2.0, (m.y + p.y) / 2.0)
    if not point_in_simple_polygon(mid, current_boundary):
        return False

    n = len(current_boundary)
    for i in range(n):
        a = current_boundary[i]
        b = current_boundary[(i + 1) % n]
        if same_point(a, p) or same_point(b, p):
            continue
        if strict_segment_intersection(m, p, a, b):
            return False

    for hole in other_holes:
        k = len(hole)
        for i in range(k):
            a = hole[i]
            b = hole[(i + 1) % k]
            if same_point(a, m) or same_point(b, m):
                continue
            if strict_segment_intersection(m, p, a, b):
                return False
    return True


def hole_rightmost_vertex(hole: Sequence[Point]) -> int:
    best = 0
    for i in range(1, len(hole)):
        if hole[i].x > hole[best].x + EPS or (
            abs(hole[i].x - hole[best].x) <= EPS and hole[i].y < hole[best].y - EPS
        ):
            best = i
    return best


def choose_bridge_vertex(
    hole: Sequence[Point],
    current_boundary: Sequence[Point],
    remaining_holes: Sequence[Sequence[Point]],
) -> Tuple[int, int]:
    m_idx = hole_rightmost_vertex(hole)
    m = hole[m_idx]

    candidates: List[Tuple[float, float, int]] = []
    for i, p in enumerate(current_boundary):
        if bridge_visibility(m, p, current_boundary, remaining_holes):
            right_penalty = 0.0 if p.x >= m.x - EPS else 1.0
            candidates.append((right_penalty, dist2(m, p), i))

    if not candidates:
        raise ValueError("Could not find a visible bridge from a hole to the current boundary.")

    candidates.sort(key=lambda t: (t[0], t[1], current_boundary[t[2]].y, current_boundary[t[2]].x))
    return m_idx, candidates[0][2]


def merge_hole_into_boundary(
    current_boundary_geom: Sequence[Point],
    current_boundary_disp: Sequence[Point],
    hole_geom: Sequence[Point],
    hole_disp: Sequence[Point],
    boundary_idx: int,
    hole_idx: int,
) -> Tuple[List[Point], List[Point]]:
    outer_g = list(current_boundary_geom)
    outer_d = list(current_boundary_disp)
    hole_g = list(hole_geom)
    hole_d = list(hole_disp)
    m = len(outer_g)
    k = len(hole_g)

    P_g = outer_g[boundary_idx]
    P_d = outer_d[boundary_idx]
    M_g = hole_g[hole_idx]
    M_d = hole_d[hole_idx]

    merged_g: List[Point] = [P_g, M_g]
    merged_d: List[Point] = [P_d, M_d]
    for step in range(1, k + 1):
        idx = (hole_idx + step) % k
        merged_g.append(hole_g[idx])
        merged_d.append(hole_d[idx])
    merged_g.append(P_g)
    merged_d.append(P_d)
    for step in range(1, m):
        idx = (boundary_idx + step) % m
        merged_g.append(outer_g[idx])
        merged_d.append(outer_d[idx])

    if polygon_area(merged_g) < 0:
        merged_g.reverse()
        merged_d.reverse()
    return merged_g, merged_d


def bridge_holes_into_simple_polygon(outer: List[Point], holes: List[List[Point]]) -> Tuple[List[Point], List[Point]]:
    current_boundary_geom = ensure_ccw(normalize_input_polygon(outer))
    current_boundary_disp = current_boundary_geom[:]
    normalized_holes = [ensure_cw(normalize_input_polygon(h)) for h in holes]

    order = list(range(len(normalized_holes)))
    order.sort(key=lambda idx: max(p.x for p in normalized_holes[idx]), reverse=True)

    remaining: List[List[Point]] = [normalized_holes[idx] for idx in order]
    while remaining:
        hole = remaining.pop(0)
        hole_idx, boundary_idx = choose_bridge_vertex(hole, current_boundary_geom, remaining)
        current_boundary_geom, current_boundary_disp = merge_hole_into_boundary(
            current_boundary_geom,
            current_boundary_disp,
            hole,
            hole,
            boundary_idx,
            hole_idx,
        )
    return current_boundary_geom, current_boundary_disp




class TreapNode:
    __slots__ = ('edge_idx', 'prio', 'left', 'right')

    def __init__(self, edge_idx: int):
        self.edge_idx = edge_idx
        self.prio = RNG.random()
        self.left: Optional['TreapNode'] = None
        self.right: Optional['TreapNode'] = None


class SweepLineStatus:
    def __init__(self, poly: Sequence[Point]):
        self.poly = poly
        self.root: Optional[TreapNode] = None
        self.sweep_y = 0.0

    def set_sweep_y(self, y: float) -> None:
        self.sweep_y = y

    def edge_key(self, edge_idx: int) -> Tuple[float, float, float]:
        a = self.poly[edge_idx]
        b = self.poly[(edge_idx + 1) % len(self.poly)]
        x = edge_intersection_x_at_y(a, b, self.sweep_y)
        x2 = edge_intersection_x_at_y(a, b, self.sweep_y - 1e-7)
        return (x, x2, float(edge_idx))

    def less(self, e1: int, e2: int) -> bool:
        return self.edge_key(e1) < self.edge_key(e2)

    def rotate_left(self, x: TreapNode) -> TreapNode:
        y = x.right
        assert y is not None
        x.right = y.left
        y.left = x
        return y

    def rotate_right(self, y: TreapNode) -> TreapNode:
        x = y.left
        assert x is not None
        y.left = x.right
        x.right = y
        return x

    def _insert(self, node: Optional[TreapNode], edge_idx: int) -> TreapNode:
        if node is None:
            return TreapNode(edge_idx)
        if self.less(edge_idx, node.edge_idx):
            node.left = self._insert(node.left, edge_idx)
            if node.left and node.left.prio < node.prio:
                node = self.rotate_right(node)
        elif self.less(node.edge_idx, edge_idx):
            node.right = self._insert(node.right, edge_idx)
            if node.right and node.right.prio < node.prio:
                node = self.rotate_left(node)
        return node

    def insert(self, edge_idx: int) -> None:
        self.root = self._insert(self.root, edge_idx)

    def _delete(self, node: Optional[TreapNode], edge_idx: int) -> Optional[TreapNode]:
        if node is None:
            return None
        if self.less(edge_idx, node.edge_idx):
            node.left = self._delete(node.left, edge_idx)
        elif self.less(node.edge_idx, edge_idx):
            node.right = self._delete(node.right, edge_idx)
        else:
            if node.left is None:
                return node.right
            if node.right is None:
                return node.left
            if node.left.prio < node.right.prio:
                node = self.rotate_right(node)
                node.right = self._delete(node.right, edge_idx)
            else:
                node = self.rotate_left(node)
                node.left = self._delete(node.left, edge_idx)
        return node

    def delete(self, edge_idx: int) -> None:
        self.root = self._delete(self.root, edge_idx)

    def find_left_edge(self, x: float) -> Optional[int]:
        node = self.root
        best: Optional[int] = None
        while node is not None:
            kx = self.edge_key(node.edge_idx)[0]
            if kx < x - EPS:
                best = node.edge_idx
                node = node.right
            else:
                node = node.left
        return best

def find_left_edge_with_helper(status: SweepLineStatus, x: float, helper: Dict[int, int]) -> Optional[int]:
    while True:
        left = status.find_left_edge(x)
        if left is None:
            return None
        if left in helper:
            return left
        status.delete(left)

START = 'start'
END = 'end'
SPLIT = 'split'
MERGE = 'merge'
REGULAR = 'regular'


def vertex_type(poly: Sequence[Point], i: int) -> str:
    n = len(poly)
    prev = poly[(i - 1) % n]
    curr = poly[i]
    nxt = poly[(i + 1) % n]
    reflex = orient(prev, curr, nxt) < -EPS

    if vertex_below(prev, curr) and vertex_below(nxt, curr):
        return SPLIT if reflex else START
    if vertex_above(prev, curr) and vertex_above(nxt, curr):
        return MERGE if reflex else END
    return REGULAR


def regular_vertex_interior_right(poly: Sequence[Point], i: int) -> bool:
    curr = poly[i]
    nxt = poly[(i + 1) % len(poly)]
    return vertex_below(nxt, curr)


def add_diagonal(diagonals: Set[Tuple[int, int]], u: int, v: int, n: int) -> None:
    if u == v:
        return
    if (u + 1) % n == v or (v + 1) % n == u:
        return
    diagonals.add(tuple(sorted((u, v))))


def e_next(i: int) -> int:
    return i


def e_prev(i: int, n: int) -> int:
    return (i - 1) % n


def make_monotone(poly: Sequence[Point]) -> List[Tuple[int, int]]:
    n = len(poly)
    status = SweepLineStatus(poly)
    helper: Dict[int, int] = {}
    diagonals: Set[Tuple[int, int]] = set()
    vtype = [vertex_type(poly, i) for i in range(n)]

    order = list(range(n))
    order.sort(key=lambda i: (-poly[i].y, poly[i].x))

    for i in order:
        status.set_sweep_y(poly[i].y - 1e-7)
        t = vtype[i]

        if t == START:
            status.insert(e_next(i))
            helper[e_next(i)] = i
        elif t == END:
            ep = e_prev(i, n)
            if ep in helper and vtype[helper[ep]] == MERGE:
                add_diagonal(diagonals, i, helper[ep], n)
            status.delete(ep)
            helper.pop(ep, None)
        elif t == SPLIT:
            left = find_left_edge_with_helper(status, poly[i].x, helper)
            if left is not None:
                add_diagonal(diagonals, i, helper[left], n)
                helper[left] = i
            status.insert(e_next(i))
            helper[e_next(i)] = i
        elif t == MERGE:
            ep = e_prev(i, n)
            if ep in helper and vtype[helper[ep]] == MERGE:
                add_diagonal(diagonals, i, helper[ep], n)
            status.delete(ep)
            helper.pop(ep, None)
            left = find_left_edge_with_helper(status, poly[i].x, helper)
            if left is not None:
                if vtype[helper[left]] == MERGE:
                    add_diagonal(diagonals, i, helper[left], n)
                helper[left] = i
        else:
            if regular_vertex_interior_right(poly, i):
                ep = e_prev(i, n)
                if ep in helper and vtype[helper[ep]] == MERGE:
                    add_diagonal(diagonals, i, helper[ep], n)
                status.delete(ep)
                helper.pop(ep, None)
                status.insert(e_next(i))
                helper[e_next(i)] = i
            else:
                left = find_left_edge_with_helper(status, poly[i].x, helper)
                if left is not None:
                    if vtype[helper[left]] == MERGE:
                        add_diagonal(diagonals, i, helper[left], n)
                    helper[left] = i

    return sorted(diagonals)


def monotone_chains(poly_indices: List[int], points: Sequence[Point]) -> Tuple[List[int], Dict[int, str]]:
    m = len(poly_indices)
    top_pos = min(range(m), key=lambda t: (-points[poly_indices[t]].y, points[poly_indices[t]].x))
    bottom_pos = min(range(m), key=lambda t: (points[poly_indices[t]].y, -points[poly_indices[t]].x))

    chain1: List[int] = []
    i = top_pos
    while True:
        chain1.append(poly_indices[i])
        if i == bottom_pos:
            break
        i = (i + 1) % m

    chain2: List[int] = []
    i = top_pos
    while True:
        chain2.append(poly_indices[i])
        if i == bottom_pos:
            break
        i = (i - 1 + m) % m

    def first_below(chain: List[int]) -> Point:
        return points[chain[1]] if len(chain) > 1 else points[chain[0]]

    p1 = first_below(chain1)
    p2 = first_below(chain2)
    if p1.x < p2.x - EPS:
        left_chain, right_chain = chain1, chain2
    else:
        left_chain, right_chain = chain2, chain1

    label: Dict[int, str] = {}
    for v in left_chain:
        label[v] = 'left'
    for v in right_chain:
        label[v] = 'right'
    label[left_chain[0]] = 'both'
    label[left_chain[-1]] = 'both'
    return sorted(poly_indices, key=lambda idx: (-points[idx].y, points[idx].x)), label


def triangulate_monotone_polygon(poly_indices: List[int], points: Sequence[Point]) -> List[Tuple[int, int]]:
    if len(poly_indices) <= 3:
        return []
    order, chain = monotone_chains(poly_indices, points)
    stack: List[int] = [order[0], order[1]]
    diagonals: List[Tuple[int, int]] = []

    for j in range(2, len(order) - 1):
        curr = order[j]
        curr_chain = chain[curr]
        top_chain = chain[stack[-1]]
        different_chain = (curr_chain != top_chain) and curr_chain != 'both' and top_chain != 'both'
        if different_chain:
            while len(stack) > 1:
                diagonals.append(tuple(sorted((curr, stack[-1]))))
                stack.pop()
            stack.pop()
            stack = [order[j - 1], curr]
        else:
            last = stack.pop()
            while stack:
                top = stack[-1]
                val = orient(points[curr], points[last], points[top])
                if curr_chain == 'left' or (curr_chain == 'both' and chain[last] == 'left'):
                    ok = val < -EPS
                else:
                    ok = val > EPS
                if not ok:
                    break
                diagonals.append(tuple(sorted((curr, top))))
                last = stack.pop()
            stack.append(last)
            stack.append(curr)

    last_vertex = order[-1]
    stack.pop()
    while len(stack) > 1:
        diagonals.append(tuple(sorted((last_vertex, stack[-1]))))
        stack.pop()

    seen: Set[Tuple[int, int]] = set()
    out: List[Tuple[int, int]] = []
    for a, b in diagonals:
        if a != b and (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b))
    return out


def planar_faces(num_vertices: int, points: Sequence[Point], extra_edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: List[Set[int]] = [set() for _ in range(num_vertices)]
    for i in range(num_vertices):
        j = (i + 1) % num_vertices
        adj[i].add(j)
        adj[j].add(i)
    for u, v in extra_edges:
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)

    ordered_neighbors: List[List[int]] = []
    neighbor_pos: List[Dict[int, int]] = []
    for u in range(num_vertices):
        nbrs = sorted(adj[u], key=lambda v: angle_of(points[u], points[v]))
        ordered_neighbors.append(nbrs)
        neighbor_pos.append({v: i for i, v in enumerate(nbrs)})

    visited: Set[Tuple[int, int]] = set()
    faces: List[List[int]] = []
    for u in range(num_vertices):
        for v in ordered_neighbors[u]:
            if (u, v) in visited:
                continue
            start = (u, v)
            cu, cv = u, v
            face: List[int] = []
            while True:
                visited.add((cu, cv))
                face.append(cu)
                lst = ordered_neighbors[cv]
                idx = neighbor_pos[cv][cu]
                nw = lst[(idx - 1) % len(lst)]
                cu, cv = cv, nw
                if (cu, cv) == start:
                    break
            if len(face) >= 3:
                faces.append(face)

    inner_faces = [face for face in faces if cycle_area(face, points) > EPS]
    return inner_faces


def triangles_from_faces(faces: Sequence[List[int]]) -> List[Tuple[int, int, int]]:
    tris: List[Tuple[int, int, int]] = []
    for face in faces:
        if len(face) == 3:
            tris.append((face[0], face[1], face[2]))
    return tris


def triangle_adjacency(triangles: Sequence[Tuple[int, int, int]]) -> List[List[int]]:
    edge_to_tris: Dict[Tuple[int, int], List[int]] = {}
    for idx, tri in enumerate(triangles):
        a, b, c = tri
        for e in [(a, b), (b, c), (a, c)]:
            edge_to_tris.setdefault(tuple(sorted(e)), []).append(idx)
    adj = [[] for _ in triangles]
    for tris in edge_to_tris.values():
        if len(tris) == 2:
            u, v = tris
            adj[u].append(v)
            adj[v].append(u)
    return adj


def color_triangulation(num_vertices: int, triangles: Sequence[Tuple[int, int, int]]) -> List[int]:
    colors = [-1] * num_vertices
    if not triangles:
        return colors
    adj = triangle_adjacency(triangles)
    stack = [0]
    visited = [False] * len(triangles)
    a, b, c = triangles[0]
    colors[a], colors[b], colors[c] = 0, 1, 2

    while stack:
        t = stack.pop()
        if visited[t]:
            continue
        visited[t] = True
        tri = triangles[t]
        tri_set = set(tri)
        for nb in adj[t]:
            if visited[nb]:
                continue
            other = triangles[nb]
            common = list(tri_set.intersection(other))
            if len(common) != 2:
                continue
            third = next(v for v in other if v not in common)
            used = {colors[common[0]], colors[common[1]]}
            for col in range(3):
                if col not in used:
                    colors[third] = col
                    break
            stack.append(nb)

    for tri in triangles:
        for v in tri:
            if colors[v] == -1:
                used = {colors[u] for u in tri if u != v and colors[u] != -1}
                for c in range(3):
                    if c not in used:
                        colors[v] = c
                        break

    for i in range(num_vertices):
        if colors[i] == -1:
            colors[i] = 0
    return colors

def normalize_cycle(face: List[int]) -> List[int]:
    out = face[:]
    if len(out) >= 2 and out[0] == out[-1]:
        out.pop()
    cleaned: List[int] = []
    for x in out:
        if not cleaned or cleaned[-1] != x:
            cleaned.append(x)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def split_cycle_by_diagonal_local(cycle: List[int], u: int, v: int):
    cycle = normalize_cycle(cycle)
    if u not in cycle or v not in cycle:
        return None
    pu = cycle.index(u)
    pv = cycle.index(v)
    m = len(cycle)

    if (pu + 1) % m == pv or (pv + 1) % m == pu:
        return None

    if pu < pv:
        a = cycle[pu:pv + 1]
        b = cycle[pv:] + cycle[:pu + 1]
    else:
        a = cycle[pu:] + cycle[:pv + 1]
        b = cycle[pv:pu + 1]

    return normalize_cycle(a), normalize_cycle(b)


def partition_face_by_diagonals_local(face: List[int], diagonals: Sequence[Tuple[int, int]]) -> List[List[int]]:
    pieces: List[List[int]] = [normalize_cycle(face)]
    for u, v in diagonals:
        updated = False
        for i, piece in enumerate(pieces):
            parts = split_cycle_by_diagonal_local(piece, u, v)
            if parts is None:
                continue
            a, b = parts
            pieces = pieces[:i] + [a, b] + pieces[i + 1:]
            updated = True
            break
        if not updated:
            raise RuntimeError(f"Could not split monotone face {face} by diagonal {(u, v)}")
    return [normalize_cycle(p) for p in pieces]

def normalize_cycle(face: List[int]) -> List[int]:
    out = face[:]
    if len(out) >= 2 and out[0] == out[-1]:
        out.pop()
    cleaned: List[int] = []
    for x in out:
        if not cleaned or cleaned[-1] != x:
            cleaned.append(x)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def triangulate_monotone_face_to_triangles(
    poly_indices: List[int],
    points: Sequence[Point],
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int]]]:
    poly_indices = normalize_cycle(poly_indices)

    if len(poly_indices) < 3:
        return [], []
    if len(poly_indices) == 3:
        return [tuple(poly_indices)], []

    order, chain = monotone_chains(poly_indices, points)
    stack: List[int] = [order[0], order[1]]
    triangles: List[Tuple[int, int, int]] = []
    diagonals: Set[Tuple[int, int]] = set()
    face_set = set(poly_indices)

    def add_diag(u: int, v: int) -> None:
        if u == v:
            return
        a, b = sorted((u, v))
        diagonals.add((a, b))

    for j in range(2, len(order) - 1):
        curr = order[j]
        curr_chain = chain[curr]
        top_chain = chain[stack[-1]]

        different_chain = (
            (curr_chain != top_chain)
            and curr_chain != 'both'
            and top_chain != 'both'
        )

        if different_chain:
            prev = stack.pop()
            while stack:
                top = stack.pop()
                triangles.append((curr, prev, top))
                add_diag(curr, top)
                prev = top
            stack = [order[j - 1], curr]

        else:
            last = stack.pop()
            while stack:
                top = stack[-1]
                val = orient(points[curr], points[last], points[top])

                # allow collinear pops too
                if curr_chain == 'left' or (curr_chain == 'both' and chain[last] == 'left'):
                    ok = val <= EPS
                else:
                    ok = val >= -EPS

                if not ok:
                    break

                triangles.append((curr, last, top))
                add_diag(curr, top)
                last = stack.pop()

            stack.append(last)
            stack.append(curr)

    last_vertex = order[-1]
    prev = stack.pop()
    while stack:
        top = stack.pop()
        triangles.append((last_vertex, prev, top))
        add_diag(last_vertex, top)
        prev = top

    # remove polygon-boundary edges from diagonal set
    face_cycle = normalize_cycle(poly_indices)
    face_edges = set()
    m = len(face_cycle)
    for i in range(m):
        a, b = sorted((face_cycle[i], face_cycle[(i + 1) % m]))
        face_edges.add((a, b))

    out_diags = sorted(d for d in diagonals if d not in face_edges and d[0] in face_set and d[1] in face_set)
    return triangles, out_diags


def triangulate_monotone_face_to_triangles(face: List[int], points: Sequence[Point]):
    face = normalize_cycle(face)
    if len(face) < 3:
        return [], []
    if len(face) == 3:
        return [tuple(face)], []

    diags = triangulate_monotone_polygon(face, points)
    pieces = partition_face_by_diagonals_local(face, diags)

    triangles: List[Tuple[int, int, int]] = []
    for p in pieces:
        p = normalize_cycle(p)
        if len(p) != 3:
            raise RuntimeError(f"Monotone face did not fully triangulate. Face={face}, piece={p}, diags={diags}")
        triangles.append((p[0], p[1], p[2]))

    return triangles, diags

def triangulate_gallery(outer: List[Point], holes: List[List[Point]]):
    simple_polygon, display_polygon = bridge_holes_into_simple_polygon(outer, holes)
    num_vertices = len(simple_polygon)

    monotone_diagonals = make_monotone(simple_polygon)
    monotone_faces = planar_faces(num_vertices, simple_polygon, monotone_diagonals)

    triangles: List[Tuple[int, int, int]] = []
    triangulation_diagonals: Set[Tuple[int, int]] = set()

    for face in monotone_faces:
        face_triangles, face_diags = triangulate_monotone_face_to_triangles(face, simple_polygon)
        triangles.extend(face_triangles)
        for e in face_diags:
            triangulation_diagonals.add(tuple(sorted(e)))

    if len(triangles) != num_vertices - 2:
        raise RuntimeError(f"Triangulation failed: got {len(triangles)}, expected {num_vertices - 2}")

    colors = color_triangulation(num_vertices, triangles)

    color_classes = {0: [], 1: [], 2: []}
    for idx, col in enumerate(colors):
        if col not in color_classes:
            color_classes[col] = []
        color_classes[col].append(idx)
    best_class = min(color_classes.values(), key=len)

    guard_points: List[Point] = []
    seen_coords: Set[Tuple[float, float]] = set()
    for idx in best_class:
        pt = display_polygon[idx]
        key = (round(pt.x, 10), round(pt.y, 10))
        if key not in seen_coords:
            seen_coords.add(key)
            guard_points.append(pt)

    theoretical_bound = (len(outer) + sum(len(h) for h in holes) + 2 * len(holes)) // 3

    final_edges: Set[Tuple[int, int]] = set()
    for i in range(num_vertices):
        final_edges.add(tuple(sorted((i, (i + 1) % num_vertices))))
    for e in monotone_diagonals:
        final_edges.add(tuple(sorted(e)))
    for e in triangulation_diagonals:
        final_edges.add(tuple(sorted(e)))

    return {
        'simple_polygon': simple_polygon,
        'display_polygon': display_polygon,
        'monotone_diagonals': monotone_diagonals,
        'monotone_faces': monotone_faces,
        'triangulation_diagonals': sorted(triangulation_diagonals),
        'triangles': triangles,
        'colors': colors,
        'guard_points': guard_points,
        'theoretical_bound': theoretical_bound,
        'final_edges': final_edges,
    }


def MakeMonotone(P: Sequence[Point]) -> List[Tuple[int, int]]:
    return make_monotone(P)


def TriangulateMonotonePolygon(poly_indices: List[int], points: Sequence[Point]) -> List[Tuple[int, int]]:
    return triangulate_monotone_polygon(poly_indices, points)


# def plot_gallery(
#     testcase_id: int,
#     outer: Sequence[Point],
#     holes: Sequence[Sequence[Point]],
#     simple_polygon: Sequence[Point],
#     triangles: Sequence[Tuple[int, int, int]],
#     guard_points: Sequence[Point],
#     out_path: str,
# ) -> None:
#     fig, ax = plt.subplots(figsize=(8, 8))

#     ox = [p.x for p in outer] + [outer[0].x]
#     oy = [p.y for p in outer] + [outer[0].y]
#     ax.plot(ox, oy, linewidth=2)

#     for hole in holes:
#         hx = [p.x for p in hole] + [hole[0].x]
#         hy = [p.y for p in hole] + [hole[0].y]
#         ax.plot(hx, hy, linewidth=2)

#     for a, b, c in triangles:
#         tri = [simple_polygon[a], simple_polygon[b], simple_polygon[c], simple_polygon[a]]
#         ax.plot([p.x for p in tri], [p.y for p in tri], linewidth=1)

#     if guard_points:
#         ax.scatter([p.x for p in guard_points], [p.y for p in guard_points], s=60, marker='o')

#     ax.set_title(f"Test case {testcase_id}: polygon with holes and triangulation")
#     ax.set_aspect('equal', adjustable='box')
#     ax.grid(True, alpha=0.25)
#     fig.tight_layout()
#     fig.savefig(out_path, dpi=200)
#     plt.close(fig)

def plot_gallery(
    testcase_id: int,
    outer: Sequence[Point],
    holes: Sequence[Sequence[Point]],
    simple_polygon: Sequence[Point],
    monotone_faces: Sequence[Sequence[int]],
    triangles: Sequence[Tuple[int, int, int]],
    guard_points: Sequence[Point],
    out_path: str,
) -> None:
    def point_key(p: Point) -> Tuple[float, float]:
        return (round(p.x, 10), round(p.y, 10))

    def edge_key(a: Point, b: Point) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        ka = point_key(a)
        kb = point_key(b)
        return (ka, kb) if ka <= kb else (kb, ka)

    def draw_ring(ax, ring: Sequence[Point], **kwargs) -> None:
        xs = [p.x for p in ring] + [ring[0].x]
        ys = [p.y for p in ring] + [ring[0].y]
        ax.plot(xs, ys, **kwargs)

    def normalize_cycle(face: Sequence[int]) -> List[int]:
        out = list(face)
        if len(out) >= 2 and out[0] == out[-1]:
            out.pop()
        cleaned: List[int] = []
        for x in out:
            if not cleaned or cleaned[-1] != x:
                cleaned.append(x)
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
            cleaned.pop()
        return cleaned

    def face_patch_from_indices(face: Sequence[int], pts: Sequence[Point]):
        cyc = normalize_cycle(face)
        coords = [(pts[i].x, pts[i].y) for i in cyc]
        return MplPolygon(coords, closed=True)

    def triangle_patch(tri: Tuple[int, int, int], pts: Sequence[Point]):
        a, b, c = tri
        coords = [(pts[a].x, pts[a].y), (pts[b].x, pts[b].y), (pts[c].x, pts[c].y)]
        return MplPolygon(coords, closed=True)

    def original_boundary_edges() -> Set[Tuple[Tuple[float, float], Tuple[float, float]]]:
        s: Set[Tuple[Tuple[float, float], Tuple[float, float]]] = set()
        for ring in [outer] + list(holes):
            m = len(ring)
            for i in range(m):
                s.add(edge_key(ring[i], ring[(i + 1) % m]))
        return s

    def bridge_edges() -> List[Tuple[Point, Point]]:
        base = original_boundary_edges()
        seen: Set[Tuple[Tuple[float, float], Tuple[float, float]]] = set()
        out: List[Tuple[Point, Point]] = []
        n = len(simple_polygon)
        for i in range(n):
            a = simple_polygon[i]
            b = simple_polygon[(i + 1) % n]
            if same_point(a, b):
                continue
            k = edge_key(a, b)
            if k not in base and k not in seen:
                seen.add(k)
                out.append((a, b))
        return out

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    ax1, ax2, ax3, ax4 = axes

    # 1) Original polygon with holes
    draw_ring(ax1, outer, linewidth=2, color='black')
    for hole in holes:
        draw_ring(ax1, hole, linewidth=2, color='black')
    ax1.set_title("Original polygon")

    # 2) Polygon with bridges
    draw_ring(ax2, outer, linewidth=2, color='black')
    for hole in holes:
        draw_ring(ax2, hole, linewidth=2, color='black')
    for a, b in bridge_edges():
        ax2.plot([a.x, b.x], [a.y, b.y], color='red', linewidth=2.5)
    ax2.set_title("Polygon with bridges")

    # 3) y-monotone pieces
    mono_colors = plt.cm.tab20.colors
    for idx, face in enumerate(monotone_faces):
        patch = face_patch_from_indices(face, simple_polygon)
        patch.set_facecolor(mono_colors[idx % len(mono_colors)])
        patch.set_alpha(0.25)
        patch.set_edgecolor('none')
        ax3.add_patch(patch)

    draw_ring(ax3, outer, linewidth=2, color='black')
    for hole in holes:
        draw_ring(ax3, hole, linewidth=2, color='black')
    for a, b in bridge_edges():
        ax3.plot([a.x, b.x], [a.y, b.y], color='red', linewidth=2)
    ax3.set_title("y-monotone decomposition")

    # 4) Triangles filled lightly
    tri_colors = plt.cm.Pastel1.colors
    for idx, tri in enumerate(triangles):
        patch = triangle_patch(tri, simple_polygon)
        patch.set_facecolor(tri_colors[idx % len(tri_colors)])
        patch.set_alpha(0.35)
        patch.set_edgecolor('black')
        patch.set_linewidth(0.8)
        ax4.add_patch(patch)

    draw_ring(ax4, outer, linewidth=2, color='black')
    for hole in holes:
        draw_ring(ax4, hole, linewidth=2, color='black')

    if guard_points:
        ax4.scatter([p.x for p in guard_points], [p.y for p in guard_points], s=50, color='red', zorder=5)

    ax4.set_title("Triangulation")

    for ax in axes:
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.25)

    fig.suptitle(f"Test case {testcase_id}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def read_testcases(tokens: List[str]):
    idx = 0

    def nxt(label: str) -> str:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(f"Input ended early while reading {label} at token index {idx}")
        val = tokens[idx]
        idx += 1
        return val

    t = int(nxt("T"))
    tests = []
    for tc in range(1, t + 1):
        v0 = int(nxt(f"v0 of testcase {tc}"))
        outer = []
        for j in range(v0):
            x = float(nxt(f"outer vertex {j} x of testcase {tc}"))
            y = float(nxt(f"outer vertex {j} y of testcase {tc}"))
            outer.append(Point(x, y))
        h = int(nxt(f"h of testcase {tc}"))
        holes = []
        for hi in range(1, h + 1):
            vi = int(nxt(f"v{hi} of hole {hi} in testcase {tc}"))
            hole = []
            for j in range(vi):
                x = float(nxt(f"hole {hi} vertex {j} x of testcase {tc}"))
                y = float(nxt(f"hole {hi} vertex {j} y of testcase {tc}"))
                hole.append(Point(x, y))
            holes.append(hole)
        tests.append((outer, holes))
    if idx != len(tokens):
        print(f"Warning: {len(tokens) - idx} extra tokens at end of input")
    return tests



def solve(stdin: str) -> str:
    tokens = stdin.strip().split()
    if not tokens:
        return ''
    tests = read_testcases(tokens)
    output_lines: List[str] = []
    for tc_id, (outer, holes) in enumerate(tests, start=1):
        result = triangulate_gallery(outer, holes)
        triangles = result['triangles']
        guard_points = result['guard_points']
        bound = result['theoretical_bound']

        output_lines.append(f"Case {tc_id}:")
        output_lines.append("Triangles:")
        for tri in triangles:
            pts = [result['simple_polygon'][idx] for idx in tri]
            output_lines.append(" ".join(f"({format_number(p.x)},{format_number(p.y)})" for p in pts))

        output_lines.append(f"GuardBound {bound}")
        output_lines.append(f"Guards {len(guard_points)}")
        if guard_points:
            output_lines.append(" ".join(f"({format_number(p.x)},{format_number(p.y)})" for p in guard_points))
        else:
            output_lines.append("")

        plot_gallery(
            testcase_id=tc_id,
            outer=outer,
            holes=holes,
            simple_polygon=result['simple_polygon'],
            monotone_faces=result['monotone_faces'],
            triangles=triangles,
            guard_points=guard_points,
            out_path=f"plots/triangulation_case_{tc_id}.png",
        )
    return "\n".join(output_lines)


def main() -> None:
    data = sys.stdin.read()
    sys.stdout.write(solve(data))


if __name__ == '__main__':
    main()
