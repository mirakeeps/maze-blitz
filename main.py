"""64-Maze Blitz solver.

Reads a batch of grid mazes from the single .in file in the input
directory and writes one shortest-path length per maze to the matching
.out file in the output directory.

Two exact BFS engines, chosen per maze from cheap features gathered
while parsing (open-cell count and mean open-neighbour degree):

* Bitset BFS for wide-frontier mazes (open grids, caves, rooms, random
  walls).  The whole grid is packed into one Python int, two guard bits
  per row included, so one BFS layer is a handful of big-int shifts and
  masks in C instead of a Python loop over frontier cells.  Guard bits
  are walls, so shifts can never wrap a row or cross the border.

* Flat BFS for narrow-frontier mazes (serpentines, spirals, perfect /
  braided corridor mazes), where a frontier is a cell or two wide and
  per-layer big-int work would be wasted.  Two flavours on the same
  padded flat grid with integer cell ids: bidirectional (signed
  distance array, positive = from S, negative = from E, smaller
  frontier expanded layer by layer) when the open graph has enough
  loops for two frontiers to meet usefully -- meeting in the middle
  is also what makes walled pockets cheap, the pocket side exhausts
  itself almost immediately -- and plain one-way BFS when the open
  graph is nearly a forest, where the two search balls overlap so
  much that one-way expands fewer cells (measured, see BUILD.md).

Both engines are plain breadth-first search: every answer is the exact
minimum number of 4-directional steps, or -1 when E is unreachable.
"""

import os

# Translation tables, built once.
# For bit masks: open cells become the character '1', walls '0', so a row
# turns into an int with int(row, 2) at C speed.
_TO_BITS = bytes.maketrans(b".SE#", b"1110")
# For the flat grid: open cells become byte 1, walls byte 0.
_TO_CELL = bytes.maketrans(b".SE#", b"\x01\x01\x01\x00")


def _solve_bitset(open_int, width_bits, s_bit, e_bit):
    """Unidirectional BFS over a grid packed into a single int.

    Bit layout is mirrored on both axes (row 0 is the most significant
    band, column 0 the most significant bit of its band).  Mirroring is
    harmless: a layer expansion applies both shifts on both axes, so
    the neighbour set is identical either way.
    """
    if s_bit == e_bit:
        return 0
    visited = s_bit
    frontier = s_bit
    dist = 0
    w = width_bits
    while frontier:
        if frontier & e_bit:
            return dist
        nxt = ((frontier << 1) | (frontier >> 1) |
               (frontier << w) | (frontier >> w)) & open_int & ~visited
        visited |= nxt
        frontier = nxt
        dist += 1
    return -1


def _solve_flat(grid, width, start, goal):
    """Bidirectional BFS on a padded flat grid (bytearray, 1 = open).

    dist[] holds 0 for unvisited, d+1 for a cell reached from S in d
    steps and -(d+1) for a cell reached from E in d steps.  Whole layers
    are expanded, always from the side whose frontier is smaller.  When
    an expansion reaches a cell held by the other side, the exact path
    length through that edge is known from both stored distances.
    """
    if start == goal:
        return 0
    dist = [0] * len(grid)
    dist[start] = 1
    dist[goal] = -1
    front_s = [start]
    front_e = [goal]
    ds = 0  # distance of every cell in front_s
    de = 0  # distance of every cell in front_e
    best = None
    w = width
    while front_s and front_e:
        if best is not None and ds + de + 1 >= best:
            return best
        if len(front_s) <= len(front_e):
            nd = ds + 1
            nxt = []
            add = nxt.append
            for cell in front_s:
                for nb in (cell - w, cell + w, cell - 1, cell + 1):
                    if grid[nb]:
                        v = dist[nb]
                        if v == 0:
                            dist[nb] = nd + 1
                            add(nb)
                        elif v < 0:
                            cand = nd - v - 1
                            if best is None or cand < best:
                                best = cand
            front_s = nxt
            ds = nd
        else:
            nd = de + 1
            nxt = []
            add = nxt.append
            for cell in front_e:
                for nb in (cell - w, cell + w, cell - 1, cell + 1):
                    if grid[nb]:
                        v = dist[nb]
                        if v == 0:
                            dist[nb] = -nd - 1
                            add(nb)
                        elif v > 0:
                            cand = nd + v - 1
                            if best is None or cand < best:
                                best = cand
            front_e = nxt
            de = nd
    return best if best is not None else -1


def _solve_flat_uni(grid, width, start, goal):
    """Unidirectional BFS on the padded flat grid.

    Used when the open graph is nearly a forest (perfect and braided
    corridor mazes, serpentines, spirals): there the two balls of a
    bidirectional search overlap so much that meeting in the middle
    expands *more* cells than searching from S alone (measured, see
    BUILD.md).  Neighbours are unrolled and the search stops the
    moment E is generated, which BFS layer order makes exact.
    """
    dist = [0] * len(grid)
    dist[start] = 1
    frontier = [start]
    d = 0
    w = width
    g = grid
    while frontier:
        nd = d + 1
        nxt = []
        add = nxt.append
        for cell in frontier:
            nb = cell - w
            if g[nb] and not dist[nb]:
                if nb == goal:
                    return nd
                dist[nb] = 1
                add(nb)
            nb = cell + w
            if g[nb] and not dist[nb]:
                if nb == goal:
                    return nd
                dist[nb] = 1
                add(nb)
            nb = cell - 1
            if g[nb] and not dist[nb]:
                if nb == goal:
                    return nd
                dist[nb] = 1
                add(nb)
            nb = cell + 1
            if g[nb] and not dist[nb]:
                if nb == goal:
                    return nd
                dist[nb] = 1
                add(nb)
        frontier = nxt
        d = nd
    return -1


def _solve_maze(rows, r_count, c_count, s_pos, e_pos):
    """Parse one maze's rows once, pick an engine, return the answer."""
    # --- Parse rows into bit masks, gathering engine-choice features. ---
    masks = []
    prev_mask = 0
    open_cells = 0
    edges = 0  # open-open adjacency pairs (right and down)
    for row in rows:
        mask = int(row.translate(_TO_BITS), 2)
        masks.append(mask)
        open_cells += mask.bit_count()
        edges += (mask & (mask >> 1)).bit_count()
        edges += (mask & prev_mask).bit_count()
        prev_mask = mask

    cells = r_count * c_count
    # Mean degree of an open cell.  Corridors sit near 2, open ground
    # near 4.  It is the single best cheap separator between the two
    # engine regimes.
    mean_degree = (2.0 * edges / open_cells) if open_cells else 0.0

    if cells >= 700 and mean_degree >= 2.35:
        # Pack the grid into one int, one band per row, guard bit on
        # each side; a zero band above and below comes free because
        # shifts into them are masked away by open_int itself.
        open_int = 0
        for mask in masks:
            open_int = (open_int << (c_count + 2)) | (mask << 1)
        open_int <<= (c_count + 2)
        width_bits = c_count + 2
        total_bits = (r_count + 2) * width_bits
        sr, sc = s_pos
        er, ec = e_pos
        s_bit = 1 << (total_bits - 1 - ((sr + 1) * width_bits + (sc + 1)))
        e_bit = 1 << (total_bits - 1 - ((er + 1) * width_bits + (ec + 1)))
        return _solve_bitset(open_int, width_bits, s_bit, e_bit)

    # --- Flat engines: rebuild the grid as padded 0/1 bytes. ---
    width = c_count + 2
    pad = bytes(width)
    parts = [pad]
    for row in rows:
        parts.append(b"\x00" + row.translate(_TO_CELL) + b"\x00")
    parts.append(pad)
    grid = b"".join(parts)
    sr, sc = s_pos
    er, ec = e_pos
    start = (sr + 1) * width + (sc + 1)
    goal = (er + 1) * width + (ec + 1)
    # Nearly a forest (few independent cycles): go one way.  Otherwise
    # the graph has enough loops for two frontiers to meet usefully,
    # which is also the case that hides walled pockets.
    if edges - open_cells + 1 <= max(2, open_cells // 50):
        return _solve_flat_uni(grid, width, start, goal)
    return _solve_flat(grid, width, start, goal)


def solve_batch(text_lines):
    """Solve every maze in a batch given as a list of byte lines."""
    t = int(text_lines[0])
    answers = []
    idx = 1
    for _ in range(t):
        r_count, c_count = map(int, text_lines[idx].split())
        idx += 1
        rows = text_lines[idx:idx + r_count]
        idx += r_count
        s_pos = e_pos = None
        for r, row in enumerate(rows):
            c = row.find(b"S")
            if c >= 0:
                s_pos = (r, c)
            c = row.find(b"E")
            if c >= 0:
                e_pos = (r, c)
        answers.append(str(_solve_maze(rows, r_count, c_count,
                                       s_pos, e_pos)))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    if not names:  # fall back to the only file present, whatever its name
        names = os.listdir(in_dir)
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        lines = fh.read().splitlines()
    answers = solve_batch(lines)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
