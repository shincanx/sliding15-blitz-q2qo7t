"""Sliding 15-puzzle: exact fewest-move solver, built for speed.

Method
------
A* search over boards packed into a 64-bit integer (four bits per cell),
guided by additive disjoint pattern databases.  The fifteen tiles are
split into two different partitions of three groups of five tiles:

    rows:   (1 2 3 4 8) (5 6 7 9 13) (10 11 12 14 15)
    blocks: (1 2 5 6 9) (3 4 7 8 12) (10 11 13 14 15)

For one group, the table in table.txt holds, for every placement of its
five tiles, the exact abstract distance to bring those tiles home when
the blank is allowed to start on whichever cell helps most (the minimum
over blank cells of a blank-aware 0-1 BFS in the abstract space where
sliding a group tile costs one and sliding any other tile costs zero).
That value never overcounts the moves of the group's tiles in a real
solution, so the sum over the three disjoint groups of a partition is an
admissible lower bound on the whole solution.  Each partition is also
read under diagonal reflection (transpose the board and relabel tiles by
the reflection of their homes, which fixes the blank's home cell), giving
four admissible readings; the heuristic is their maximum.  The tables
store the excess over the group's Manhattan distance, which keeps them
small; the Manhattan part is maintained incrementally during search.

Search details
--------------
The frontier is a Dial bucket array indexed by f = g + h, with a stack
per (f, g) pair; within one f layer the largest g is expanded first,
which is where most of the saving over a plain stack comes from.  A
closed dictionary records the best g known for each board, and the move
that would undo the previous slide is never generated.  Node state that
the heuristic needs (the twelve group-placement indices, their table
values, and the four reading sums) is packed into three integers and
updated with a single precomputed delta per slide, so generating a
neighbour costs four table lookups and a handful of integer operations.
The heuristic is admissible but not consistent (the min-over-blank
tables can drop by more than one along a slide), so a neighbour whose f
falls below the layer currently being expanded pulls the layer pointer
back down, and boards may be re-opened if a shorter path reaches them;
the first time the solved board is taken from the frontier its g is the
exact optimum.

Input is one file of boards (four lines of four integers each, 0 for the
blank) in the input directory; the answer file holds one line per board
with the fewest single-tile slides that solve it.
"""

import base64
import os
import zlib

# ---------------------------------------------------------------- tables

PARTITIONS = (
    ((1, 2, 3, 4, 8), (5, 6, 7, 9, 13), (10, 11, 12, 14, 15)),
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
)

# Neighbour cells of each cell, in a fixed order.
NEIGH = (
    (1, 4), (0, 2, 5), (1, 3, 6), (2, 7),
    (0, 5, 8), (1, 4, 6, 9), (2, 5, 7, 10), (3, 6, 11),
    (4, 9, 12), (5, 8, 10, 13), (6, 9, 11, 14), (7, 10, 15),
    (8, 13), (9, 12, 14), (10, 13, 15), (11, 14),
)

GOAL = 0
for _i in range(15):
    GOAL |= (_i + 1) << (4 * _i)

# MAN[tile][cell]: Manhattan distance from cell to the tile's home.
MAN = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _hr, _hc = divmod(_t - 1, 4)
    for _c in range(16):
        _r, _cc = divmod(_c, 4)
        MAN[_t][_c] = abs(_hr - _r) + abs(_hc - _cc)

# Diagonal reflection of cells: (r, c) -> (c, r).
TRANSPOSE = tuple((c % 4) * 4 + c // 4 for c in range(16))
IDENTITY = tuple(range(16))

# Readings: (partition, cell map).  Slot = reading * 3 + group.
READINGS = []
for _part in PARTITIONS:
    READINGS.append((_part, IDENTITY))
    READINGS.append((_part, TRANSPOSE))
NR = len(READINGS)


def load_tables():
    """Read table.txt: six base64 lines, one zlib-compressed delta table
    per distinct group (rows groups first, then blocks groups).  Returns
    the twelve slot tables (readings share their partition's tables)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "table.txt")
    with open(path, "rb") as fh:
        lines = fh.read().split()
    group_tables = {}
    order = []
    for part in PARTITIONS:
        for group in part:
            if group not in group_tables:
                group_tables[group] = None
                order.append(group)
    for group, line in zip(order, lines):
        group_tables[group] = zlib.decompress(base64.b64decode(line))
    tables = []
    for part, _cmap in READINGS:
        for group in part:
            tables.append(group_tables[group])
    return tables


TABLES = load_tables()

# TILE_SLOT[tile][reading] = slot whose group contains the tile's image.
# SLOT_TILES[slot] = original tiles in group order (for the first index).
# SLOT_CMAP[slot] = cell map of the slot's reading.
TILE_SLOT = [[0] * NR for _ in range(16)]
SLOT_TILES = []
SLOT_CMAP = []
for _ri, (_part, _cmap) in enumerate(READINGS):
    for _gi, _group in enumerate(_part):
        _tiles = []
        for _u in _group:
            # original tile t with cmap[home(t)] == home(u)
            _home_t = _cmap.index(_u - 1)
            _t = _home_t + 1
            _tiles.append(_t)
            TILE_SLOT[_t][_ri] = _ri * 3 + _gi
        SLOT_TILES.append(tuple(_tiles))
        SLOT_CMAP.append(_cmap)

# Flat per-tile reading data for the neighbour loop:
# (index shift, value shift, table) for each of the four readings.
TILE_FLAT = []
for _tile in range(16):
    _row = []
    for _ri in range(NR):
        _slot = TILE_SLOT[_tile][_ri]
        _row += (20 * _slot, 4 * _slot, TABLES[_slot])
    TILE_FLAT.append(tuple(_row))

# Packed placement-index delta and Manhattan delta for sliding a tile
# from one cell to an adjacent one, indexed [tile][from * 16 + to].
IDX_DELTA = [[0] * 256 for _ in range(16)]
MAN_DELTA = [[0] * 256 for _ in range(16)]
for _tile in range(1, 16):
    for _frm in range(16):
        for _to in NEIGH[_frm]:
            _total = 0
            for _ri, (_part, _cmap) in enumerate(READINGS):
                _slot = TILE_SLOT[_tile][_ri]
                _group = _part[_slot % 3]
                _image = _cmap[_tile - 1] + 1
                _ish = 4 * _group.index(_image)
                _total += ((_cmap[_to] - _cmap[_frm]) << _ish) << (20 * _slot)
            IDX_DELTA[_tile][_frm * 16 + _to] = _total
            MAN_DELTA[_tile][_frm * 16 + _to] = MAN[_tile][_to] - MAN[_tile][_frm]


# ---------------------------------------------------------------- solver

def solve(board):
    """board: sequence of 16 tile numbers.  Returns the exact optimum."""
    pos = [0] * 16
    packed = 0
    man = 0
    for cell, tile in enumerate(board):
        packed |= tile << (4 * cell)
        pos[tile] = cell
        if tile:
            man += MAN[tile][cell]
    if packed == GOAL:
        return 0
    blank = pos[0]

    # Initial packed placement indices, table values and reading sums.
    idxp = 0
    valsp = 0
    sums = [0] * NR
    for slot in range(NR * 3):
        cmap = SLOT_CMAP[slot]
        idx = 0
        for i, tile in enumerate(SLOT_TILES[slot]):
            idx |= cmap[pos[tile]] << (4 * i)
        idxp |= idx << (20 * slot)
        value = TABLES[slot][idx]
        valsp |= value << (4 * slot)
        sums[slot // 3] += value
    s0, s1, s2, s3 = sums
    h0 = man + max(sums)

    closed = {packed: 0}
    neigh = NEIGH
    idx_delta = IDX_DELTA
    man_delta = MAN_DELTA
    tile_flat = TILE_FLAT
    goal = GOAL

    # buckets[f] is a list of stacks indexed by g, created on demand;
    # maxg[f] is the largest g that may still hold a node in that layer.
    buckets = [None] * 160
    maxg = [-1] * 160

    # Node: (board, blank, previous blank, manhattan, idxp, valsp,
    #        reading sums s0..s3).  Frontier insertion is inlined in the
    # neighbour loop below; a helper call per generated node is a
    # measurable share of the running time at this node rate.
    buckets[h0] = [[] for _ in range(80)]
    buckets[h0][0].append((packed, blank, -1, man, idxp, valsp,
                           s0, s1, s2, s3))
    maxg[h0] = 0
    cur_f = h0
    while cur_f < len(buckets):
        layer = buckets[cur_f]
        if layer is None:
            cur_f += 1
            continue
        g = maxg[cur_f]
        while g >= 0 and not layer[g]:
            g -= 1
        if g < 0:
            maxg[cur_f] = -1
            cur_f += 1
            continue
        maxg[cur_f] = g
        bd, bl, prev, man, idxp, valsp, s0, s1, s2, s3 = layer[g].pop()
        if closed.get(bd, -1) < g:
            continue
        if bd == goal:
            return g
        ng = g + 1
        bl4 = 4 * bl
        for cell in neigh[bl]:
            if cell == prev:
                continue
            sh = 4 * cell
            tile = (bd >> sh) & 15
            nb = bd ^ (tile << sh) ^ (tile << bl4)
            old = closed.get(nb)
            if old is not None and old <= ng:
                continue
            closed[nb] = ng
            key = cell * 16 + bl
            nman = man + man_delta[tile][key]
            nidxp = idxp + idx_delta[tile][key]
            (ish0, vsh0, tab0, ish1, vsh1, tab1,
             ish2, vsh2, tab2, ish3, vsh3, tab3) = tile_flat[tile]
            nv = tab0[(nidxp >> ish0) & 0xFFFFF]
            ov = (valsp >> vsh0) & 15
            ns0 = s0 + nv - ov
            nvalsp = valsp + ((nv - ov) << vsh0)
            nv = tab1[(nidxp >> ish1) & 0xFFFFF]
            ov = (valsp >> vsh1) & 15
            ns1 = s1 + nv - ov
            nvalsp += (nv - ov) << vsh1
            nv = tab2[(nidxp >> ish2) & 0xFFFFF]
            ov = (valsp >> vsh2) & 15
            ns2 = s2 + nv - ov
            nvalsp += (nv - ov) << vsh2
            nv = tab3[(nidxp >> ish3) & 0xFFFFF]
            ov = (valsp >> vsh3) & 15
            ns3 = s3 + nv - ov
            nvalsp += (nv - ov) << vsh3
            nf = ng + nman + max(ns0, ns1, ns2, ns3)
            if nf < cur_f:
                cur_f = nf
            if nf >= len(buckets):
                buckets.extend([None] * (nf - len(buckets) + 16))
                maxg.extend([-1] * (nf - len(maxg) + 16))
            nlayer = buckets[nf]
            if nlayer is None:
                nlayer = buckets[nf] = [[] for _ in range(80)]
            if ng >= len(nlayer):
                nlayer.extend([] for _ in range(ng - len(nlayer) + 16))
            nlayer[ng].append((nb, cell, bl, nman, nidxp, nvalsp,
                              ns0, ns1, ns2, ns3))
            if ng > maxg[nf]:
                maxg[nf] = ng
    raise AssertionError("frontier exhausted on a solvable board")


# ------------------------------------------------------------------- io

def main():
    os.environ.setdefault("MAKEFUN_INPUT_DIR", "/input")
    os.environ.setdefault("MAKEFUN_OUTPUT_DIR", "/output")
    in_dir = os.environ["MAKEFUN_INPUT_DIR"]
    out_dir = os.environ["MAKEFUN_OUTPUT_DIR"]
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if not names:
        return
    name = sorted(names)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        numbers = fh.read().split()
    answers = []
    # Each board is sixteen numbers; anything trailing that cannot make
    # a whole board is ignored rather than crashing the run.
    usable = len(numbers) - (len(numbers) % 16)
    for start in range(0, usable, 16):
        board = [int(x) for x in numbers[start:start + 16]]
        answers.append(str(solve(board)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = os.path.basename(name)[:-3] + ".out"
    with open(os.path.join(os.environ["MAKEFUN_OUTPUT_DIR"],
                           out_name), "w") as fh:
        if answers:
            fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
