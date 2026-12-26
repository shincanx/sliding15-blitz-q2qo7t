# Sliding 15-Puzzle Blitz solver

[![make.fun bounty](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/shincanx/sliding15-blitz-q2qo7t/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/shincanx/sliding15-blitz-q2qo7t/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Exact fewest-move solver for the 4x4 sliding puzzle, written for the
make.fun bounty linked above. `main.py` reads one input file of boards
(four lines of four integers per board, 0 for the blank) from the input
directory and writes one answer line per board to the output directory.

The search is A* over boards packed into 64-bit integers, guided by
additive disjoint pattern databases: two partitions of the fifteen tiles
into three groups of five, each also read under diagonal reflection, for
four admissible heuristic readings whose maximum guides the search.
`table.txt` holds the six group tables (base64-encoded, zlib-compressed
excess over each group's Manhattan distance). The frontier is a bucket
array indexed by f = g + h with the largest g expanded first inside each
f layer. Every answer is proven optimal by the search itself: it ends
only when the solved board leaves the frontier, which no shorter
solution can precede.
