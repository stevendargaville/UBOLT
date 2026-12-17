#!/usr/bin/env python3
"""Write the coarse quad meshes of the exact-circle tests (Gmsh 2.2 ASCII).

The meshes are straight-sided: which edges are arcs comes from "circles" in the problem file
(docs/problem_files.md). Run from this directory; the outputs are committed.
  annulus_quad.msh         1 < r < 2, 8 quads. Face Sets 1 inner, 2 outer. Cell Sets 1
  disc_in_square_quad.msh  [0, 2]^2 with a disc of radius 0.5 at (1, 1), 9 quads. Face Sets are PETSc's box ids
                           (1 bottom, 2 right, 3 top, 4 left), Cell Sets 1 disc, 2 the rest
"""
from math import cos, pi, sin, sqrt


def write(name, nodes, lines, quads):
    with open(name, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n" % len(nodes))
        for i, (x, y) in enumerate(nodes):
            f.write("%d %.17g %.17g 0\n" % (i + 1, x, y))
        f.write("$EndNodes\n$Elements\n%d\n" % (len(lines) + len(quads)))
        for e, (tag, v) in enumerate(lines + quads):
            f.write("%d %d 2 %d %d %s\n" % (e + 1, 1 if len(v) == 2 else 3, tag, tag, " ".join(str(k + 1) for k in v)))
        f.write("$EndElements\n")


n = 8
ring = [(r * cos(2 * pi * k / n), r * sin(2 * pi * k / n)) for r in (1.0, 2.0) for k in range(n)]
write("annulus_quad.msh", ring,
      [(1, (k, (k + 1) % n)) for k in range(n)] + [(2, (n + k, n + (k + 1) % n)) for k in range(n)],
      [(1, (k, n + k, n + (k + 1) % n, (k + 1) % n)) for k in range(n)])

corner = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
nodes = [(1 + s * x, 1 + s * y) for s in (0.25 / sqrt(2), 0.5 / sqrt(2), 1.0) for x, y in corner]
quads = [(1, (0, 1, 2, 3))]
for ring0, tag in ((0, 1), (4, 2)):
    quads += [(tag, (ring0 + 4 + k, ring0 + 4 + (k + 1) % 4, ring0 + (k + 1) % 4, ring0 + k)) for k in range(4)]
write("disc_in_square_quad.msh", nodes, [(k + 1, (8 + k, 8 + (k + 1) % 4)) for k in range(4)], quads)
