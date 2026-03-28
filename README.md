# Silicon Diamond Surface Viewer

Interactive VTK viewer for understanding bond counting on diamond-cubic silicon.

The viewer is built for one specific question:

Why does a silicon `{111}` surface etch more slowly than `{100}`?

The short answer is that a surface atom on `{111}` is held more tightly by the crystal:

- `{100}` surface atom: `2` back-bonds and `2` dangling directions
- `{111}` surface atom: `3` back-bonds and `1` dangling direction

This viewer lets you rotate the crystal, cut it with a plane, and inspect one representative surface atom directly.

## What The Viewer Shows

- `Bulk mode`: one central atom in diamond-cubic silicon with all `4` nearest-neighbor bonds intact.
- `(100) mode`: a plane cuts the crystal through the middle. The selected surface atom keeps `2` neighbors inside the crystal and loses `2`.
- `(111) mode`: a plane cuts the crystal through the middle. The selected surface atom keeps `3` neighbors inside the crystal and loses `1`.

## Back-Bond vs Dangling Direction

For the selected atom only:

- `Back-bond`: a bond to a nearest neighbor that still remains in the kept half of the crystal after the cut.
- `Dangling direction`: one of the atom's tetrahedral bond directions that points toward a neighbor removed by the cut.

So the counting rule is simple:

1. Start with a silicon atom in the bulk. It has `4` covalent bonds.
2. Cut the crystal with a plane.
3. Look only at the selected surface atom.
4. Count how many of its `4` nearest neighbors are still present behind the cut plane.

Those surviving bonds are the back-bonds. The missing ones become dangling directions.

## Visual Legend

- Gray atoms and faint gray lines: the kept crystal
- Bright blue atom: the selected atom whose bonds are being counted
- Dark blue atoms and blue bonds: neighbors that remain in the crystal (`back-bonds`)
- Cyan atoms: a small patch of atoms that lie in the same visible surface layer
- Orange dashed line and orange wireframe marker: the bond direction where the neighboring atom was removed by the cut
- Beige translucent patch: the cut plane

## Install

Create a Python environment and install the two dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python silicon_diamond_surface_viewer_vtk.py
```

You can also start directly in a specific mode:

```bash
python silicon_diamond_surface_viewer_vtk.py --mode bulk
python silicon_diamond_surface_viewer_vtk.py --mode 100
python silicon_diamond_surface_viewer_vtk.py --mode 111
```

Useful options:

```bash
python silicon_diamond_surface_viewer_vtk.py --cells 5
python silicon_diamond_surface_viewer_vtk.py --bond-opacity 0.18
```

## Controls

- Mouse: rotate / pan / zoom
- `b`: bulk view
- `1`: `(100)` surface cut
- `3`: `(111)` surface cut
- `r`: reset camera for the current mode

## Why This Matters For Wet Etching

In anisotropic wet etching of silicon, surfaces near `{111}` tend to etch much more slowly than `{100}`-like surfaces. A useful physical picture is:

- `{100}` surface atoms are easier to remove because fewer strong bonds still hold them into the crystal.
- `{111}` surface atoms are harder to remove because more strong bonds still hold them into the crystal.

That is why `{111}` facets tend to survive while faster-etching orientations disappear.
