"""Interactive VTK viewer for bond counting on silicon diamond-cubic surfaces.

The viewer shows a bulk silicon cluster and two surface cuts:

- `(100)`: a selected surface atom keeps 2 neighbors in the crystal and loses 2
- `(111)`: a selected surface atom keeps 3 neighbors in the crystal and loses 1

In the overlays and highlighting:

- `back-bond` means a bond from the selected atom to a nearest neighbor that
  remains inside the kept half-crystal after the cut.
- `dangling direction` means one of the selected atom's tetrahedral bond
  directions that points to a neighbor removed by the cut.
"""

import argparse

import numpy as np
import vtk


LATTICE_CONSTANT = 1.0
NEAREST_NEIGHBOR = np.sqrt(3.0) * LATTICE_CONSTANT / 4.0


def diamond_cubic_positions(cells_per_axis=4, lattice_constant=LATTICE_CONSTANT):
    fcc_sites = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ]
    )
    basis = np.vstack([fcc_sites, fcc_sites + 0.25])

    positions = []
    for i in range(cells_per_axis):
        for j in range(cells_per_axis):
            for k in range(cells_per_axis):
                positions.append(np.array([i, j, k], dtype=float) + basis)

    positions = np.vstack(positions) * lattice_constant
    positions -= positions.mean(axis=0)
    return positions


def neighbor_graph(positions, nearest_neighbor=NEAREST_NEIGHBOR):
    cutoff = 1.05 * nearest_neighbor
    neighbors = [[] for _ in range(len(positions))]
    bonds = []

    for i in range(len(positions) - 1):
        deltas = positions[i + 1 :] - positions[i]
        distances = np.linalg.norm(deltas, axis=1)
        for j_offset in np.flatnonzero(distances < cutoff):
            j = i + 1 + j_offset
            neighbors[i].append(j)
            neighbors[j].append(i)
            bonds.append((i, j))

    return neighbors, bonds


def central_bulk_atom(positions, neighbors):
    candidates = [i for i, bonded in enumerate(neighbors) if len(bonded) == 4]
    return min(candidates, key=lambda index: np.linalg.norm(positions[index]))


def plane_basis(normal):
    normal = normal / np.linalg.norm(normal)
    helper = np.array([0.0, 0.0, 1.0])
    if np.abs(np.dot(helper, normal)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])

    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v


def choose_surface_site(positions, neighbors, normal, back_bond_target):
    """Pick a representative central surface atom for a plane cut.

    The chosen atom must have the requested number of kept nearest neighbors.
    Among all matching lattice layers, prefer a broad layer near the middle of
    the finite cluster instead of a tiny corner slice.
    """
    normal = normal / np.linalg.norm(normal)
    projections = positions @ normal
    in_plane_vectors = positions - np.outer(projections, normal)
    in_plane_radius = np.linalg.norm(in_plane_vectors, axis=1)

    candidates = []
    for atom_index, bonded_indices in enumerate(neighbors):
        cut_projection = projections[atom_index]
        kept = [j for j in bonded_indices if projections[j] <= cut_projection + 1e-9]
        removed = [j for j in bonded_indices if projections[j] > cut_projection + 1e-9]

        if len(kept) == back_bond_target and len(removed) == 4 - back_bond_target:
            candidates.append(
                {
                    "atom_index": atom_index,
                    "surface_depth": projections.max() - cut_projection,
                    "in_plane_radius": in_plane_radius[atom_index],
                    "cut_projection": cut_projection,
                    "kept_neighbors": kept,
                    "removed_neighbors": removed,
                }
            )

    if not candidates:
        raise RuntimeError("Could not find a surface atom with the requested bond count.")

    layers = {}
    for candidate in candidates:
        layer_key = round(candidate["cut_projection"], 6)
        layers.setdefault(layer_key, []).append(candidate)

    selected_layer = min(
        layers.values(),
        key=lambda layer: (
            -len(layer),
            abs(np.mean([candidate["cut_projection"] for candidate in layer])),
            min(candidate["in_plane_radius"] for candidate in layer),
        ),
    )
    selected = min(selected_layer, key=lambda candidate: candidate["in_plane_radius"])
    slab_mask = projections <= selected["cut_projection"] + 1e-9
    return selected, slab_mask, selected_layer


def plane_patch_vertices(normal, cut_projection, extent):
    normal = normal / np.linalg.norm(normal)
    u, v = plane_basis(normal)
    center = normal * cut_projection
    return [
        center + extent * (+u + v),
        center + extent * (+u - v),
        center + extent * (-u - v),
        center + extent * (-u + v),
    ]


def build_mode_payload(positions, neighbors, bonds):
    bulk_index = central_bulk_atom(positions, neighbors)
    payload = {
        "bulk": {
            "title": "Bulk Diamond-Cubic Silicon",
            "info": "Bulk atom: 4 covalent bonds.\nNothing is dangling before you cut a surface.",
            "label": "selected bulk atom: 4 bonds",
            "visible_mask": np.ones(len(positions), dtype=bool),
            "selected_atom": bulk_index,
            "back_bonds": list(neighbors[bulk_index]),
            "removed_bonds": [],
            "plane_vertices": None,
            "default_view": (18.0, 36.0),
        }
    }

    surface_modes = {
        "100": {
            "normal": np.array([1.0, 0.0, 0.0]),
            "back_bond_target": 2,
            "title": "(100) Surface Cut",
            "info": "Cut with a (100) plane.\nSelected surface atom keeps 2 back-bonds and loses 2 bonds.",
            "label": "selected surface atom: 2 back-bonds + 2 dangling",
            "default_view": (18.0, -55.0),
        },
        "111": {
            "normal": np.array([1.0, 1.0, 1.0]),
            "back_bond_target": 3,
            "title": "(111) Surface Cut",
            "info": "Cut with a (111) plane.\nSelected surface atom keeps 3 back-bonds and loses 1 bond.",
            "label": "selected surface atom: 3 back-bonds + 1 dangling",
            "default_view": (22.0, 38.0),
        },
    }

    extent = np.ptp(positions, axis=0).max() * 0.45
    for name, config in surface_modes.items():
        selected, slab_mask, selected_layer = choose_surface_site(
            positions, neighbors, config["normal"], config["back_bond_target"]
        )
        payload[name] = {
            "title": config["title"],
            "info": (
                "Plane chosen through the middle of the finite crystal.\n"
                "For the selected atom only:\n"
                "solid blue bond = neighbor still inside the kept crystal (back-bond)\n"
                "orange dashed direction = bond direction to a neighbor removed by the cut\n"
                f"Here: {len(selected['kept_neighbors'])} back-bonds and "
                f"{len(selected['removed_neighbors'])} dangling direction(s)."
            ),
            "label": config["label"],
            "visible_mask": slab_mask,
            "selected_atom": selected["atom_index"],
            "back_bonds": selected["kept_neighbors"],
            "removed_bonds": selected["removed_neighbors"],
            "surface_layer_atoms": [
                candidate["atom_index"]
                for candidate in selected_layer
                if np.linalg.norm(positions[candidate["atom_index"]] - positions[selected["atom_index"]])
                <= 1.4
            ],
            "plane_vertices": plane_patch_vertices(
                config["normal"], selected["cut_projection"], extent
            ),
            "default_view": config["default_view"],
        }

    scene_data = {}
    for name, data in payload.items():
        visible_indices = np.flatnonzero(data["visible_mask"])
        visible_lookup = set(visible_indices.tolist())
        visible_bonds = [bond for bond in bonds if bond[0] in visible_lookup and bond[1] in visible_lookup]
        selected_atom = data["selected_atom"]
        scene_data[name] = {
            "title": data["title"],
            "info": data["info"],
            "label": data["label"],
            "default_view": data["default_view"],
            "visible_atoms": positions[visible_indices],
            "crystal_segments": [(positions[i], positions[j]) for i, j in visible_bonds],
            "back_segments": [(positions[selected_atom], positions[j]) for j in data["back_bonds"]],
            "selected_atom": positions[[selected_atom]],
            "surface_layer_atoms": (
                positions[data["surface_layer_atoms"]]
                if "surface_layer_atoms" in data
                else np.empty((0, 3))
            ),
            "back_atoms": positions[data["back_bonds"]] if data["back_bonds"] else np.empty((0, 3)),
            "dangling_tips": positions[data["removed_bonds"]] if data["removed_bonds"] else np.empty((0, 3)),
            "plane_vertices": data["plane_vertices"],
            "dangling_segments": [
                (positions[selected_atom], positions[j]) for j in data["removed_bonds"]
            ],
        }

    return scene_data


def empty_polydata():
    return vtk.vtkPolyData()


def build_vertex_polydata(points):
    polydata = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    cells = vtk.vtkCellArray()

    for point in points:
        point_id = vtk_points.InsertNextPoint(float(point[0]), float(point[1]), float(point[2]))
        cells.InsertNextCell(1)
        cells.InsertCellPoint(point_id)

    polydata.SetPoints(vtk_points)
    polydata.SetVerts(cells)
    return polydata


def build_line_polydata(segments):
    polydata = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    lines = vtk.vtkCellArray()

    for start, end in segments:
        start_id = vtk_points.InsertNextPoint(float(start[0]), float(start[1]), float(start[2]))
        end_id = vtk_points.InsertNextPoint(float(end[0]), float(end[1]), float(end[2]))
        line = vtk.vtkLine()
        line.GetPointIds().SetId(0, start_id)
        line.GetPointIds().SetId(1, end_id)
        lines.InsertNextCell(line)

    polydata.SetPoints(vtk_points)
    polydata.SetLines(lines)
    return polydata


def build_dashed_line_polydata(segments, dash_count=7, dash_fraction=0.55):
    dashed_segments = []
    for start, end in segments:
        direction = end - start
        for index in range(dash_count):
            t0 = index / dash_count
            t1 = min(t0 + dash_fraction / dash_count, 1.0)
            dashed_segments.append((start + t0 * direction, start + t1 * direction))
    return build_line_polydata(dashed_segments)


def build_plane_polydata(vertices):
    if vertices is None:
        return empty_polydata()

    polygon = vtk.vtkPolygon()
    polygon.GetPointIds().SetNumberOfIds(len(vertices))
    vtk_points = vtk.vtkPoints()
    for index, vertex in enumerate(vertices):
        vtk_points.InsertNextPoint(float(vertex[0]), float(vertex[1]), float(vertex[2]))
        polygon.GetPointIds().SetId(index, index)

    cells = vtk.vtkCellArray()
    cells.InsertNextCell(polygon)

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(vtk_points)
    polydata.SetPolys(cells)
    return polydata


def make_sphere_actor(color, radius, opacity=1.0, wireframe=False):
    source = vtk.vtkSphereSource()
    source.SetRadius(radius)
    source.SetThetaResolution(18)
    source.SetPhiResolution(18)

    mapper = vtk.vtkGlyph3DMapper()
    mapper.SetSourceConnection(source.GetOutputPort())
    mapper.ScalingOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetAmbient(0.25)
    actor.GetProperty().SetDiffuse(0.75)
    if wireframe:
        actor.GetProperty().SetRepresentationToWireframe()

    return actor, mapper


def make_line_actor(color, opacity, width):
    mapper = vtk.vtkPolyDataMapper()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetLineWidth(width)
    actor.GetProperty().SetRenderLinesAsTubes(True)
    return actor, mapper


def make_plane_actor():
    mapper = vtk.vtkPolyDataMapper()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(1.0, 0.78, 0.56)
    actor.GetProperty().SetOpacity(0.18)
    actor.GetProperty().SetEdgeColor(0.91, 0.41, 0.09)
    actor.GetProperty().EdgeVisibilityOn()
    return actor, mapper


def make_text_actor(
    text,
    x,
    y,
    font_size,
    color=(0.08, 0.08, 0.08),
    bold=False,
    background_color=(0.965, 0.972, 0.985),
    background_opacity=0.98,
    frame_color=(0.22, 0.22, 0.22),
):
    actor = vtk.vtkTextActor()
    actor.SetInput(text)
    actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    actor.SetPosition(x, y)
    actor.SetTextScaleModeToNone()
    text_property = actor.GetTextProperty()
    text_property.SetFontSize(font_size)
    text_property.SetColor(*color)
    text_property.SetBold(bold)
    text_property.SetFontFamilyToArial()
    text_property.SetJustificationToLeft()
    if hasattr(text_property, "SetLineSpacing"):
        text_property.SetLineSpacing(1.1)
    if hasattr(text_property, "SetLineOffset"):
        text_property.SetLineOffset(2)

    if hasattr(text_property, "SetBackgroundColor"):
        text_property.SetBackgroundColor(*background_color)
    if hasattr(text_property, "SetBackgroundOpacity"):
        text_property.SetBackgroundOpacity(background_opacity)
    if hasattr(text_property, "FrameOn"):
        text_property.FrameOn()
    if hasattr(text_property, "SetFrameColor"):
        text_property.SetFrameColor(*frame_color)
    if hasattr(text_property, "SetFrameWidth"):
        text_property.SetFrameWidth(3)
    if hasattr(text_property, "ShadowOn"):
        text_property.ShadowOn()
    if hasattr(text_property, "SetShadowOffset"):
        text_property.SetShadowOffset(1, -1)

    return actor


def set_camera(renderer, elev_deg, azim_deg, distance):
    elev = np.deg2rad(elev_deg)
    azim = np.deg2rad(azim_deg)

    position = np.array(
        [
            distance * np.cos(elev) * np.cos(azim),
            distance * np.cos(elev) * np.sin(azim),
            distance * np.sin(elev),
        ]
    )

    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetPosition(float(position[0]), float(position[1]), float(position[2]))
    camera.SetViewUp(0.0, 0.0, 1.0 if np.abs(np.sin(elev)) < 0.95 else 0.0)
    if np.abs(np.sin(elev)) >= 0.95:
        camera.SetViewUp(0.0, 1.0, 0.0)
    renderer.ResetCameraClippingRange()


class SiliconDiamondViewer:
    def __init__(self, cells_per_axis=4, initial_mode="bulk", bond_opacity=0.24):
        positions = diamond_cubic_positions(cells_per_axis=cells_per_axis)
        neighbors, bonds = neighbor_graph(positions)
        self.scene_data = build_mode_payload(positions, neighbors, bonds)
        self.mode = initial_mode
        self.radius = np.ptp(positions, axis=0).max() * 0.62
        self.camera_distance = self.radius * 3.2
        self.bond_opacity = bond_opacity

        self.scene_polydata = {}
        for name, scene in self.scene_data.items():
            self.scene_polydata[name] = {
                "visible_atoms": build_vertex_polydata(scene["visible_atoms"]),
                "crystal_bonds": build_line_polydata(scene["crystal_segments"]),
                "back_bonds": build_line_polydata(scene["back_segments"]),
                "dangling_bonds": build_dashed_line_polydata(scene["dangling_segments"]),
                "selected_atom": build_vertex_polydata(scene["selected_atom"]),
                "surface_layer_atoms": build_vertex_polydata(scene["surface_layer_atoms"]),
                "back_atoms": build_vertex_polydata(scene["back_atoms"]),
                "dangling_tips": build_vertex_polydata(scene["dangling_tips"]),
                "plane": build_plane_polydata(scene["plane_vertices"]),
            }

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(1.0, 1.0, 1.0)

        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetWindowName("Silicon Diamond Surface Viewer (VTK)")
        self.render_window.SetSize(1400, 950)
        self.render_window.AddRenderer(self.renderer)
        self.render_window.StereoRenderOff()

        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.render_window)
        self.interactor_style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor_style.AddObserver("CharEvent", self.on_char_event)
        self.interactor.SetInteractorStyle(self.interactor_style)

        self.visible_atom_actor, self.visible_atom_mapper = make_sphere_actor(
            color=(0.36, 0.36, 0.36), radius=0.042, opacity=0.96
        )
        self.surface_layer_actor, self.surface_layer_mapper = make_sphere_actor(
            color=(0.46, 0.82, 0.96), radius=0.044, opacity=0.62
        )
        self.back_atom_actor, self.back_atom_mapper = make_sphere_actor(
            color=(0.17, 0.48, 0.90), radius=0.052, opacity=1.0
        )
        self.selected_atom_actor, self.selected_atom_mapper = make_sphere_actor(
            color=(0.36, 0.68, 1.0), radius=0.070, opacity=1.0
        )
        self.dangling_tip_actor, self.dangling_tip_mapper = make_sphere_actor(
            color=(0.91, 0.41, 0.09), radius=0.040, opacity=1.0, wireframe=True
        )

        self.crystal_bond_actor, self.crystal_bond_mapper = make_line_actor(
            color=(0.72, 0.72, 0.72), opacity=self.bond_opacity, width=1.2
        )
        self.back_bond_actor, self.back_bond_mapper = make_line_actor(
            color=(0.17, 0.48, 0.90), opacity=1.0, width=3.2
        )
        self.dangling_bond_actor, self.dangling_bond_mapper = make_line_actor(
            color=(0.91, 0.41, 0.09), opacity=1.0, width=2.4
        )
        self.plane_actor, self.plane_mapper = make_plane_actor()

        self.title_actor = make_text_actor(
            "",
            0.02,
            0.95,
            23,
            bold=True,
            background_color=(0.955, 0.968, 0.992),
            background_opacity=0.995,
            frame_color=(0.16, 0.16, 0.16),
        )
        self.info_actor = make_text_actor(
            "",
            0.02,
            0.86,
            19,
            color=(0.12, 0.12, 0.12),
            background_color=(0.97, 0.975, 0.988),
            background_opacity=0.995,
            frame_color=(0.22, 0.22, 0.22),
        )
        self.help_actor = make_text_actor(
            "Mouse: rotate / pan / zoom\nKeys: b = bulk, 1 = (100), 3 = (111), r = reset camera\naxes: x = [100], y = [010], z = [001]",
            0.02,
            0.025,
            18,
            color=(0.07, 0.07, 0.07),
            background_color=(0.955, 0.962, 0.972),
            background_opacity=0.998,
            frame_color=(0.15, 0.15, 0.15),
        )

        for actor in (
            self.crystal_bond_actor,
            self.plane_actor,
            self.visible_atom_actor,
            self.surface_layer_actor,
            self.back_bond_actor,
            self.dangling_bond_actor,
            self.back_atom_actor,
            self.selected_atom_actor,
            self.dangling_tip_actor,
            self.title_actor,
            self.info_actor,
            self.help_actor,
        ):
            self.renderer.AddActor(actor)

        orientation_axes = vtk.vtkAxesActor()
        orientation_axes.SetTotalLength(0.8, 0.8, 0.8)
        self.orientation_widget = vtk.vtkOrientationMarkerWidget()
        self.orientation_widget.SetOrientationMarker(orientation_axes)
        self.orientation_widget.SetInteractor(self.interactor)
        self.orientation_widget.SetViewport(0.82, 0.02, 0.98, 0.18)
        self.orientation_widget.EnabledOn()
        self.orientation_widget.InteractiveOff()

        self.interactor.AddObserver("KeyPressEvent", self.on_key_press)
        self.update_scene(reset_camera=True)

    def update_scene(self, reset_camera=False):
        scene = self.scene_polydata[self.mode]
        data = self.scene_data[self.mode]

        self.visible_atom_mapper.SetInputData(scene["visible_atoms"])
        self.crystal_bond_mapper.SetInputData(scene["crystal_bonds"])
        self.back_bond_mapper.SetInputData(scene["back_bonds"])
        self.dangling_bond_mapper.SetInputData(scene["dangling_bonds"])
        self.back_atom_mapper.SetInputData(scene["back_atoms"])
        self.selected_atom_mapper.SetInputData(scene["selected_atom"])
        self.surface_layer_mapper.SetInputData(scene["surface_layer_atoms"])
        self.dangling_tip_mapper.SetInputData(scene["dangling_tips"])
        self.plane_mapper.SetInputData(scene["plane"])
        self.plane_actor.SetVisibility(self.mode != "bulk")
        self.surface_layer_actor.SetVisibility(self.mode != "bulk")

        self.title_actor.SetInput(data["title"])
        self.info_actor.SetInput(f"{data['info']}\n{data['label']}")

        if reset_camera:
            elev, azim = data["default_view"]
            set_camera(self.renderer, elev, azim, self.camera_distance)

        self.render_window.Render()

    def on_key_press(self, _obj, _event):
        key = self.interactor.GetKeySym()
        if key in {"b", "1", "3"}:
            self.render_window.StereoRenderOff()
            self.mode = {"b": "bulk", "1": "100", "3": "111"}[key]
            self.update_scene(reset_camera=False)
        elif key == "r":
            self.render_window.StereoRenderOff()
            self.update_scene(reset_camera=True)

    def on_char_event(self, _obj, _event):
        # Suppress VTK's built-in char shortcuts, especially "3" toggling stereo.
        return

    def start(self):
        self.render_window.Render()
        self.interactor.Initialize()
        self.interactor.Start()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Interactive VTK viewer for diamond-cubic silicon and surface "
            "back-bond counting on (100) and (111) cuts."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["bulk", "100", "111"],
        default="bulk",
        help="Initial view mode.",
    )
    parser.add_argument(
        "--cells",
        type=int,
        default=4,
        help="Number of conventional cubic cells along each axis.",
    )
    parser.add_argument(
        "--bond-opacity",
        type=float,
        default=0.24,
        help="Opacity for the background crystal-bond network.",
    )
    args = parser.parse_args()

    viewer = SiliconDiamondViewer(
        cells_per_axis=args.cells,
        initial_mode=args.mode,
        bond_opacity=args.bond_opacity,
    )
    viewer.start()


if __name__ == "__main__":
    main()
