from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from PySide6 import QtWidgets

from vispy import gloo, scene
from vispy.scene import visuals

from pdf_fitting.models.crystallite_shapes import (
    CrystalliteShapeSpec,
    build_orientation_basis,
    shape_dimension_lengths,
)

from .atom_style import (
    COLOR_RANDOM,
    atom_colors,
    atom_diameters,
    element_counts,
)


_ATOM_COLORS = {
    "H": (1.00, 1.00, 1.00, 1.00),
    "C": (0.25, 0.25, 0.25, 1.00),
    "N": (0.15, 0.25, 0.95, 1.00),
    "O": (0.95, 0.10, 0.10, 1.00),
    "F": (0.45, 0.85, 0.25, 1.00),
    "P": (1.00, 0.45, 0.00, 1.00),
    "S": (0.95, 0.85, 0.10, 1.00),
    "Cl": (0.10, 0.85, 0.10, 1.00),
    "Si": (0.90, 0.70, 0.55, 1.00),
    "Fe": (0.85, 0.35, 0.18, 1.00),
    "Co": (0.90, 0.50, 0.60, 1.00),
    "Ni": (0.25, 0.75, 0.25, 1.00),
    "Cu": (0.75, 0.45, 0.20, 1.00),
    "Zn": (0.45, 0.50, 0.70, 1.00),
    "Ca": (0.30, 0.90, 0.10, 1.00),
}


def clean_element_symbol(value: str) -> str:
    text = str(value or "").strip()

    if not text:
        return "X"

    first = text[0].upper()

    if len(text) > 1 and text[1].islower():
        return first + text[1].lower()

    return first


def color_for_element(element: str) -> Tuple[float, float, float, float]:
    return _ATOM_COLORS.get(
        clean_element_symbol(element),
        (0.50, 0.50, 0.50, 1.00),
    )


_ENVELOPE_GL_STATE = dict(
    preset="translucent",
    depth_test=True,
    cull_face=False,
    depth_mask=False,
)


class _EnvelopeMesh(scene.visuals.Mesh):
    """
    Translucent envelope drawn without depth writes.

    VisPy applies a visual's GL state before drawing it and never restores
    it. glClear respects the depth mask, so leaving depth writes off would
    keep the previous frame's depth buffer: after a rotation the atoms fail
    the depth test where old atoms were, and the background shows through
    as "phantom" balls. Depth writes are switched back on after drawing.
    """

    def draw(self):
        super().draw()
        gloo.set_depth_mask(True)


def _rgb_from_color(color) -> Tuple[float, float, float]:
    """'#rrggbb', (r, g, b) in 0..1 or 0..255 -> (r, g, b) in 0..1."""
    if isinstance(color, str):
        text = color.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) != 6:
            raise ValueError(f"Not a colour: {color!r}")
        return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    values = [float(x) for x in list(color)[:3]]
    if max(values) > 1.0:
        values = [x / 255.0 for x in values]
    return tuple(min(1.0, max(0.0, x)) for x in values)


def _feature_edge_segments(
    vertices: np.ndarray,
    faces: np.ndarray,
    angle_deg: float = 30.0,
) -> np.ndarray:
    """
    Line segments (2 points per edge) along the sharp edges of a mesh.

    An edge is sharp when it has one face only, or when its two faces meet
    at more than ``angle_deg``. Coincident vertices are merged first, and
    the face orientation is ignored, so the meshes need no consistent
    winding. Gives the rims of a cylinder and the 12 edges of a prism, and
    nothing for a sphere or an ellipsoid.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.shape[0] == 0 or f.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    scale = max(float(np.ptp(v, axis=0).max()), 1.0e-9)
    key = np.round(v / scale * 1.0e6).astype(np.int64)
    unique_key, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    merged = np.zeros((unique_key.shape[0], 3), dtype=np.float64)
    merged[inverse] = v
    f = inverse[f]

    normals = np.cross(merged[f[:, 1]] - merged[f[:, 0]], merged[f[:, 2]] - merged[f[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1.0e-12 * scale * scale
    f = f[good]
    normals = normals[good] / lengths[good, None]

    edge_faces = {}
    for face_index, (a, b, c) in enumerate(f):
        for p, q in ((a, b), (b, c), (c, a)):
            if p == q:
                continue
            edge_faces.setdefault((min(p, q), max(p, q)), []).append(face_index)

    cos_limit = np.cos(np.radians(angle_deg))
    segments = []
    for (p, q), owners in edge_faces.items():
        if len(owners) == 1:
            sharp = True
        else:
            sharp = any(
                abs(float(np.dot(normals[owners[0]], normals[other]))) < cos_limit
                for other in owners[1:]
            )
        if sharp:
            segments.append(merged[p])
            segments.append(merged[q])
    if not segments:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(segments, dtype=np.float32)


class FiniteCrystallitePreview(QtWidgets.QWidget):
    """
    VisPy preview for a finite crystallite and explicit layer stack.

    Camera fitting is controlled through ``auto_fit`` or ``fit_scene()``.
    Normal atom/table edits therefore remain visually observable instead
    of being hidden by automatic recentering.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.canvas = scene.SceneCanvas(
            keys="interactive",
            bgcolor="#F4F4F4",
            show=False,
        )

        self.view = self.canvas.central_widget.add_view()

        self.view.camera = scene.cameras.TurntableCamera(
            fov=45.0,
            distance=75.0,
            elevation=25.0,
            azimuth=35.0,
        )

        # Shaded spheres sized in Å (scene scaling), as in the unit-cell
        # viewer.
        self.atom_markers = visuals.Markers(
            parent=self.view.scene,
            spherical=True,
            scaling="scene",
            light_ambient=0.6,
        )

        self._atom_color_mode = COLOR_RANDOM
        self._atom_size_scale = 1.0
        self._atom_style_cache_key = None
        self._atom_style_cache = None
        self.last_element_counts = {}

        self.layer_origin_markers = visuals.Markers(
            parent=self.view.scene
        )

        self.layer_label_visual = scene.visuals.Text(
            parent=self.view.scene,
            color="black",
            font_size=12,
            anchor_x="center",
            anchor_y="bottom",
        )

        self.layer_label_visual.visible = False

        self._last_layer_labels = []
        self._last_layer_label_positions = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self._show_parent_unit_cell = True
        self._show_lattice_vectors = True

        self.transition_lines = scene.visuals.Line(
            parent=self.view.scene,
            width=5.0,
            connect="segments",
        )
        self.transition_lines.visible = False

        self.cell_edges = scene.visuals.Line(
            parent=self.view.scene,
            color=(0.08, 0.08, 0.08, 1.0),
            width=2.0,
            connect="segments",
        )
        self.cell_edges.visible = False

        self.lattice_axis_lines = scene.visuals.Line(
            parent=self.view.scene,
            width=3.0,
            connect="segments",
        )
        self.lattice_axis_lines.visible = False

        self.shape_axis_lines = scene.visuals.Line(
            parent=self.view.scene,
            width=4.0,
            connect="segments",
        )
        self.shape_axis_lines.visible = False

        # Envelope: one flat translucent colour (no lighting), drawn after
        # the opaque atoms and without writing depth. Blending a uniform
        # colour does not depend on the triangle order, so the faces of
        # the envelope no longer hide each other or the atoms behind them.
        self.shape_surface = _EnvelopeMesh(
            parent=self.view.scene,
            shading=None,
        )
        self.shape_surface.set_gl_state(**_ENVELOPE_GL_STATE)
        self.shape_surface.order = 10
        self.shape_surface.visible = False

        # Sharp edges of the envelope (cylinder rims, prism edges).
        self.shape_edges = scene.visuals.Line(
            parent=self.view.scene,
            color=(0.0, 0.0, 0.0, 1.0),
            width=2.0,
            connect="segments",
        )
        self.shape_edges.order = 11
        self.shape_edges.visible = False

        self._shape_rgb = (0.15, 0.45, 0.95)
        self._show_shape_edges = True
        self._last_shape_edge_segments = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas.native)

        self._last_atom_positions = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self._last_layer_origins = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self._last_transition_points = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self._last_shape_vertices = np.zeros(
            (0, 3),
            dtype=np.float32,
        )
        self._last_shape_faces = None
        self._has_shape_axes = False

    # -----------------------------------------------------------------
    # Atom style and fast display toggles
    # -----------------------------------------------------------------

    def set_atom_color_mode(
        self,
        mode: str,
    ) -> None:
        self._atom_color_mode = str(mode or COLOR_RANDOM)
        self._atom_style_cache_key = None

    def set_atom_size_scale(
        self,
        scale: float,
    ) -> None:
        self._atom_size_scale = max(0.05, float(scale))
        self._atom_style_cache_key = None

    def set_display(
        self,
        *,
        show_atoms: bool,
        show_shape_surface: bool,
        show_shape_axes: bool,
        shape_opacity: float,
        show_shape_edges: Optional[bool] = None,
    ) -> None:
        """
        Show / hide drawn items without rebuilding anything (instant).
        """
        if show_shape_edges is not None:
            self._show_shape_edges = bool(show_shape_edges)
        self.atom_markers.visible = bool(show_atoms)
        self.shape_axis_lines.visible = bool(show_shape_axes) and self._has_shape_axes
        self._set_shape_opacity(shape_opacity)
        has_shape = self._last_shape_vertices.shape[0] > 0
        self.shape_surface.visible = bool(show_shape_surface) and has_shape
        self.shape_edges.visible = (
            bool(show_shape_surface)
            and self._show_shape_edges
            and self._last_shape_edge_segments.shape[0] > 0
        )
        self.canvas.update()

    def set_shape_edges_enabled(
        self,
        enabled: bool,
    ) -> None:
        """Whether the envelope edges are drawn with the envelope."""
        self._show_shape_edges = bool(enabled)
        self.shape_edges.visible = (
            self._show_shape_edges
            and self.shape_surface.visible
            and self._last_shape_edge_segments.shape[0] > 0
        )
        self.canvas.update()

    def set_shape_color(
        self,
        color,
    ) -> None:
        """Envelope colour: '#rrggbb' or an (r, g, b) tuple."""
        self._shape_rgb = _rgb_from_color(color)
        self._set_shape_opacity(getattr(self, "_shape_alpha", 0.18))
        self.canvas.update()

    def _set_shape_opacity(
        self,
        opacity: float,
    ) -> None:
        self._shape_alpha = max(0.02, min(0.90, float(opacity)))
        faces = getattr(self, "_last_shape_faces", None)
        if faces is None or self._last_shape_vertices.shape[0] == 0:
            return
        color = np.asarray([*self._shape_rgb, self._shape_alpha], dtype=np.float32)
        self.shape_surface.set_data(
            vertices=self._last_shape_vertices,
            faces=faces,
            face_colors=np.tile(color, (faces.shape[0], 1)),
        )

    def set_parent_unit_cell_visible(
        self,
        visible: bool,
    ) -> None:
        self._show_parent_unit_cell = bool(
            visible
        )

        self.cell_edges.visible = bool(
            visible
        )

        self.canvas.update()

    def set_lattice_vectors_visible(
        self,
        visible: bool,
    ) -> None:
        self._show_lattice_vectors = bool(
            visible
        )

        self.lattice_axis_lines.visible = bool(
            visible
        )

        self.canvas.update()

    def set_view_preset(
        self,
        preset: str,
    ) -> None:
        """
        Set standard crystallographic camera orientations.

        Default:
            ac_section

        This is intended for layered structures:
            a horizontal
            c vertical
            looking approximately along b.
        """
        preset = str(
            preset
            or "ac_section"
        ).strip().lower()

        camera = self.view.camera

        if preset == "ac_section":
            camera.azimuth = -90.0
            camera.elevation = 0.0

        elif preset == "bc_section":
            camera.azimuth = 0.0
            camera.elevation = 0.0

        elif preset == "ab_plane":
            camera.azimuth = 0.0
            camera.elevation = 90.0

        elif preset == "stack_axis":
            camera.azimuth = -90.0
            camera.elevation = 0.0

        elif preset == "isometric":
            camera.azimuth = 35.0
            camera.elevation = 25.0

        self.canvas.update()

    def set_custom_view_direction(
        self,
        direction,
        *,
        horizontal_direction=None,
    ) -> None:
        """
        Approximate custom view orientation.

        direction:
            Cartesian viewing direction.

        horizontal_direction:
            Preferred Cartesian horizontal direction.

        The current implementation maps the direction onto TurntableCamera
        azimuth/elevation. It is suitable for inspection and does not alter
        the physical structure.
        """
        direction = np.asarray(
            direction,
            dtype=float,
        )

        norm = float(
            np.linalg.norm(
                direction
            )
        )

        if norm <= 1.0e-12:
            return

        direction = direction / norm

        elevation = np.degrees(
            np.arcsin(
                np.clip(
                    direction[2],
                    -1.0,
                    1.0,
                )
            )
        )

        azimuth = np.degrees(
            np.arctan2(
                direction[1],
                direction[0],
            )
        )

        self.view.camera.azimuth = float(
            azimuth
        )

        self.view.camera.elevation = float(
            elevation
        )

        self.canvas.update()

    def save_screenshot(
        self,
        filename: str,
    ) -> None:
        image = self.canvas.render(
            alpha=True
        )

        # vispy's own PNG writer (imageio is not a dependency).
        from vispy.io import write_png

        write_png(
            filename,
            image,
        )

    def set_orthographic_projection(
        self,
        enabled: bool,
    ) -> None:
        self.view.camera.fov = (
            0.0
            if bool(enabled)
            else 45.0
        )

        self.canvas.update()

    def set_scene(
        self,
        *,
        lattice_matrix: np.ndarray,
        atom_cart: np.ndarray,
        atom_elements: List[str],
        atom_colors: Optional[np.ndarray],
        layer_origins: np.ndarray,
        show_atoms: bool,
        show_layer_origins: bool,
        preview_center: np.ndarray,
        shape_spec: CrystalliteShapeSpec,
        show_shape_surface: bool,
        shape_opacity: float,
        show_shape_axes: bool,
        transition_starts: Optional[np.ndarray] = None,
        transition_ends: Optional[np.ndarray] = None,
        show_transition_vectors: bool = False,
        layer_labels=None,
        show_layer_labels: bool = False,
        layer_label_font_size: int = 12,
        maximum_layer_labels: int = 50,
        auto_fit: bool = False,
    ) -> None:
        lattice_matrix = np.asarray(
            lattice_matrix,
            dtype=np.float32,
        )

        atom_cart = np.asarray(
            atom_cart,
            dtype=np.float32,
        )

        layer_origins = np.asarray(
            layer_origins,
            dtype=np.float32,
        )

        preview_center = np.asarray(
            preview_center,
            dtype=np.float32,
        )

        self._last_atom_positions = atom_cart
        self._last_layer_origins = layer_origins

        self._draw_unit_cell(
            lattice_matrix
        )

        self._draw_lattice_vectors(
            lattice_matrix
        )

        self.cell_edges.visible = bool(
            self._show_parent_unit_cell
        )

        self.lattice_axis_lines.visible = bool(
            self._show_lattice_vectors
        )

        self._draw_atoms(
            atom_cart,
            atom_elements,
            colors=atom_colors,
            visible=show_atoms,
        )

        self._draw_layer_origins(
            layer_origins,
            visible=show_layer_origins,
        )

        self.set_layer_labels(
            layer_origins,
            layer_labels,
            visible=show_layer_labels,
            font_size=layer_label_font_size,
            maximum_labels=maximum_layer_labels,
        )

        self._draw_transition_vectors(
            transition_starts,
            transition_ends,
            visible=show_transition_vectors,
        )

        self._draw_shape_axes(
            lattice_matrix=lattice_matrix,
            center=preview_center,
            shape_spec=shape_spec,
            visible=show_shape_axes,
        )

        self._draw_shape_surface(
            lattice_matrix=lattice_matrix,
            center=preview_center,
            shape_spec=shape_spec,
            visible=show_shape_surface,
            opacity=shape_opacity,
        )

        if auto_fit:
            self.fit_scene()
        else:
            self.canvas.update()

    def clear_scene(self) -> None:
        self.atom_markers.set_data(
            np.zeros((0, 3), dtype=np.float32)
        )

        self.layer_origin_markers.set_data(
            np.zeros((0, 3), dtype=np.float32)
        )

        self.transition_lines.visible = False
        self.shape_surface.visible = False
        self.shape_edges.visible = False
        self.shape_axis_lines.visible = False

        self._last_atom_positions = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self._last_layer_origins = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self._last_transition_points = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self._last_shape_vertices = np.zeros(
            (0, 3),
            dtype=np.float32,
        )
        self._last_shape_edge_segments = np.zeros(
            (0, 3),
            dtype=np.float32,
        )

        self.canvas.update()

    def _draw_atoms(
        self,
        coordinates: np.ndarray,
        elements: List[str],
        *,
        colors: Optional[np.ndarray],
        visible: bool,
    ) -> None:
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 3
            or coordinates.shape[0] == 0
        ):
            self.atom_markers.set_data(
                np.zeros((0, 3), dtype=np.float32)
            )
            self.last_element_counts = {}
            self.atom_markers.visible = bool(visible)
            return

        # Element colours (viewer palette). Mixed / partial sites follow the
        # colour mode: one random realization, blended or majority colour.
        key = (
            id(elements),
            len(elements),
            self._atom_color_mode,
            self._atom_size_scale,
        )
        if key != self._atom_style_cache_key:
            element_rgba, keep, realized = atom_colors(
                elements,
                mode=self._atom_color_mode,
            )
            sizes = atom_diameters(realized, scale=self._atom_size_scale)
            self._atom_style_cache = (element_rgba, keep, realized, sizes)
            self._atom_style_cache_key = key
            self.last_element_counts = element_counts(
                [e for e, k in zip(realized, keep) if k]
            )
        element_rgba, keep, realized, sizes = self._atom_style_cache

        if colors is None:
            face_colors = element_rgba
        else:
            face_colors = np.asarray(
                colors,
                dtype=np.float32,
            )

            valid = (
                face_colors.ndim == 2
                and face_colors.shape[0]
                == coordinates.shape[0]
                and face_colors.shape[1] in (3, 4)
            )

            if not valid:
                face_colors = np.asarray(
                    [
                        color_for_element(element)
                        for element in elements
                    ],
                    dtype=np.float32,
                )

            elif face_colors.shape[1] == 3:
                alpha = np.ones(
                    (face_colors.shape[0], 1),
                    dtype=np.float32,
                )

                face_colors = np.hstack(
                    [face_colors, alpha]
                )

        if keep.shape[0] == coordinates.shape[0] and not np.all(keep):
            coordinates = coordinates[keep]
            face_colors = np.asarray(face_colors)[keep]
            sizes_drawn = sizes[keep]
        else:
            sizes_drawn = sizes

        self.atom_markers.set_data(
            coordinates,
            face_color=face_colors,
            edge_color=(0.0, 0.0, 0.0, 0.0),
            size=sizes_drawn,
            symbol="disc",
            edge_width=0.0,
        )
        self.atom_markers.visible = bool(visible)

    def _draw_layer_origins(
        self,
        origins: np.ndarray,
        *,
        visible: bool,
    ) -> None:
        if (
            not visible
            or origins.ndim != 2
            or origins.shape[1] != 3
            or origins.shape[0] == 0
        ):
            self.layer_origin_markers.set_data(
                np.zeros(
                    (0, 3),
                    dtype=np.float32,
                )
            )
            return

        palette = np.asarray(
            [
                (0.90, 0.15, 0.15, 0.95),
                (0.10, 0.45, 0.90, 0.95),
                (0.15, 0.70, 0.25, 0.95),
                (0.82, 0.35, 0.85, 0.95),
                (0.95, 0.55, 0.10, 0.95),
                (0.10, 0.72, 0.72, 0.95),
            ],
            dtype=np.float32,
        )

        colors = palette[
            np.arange(
                origins.shape[0]
            )
            % palette.shape[0]
        ]

        self.layer_origin_markers.set_data(
            origins,
            face_color=colors,
            edge_color=(0.02, 0.02, 0.02, 1.0),
            size=15.0,
            symbol="diamond",
            edge_width=1.5,
        )

    def set_layer_labels(
        self,
        positions: np.ndarray,
        labels,
        *,
        visible: bool,
        font_size: int = 12,
        maximum_labels: int = 50,
    ) -> None:
        positions = np.asarray(
            positions,
            dtype=np.float32,
        )

        labels = list(
            labels
            or []
        )

        if (
            not visible
            or positions.ndim != 2
            or positions.shape[1] != 3
            or positions.shape[0] == 0
            or not labels
        ):
            # Only hide: this VisPy version rejects an empty position array.
            self.layer_label_visual.visible = False
            self.canvas.update()
            return

        maximum_labels = max(
            1,
            int(
                maximum_labels
            ),
        )

        number = min(
            positions.shape[0],
            len(labels),
            maximum_labels,
        )

        positions = positions[:number]
        labels = labels[:number]

        self._last_layer_labels = list(
            labels
        )

        self._last_layer_label_positions = positions.copy()

        self.layer_label_visual.text = [
            str(label)
            for label in labels
        ]

        self.layer_label_visual.pos = positions

        self.layer_label_visual.font_size = int(
            font_size
        )

        self.layer_label_visual.visible = True

        self.canvas.update()

    def _draw_transition_vectors(
        self,
        starts: Optional[np.ndarray],
        ends: Optional[np.ndarray],
        *,
        visible: bool,
    ) -> None:
        if (
            not visible
            or starts is None
            or ends is None
        ):
            self.transition_lines.visible = False

            self._last_transition_points = np.zeros(
                (0, 3),
                dtype=np.float32,
            )
            return

        starts = np.asarray(
            starts,
            dtype=np.float32,
        )

        ends = np.asarray(
            ends,
            dtype=np.float32,
        )

        valid = (
            starts.ndim == 2
            and ends.ndim == 2
            and starts.shape == ends.shape
            and starts.shape[1] == 3
            and starts.shape[0] > 0
        )

        if not valid:
            self.transition_lines.visible = False

            self._last_transition_points = np.zeros(
                (0, 3),
                dtype=np.float32,
            )
            return

        positions = np.empty(
            (starts.shape[0] * 2, 3),
            dtype=np.float32,
        )

        positions[0::2] = starts
        positions[1::2] = ends

        self.transition_lines.set_data(
            pos=positions,
            color=(1.0, 0.35, 0.02, 1.0),
            width=5.0,
            connect="segments",
        )

        self.transition_lines.visible = True
        self._last_transition_points = positions

    def _draw_unit_cell(
        self,
        matrix: np.ndarray,
    ) -> None:
        a = matrix[0]
        b = matrix[1]
        c = matrix[2]

        zero = np.zeros(
            3,
            dtype=np.float32,
        )

        corners = np.asarray(
            [
                zero,
                a,
                b,
                c,
                a + b,
                a + c,
                b + c,
                a + b + c,
            ],
            dtype=np.float32,
        )

        edges = (
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 4),
            (1, 5),
            (2, 4),
            (2, 6),
            (3, 5),
            (3, 6),
            (4, 7),
            (5, 7),
            (6, 7),
        )

        positions = np.asarray(
            [
                corners[index]
                for edge in edges
                for index in edge
            ],
            dtype=np.float32,
        )

        self.cell_edges.set_data(
            pos=positions,
            color=(0.08, 0.08, 0.08, 1.0),
            width=2.0,
            connect="segments",
        )

        self.cell_edges.visible = True

    def _draw_lattice_vectors(
        self,
        matrix: np.ndarray,
    ) -> None:
        zero = np.zeros(
            3,
            dtype=np.float32,
        )

        positions = np.asarray(
            [
                zero,
                matrix[0],
                zero,
                matrix[1],
                zero,
                matrix[2],
            ],
            dtype=np.float32,
        )

        colors = np.asarray(
            [
                (0.90, 0.10, 0.10, 1.0),
                (0.90, 0.10, 0.10, 1.0),
                (0.10, 0.70, 0.15, 1.0),
                (0.10, 0.70, 0.15, 1.0),
                (0.10, 0.25, 0.95, 1.0),
                (0.10, 0.25, 0.95, 1.0),
            ],
            dtype=np.float32,
        )

        self.lattice_axis_lines.set_data(
            pos=positions,
            color=colors,
            width=3.0,
            connect="segments",
        )

        self.lattice_axis_lines.visible = True

    @staticmethod
    def _shape_geometry(
        lattice_matrix: np.ndarray,
        shape_spec: CrystalliteShapeSpec,
    ):
        e1, e2, e3 = build_orientation_basis(
            lattice_matrix,
            axis_hkl=(
                shape_spec.axis_h,
                shape_spec.axis_k,
                shape_spec.axis_l,
            ),
            base1_hkl=(
                shape_spec.base1_h,
                shape_spec.base1_k,
                shape_spec.base1_l,
            ),
            base2_hkl=(
                shape_spec.base2_h,
                shape_spec.base2_k,
                shape_spec.base2_l,
            ),
        )

        length_1, length_2, length_3 = (
            shape_dimension_lengths(
                lattice_matrix,
                axis_hkl=(
                    shape_spec.axis_h,
                    shape_spec.axis_k,
                    shape_spec.axis_l,
                ),
                base1_hkl=(
                    shape_spec.base1_h,
                    shape_spec.base1_k,
                    shape_spec.base1_l,
                ),
                base2_hkl=(
                    shape_spec.base2_h,
                    shape_spec.base2_k,
                    shape_spec.base2_l,
                ),
            )
        )

        axis1_cells = float(
            getattr(
                shape_spec,
                "axis1_cells",
                shape_spec.diameter_cells,
            )
        )

        axis2_cells = float(
            getattr(
                shape_spec,
                "axis2_cells",
                shape_spec.diameter_cells,
            )
        )

        axis3_cells = float(
            getattr(
                shape_spec,
                "axis3_cells",
                shape_spec.height_cells,
            )
        )

        shape_type = str(
            shape_spec.shape_type
        ).strip().lower()

        if shape_type in {"sphere", "spherical"}:
            axis2_cells = axis1_cells
            axis3_cells = axis1_cells

        elif shape_type in {
            "cylinder",
            "disk",
            "disk-like",
            "disk_like",
        }:
            axis2_cells = axis1_cells

        half_1 = max(
            0.5 * axis1_cells * length_1,
            1.0e-6,
        )

        half_2 = max(
            0.5 * axis2_cells * length_2,
            1.0e-6,
        )

        half_3 = max(
            0.5 * axis3_cells * length_3,
            1.0e-6,
        )

        return (
            shape_type,
            e1,
            e2,
            e3,
            half_1,
            half_2,
            half_3,
        )

    def _draw_shape_axes(
        self,
        *,
        lattice_matrix: np.ndarray,
        center: np.ndarray,
        shape_spec: CrystalliteShapeSpec,
        visible: bool,
    ) -> None:
        self._has_shape_axes = True

        (
            _,
            e1,
            e2,
            e3,
            half_1,
            half_2,
            half_3,
        ) = self._shape_geometry(
            lattice_matrix,
            shape_spec,
        )

        length = max(
            half_1,
            half_2,
            half_3,
            5.0,
        ) * 1.2

        positions = np.asarray(
            [
                center,
                center + length * e1,
                center,
                center + length * e2,
                center,
                center + length * e3,
            ],
            dtype=np.float32,
        )

        colors = np.asarray(
            [
                (0.10, 0.70, 0.15, 1.0),
                (0.10, 0.70, 0.15, 1.0),
                (0.65, 0.10, 0.85, 1.0),
                (0.65, 0.10, 0.85, 1.0),
                (0.95, 0.10, 0.10, 1.0),
                (0.95, 0.10, 0.10, 1.0),
            ],
            dtype=np.float32,
        )

        self.shape_axis_lines.set_data(
            pos=positions,
            color=colors,
            width=4.0,
            connect="segments",
        )

        self.shape_axis_lines.visible = bool(visible)

    def _draw_shape_surface(
        self,
        *,
        lattice_matrix: np.ndarray,
        center: np.ndarray,
        shape_spec: CrystalliteShapeSpec,
        visible: bool,
        opacity: float,
    ) -> None:
        (
            shape_type,
            e1,
            e2,
            e3,
            half_1,
            half_2,
            half_3,
        ) = self._shape_geometry(
            lattice_matrix,
            shape_spec,
        )

        if shape_type in {"sphere", "spherical"}:
            vertices, faces = self._ellipsoid_mesh(
                center=center,
                e1=e1,
                e2=e2,
                e3=e3,
                radius_1=half_1,
                radius_2=half_1,
                radius_3=half_1,
            )

        elif shape_type in {
            "ellipsoid",
            "ellipsoidal",
        }:
            vertices, faces = self._ellipsoid_mesh(
                center=center,
                e1=e1,
                e2=e2,
                e3=e3,
                radius_1=half_1,
                radius_2=half_2,
                radius_3=half_3,
            )

        elif shape_type in {
            "prism",
            "rectangular_prism",
        }:
            vertices, faces = self._prism_mesh(
                center=center,
                e1=e1,
                e2=e2,
                e3=e3,
                half_1=half_1,
                half_2=half_2,
                half_3=half_3,
            )

        else:
            vertices, faces = self._cylinder_mesh(
                center=center,
                e1=e1,
                e2=e2,
                e3=e3,
                radius_1=half_1,
                radius_2=half_2,
                half_height=half_3,
            )

        # The envelope vertices are kept even when the surface is hidden,
        # so that fit_scene() always frames the whole crystallite.
        self._last_shape_vertices = np.asarray(
            vertices,
            dtype=np.float32,
        )
        self._last_shape_faces = np.asarray(
            faces,
            dtype=np.uint32,
        )

        self._set_shape_opacity(opacity)
        self.shape_surface.set_gl_state(**_ENVELOPE_GL_STATE)
        self.shape_surface.visible = bool(visible)

        self._last_shape_edge_segments = _feature_edge_segments(
            self._last_shape_vertices,
            self._last_shape_faces,
        )
        if self._last_shape_edge_segments.shape[0] > 0:
            self.shape_edges.set_data(
                pos=self._last_shape_edge_segments,
                color=(0.0, 0.0, 0.0, 1.0),
                width=2.0,
                connect="segments",
            )
        self.shape_edges.visible = (
            bool(visible)
            and self._show_shape_edges
            and self._last_shape_edge_segments.shape[0] > 0
        )

    @staticmethod
    def _ellipsoid_mesh(
        *,
        center,
        e1,
        e2,
        e3,
        radius_1,
        radius_2,
        radius_3,
        n_theta=40,
        n_phi=20,
    ):
        theta = np.linspace(
            0.0,
            2.0 * np.pi,
            n_theta,
            endpoint=False,
        )

        phi = np.linspace(
            0.0,
            np.pi,
            n_phi,
        )

        vertices = []

        for phi_value in phi:
            for theta_value in theta:
                vertices.append(
                    center
                    + radius_1
                    * np.sin(phi_value)
                    * np.cos(theta_value)
                    * e1
                    + radius_2
                    * np.sin(phi_value)
                    * np.sin(theta_value)
                    * e2
                    + radius_3
                    * np.cos(phi_value)
                    * e3
                )

        faces = []

        for ip in range(n_phi - 1):
            for it in range(n_theta):
                next_it = (it + 1) % n_theta

                a = ip * n_theta + it
                b = ip * n_theta + next_it
                c = (ip + 1) * n_theta + it
                d = (ip + 1) * n_theta + next_it

                faces.append((a, c, b))
                faces.append((b, c, d))

        return (
            np.asarray(vertices, dtype=np.float32),
            np.asarray(faces, dtype=np.uint32),
        )

    @staticmethod
    def _prism_mesh(
        *,
        center,
        e1,
        e2,
        e3,
        half_1,
        half_2,
        half_3,
    ):
        vertices = np.asarray(
            [
                center - half_1 * e1 - half_2 * e2 - half_3 * e3,
                center + half_1 * e1 - half_2 * e2 - half_3 * e3,
                center + half_1 * e1 + half_2 * e2 - half_3 * e3,
                center - half_1 * e1 + half_2 * e2 - half_3 * e3,
                center - half_1 * e1 - half_2 * e2 + half_3 * e3,
                center + half_1 * e1 - half_2 * e2 + half_3 * e3,
                center + half_1 * e1 + half_2 * e2 + half_3 * e3,
                center - half_1 * e1 + half_2 * e2 + half_3 * e3,
            ],
            dtype=np.float32,
        )

        faces = np.asarray(
            [
                (0, 2, 1),
                (0, 3, 2),
                (4, 5, 6),
                (4, 6, 7),
                (0, 1, 5),
                (0, 5, 4),
                (1, 2, 6),
                (1, 6, 5),
                (2, 3, 7),
                (2, 7, 6),
                (3, 0, 4),
                (3, 4, 7),
            ],
            dtype=np.uint32,
        )

        return vertices, faces

    @staticmethod
    def _cylinder_mesh(
        *,
        center,
        e1,
        e2,
        e3,
        radius_1,
        radius_2,
        half_height,
        n_segments=48,
    ):
        theta = np.linspace(
            0.0,
            2.0 * np.pi,
            n_segments,
            endpoint=False,
        )

        vertices = []

        for z_sign in (-1.0, 1.0):
            for theta_value in theta:
                vertices.append(
                    center
                    + z_sign * half_height * e3
                    + radius_1 * np.cos(theta_value) * e1
                    + radius_2 * np.sin(theta_value) * e2
                )

        vertices.append(
            center - half_height * e3
        )
        bottom_center = len(vertices) - 1

        vertices.append(
            center + half_height * e3
        )
        top_center = len(vertices) - 1

        faces = []

        for index in range(n_segments):
            next_index = (
                index + 1
            ) % n_segments

            bottom_a = index
            bottom_b = next_index
            top_a = n_segments + index
            top_b = n_segments + next_index

            faces.append(
                (bottom_a, top_a, bottom_b)
            )
            faces.append(
                (bottom_b, top_a, top_b)
            )

            faces.append(
                (
                    bottom_center,
                    bottom_b,
                    bottom_a,
                )
            )

            faces.append(
                (
                    top_center,
                    top_a,
                    top_b,
                )
            )

        return (
            np.asarray(vertices, dtype=np.float32),
            np.asarray(faces, dtype=np.uint32),
        )

    def fit_scene(
        self,
        margin: float = 1.15,
    ) -> None:
        """
        Center the camera on everything drawn and zoom out so the whole
        crystallite (atoms, layer origins and shape envelope) is visible.

        VisPy's TurntableCamera zooms through ``scale_factor`` (the visible
        extent along the shorter canvas side). In orthographic mode
        (fov = 0) ``distance`` has no effect at all, so the fit must set
        ``scale_factor``; ``distance`` is reset to None so perspective mode
        derives the matching distance from the same scale factor.
        """
        all_points = []

        for points in (
            self._last_atom_positions,
            self._last_layer_origins,
            self._last_transition_points,
            self._last_shape_vertices,
        ):
            if (
                points.ndim == 2
                and points.shape[0] > 0
                and points.shape[1] == 3
            ):
                all_points.append(points)

        if not all_points:
            return

        points = np.vstack(all_points)

        lower = np.min(
            points,
            axis=0,
        )

        upper = np.max(
            points,
            axis=0,
        )

        center = 0.5 * (
            lower + upper
        )

        # Bounding-sphere radius: the view must contain the object for any
        # camera orientation, not only the current one.
        radius = max(
            float(
                np.max(
                    np.linalg.norm(
                        points - center[None, :],
                        axis=1,
                    )
                )
            ),
            2.5,
        )

        camera = self.view.camera

        # Perspective projection enlarges the near half of the object, so
        # give it a little more room than the orthographic view.
        if float(camera.fov) > 0.0:
            margin = float(margin) * 1.25

        camera.center = tuple(
            float(value)
            for value in center
        )
        camera.distance = None
        camera.scale_factor = (
            2.0 * radius * float(margin)
        )

        self.canvas.update()