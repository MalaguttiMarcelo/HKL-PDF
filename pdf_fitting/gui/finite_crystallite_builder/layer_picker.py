"""
Layer picker: select the atoms of each stacking layer with the mouse.

The source structure (the full CIF) is shown in 3D. The user selects atoms
(single atoms, a whole slab, a bonded network or a Ctrl+drag box), stores
each selection as a named layer type, and sends the layer types back to the
finite-crystallite builder. The structure itself is never modified: a layer
type is a list of source-site indices.

"Bonded layer -> orthogonal cell" finds the covalently bonded layers
automatically and sends one of them to the builder as an orthogonal layer
cell (alpha = beta = gamma = 90, used only by the stacking model), or exports
that cell as a CIF (see models/layer_cell.py).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from vispy import scene
from vispy.scene import visuals

from pdf_fitting.models.layer_stacking import (
    LayerTypeDefinition,
    layer_basis,
    normalize_layer_types,
)

from .renderer import (
    clean_element_symbol,
)

from .atom_style import (
    element_rgba,
    legend_html,
    parse_species,
    sector_sphere_mesh,
)

from pdf_fitting.gui.structure_studio.chemistry import display_radius


# Covalent radii (Cordero et al. 2008), Angstrom. Unknown elements: 1.2 A.
_COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
    "Li": 1.28, "Na": 1.66, "K": 2.03, "Mg": 1.41, "Ca": 1.76, "Al": 1.21,
    "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26,
    "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "Se": 1.20,
    "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Ag": 1.45, "Cd": 1.44, "Sn": 1.39,
    "Sb": 1.39, "Te": 1.38, "W": 1.62, "Pt": 1.36, "Au": 1.36, "Pb": 1.46,
    "Bi": 1.48,
}

_BOND_TOLERANCE = 0.45

# Distinct colours for layer types (RGB 0..1).
_LAYER_PALETTE = (
    (0.90, 0.30, 0.30),
    (0.25, 0.50, 0.90),
    (0.25, 0.70, 0.35),
    (0.75, 0.35, 0.80),
    (0.95, 0.60, 0.15),
    (0.15, 0.70, 0.70),
    (0.55, 0.40, 0.20),
    (0.50, 0.50, 0.50),
)

_SELECTED_COLOR = (1.0, 0.80, 0.0, 1.0)

MODE_ATOM = "atom"
MODE_SLAB = "slab"
MODE_NETWORK = "network"


def layer_color(index: int):
    return _LAYER_PALETTE[int(index) % len(_LAYER_PALETTE)]


class LayerPickerDialog(QtWidgets.QDialog):
    """
    Pick the atoms of each layer type from the source structure.

    layersAccepted(list_of_layer_type_dicts, build_parent_sequence)
    layerCellAccepted(layer_cell_dict, build_parent_sequence)
    """

    layersAccepted = QtCore.Signal(list, bool)
    layerCellAccepted = QtCore.Signal(dict, bool)

    def __init__(
        self,
        parent=None,
        *,
        structure,
        layer_types: Optional[List[Any]] = None,
        layer_cell: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(parent)

        from pdf_fitting.models.layer_cell import normalize_layer_cell

        self._initial_layer_cell = normalize_layer_cell(layer_cell or {})
        self._bonded_layers: List[Dict[str, Any]] = []

        self.setWindowTitle("Pick stacking layers")
        self.setWindowFlags(
            self.windowFlags()
            | Qt.Window
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
        )
        self.resize(1300, 820)

        self.structure = structure

        self._lattice = np.asarray(structure.lattice.matrix, dtype=float)
        self._vector_a, self._vector_b, self._normal = layer_basis(self._lattice)

        # Same convention as the stacking backends: in-plane fractional
        # coordinates wrapped into the cell, c left as written in the CIF.
        fractional = np.asarray(structure.frac_coords, dtype=float).copy()
        fractional[:, 0] %= 1.0
        fractional[:, 1] %= 1.0
        self._fractional = fractional
        self._cart = fractional @ self._lattice

        self._elements = [
            clean_element_symbol(site_element(site))
            for site in structure.sites
        ]

        # Every component of each site (mixed / partial sites have several).
        self._components = [
            parse_species(str(site.species))
            for site in structure.sites
        ]
        self._mixed = np.asarray(
            [
                len(c) > 1 or sum(o for _e, o in c) < 0.999
                for c in self._components
            ],
            dtype=bool,
        )
        major_color = []
        for components in self._components:
            weights = np.asarray([o for _e, o in components], dtype=float)
            colors = np.asarray([element_rgba(e) for e, _o in components], dtype=np.float32)
            total = max(float(weights.sum()), 1.0)
            blended = (weights / total) @ colors[:, :3] + max(0.0, 1.0 - weights.sum() / total) * 0.82
            major_color.append((*blended, 1.0))
        # Pure sites: their element colour; mixed sites (images only): blend.
        self._site_rgba = np.asarray(major_color, dtype=np.float32)
        self._site_diameter = np.asarray(
            [2.0 * display_radius(e) for e in self._elements],
            dtype=np.float32,
        )

        self._labels = [
            str(getattr(site, "label", "") or f"{self._elements[i]}{i + 1}")
            for i, site in enumerate(structure.sites)
        ]

        self._period = float(np.dot(self._lattice[2], self._normal))
        self._heights = self._cart @ self._normal

        self._selected = np.zeros(len(self._elements), dtype=bool)

        self._layer_types: List[LayerTypeDefinition] = normalize_layer_types(
            layer_types or []
        )

        self._bond_neighbors: Optional[List[np.ndarray]] = None

        self._display_positions = np.zeros((0, 3), dtype=np.float32)
        self._display_sites = np.zeros(0, dtype=np.int64)
        self._display_ghost = np.zeros(0, dtype=bool)

        self._press_position = None
        self._press_modifiers = None
        self._dragging_box = False

        self._build_ui()
        self._rebuild_display_atoms()
        self._refresh_layer_table()
        self._refresh_colors()
        self._update_selection_label()

        self.set_view("ac")
        QtCore.QTimer.singleShot(0, self.fit_view)

        if self._initial_layer_cell:
            QtCore.QTimer.singleShot(0, self._show_initial_layer_cell)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        splitter = QtWidgets.QSplitter(Qt.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        # ---------------------------------------------------- 3D view
        view_panel = QtWidgets.QWidget()
        view_layout = QtWidgets.QVBoxLayout(view_panel)
        view_layout.setContentsMargins(0, 0, 0, 0)
        view_layout.setSpacing(4)

        self.canvas = scene.SceneCanvas(
            keys="interactive",
            bgcolor="#F4F4F4",
            show=False,
        )
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(
            fov=0.0,
            elevation=0.0,
            azimuth=-90.0,
        )

        self.cell_lines = scene.visuals.Line(
            parent=self.view.scene,
            color=(0.1, 0.1, 0.1, 1.0),
            width=1.5,
            connect="segments",
        )
        self.axis_lines = scene.visuals.Line(
            parent=self.view.scene,
            width=3.0,
            connect="segments",
        )
        # Atoms as shaded spheres in element colours (unit-cell viewer
        # palette), sized in Å.
        self.atom_markers = visuals.Markers(
            parent=self.view.scene,
            spherical=True,
            scaling="scene",
            light_ambient=0.6,
        )
        # Mixed / partial sites of the cell: VESTA-style split spheres.
        self.mixed_mesh = scene.visuals.Mesh(
            parent=self.view.scene,
            shading="smooth",
        )
        self.mixed_mesh.visible = False
        try:
            filt = self.mixed_mesh.shading_filter
            filt.ambient_light = (1.0, 1.0, 1.0, 0.55)
            filt.diffuse_light = (1.0, 1.0, 1.0, 0.6)
            filt.specular_light = (1.0, 1.0, 1.0, 0.25)
        except Exception:  # noqa: BLE001 - older vispy
            pass
        # Bonds: two-coloured sticks (each half in its atom's colour).
        self.bond_lines = scene.visuals.Line(
            parent=self.view.scene,
            width=3.0,
            connect="segments",
            antialias=True,
        )
        self.bond_lines.visible = False

        # Faded periodic images: translucent and drawn after the cell, so a
        # ghost in front only blends over a cell atom. They write depth like
        # everything else: switching depth writes off leaked into the next
        # frame (the depth buffer was not cleared -> white patches).
        self.ghost_markers = visuals.Markers(
            parent=self.view.scene,
            spherical=True,
            scaling="scene",
            light_ambient=0.6,
        )
        self.ghost_markers.set_gl_state("translucent", depth_test=True, depth_mask=True)
        self.ghost_markers.order = 1
        # Rings: layer membership (layer colour) and selection (yellow),
        # always on top.
        self.ring_markers = visuals.Markers(
            parent=self.view.scene,
            scaling="scene",
        )
        # depth_mask=True restores the mask switched off by the ghosts, so
        # the depth buffer is cleared at the next frame.
        self.ring_markers.set_gl_state("translucent", depth_test=False, depth_mask=True)
        self.ring_markers.order = 2
        for visual in (self.atom_markers, self.mixed_mesh, self.cell_lines, self.axis_lines, self.bond_lines):
            visual.set_gl_state("translucent", depth_test=True, depth_mask=True)
            visual.order = 0

        # Rubber band in canvas pixels (drawn on top of the scene).
        self.box_line = scene.visuals.Line(
            parent=self.canvas.scene,
            color=(0.10, 0.35, 0.85, 1.0),
            width=1.5,
            connect="strip",
        )
        self.box_line.visible = False

        self.canvas.events.mouse_press.connect(self._on_mouse_press)
        self.canvas.events.mouse_move.connect(self._on_mouse_move)
        self.canvas.events.mouse_release.connect(self._on_mouse_release)

        view_layout.addWidget(self.canvas.native, 1)

        view_buttons = QtWidgets.QHBoxLayout()
        view_buttons.setContentsMargins(6, 0, 6, 6)

        for text, preset in (
            ("View along b (a–c)", "ac"),
            ("View along a (b–c)", "bc"),
            ("View down c* (a–b)", "ab"),
            ("Isometric", "iso"),
        ):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(
                lambda _checked=False, value=preset: self.set_view(value)
            )
            view_buttons.addWidget(button)

        button_fit = QtWidgets.QPushButton("Fit")
        button_fit.clicked.connect(self.fit_view)
        view_buttons.addWidget(button_fit)

        view_buttons.addStretch(1)
        view_layout.addLayout(view_buttons)

        # Display options: boundary atoms, ghost atoms, bonds.
        options_row = QtWidgets.QHBoxLayout()
        options_row.setContentsMargins(6, 0, 6, 6)

        self.chk_boundary = QtWidgets.QCheckBox("Boundary atoms")
        self.chk_boundary.setToolTip(
            "Repeat atoms lying on a cell face, edge or corner on the opposite "
            "side of the cell (as in VESTA). They are the same atoms: clicking "
            "one selects its site."
        )
        self.chk_boundary.setChecked(True)
        self.chk_boundary.toggled.connect(self._on_neighbors_toggled)
        options_row.addWidget(self.chk_boundary)

        self.chk_neighbors = QtWidgets.QCheckBox("Ghost atoms (neighbouring cells)")
        self.chk_neighbors.setToolTip(
            "Draw faded periodic images of the 26 neighbouring cells. Clicking "
            "an image selects the corresponding atom of the cell."
        )
        self.chk_neighbors.setChecked(False)
        self.chk_neighbors.toggled.connect(self._on_neighbors_toggled)
        options_row.addWidget(self.chk_neighbors)

        self.chk_bonds = QtWidgets.QCheckBox("Bonds")
        self.chk_bonds.setToolTip(
            "Draw bonds between atoms closer than the sum of their covalent "
            "radii plus the tolerance. The same rule is used by the 'Bonded "
            "network' selection."
        )
        self.chk_bonds.setChecked(True)
        self.chk_bonds.toggled.connect(self._on_bonds_changed)
        options_row.addWidget(self.chk_bonds)

        options_row.addWidget(QtWidgets.QLabel("tolerance"))
        self.spin_bond_tolerance = QtWidgets.QDoubleSpinBox()
        self.spin_bond_tolerance.setRange(0.0, 2.0)
        self.spin_bond_tolerance.setDecimals(2)
        self.spin_bond_tolerance.setSingleStep(0.05)
        self.spin_bond_tolerance.setValue(_BOND_TOLERANCE)
        self.spin_bond_tolerance.setSuffix(" Å")
        self.spin_bond_tolerance.valueChanged.connect(self._on_bonds_changed)
        options_row.addWidget(self.spin_bond_tolerance)
        options_row.addStretch(1)

        view_layout.addLayout(options_row)

        hint = QtWidgets.QLabel(
            "<b>Click</b> an atom to select (mode on the right). "
            "<b>Shift+click</b> adds, <b>Ctrl+click</b> removes, "
            "<b>Ctrl+drag</b> draws a box that adds atoms. "
            "Drag to rotate, Shift+drag to pan, wheel to zoom."
        )
        hint.setWordWrap(True)
        hint.setContentsMargins(8, 0, 8, 8)
        view_layout.addWidget(hint)

        splitter.addWidget(view_panel)

        # ---------------------------------------------------- side panel
        side = QtWidgets.QWidget()
        side.setMinimumWidth(430)
        side_layout = QtWidgets.QVBoxLayout(side)
        side_layout.setContentsMargins(8, 8, 8, 8)

        # Selection
        selection_group = QtWidgets.QGroupBox("1. Select atoms")
        selection_form = QtWidgets.QFormLayout(selection_group)

        self.combo_mode = QtWidgets.QComboBox()
        self.combo_mode.addItem("Bonded network (whole covalent layer)", MODE_NETWORK)
        self.combo_mode.addItem("Slab at the clicked height", MODE_SLAB)
        self.combo_mode.addItem("Single atom", MODE_ATOM)
        self.combo_mode.setToolTip(
            "Bonded network: every atom bonded, directly or through other "
            "atoms (including periodic images), to the clicked atom. Best "
            "for covalent sheets (COFs, graphite).\n"
            "Slab: every atom whose height along the layer normal is "
            "within the tolerance of the clicked atom.\n"
            "Single atom: only the clicked atom."
        )
        selection_form.addRow("Click selects:", self.combo_mode)

        self.spin_slab_tolerance = QtWidgets.QDoubleSpinBox()
        self.spin_slab_tolerance.setRange(0.01, 50.0)
        self.spin_slab_tolerance.setDecimals(2)
        self.spin_slab_tolerance.setSingleStep(0.1)
        self.spin_slab_tolerance.setValue(1.0)
        self.spin_slab_tolerance.setSuffix(" Å")
        self.spin_slab_tolerance.setToolTip(
            "Half thickness of the slab, along the layer normal."
        )
        selection_form.addRow("Slab half thickness:", self.spin_slab_tolerance)

        selection_buttons = QtWidgets.QHBoxLayout()
        for text, slot in (
            ("All", self._select_all),
            ("None", self._select_none),
            ("Invert", self._select_invert),
            ("Unassigned", self._select_unassigned),
        ):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            selection_buttons.addWidget(button)
        selection_form.addRow(selection_buttons)

        self.label_selection = QtWidgets.QLabel()
        self.label_selection.setWordWrap(True)
        selection_form.addRow(self.label_selection)

        self.label_legend = QtWidgets.QLabel()
        self.label_legend.setWordWrap(True)
        self.label_legend.setTextFormat(Qt.RichText)
        selection_form.addRow("Colours:", self.label_legend)

        side_layout.addWidget(selection_group)

        # Layers
        layers_group = QtWidgets.QGroupBox("2. Store the selection as layers")
        layers_layout = QtWidgets.QVBoxLayout(layers_group)

        self.table_layers = QtWidgets.QTableWidget(0, 4)
        self.table_layers.setHorizontalHeaderLabels(
            ["Layer", "Atoms", "Composition", "Mid-plane"]
        )
        self.table_layers.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )
        self.table_layers.horizontalHeader().setStretchLastSection(True)
        self.table_layers.verticalHeader().setVisible(False)
        self.table_layers.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.table_layers.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self.table_layers.setToolTip(
            "Double-click a name to rename the layer. Mid-plane: height of "
            "the layer centre along the normal, in Å and as a fraction of c."
        )
        self.table_layers.itemChanged.connect(self._on_layer_item_changed)
        layers_layout.addWidget(self.table_layers, 1)

        layer_buttons = QtWidgets.QGridLayout()

        self.btn_add_layer = QtWidgets.QPushButton("Add selection as new layer")
        self.btn_add_layer.clicked.connect(self._add_layer_from_selection)

        self.btn_replace_layer = QtWidgets.QPushButton("Replace atoms of layer")
        self.btn_replace_layer.setToolTip(
            "Replace the atoms of the highlighted layer by the current "
            "selection."
        )
        self.btn_replace_layer.clicked.connect(self._replace_layer_atoms)

        self.btn_show_layer = QtWidgets.QPushButton("Select atoms of layer")
        self.btn_show_layer.clicked.connect(self._select_layer_atoms)

        self.btn_remove_layer = QtWidgets.QPushButton("Remove layer")
        self.btn_remove_layer.clicked.connect(self._remove_layer)

        layer_buttons.addWidget(self.btn_add_layer, 0, 0, 1, 2)
        layer_buttons.addWidget(self.btn_replace_layer, 1, 0)
        layer_buttons.addWidget(self.btn_show_layer, 1, 1)
        layer_buttons.addWidget(self.btn_remove_layer, 2, 0)

        self.btn_auto_detect = QtWidgets.QPushButton("Auto-detect layers")
        self.btn_auto_detect.setToolTip(
            "Split the cell into layers at every gap along the layer normal "
            "larger than the threshold. Replaces the current layer list."
        )
        self.btn_auto_detect.clicked.connect(self._auto_detect_layers)
        layer_buttons.addWidget(self.btn_auto_detect, 2, 1)

        self.spin_gap = QtWidgets.QDoubleSpinBox()
        self.spin_gap.setRange(0.1, 50.0)
        self.spin_gap.setDecimals(2)
        self.spin_gap.setSingleStep(0.1)
        self.spin_gap.setValue(1.5)
        self.spin_gap.setSuffix(" Å")
        gap_row = QtWidgets.QHBoxLayout()
        gap_row.addWidget(QtWidgets.QLabel("Auto-detect: gap ≥"))
        gap_row.addWidget(self.spin_gap)
        gap_row.addStretch(1)

        layers_layout.addLayout(layer_buttons)
        layers_layout.addLayout(gap_row)

        self.label_coverage = QtWidgets.QLabel()
        self.label_coverage.setWordWrap(True)
        layers_layout.addWidget(self.label_coverage)

        side_layout.addWidget(layers_group, 1)

        # Orthogonal layer cell
        cell_group = QtWidgets.QGroupBox("Bonded layer → orthogonal cell (stacking)")
        cell_group.setToolTip(
            "Find the covalently bonded layers automatically and use one of "
            "them, in an orthogonal cell (x || a, z || a × b, "
            "alpha = beta = gamma = 90), as the stacked layer. The structure "
            "file is not changed: the new cell is only used by the stacking "
            "model. The layer can also be exported as a CIF (e.g. for a bulk "
            "phase)."
        )
        cell_form = QtWidgets.QFormLayout(cell_group)

        detect_row = QtWidgets.QHBoxLayout()
        self.spin_cell_bond_factor = QtWidgets.QDoubleSpinBox()
        self.spin_cell_bond_factor.setRange(0.8, 2.0)
        self.spin_cell_bond_factor.setDecimals(2)
        self.spin_cell_bond_factor.setSingleStep(0.05)
        self.spin_cell_bond_factor.setValue(1.20)
        self.spin_cell_bond_factor.setPrefix("× ")
        self.spin_cell_bond_factor.setToolTip(
            "Bond if d < factor × (r_cov,i + r_cov,j), periodic images "
            "included. Each connected component is one layer."
        )
        self.btn_detect_bonded = QtWidgets.QPushButton("Detect bonded layers")
        self.btn_detect_bonded.clicked.connect(self._detect_bonded_layers)
        detect_row.addWidget(QtWidgets.QLabel("Bond tolerance"))
        detect_row.addWidget(self.spin_cell_bond_factor)
        detect_row.addWidget(self.btn_detect_bonded, 1)
        cell_form.addRow(detect_row)

        self.combo_bonded_layer = QtWidgets.QComboBox()
        self.combo_bonded_layer.setToolTip(
            "Detected layers, lowest first along the layer normal. The atoms "
            "of the chosen layer are selected in the view."
        )
        self.combo_bonded_layer.currentIndexChanged.connect(self._on_bonded_layer_changed)
        cell_form.addRow("Layer:", self.combo_bonded_layer)

        padding_row = QtWidgets.QHBoxLayout()
        self.spin_cell_padding = QtWidgets.QDoubleSpinBox()
        self.spin_cell_padding.setRange(0.0, 100.0)
        self.spin_cell_padding.setDecimals(3)
        self.spin_cell_padding.setSingleStep(0.1)
        self.spin_cell_padding.setSuffix(" Å")
        self.spin_cell_padding.setToolTip(
            "Added to c' (half below, half above the layer): "
            "c' = layer thickness + padding."
        )
        self.spin_cell_padding.valueChanged.connect(self._update_cell_label)
        self.btn_bulk_padding = QtWidgets.QPushButton("c′ = interlayer spacing")
        self.btn_bulk_padding.setToolTip(
            "Set the padding so that c' equals the interlayer spacing of the "
            "parent cell (component of c normal to the layers). Useful for a "
            "bulk CIF (eclipsed stacking of the orthogonal cell)."
        )
        self.btn_bulk_padding.clicked.connect(self._set_bulk_padding)
        padding_row.addWidget(self.spin_cell_padding)
        padding_row.addWidget(self.btn_bulk_padding)
        cell_form.addRow("Padding:", padding_row)

        self.label_cell = QtWidgets.QLabel("Press 'Detect bonded layers'.")
        self.label_cell.setWordWrap(True)
        self.label_cell.setTextFormat(Qt.RichText)
        cell_form.addRow(self.label_cell)

        cell_buttons = QtWidgets.QHBoxLayout()
        self.btn_use_cell = QtWidgets.QPushButton("Use as stacking layer")
        self.btn_use_cell.setToolTip(
            "Stack this layer in its orthogonal cell. The crystallite "
            "orientation and the stacking vectors then refer to the new "
            "a', b', c'. With 'Start from the parent cell' the stacking "
            "vector reproduces the parent crystal."
        )
        self.btn_use_cell.clicked.connect(self._accept_layer_cell)
        self.btn_export_cell = QtWidgets.QPushButton("Export as CIF…")
        self.btn_export_cell.setToolTip(
            "Write the layer in its orthogonal cell to a new CIF (the "
            "structure file is not changed). Load it as the structure of a "
            "phase to use it as a bulk model."
        )
        self.btn_export_cell.clicked.connect(self._export_layer_cell)
        cell_buttons.addWidget(self.btn_use_cell, 1)
        cell_buttons.addWidget(self.btn_export_cell)
        cell_form.addRow(cell_buttons)

        side_layout.addWidget(cell_group)
        self._update_cell_buttons()

        # Plug in
        use_group = QtWidgets.QGroupBox("3. Use the layers in the builder")
        use_layout = QtWidgets.QVBoxLayout(use_group)

        self.chk_build_sequence = QtWidgets.QCheckBox(
            "Start from the parent cell (build the stacking from the layers)"
        )
        self.chk_build_sequence.setChecked(True)
        self.chk_build_sequence.setToolTip(
            "Order the layers by height and set the stacking vectors between "
            "consecutive layers so that the model reproduces the parent "
            "cell. The vectors can then be refined. For the A/B model the "
            "first two layers become states A and B; for the generic Markov "
            "model every layer becomes a state."
        )
        use_layout.addWidget(self.chk_build_sequence)

        footer = QtWidgets.QHBoxLayout()
        self.btn_use = QtWidgets.QPushButton("Use in builder")
        self.btn_use.setDefault(True)
        self.btn_use.setMinimumHeight(36)
        self.btn_use.clicked.connect(self._accept_layers)
        button_close = QtWidgets.QPushButton("Close")
        button_close.setMinimumHeight(36)
        button_close.clicked.connect(self.reject)
        footer.addWidget(self.btn_use, 1)
        footer.addWidget(button_close)
        use_layout.addLayout(footer)

        side_layout.addWidget(use_group)

        splitter.addWidget(side)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([880, 420])

    # ----------------------------------------------------------- display

    def _boundary_shifts(self, frac: np.ndarray, tol: float = 1.0e-3) -> List[tuple]:
        """
        Lattice shifts copying an atom on a cell face / edge / corner onto
        the opposite side(s): coordinate 0 -> also 1, coordinate 1 -> also 0.
        """
        options = []
        for value in frac:
            nearest = round(float(value))
            choices = [0]
            if abs(float(value) - nearest) < tol:
                if nearest == 0:
                    choices.append(1)
                elif nearest == 1:
                    choices.append(-1)
            options.append(choices)
        return [
            (i, j, k)
            for i in options[0]
            for j in options[1]
            for k in options[2]
            if (i, j, k) != (0, 0, 0)
        ]

    def _rebuild_display_atoms(self) -> None:
        positions = [self._cart]
        sites = [np.arange(len(self._elements))]
        ghost = [np.zeros(len(self._elements), dtype=bool)]

        def add(site_indices, shift, is_ghost):
            translation = np.asarray(shift, dtype=float) @ self._lattice
            positions.append(self._cart[site_indices] + translation[None, :])
            sites.append(np.asarray(site_indices, dtype=np.int64))
            ghost.append(np.full(len(site_indices), bool(is_ghost)))

        # Boundary atoms (solid, part of the cell drawing).
        if self.chk_boundary.isChecked():
            for site in range(len(self._elements)):
                for shift in self._boundary_shifts(self._fractional[site]):
                    add([site], shift, False)

        # Ghost atoms: the 26 neighbouring cells, without repeating atoms
        # already drawn as boundary atoms.
        if self.chk_neighbors.isChecked():
            drawn = {
                tuple(np.round(row, 3))
                for row in np.vstack(positions)
            }
            for shift in [
                (i, j, k)
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
                for k in (-1, 0, 1)
                if (i, j, k) != (0, 0, 0)
            ]:
                translation = np.asarray(shift, dtype=float) @ self._lattice
                moved = self._cart + translation[None, :]
                keep = [
                    index
                    for index, row in enumerate(moved)
                    if tuple(np.round(row, 3)) not in drawn
                ]
                if keep:
                    add(keep, shift, True)

        self._display_positions = np.vstack(positions).astype(np.float32)
        self._display_sites = np.concatenate(sites).astype(np.int64)
        self._display_ghost = np.concatenate(ghost)

        self._build_bonds()

        # Split spheres for mixed sites of the cell (images use the blend).
        mixed_rows = np.flatnonzero(
            self._mixed[self._display_sites] & ~self._display_ghost
        )
        if mixed_rows.size:
            sites_mixed = self._display_sites[mixed_rows]
            vertices, faces, vertex_colors = sector_sphere_mesh(
                self._display_positions[mixed_rows],
                0.5 * self._site_diameter[sites_mixed],
                [self._components[int(i)] for i in sites_mixed],
            )
            self.mixed_mesh.set_data(
                vertices=vertices,
                faces=faces,
                vertex_colors=vertex_colors,
            )
            self.mixed_mesh.visible = True
        else:
            self.mixed_mesh.visible = False

        self._draw_cell()

    def _covalent_radius(self, site: int) -> float:
        return float(_COVALENT_RADII.get(self._elements[int(site)], 1.2))

    def _build_bonds(self) -> None:
        """Two-coloured bond segments between the drawn atoms."""
        if not self.chk_bonds.isChecked() or self._display_positions.shape[0] < 2:
            self.bond_lines.visible = False
            return

        from scipy.spatial import cKDTree

        tolerance = float(self.spin_bond_tolerance.value())
        radii = np.asarray(
            [self._covalent_radius(i) for i in range(len(self._elements))],
            dtype=float,
        )[self._display_sites]

        positions = self._display_positions.astype(float)
        cutoff = 2.0 * float(np.max(radii)) + tolerance
        pairs = cKDTree(positions).query_pairs(r=cutoff, output_type="ndarray")

        if pairs.size == 0:
            self.bond_lines.visible = False
            return

        first, second = pairs[:, 0], pairs[:, 1]
        distance = np.linalg.norm(positions[second] - positions[first], axis=1)
        bonded = (distance > 0.4) & (distance <= radii[first] + radii[second] + tolerance)
        # No bonds between two ghost atoms.
        bonded &= ~(self._display_ghost[first] & self._display_ghost[second])
        first, second = first[bonded], second[bonded]

        if first.size == 0:
            self.bond_lines.visible = False
            return

        middle = 0.5 * (positions[first] + positions[second])
        segments = np.empty((4 * first.size, 3), dtype=np.float32)
        segments[0::4] = positions[first]
        segments[1::4] = middle
        segments[2::4] = middle
        segments[3::4] = positions[second]

        site_rgba = self._site_rgba
        colors = np.empty((4 * first.size, 4), dtype=np.float32)
        color_first = site_rgba[self._display_sites[first]]
        color_second = site_rgba[self._display_sites[second]]
        colors[0::4] = color_first
        colors[1::4] = color_first
        colors[2::4] = color_second
        colors[3::4] = color_second
        faded = self._display_ghost[first] | self._display_ghost[second]
        for offset in range(4):
            colors[offset::4, 3] = np.where(faded, 0.25, 1.0)

        self.bond_lines.set_data(pos=segments, color=colors, connect="segments")
        self.bond_lines.visible = True

    def _on_bonds_changed(self, *_args) -> None:
        # The bonded-network selection uses the same tolerance.
        self._bond_neighbors = None
        self._build_bonds()
        self.canvas.update()

    def _draw_cell(self) -> None:
        a, b, c = self._lattice
        zero = np.zeros(3)
        corners = [zero, a, b, c, a + b, a + c, b + c, a + b + c]
        edges = (
            (0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4),
            (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7),
        )
        self.cell_lines.set_data(
            pos=np.asarray(
                [corners[index] for edge in edges for index in edge],
                dtype=np.float32,
            ),
            connect="segments",
        )

        self.axis_lines.set_data(
            pos=np.asarray([zero, a, zero, b, zero, c], dtype=np.float32),
            color=np.asarray(
                [
                    (0.9, 0.1, 0.1, 1.0), (0.9, 0.1, 0.1, 1.0),
                    (0.1, 0.7, 0.15, 1.0), (0.1, 0.7, 0.15, 1.0),
                    (0.1, 0.25, 0.95, 1.0), (0.1, 0.25, 0.95, 1.0),
                ],
                dtype=np.float32,
            ),
            connect="segments",
        )

    def _site_layer_index(self) -> np.ndarray:
        """Index of the first layer type containing each site, or -1."""
        owner = np.full(len(self._elements), -1, dtype=np.int64)

        for type_index, definition in enumerate(self._layer_types):
            for site in definition.site_indices:
                if 0 <= int(site) < owner.size and owner[int(site)] < 0:
                    owner[int(site)] = type_index

        return owner

    def _refresh_colors(self) -> None:
        owner = self._site_layer_index()
        sites = self._display_sites
        ghost = self._display_ghost

        # Spheres: element colours; mixed sites of the cell are the split
        # spheres of mixed_mesh, so they are not drawn as markers.
        face = self._site_rgba[sites].copy()
        diameter = self._site_diameter[sites]

        cell_draw = ~ghost & ~self._mixed[sites]
        self.atom_markers.set_data(
            self._display_positions[cell_draw],
            face_color=face[cell_draw],
            edge_color=(0.0, 0.0, 0.0, 0.0),
            edge_width=0.0,
            size=diameter[cell_draw].astype(np.float32),
            symbol="disc",
        )

        if np.any(ghost):
            ghost_face = face[ghost].copy()
            ghost_face[:, 3] = 0.25
            self.ghost_markers.set_data(
                self._display_positions[ghost],
                face_color=ghost_face,
                edge_color=(0.0, 0.0, 0.0, 0.0),
                edge_width=0.0,
                size=(0.8 * diameter[ghost]).astype(np.float32),
                symbol="disc",
            )
            self.ghost_markers.visible = True
        else:
            self.ghost_markers.visible = False

        # Rings around atoms of the cell: selection (yellow) wins over the
        # colour of the layer the atom belongs to.
        cell = ~ghost
        selected = self._selected[sites] & cell
        in_layer = (owner[sites] >= 0) & cell & ~selected
        ring_rows = np.flatnonzero(selected | in_layer)

        if ring_rows.size:
            ring_colors = np.zeros((ring_rows.size, 4), dtype=np.float32)
            for k, row in enumerate(ring_rows):
                if selected[row]:
                    ring_colors[k] = _SELECTED_COLOR
                else:
                    ring_colors[k] = (*layer_color(int(owner[sites[row]])), 1.0)
            self.ring_markers.set_data(
                self._display_positions[ring_rows],
                face_color=(0.0, 0.0, 0.0, 0.0),
                edge_color=ring_colors,
                size=(self._site_diameter[sites[ring_rows]] * 1.55).astype(np.float32),
                edge_width_rel=0.16,
                symbol="disc",  # transparent face + coloured edge = ring
            )
            self.ring_markers.visible = True
        else:
            self.ring_markers.visible = False

        self._update_legend()
        self.canvas.update()

    def _update_legend(self) -> None:
        counts: Dict[str, int] = {}
        for components in self._components:
            for element, _occ in components:
                counts[element] = counts.get(element, 0) + 1
        note = "Rings: yellow = selected; layer colour = atom stored in that layer."
        if np.any(self._mixed):
            note += " Split spheres: mixed / partly occupied sites (grey = vacancy)."
        self.label_legend.setText(legend_html(dict(sorted(counts.items())), note=note))

    def set_view(self, preset: str) -> None:
        camera = self.view.camera

        if preset == "ac":
            camera.azimuth, camera.elevation = -90.0, 0.0
        elif preset == "bc":
            camera.azimuth, camera.elevation = 0.0, 0.0
        elif preset == "ab":
            camera.azimuth, camera.elevation = 0.0, 90.0
        else:
            camera.azimuth, camera.elevation = 35.0, 25.0

        self.canvas.update()

    def fit_view(self) -> None:
        points = self._display_positions

        if points.shape[0] == 0:
            return

        lower = np.min(points, axis=0)
        upper = np.max(points, axis=0)
        center = 0.5 * (lower + upper)
        radius = max(
            float(np.max(np.linalg.norm(points - center[None, :], axis=1))),
            2.5,
        )

        camera = self.view.camera
        camera.center = tuple(float(value) for value in center)
        camera.distance = None
        camera.scale_factor = 2.0 * radius * 1.10
        self.canvas.update()

    def _on_neighbors_toggled(self, _checked: bool) -> None:
        self._rebuild_display_atoms()
        self._refresh_colors()
        self.fit_view()

    # ------------------------------------------------------------ picking

    def _projected(self) -> np.ndarray:
        transform = self.atom_markers.get_transform("visual", "canvas")
        mapped = np.asarray(
            transform.map(self._display_positions),
            dtype=float,
        )
        w = mapped[:, 3:4]
        w[np.abs(w) < 1.0e-12] = 1.0
        return mapped[:, :2] / w

    def _pick_display_index(self, position) -> Optional[int]:
        if self._display_positions.shape[0] == 0:
            return None

        projected = self._projected()
        distance = np.linalg.norm(
            projected - np.asarray(position, dtype=float)[None, :2],
            axis=1,
        )

        # Prefer atoms of the cell over faded periodic images.
        score = distance + np.where(self._display_ghost, 3.0, 0.0)
        best = int(np.argmin(score))

        if distance[best] > 12.0:
            return None

        return best

    def _modifier_names(self, event) -> set:
        return {
            str(getattr(modifier, "name", modifier)).lower()
            for modifier in (getattr(event, "modifiers", None) or ())
        }

    def _on_mouse_press(self, event) -> None:
        if event.button != 1:
            return

        self._press_position = np.asarray(event.pos[:2], dtype=float)
        self._press_modifiers = self._modifier_names(event)
        self._dragging_box = "control" in self._press_modifiers

        if self._dragging_box:
            event.handled = True

    def _on_mouse_move(self, event) -> None:
        if not self._dragging_box or self._press_position is None:
            return

        x0, y0 = self._press_position
        x1, y1 = np.asarray(event.pos[:2], dtype=float)

        self.box_line.set_data(
            pos=np.asarray(
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
                dtype=np.float32,
            )
        )
        self.box_line.visible = True
        self.canvas.update()
        event.handled = True

    def _on_mouse_release(self, event) -> None:
        if self._press_position is None or event.button != 1:
            return

        release = np.asarray(event.pos[:2], dtype=float)
        moved = float(np.linalg.norm(release - self._press_position))
        modifiers = self._press_modifiers or set()

        if self._dragging_box and moved > 4.0:
            self._select_in_box(self._press_position, release)
        elif moved <= 4.0:
            self._click_select(release, modifiers)

        self._press_position = None
        self._dragging_box = False
        self.box_line.visible = False
        self.canvas.update()

    def _click_select(self, position, modifiers: set) -> None:
        index = self._pick_display_index(position)

        if index is None:
            if not modifiers:
                self._selected[:] = False
                self._after_selection_change()
            return

        mode = str(self.combo_mode.currentData())

        if mode == MODE_SLAB:
            picked = self._slab_sites(float(self._display_positions[index] @ self._normal))
        elif mode == MODE_NETWORK:
            picked = self._network_sites(int(self._display_sites[index]))
        else:
            picked = np.zeros(len(self._elements), dtype=bool)
            picked[int(self._display_sites[index])] = True

        if "control" in modifiers:
            self._selected &= ~picked
        elif "shift" in modifiers:
            self._selected |= picked
        else:
            self._selected = picked

        self._after_selection_change()

    def _select_in_box(self, corner_a, corner_b) -> None:
        projected = self._projected()
        lower = np.minimum(corner_a, corner_b)
        upper = np.maximum(corner_a, corner_b)

        inside = np.all((projected >= lower[None, :]) & (projected <= upper[None, :]), axis=1)

        self._selected[np.unique(self._display_sites[inside])] = True
        self._after_selection_change()

    def _slab_sites(self, height: float) -> np.ndarray:
        """Sites whose height (any periodic image along c) is near `height`."""
        tolerance = float(self.spin_slab_tolerance.value())
        period = max(abs(self._period), 1.0e-9)

        difference = self._heights - height
        difference -= period * np.round(difference / period)

        return np.abs(difference) <= tolerance + 1.0e-9

    def _network_sites(self, start: int) -> np.ndarray:
        neighbors = self._bonded_neighbors()

        visited = np.zeros(len(self._elements), dtype=bool)
        visited[start] = True
        stack = [start]

        while stack:
            site = stack.pop()
            for other in neighbors[site]:
                if not visited[other]:
                    visited[other] = True
                    stack.append(int(other))

        return visited

    def _bonded_neighbors(self) -> List[np.ndarray]:
        if self._bond_neighbors is not None:
            return self._bond_neighbors

        radii = np.asarray(
            [_COVALENT_RADII.get(element, 1.2) for element in self._elements],
            dtype=float,
        )

        tolerance = float(self.spin_bond_tolerance.value())
        cutoff = 2.0 * float(np.max(radii)) + tolerance
        number_of_sites = len(self._elements)
        neighbors = [set() for _ in range(number_of_sites)]

        try:
            center, neighbor, _images, distance = self.structure.get_neighbor_list(
                r=cutoff,
                exclude_self=True,
            )

            for i, j, d in zip(center, neighbor, distance):
                if d <= radii[int(i)] + radii[int(j)] + tolerance:
                    neighbors[int(i)].add(int(j))
                    neighbors[int(j)].add(int(i))

        except Exception as exc:  # noqa: BLE001
            print(f"[LAYER PICKER] Bond search failed: {exc}", flush=True)

        self._bond_neighbors = [
            np.asarray(sorted(items), dtype=np.int64)
            for items in neighbors
        ]

        return self._bond_neighbors

    # -------------------------------------------------- selection buttons

    def _select_all(self) -> None:
        self._selected[:] = True
        self._after_selection_change()

    def _select_none(self) -> None:
        self._selected[:] = False
        self._after_selection_change()

    def _select_invert(self) -> None:
        self._selected = ~self._selected
        self._after_selection_change()

    def _select_unassigned(self) -> None:
        self._selected = self._site_layer_index() < 0
        self._after_selection_change()

    def _after_selection_change(self) -> None:
        self._refresh_colors()
        self._update_selection_label()

    def _composition(self, sites) -> str:
        counts: Dict[str, int] = {}
        for site in sites:
            element = self._elements[int(site)]
            counts[element] = counts.get(element, 0) + 1
        return " ".join(
            f"{element}{count if count > 1 else ''}"
            for element, count in sorted(counts.items())
        )

    def _update_selection_label(self) -> None:
        sites = np.flatnonzero(self._selected)

        if sites.size == 0:
            self.label_selection.setText("Nothing selected.")
        else:
            self.label_selection.setText(
                f"Selected: <b>{sites.size}</b> of {len(self._elements)} "
                f"atoms ({self._composition(sites)})."
            )

        self.btn_add_layer.setEnabled(bool(sites.size))
        self.btn_replace_layer.setEnabled(bool(sites.size))

    # -------------------------------------------------------- layer table

    def _layer_mid_plane(self, sites) -> tuple:
        """Mid-plane of a layer: (height / A, fraction of c)."""
        from pdf_fitting.models.layer_stacking import _contiguous_along_c

        frac_z = _contiguous_along_c(self._fractional[np.asarray(sites, dtype=np.int64), 2])
        mid = 0.5 * (float(np.min(frac_z)) + float(np.max(frac_z)))
        mid = float(np.mod(mid, 1.0))
        return mid * self._period, mid

    def _refresh_layer_table(self) -> None:
        table = self.table_layers
        table.blockSignals(True)
        table.setRowCount(len(self._layer_types))

        for row, definition in enumerate(self._layer_types):
            name = QtWidgets.QTableWidgetItem(definition.label)
            name.setFlags(name.flags() | Qt.ItemIsEditable)
            swatch = QtGui.QPixmap(14, 14)
            swatch.fill(QtGui.QColor.fromRgbF(*layer_color(row)))
            name.setIcon(QtGui.QIcon(swatch))

            height, fraction = self._layer_mid_plane(definition.site_indices)

            cells = [
                name,
                QtWidgets.QTableWidgetItem(str(len(definition.site_indices))),
                QtWidgets.QTableWidgetItem(self._composition(definition.site_indices)),
                QtWidgets.QTableWidgetItem(f"{height:.3f} Å  (z = {fraction:.4f})"),
            ]

            for column, item in enumerate(cells):
                if column > 0:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                table.setItem(row, column, item)

        table.blockSignals(False)
        self._update_coverage_label()

    def _update_coverage_label(self) -> None:
        owner = np.zeros(len(self._elements), dtype=np.int64)
        for definition in self._layer_types:
            owner[np.asarray(definition.site_indices, dtype=np.int64)] += 1

        unassigned = int(np.count_nonzero(owner == 0))
        shared = int(np.count_nonzero(owner > 1))

        if not self._layer_types:
            text = "No layers yet."
        else:
            parts = [f"{len(self._layer_types)} layer(s)."]
            if unassigned:
                parts.append(
                    f"{unassigned} atom(s) belong to no layer; they will not "
                    "appear in the stacked model."
                )
            if shared:
                parts.append(f"{shared} atom(s) belong to more than one layer.")
            text = " ".join(parts)

        self.label_coverage.setText(text)

    def _current_layer_row(self) -> int:
        rows = self.table_layers.selectionModel().selectedRows()
        return int(rows[0].row()) if rows else -1

    def _next_label(self) -> str:
        used = {definition.label for definition in self._layer_types}
        index = 1
        while f"L{index}" in used:
            index += 1
        return f"L{index}"

    def _add_layer_from_selection(self) -> None:
        sites = np.flatnonzero(self._selected)
        if sites.size == 0:
            return

        self._layer_types.append(
            LayerTypeDefinition(
                label=self._next_label(),
                site_indices=[int(site) for site in sites],
            )
        )
        self._selected[:] = False
        self._refresh_layer_table()
        self.table_layers.selectRow(len(self._layer_types) - 1)
        self._after_selection_change()

    def _replace_layer_atoms(self) -> None:
        row = self._current_layer_row()
        sites = np.flatnonzero(self._selected)
        if row < 0 or sites.size == 0:
            return

        self._layer_types[row].site_indices = [int(site) for site in sites]
        self._refresh_layer_table()
        self.table_layers.selectRow(row)
        self._after_selection_change()

    def _select_layer_atoms(self) -> None:
        row = self._current_layer_row()
        if row < 0:
            return

        self._selected[:] = False
        self._selected[np.asarray(self._layer_types[row].site_indices, dtype=np.int64)] = True
        self._after_selection_change()

    def _remove_layer(self) -> None:
        row = self._current_layer_row()
        if row < 0:
            return

        del self._layer_types[row]
        self._refresh_layer_table()
        self._refresh_colors()

    def _on_layer_item_changed(self, item) -> None:
        if item.column() != 0:
            return

        row = item.row()
        if not (0 <= row < len(self._layer_types)):
            return

        label = str(item.text()).strip()
        others = {
            definition.label
            for index, definition in enumerate(self._layer_types)
            if index != row
        }

        if not label or label in others:
            QtWidgets.QMessageBox.warning(
                self,
                "Layer name",
                "Layer names must be unique and not empty.",
            )
            self._refresh_layer_table()
            return

        self._layer_types[row].label = label

    def _auto_detect_layers(self) -> None:
        if self._layer_types:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Auto-detect layers",
                "Replace the current layer list by automatically detected "
                "layers?",
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return

        groups = slab_groups(
            self._heights,
            self._period,
            float(self.spin_gap.value()),
        )

        if len(groups) <= 1:
            QtWidgets.QMessageBox.information(
                self,
                "Auto-detect layers",
                "No gap larger than the threshold was found along the layer "
                "normal: the cell contains a single layer. Lower the gap "
                "threshold or pick the layers by hand.",
            )

        self._layer_types = [
            LayerTypeDefinition(
                label=f"L{index + 1}",
                site_indices=[int(site) for site in group],
            )
            for index, group in enumerate(groups)
        ]
        self._selected[:] = False
        self._refresh_layer_table()
        self._after_selection_change()

    # ---------------------------------------------- orthogonal layer cell

    def _show_initial_layer_cell(self) -> None:
        """Opened while the builder uses a layer cell: show that layer."""
        cell = self._initial_layer_cell
        self.spin_cell_bond_factor.setValue(float(cell.get("bond_tolerance", 1.2)))
        self.spin_cell_padding.setValue(float(cell.get("padding", 0.0)))
        self._detect_bonded_layers(quiet=True)

        wanted = set(int(i) for i in cell.get("site_indices", []))
        for index, layer in enumerate(self._bonded_layers):
            if set(layer["site_indices"]) == wanted:
                self.combo_bonded_layer.setCurrentIndex(index)
                break

    def _detect_bonded_layers(self, *_args, quiet: bool = False) -> None:
        from pdf_fitting.models.layer_cell import find_bonded_layers

        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            layers = find_bonded_layers(
                self.structure,
                float(self.spin_cell_bond_factor.value()),
            )
            error = ""
        except Exception as exc:  # noqa: BLE001
            layers = []
            error = str(exc)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        self._bonded_layers = layers

        self.combo_bonded_layer.blockSignals(True)
        self.combo_bonded_layer.clear()
        for index, layer in enumerate(layers):
            self.combo_bonded_layer.addItem(
                f"{index + 1}: {len(layer['site_indices'])} atoms, "
                f"{layer['composition']}, thickness {layer['thickness']:.3f} Å"
            )
        self.combo_bonded_layer.blockSignals(False)

        if error:
            self.label_cell.setText(f"<span style='color:#b00'>{error}</span>")
            if not quiet:
                QtWidgets.QMessageBox.warning(self, "Detect bonded layers", error)
        elif layers:
            sizes = [len(layer["site_indices"]) for layer in layers]
            if min(sizes) < 0.5 * max(sizes) and not quiet:
                QtWidgets.QMessageBox.information(
                    self,
                    "Detect bonded layers",
                    "Some components are much smaller than others (unbonded "
                    "atoms, solvent?). Check the bond tolerance.",
                )
            self.combo_bonded_layer.setCurrentIndex(0)
            self._on_bonded_layer_changed(0)

        self._update_cell_buttons()

    def _current_bonded_layer(self) -> Optional[Dict[str, Any]]:
        index = int(self.combo_bonded_layer.currentIndex())
        if 0 <= index < len(self._bonded_layers):
            return self._bonded_layers[index]
        return None

    def _on_bonded_layer_changed(self, _index: int) -> None:
        layer = self._current_bonded_layer()
        if layer is not None:
            self._selected[:] = False
            self._selected[np.asarray(layer["site_indices"], dtype=np.int64)] = True
            self._after_selection_change()
        self._update_cell_label()
        self._update_cell_buttons()

    def _current_layer_cell(self) -> Dict[str, Any]:
        layer = self._current_bonded_layer()
        if layer is None:
            return {}
        return {
            "enabled": True,
            "site_indices": list(layer["site_indices"]),
            "c_shifts": list(layer["c_shifts"]),
            "padding": float(self.spin_cell_padding.value()),
            "bond_tolerance": float(self.spin_cell_bond_factor.value()),
        }

    def _build_current_cell(self, for_stacking: bool = True):
        from pdf_fitting.models.layer_cell import build_layer_cell

        cell = self._current_layer_cell()
        if not cell:
            return None, None
        return build_layer_cell(
            self.structure,
            cell["site_indices"],
            cell["c_shifts"],
            cell["padding"],
            for_stacking=for_stacking,
        )

    def _update_cell_label(self, *_args) -> None:
        if not hasattr(self, "label_cell") or self._current_bonded_layer() is None:
            return
        try:
            _layer, info = self._build_current_cell()
        except Exception as exc:  # noqa: BLE001
            self.label_cell.setText(f"<span style='color:#b00'>{exc}</span>")
            return

        text = (
            f"New cell: a′ = {info['a']:.5f} Å, b′ = {info['b']:.5f} Å, "
            f"c′ = {info['c']:.5f} Å, 90/90/90 "
            f"(thickness {info['thickness']:.3f} Å; interlayer spacing of "
            f"the parent {info['interlayer_spacing']:.3f} Å)."
        )
        if info["padding"] > info["requested_padding"] + 1.0e-9:
            text += (
                f"<br>For the stacking the padding is raised to "
                f"{info['padding']:.3f} Å (the layer has a "
                f"{info['largest_internal_gap']:.3f} Å empty gap inside it; "
                "the gap across the cell boundary must be larger so the layer "
                "stays in one piece). c′ has no effect on the stacked model. "
                f"The CIF export uses the padding as given "
                f"(c′ = {info['thickness'] + info['requested_padding']:.5f} Å)."
            )
        if len(self._bonded_layers) > 1:
            text += (
                f"<br>The parent cell holds {len(self._bonded_layers)} "
                "layers: the stacking built from the parent cell assumes "
                "they are all the same as this one."
            )
        if info["gamma_forced"]:
            text += (
                "<br><span style='color:#b00'>The parent gamma is "
                f"{info['parent_lattice'][5]:.3f}°: forcing 90° changes the "
                "in-plane periodicity (the layer does not tile exactly). "
                "Use an orthogonal supercell first.</span>"
            )
        self.label_cell.setText(text)

    def _update_cell_buttons(self) -> None:
        has = self._current_bonded_layer() is not None
        for button in (self.btn_use_cell, self.btn_export_cell, self.btn_bulk_padding):
            button.setEnabled(has)

    def _set_bulk_padding(self) -> None:
        layer = self._current_bonded_layer()
        if layer is None:
            return
        try:
            _cell, info = self._build_current_cell(for_stacking=False)
        except Exception:  # noqa: BLE001
            return
        padding = max(0.0, float(info["interlayer_spacing"]) - float(info["thickness"]))
        self.spin_cell_padding.setValue(padding)
        if info["interlayer_spacing"] < info["thickness"]:
            QtWidgets.QMessageBox.information(
                self,
                "Padding",
                "The layer is thicker than the interlayer spacing of the "
                "parent cell (interpenetrating corrugation): c′ cannot equal "
                "the spacing without overlapping atoms. Padding set to 0.",
            )

    def _accept_layer_cell(self) -> None:
        cell = self._current_layer_cell()
        if not cell:
            return
        try:
            self._build_current_cell()
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Use as stacking layer", str(exc))
            return
        self.layerCellAccepted.emit(cell, bool(self.chk_build_sequence.isChecked()))
        self.accept()

    def _export_layer_cell(self) -> None:
        import os

        try:
            layer, _info = self._build_current_cell(for_stacking=False)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Export as CIF", str(exc))
            return
        if layer is None:
            return

        source = str(getattr(self.structure, "_source_path", "") or "")
        start = ""
        if source:
            stem, _ext = os.path.splitext(source)
            start = f"{stem}_layer.cif"

        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export the layer in its orthogonal cell",
            start or "layer.cif",
            "CIF (*.cif)",
        )
        if not path:
            return
        if not path.lower().endswith(".cif"):
            path += ".cif"

        from pdf_fitting.models.layer_cell import write_layer_cif

        try:
            write_layer_cif(layer, path)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Export as CIF", f"Could not write the CIF:\n{exc}")
            return

        QtWidgets.QMessageBox.information(
            self,
            "Export as CIF",
            f"Written:\n{path}\n\nTo use it as a bulk model, choose it as "
            "the structure file of a phase (c′ = thickness + padding; use "
            "'c′ = interlayer spacing' for an eclipsed bulk cell).",
        )

    # ----------------------------------------------------------- accept

    def layer_types(self) -> List[Dict[str, Any]]:
        return [
            definition.to_dict()
            for definition in normalize_layer_types(self._layer_types)
        ]

    def _accept_layers(self) -> None:
        if not self._layer_types:
            QtWidgets.QMessageBox.information(
                self,
                "Use in builder",
                "Define at least one layer first (select atoms, then "
                "'Add selection as new layer').",
            )
            return

        self.layersAccepted.emit(
            self.layer_types(),
            bool(self.chk_build_sequence.isChecked()),
        )
        self.accept()


def site_element(site) -> str:
    try:
        return str(site.specie.symbol)
    except Exception:  # noqa: BLE001 - disordered sites
        try:
            return str(max(site.species.items(), key=lambda item: item[1])[0].symbol)
        except Exception:  # noqa: BLE001
            return str(site.species)


def slab_groups(
    heights,
    period: float,
    gap: float,
) -> List[np.ndarray]:
    """
    Split sites into slabs separated by gaps >= `gap` along the normal,
    taking the periodicity along c into account. Groups are returned in
    order of increasing height.
    """
    heights = np.asarray(heights, dtype=float)
    period = abs(float(period))

    if heights.size == 0:
        return []

    if period <= 1.0e-9:
        return [np.arange(heights.size)]

    wrapped = np.mod(heights, period)
    order = np.argsort(wrapped)
    ordered = wrapped[order]

    gaps = np.diff(ordered)
    wrap_gap = period - float(ordered[-1] - ordered[0])

    boundaries = [int(k) + 1 for k in np.flatnonzero(gaps >= gap)]

    if not boundaries:
        return [np.sort(order)]

    groups = [
        order[start:stop]
        for start, stop in zip([0] + boundaries, boundaries + [order.size])
    ]

    # Without a gap across the cell boundary, the first and last groups are
    # the same layer seen on both sides of the boundary.
    if wrap_gap < gap and len(groups) > 1:
        groups[0] = np.concatenate((groups[-1], groups[0]))
        groups = groups[:-1]

    return [np.sort(group) for group in groups]
