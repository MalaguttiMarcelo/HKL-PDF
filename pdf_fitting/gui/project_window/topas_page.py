"""
Project-window page: TOPAS generate_stack_sequences supercell stacking.

The phase is modelled exactly like TOPAS refines stacking faults: an
ensemble of periodic supercells (no finite crystallite, no direction-
dependent terms), cell a, b, al, be, ga of the str, c = Get(generated_c).
"""

from __future__ import annotations

import itertools
import math
import os
from typing import Any, Dict, List

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .panels import Panel
from .widgets import Card, ParamSection

MONO = QtGui.QFont("Consolas")
MONO.setStyleHint(QtGui.QFont.Monospace)


def _axis_values(a: Dict[str, Any]) -> List[float]:
    lo, hi, step = float(a["from"]), float(a["to"]), abs(float(a["step"]))
    if step <= 0 or hi < lo:
        return [lo]
    n = int(math.floor((hi - lo) / step + 1e-9)) + 1
    return [round(lo + i * step, 10) for i in range(min(n, 10000))]


def default_axes(model, parameters=None) -> List[Dict[str, Any]]:
    """One row per independent prm; the sequence prms (P_alt, f_slip ...) first and ticked."""
    seq = model.sequence_prms() if model is not None else []
    rows = []
    for name in seq + [q.name for q in model.prms if not q.is_equation and q.name not in seq]:
        par = (parameters or {}).get(name)
        lo = par.min if par is not None and par.min is not None else (0.0 if name in seq else None)
        hi = par.max if par is not None and par.max is not None else (1.0 if name in seq else None)
        if lo is None or hi is None:
            v = float(par.value) if par is not None else 0.0
            lo, hi = (lo if lo is not None else v), (hi if hi is not None else v)
        step = (hi - lo) / 10.0 if hi > lo else 0.1
        rows.append({"name": name, "use": name in seq, "from": float(lo), "to": float(hi), "step": float(step)})
    return rows


def scan_settings(section: Dict[str, Any], model=None, parameters=None) -> Dict[str, Any]:
    """Grid-search settings of a topas_stacking section ('list' = #list Run_Number, 'params' = value grid)."""
    raw = section.get("scan") or {}
    n_list = model.grid_points() if model is not None else 0
    last_max = max(n_list - 1, 0)
    first = min(max(int(raw.get("first", 0) or 0), 0), last_max)
    last = raw.get("last")
    last = last_max if last is None else min(max(int(last), 0), last_max)
    source = raw.get("source") or ("list" if n_list else "params")
    if source == "list" and not n_list:
        source = "params"
    axes = default_axes(model, parameters) if model is not None else []
    stored = {a.get("name"): a for a in raw.get("axes") or []}
    for a in axes:
        if a["name"] in stored:
            a.update({k: stored[a["name"]][k] for k in ("use", "from", "to", "step") if k in stored[a["name"]]})
    return {
        "enabled": bool(raw.get("enabled")),
        "source": source,
        "first": first,
        "last": last,
        "step": max(int(raw.get("step", 1) or 1), 1),
        "refine": bool(raw.get("refine", True)),
        "axes": axes,
    }


def scan_points(section: Dict[str, Any], model=None, parameters=None) -> List[Dict[str, Any]]:
    """Grid points: {"run_number": k} (#list) or {"set": {prm: value}} (value grid)."""
    sc = scan_settings(section, model, parameters)
    if sc["source"] == "list":
        lo, hi = sorted((sc["first"], sc["last"]))
        return [{"run_number": k} for k in range(lo, hi + 1, sc["step"])]
    used = [a for a in sc["axes"] if a.get("use")]
    if not used:
        return []
    names = [a["name"] for a in used]
    return [{"set": dict(zip(names, combo))} for combo in itertools.product(*[_axis_values(a) for a in used])]


class TopasStackPanel(Panel):
    def __init__(self, parent=None):
        super().__init__(parent)
        card = Card(
            "TOPAS supercell stacking (bulk stacking faults)",
            "same model as TOPAS generate_stack_sequences",
        )
        info = QtWidgets.QLabel(
            "The phase is an ensemble of periodic supercells built exactly like TOPAS: "
            "number_of_sequences sequences of number_of_stacks_per_sequence layers, cell a, b, al, be, ga "
            "of the str (c may be tilted), c = Get(generated_c). No finite crystallite and no "
            "direction-dependent terms; optional isotropic sphere damping (topas_sphere_diameter, 0 = off). "
            "The SAXS page of the phase adds the low-r SAXS belly (sphere or orientation-averaged cylinder)."
        )
        info.setWordWrap(True)
        info.setObjectName("muted")
        card.add(info)

        self.chk_enabled = QtWidgets.QCheckBox("Use the TOPAS supercell model for this phase")
        self.chk_enabled.toggled.connect(self._toggled)
        card.add(self.chk_enabled)

        self.lbl_summary = QtWidgets.QLabel()
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        card.add(self.lbl_summary)

        form = QtWidgets.QFormLayout()
        self.spin_nstr = QtWidgets.QSpinBox()
        self.spin_nstr.setRange(1, 100000)
        self.spin_nstr.setToolTip("number_of_sequences (Nstr)")
        self.spin_nv = QtWidgets.QSpinBox()
        self.spin_nv.setRange(1, 100000)
        self.spin_nv.setToolTip("number_of_stacks_per_sequence (Nv)")
        self.spin_seed = QtWidgets.QSpinBox()
        self.spin_seed.setRange(0, 2_000_000_000)
        self.spin_seed.setToolTip("Random seed of the sequences (same seed = same sequences)")
        self.spin_run = QtWidgets.QSpinBox()
        self.spin_run.setRange(0, 10_000_000)
        self.spin_run.setToolTip("Run_Number used by #list grids of the TOPAS file (e.g. P_alt, f_slip)")
        form.addRow("Sequences (number_of_sequences):", self.spin_nstr)
        form.addRow("Layers per sequence (number_of_stacks_per_sequence):", self.spin_nv)
        form.addRow("Seed:", self.spin_seed)
        self.lbl_run = QtWidgets.QLabel("#list grid point (Run_Number):")
        form.addRow(self.lbl_run, self.spin_run)
        card.body_layout.addLayout(form)
        for w in (self.spin_nstr, self.spin_nv, self.spin_seed, self.spin_run):
            w.editingFinished.connect(self._numbers_changed)

        row = QtWidgets.QHBoxLayout()
        self.btn_import = QtWidgets.QPushButton("Import from TOPAS INP…")
        self.btn_import.setObjectName("primary")
        self.btn_import.clicked.connect(self._import)
        self.btn_builder = QtWidgets.QPushButton("Use the builder's stacking model")
        self.btn_builder.setToolTip(
            "Convert the layers / transitions defined in the crystallite & stacking builder "
            "(Shape & stacking page) into a TOPAS model, keeping the cell of the CIF."
        )
        self.btn_builder.clicked.connect(self._from_builder)
        self.btn_cif = QtWidgets.QPushButton("Write a sequence as CIF…")
        self.btn_cif.clicked.connect(self._write_cif)
        for b in (self.btn_import, self.btn_builder, self.btn_cif):
            row.addWidget(b)
        row.addStretch(1)
        card.body_layout.addLayout(row)

        row2 = QtWidgets.QHBoxLayout()
        self.btn_update = QtWidgets.QPushButton("Update TOPAS INP with these values…")
        self.btn_update.setToolTip(
            "Copy a TOPAS INP (default: the imported one) with the current values of its prms "
            "and the current numbers of sequences / layers. Everything else of the file "
            "(instrument, background, ...) is kept."
        )
        self.btn_update.clicked.connect(self._update_inp)
        self.btn_export = QtWidgets.QPushButton("Export new TOPAS INP + layer .inc…")
        self.btn_export.clicked.connect(self._export_inp)
        for b in (self.btn_update, self.btn_export):
            row2.addWidget(b)
        row2.addStretch(1)
        card.body_layout.addLayout(row2)
        self.lay.addWidget(card)

        # Grid search, run from the toolbar's "Grid search".
        self.scan_card = Card("Grid search", "one refinement per grid point, keep the best")
        scan_info = QtWidgets.QLabel(
            "The stacking probabilities (e.g. P_alt, f_slip) choose the random layer sequences, so Rwp changes "
            "in steps when they change and least squares cannot refine them. Grid-search them instead: one "
            "refinement of the other flagged parameters at every grid point, each from the same starting "
            "values. Press <b>Grid search</b> in the toolbar (Refine is then disabled). At the end you can keep "
            "the best point. The SAXS term (SAXS page) is used when enabled."
        )
        scan_info.setWordWrap(True)
        scan_info.setObjectName("muted")
        self.scan_card.add(scan_info)
        self.chk_scan = QtWidgets.QCheckBox("Refine this phase by a grid search (toolbar: Grid search)")
        self.chk_scan.toggled.connect(self._scan_settings_changed)
        self.scan_card.add(self.chk_scan)

        src = QtWidgets.QHBoxLayout()
        self.rad_params = QtWidgets.QRadioButton("Grid of parameter values")
        self.rad_list = QtWidgets.QRadioButton("#list grid of the TOPAS file (Run_Number)")
        self.rad_params.setChecked(True)
        for r in (self.rad_params, self.rad_list):
            r.toggled.connect(self._scan_settings_changed)
            src.addWidget(r)
        src.addStretch(1)
        self.scan_card.body_layout.addLayout(src)

        self.list_box = QtWidgets.QWidget()
        sform = QtWidgets.QFormLayout(self.list_box)
        sform.setContentsMargins(0, 0, 0, 0)
        self.spin_first = QtWidgets.QSpinBox()
        self.spin_last = QtWidgets.QSpinBox()
        self.spin_step = QtWidgets.QSpinBox()
        self.spin_step.setMinimum(1)
        sform.addRow("First grid point:", self.spin_first)
        sform.addRow("Last grid point:", self.spin_last)
        sform.addRow("Step:", self.spin_step)
        self.scan_card.add(self.list_box)
        for w in (self.spin_first, self.spin_last, self.spin_step):
            w.editingFinished.connect(self._scan_settings_changed)

        self.axes_table = QtWidgets.QTableWidget(0, 6)
        self.axes_table.setHorizontalHeaderLabels(["Use", "Parameter", "From", "To", "Step", "Points"])
        self.axes_table.verticalHeader().setVisible(False)
        self.axes_table.setMinimumHeight(140)
        self.axes_table.horizontalHeader().setStretchLastSection(True)
        self.axes_table.itemChanged.connect(self._axes_changed)
        self.scan_card.add(self.axes_table)

        self.lbl_points = QtWidgets.QLabel()
        self.scan_card.add(self.lbl_points)
        self.chk_scan_refine = QtWidgets.QCheckBox("Refine the other flagged parameters at every point (otherwise only calculate)")
        self.chk_scan_refine.toggled.connect(self._scan_settings_changed)
        self.scan_card.add(self.chk_scan_refine)
        self.scan_table = QtWidgets.QTableWidget(0, 0)
        self.scan_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.scan_table.setMinimumHeight(160)
        self.scan_table.verticalHeader().setVisible(False)
        self.scan_card.add(self.scan_table)
        self.lay.addWidget(self.scan_card)

        self.params = ParamSection("TOPAS parameters", "prm names of the model", allow_remove=False)
        self.params.edited.connect(self.edited)
        self.lay.addWidget(self.params)

        text_card = Card("Stacking model (TOPAS syntax)")
        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(MONO)
        self.text.setMinimumHeight(260)
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        text_card.add(self.text)
        self.lay.addWidget(text_card)
        self.finish()

    # ------------------------------------------------------------------
    def _section(self) -> Dict[str, Any]:
        return self.phase.sections.setdefault("topas_stacking", {})

    def _model(self):
        from pdf_fitting.project.topas_stacking import phase_topas_model

        return phase_topas_model(self.phase)

    def load(self, win, project, dataset=None, phase=None):
        super().load(win, project, dataset, phase)
        from pdf_fitting.models.topas_stack import write_stacking_block
        from pdf_fitting.models.topas_supercell_pdf import model_parameters

        sec = self._section()
        model = self._model()
        has = model is not None
        for w in (self.chk_enabled, self.spin_nstr, self.spin_nv, self.spin_seed, self.spin_run,
                  self.btn_cif, self.btn_update, self.btn_export):
            w.setEnabled(has)
        block = [self.chk_enabled, self.spin_nstr, self.spin_nv, self.spin_seed, self.spin_run]
        for w in block:
            w.blockSignals(True)
        try:
            self.chk_enabled.setChecked(bool(sec.get("enabled")) and has)
            if has:
                self.spin_nstr.setValue(int(model.number_of_sequences))
                self.spin_nv.setValue(int(model.stacks_per_sequence))
                self.spin_seed.setValue(int(model.seed))
                self.spin_run.setValue(int(sec.get("run_number", 0) or 0))
        finally:
            for w in block:
                w.blockSignals(False)
        self.spin_run.setVisible(has and bool(model.lists))
        self.lbl_run.setVisible(has and bool(model.lists))
        self.scan_card.setVisible(has)
        if has:
            self._load_scan(sec, model)

        if not has:
            self.lbl_summary.setText(
                "No TOPAS stacking model yet. Import the stacking part of a TOPAS INP "
                "(generate_stack_sequences, prms, layer sites from #include files), or convert "
                "the builder's stacking model."
            )
            self.text.setPlainText("")
            self.params.set_rows(phase.parameters, [])
            return

        layers = model.layer_names
        lines = [
            f"Transitions: <b>{', '.join(model.state_names)}</b>; layers: "
            + ", ".join(f"{l} ({len(model.sites_of(l))} sites)" for l in layers),
            f"Ensemble: {model.number_of_sequences} × {model.stacks_per_sequence} layers, seed {model.seed}",
        ]
        if model.source:
            lines.append(f"Source: {model.source}")
        if model.lists:
            n = max(len(v) for v in model.lists.values())
            lines.append(f"#list grid with {n} points ({', '.join(model.lists)}): grid point {sec.get('run_number', 0)}")
        for note in model.notes:
            lines.append(note)
        if not sec.get("enabled"):
            lines.append("<i>Not used: the phase is computed with its CIF / builder model.</i>")
        self.lbl_summary.setText("<br>".join(lines))

        names = list(model_parameters(model)) + ["scale", "topas_sphere_diameter"]
        self.params.set_rows(phase.parameters, [n for n in names if n in phase.parameters])

        text = write_stacking_block(model, indent="")
        for layer in layers:
            sites = model.sites_of(layer)
            text.append("")
            text.append(f"' layer {layer}: {len(sites)} site(s)")
            for s in sites[:6]:
                text.append(f"site {s.label} x {s.x} y {s.y} z {s.z} occ {s.element} {s.occ} beq {s.beq} layer {layer}")
            if len(sites) > 6:
                text.append(f"' ... {len(sites) - 6} more")
        self.text.setPlainText("\n".join(text))

    def _reload(self):
        self.load(self.win, self.project, self.dataset, self.phase)
        self.edited.emit()

    # ------------------------------------------------------------------
    def _toggled(self, on: bool):
        self._section()["enabled"] = bool(on)
        self._reload()

    def _numbers_changed(self):
        from pdf_fitting.project.topas_stacking import install_topas_model

        model = self._model()
        if model is None:
            return
        changed = (
            model.number_of_sequences != self.spin_nstr.value()
            or model.stacks_per_sequence != self.spin_nv.value()
            or model.seed != self.spin_seed.value()
            or int(self._section().get("run_number", 0) or 0) != self.spin_run.value()
        )
        if not changed:
            return
        model.number_of_sequences = self.spin_nstr.value()
        model.stacks_per_sequence = self.spin_nv.value()
        model.seed = self.spin_seed.value()
        install_topas_model(self.phase, model, enabled=bool(self._section().get("enabled")),
                            run_number=self.spin_run.value())
        self._reload()

    def _start_dir(self) -> str:
        model = self._model()
        if model is not None and model.source:
            return os.path.dirname(model.source)
        if self.project is not None and self.project.path:
            return os.path.dirname(os.path.abspath(self.project.path))
        return ""

    def _import(self):
        from pdf_fitting.project.topas_stacking import import_topas_inp

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "TOPAS INP with generate_stack_sequences", self._start_dir(),
            "TOPAS input (*.inp);;All files (*)")
        if not path:
            return
        run = 0
        try:
            from pdf_fitting.models.topas_stack import read_topas_stacking

            probe = read_topas_stacking(path)
            if probe.lists:
                n = max(len(v) for v in probe.lists.values())
                run, ok = QtWidgets.QInputDialog.getInt(
                    self, "#list grid",
                    f"The file has a #list grid ({', '.join(probe.lists)}) with {n} points.\n"
                    "Grid point (Run_Number) to use:", 0, 0, max(n - 1, 0))
                if not ok:
                    return
            model = import_topas_inp(self.phase, path, run_number=run)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Import TOPAS stacking", f"Could not read the model:\n{exc}")
            return
        QtWidgets.QMessageBox.information(
            self, "Import TOPAS stacking",
            f"Read {len(model.transitions)} transition(s), {len(model.layer_names)} layer(s), "
            f"{len(model.sites)} site(s) and {len(model.refinable_prms())} refinable prm(s).\n"
            "The phase now uses the TOPAS supercell model.")
        self._reload()

    def _load_scan(self, sec, model):
        sc = scan_settings(sec, model, self.phase.parameters)
        n = model.grid_points()
        ctl = (self.chk_scan, self.rad_params, self.rad_list, self.spin_first, self.spin_last,
               self.spin_step, self.chk_scan_refine, self.axes_table)
        for w in ctl:
            w.blockSignals(True)
        try:
            for w in (self.spin_first, self.spin_last):
                w.setRange(0, max(n - 1, 0))
            self.spin_step.setRange(1, max(n, 1))
            self.chk_scan.setChecked(sc["enabled"])
            self.rad_list.setChecked(sc["source"] == "list")
            self.rad_params.setChecked(sc["source"] != "list")
            self.spin_first.setValue(sc["first"])
            self.spin_last.setValue(sc["last"])
            self.spin_step.setValue(sc["step"])
            self.chk_scan_refine.setChecked(sc["refine"])
            seq = set(model.sequence_prms())
            self.axes_table.setRowCount(len(sc["axes"]))
            for i, a in enumerate(sc["axes"]):
                use = QtWidgets.QTableWidgetItem()
                use.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                use.setCheckState(Qt.Checked if a.get("use") else Qt.Unchecked)
                name = QtWidgets.QTableWidgetItem(a["name"] + ("  (sets the sequences)" if a["name"] in seq else ""))
                name.setFlags(Qt.ItemIsEnabled)
                name.setData(Qt.UserRole, a["name"])
                cells = [use, name] + [QtWidgets.QTableWidgetItem(f"{float(a[k]):g}") for k in ("from", "to", "step")]
                npts = QtWidgets.QTableWidgetItem(str(len(_axis_values(a))))
                npts.setFlags(Qt.ItemIsEnabled)
                for j, it in enumerate(cells + [npts]):
                    self.axes_table.setItem(i, j, it)
            self.axes_table.resizeColumnsToContents()
        finally:
            for w in ctl:
                w.blockSignals(False)
        on = sc["enabled"] and bool(sec.get("enabled"))
        self.chk_scan.setEnabled(bool(sec.get("enabled")))
        self.rad_list.setVisible(bool(n))
        self.rad_params.setVisible(bool(n))
        self.list_box.setVisible(sc["source"] == "list")
        self.axes_table.setVisible(sc["source"] != "list")
        for w in (self.rad_params, self.rad_list, self.list_box, self.axes_table, self.chk_scan_refine):
            w.setEnabled(on)
        pts = scan_points(sec, model, self.phase.parameters)
        used = [a["name"] for a in sc["axes"] if a.get("use")] if sc["source"] != "list" else []
        self.lbl_points.setText(
            f"<b>{len(pts)}</b> grid point(s)" + (f" over {', '.join(used)}" if used else "")
            + (" — that is many; each point is a full refinement." if len(pts) > 200 else ""))

    def _axes_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for i in range(self.axes_table.rowCount()):
            def num(j, default=0.0):
                try:
                    return float(self.axes_table.item(i, j).text())
                except (AttributeError, ValueError):
                    return default
            rows.append({
                "name": self.axes_table.item(i, 1).data(Qt.UserRole),
                "use": self.axes_table.item(i, 0).checkState() == Qt.Checked,
                "from": num(2), "to": num(3), "step": num(4, 0.1),
            })
        return rows

    def _axes_changed(self, *_):
        QtCore.QTimer.singleShot(0, self._scan_settings_changed)

    def _scan_settings_changed(self, *_):
        self._section()["scan"] = {
            "enabled": self.chk_scan.isChecked(),
            "source": "list" if self.rad_list.isChecked() and bool(getattr(self._model(), "lists", None)) else "params",
            "first": self.spin_first.value(),
            "last": self.spin_last.value(),
            "step": self.spin_step.value(),
            "refine": self.chk_scan_refine.isChecked(),
            "axes": self._axes_rows(),
        }
        self._reload()

    def begin_scan(self, names: List[str]):
        """Clear the live table before a scan (called by the window)."""
        self._scan_names = list(names)
        self.scan_table.clear()
        self.scan_table.setColumnCount(2 + len(self._scan_names))
        self.scan_table.setHorizontalHeaderLabels(["Point", *self._scan_names, "Rwp (%)"])
        self.scan_table.setRowCount(0)

    def add_scan_row(self, row: Dict[str, Any]):
        names = getattr(self, "_scan_names", None) or list(row.get("grid") or {})
        if self.scan_table.columnCount() != 2 + len(names):
            self.scan_table.setColumnCount(2 + len(names))
            self.scan_table.setHorizontalHeaderLabels(["Point", *names, "Rwp (%)"])
        i = self.scan_table.rowCount()
        self.scan_table.insertRow(i)
        cells = [str(row["run_number"]), *[f"{(row.get('grid') or {}).get(n, float('nan')):g}" for n in names],
                 f"{row['rwp']:.3f}"]
        for j, text in enumerate(cells):
            self.scan_table.setItem(i, j, QtWidgets.QTableWidgetItem(text))
        self.scan_table.scrollToBottom()

    def _from_builder(self):
        from pymatgen.core import Structure

        from pdf_fitting.models.layer_stacking import stacking_spec_from_config
        from pdf_fitting.models.topas_stacking_export import topas_model_from_stack_spec
        from pdf_fitting.project.topas_stacking import install_topas_model

        section = dict(self.phase.sections.get("layer_stacking") or {})
        try:
            spec = stacking_spec_from_config({"layer_stacking": section})
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Builder model", f"No usable stacking model:\n{exc}")
            return
        if not spec.enabled:
            QtWidgets.QMessageBox.warning(
                self, "Builder model",
                "This phase has no stacking model. Define the layers and stacking in the "
                "crystallite & stacking builder first (Shape & stacking page).")
            return
        n, ok = QtWidgets.QInputDialog.getInt(self, "Layers per sequence",
                                              "number_of_stacks_per_sequence:", 50, 1, 100000)
        if not ok:
            return
        try:
            structure = Structure.from_file(self.project.structure_path(self.phase))
            model = topas_model_from_stack_spec(structure=structure, stack_spec=spec, number_of_layers=n)
            # Program parameters: the cell and Biso already live on the phase.
            install_topas_model(self.phase, model, enabled=True)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Builder model", f"Conversion failed:\n{exc}")
            return
        self._reload()

    def _values(self) -> Dict[str, float]:
        out = {}
        for name, p in self.phase.parameters.items():
            try:
                out[name] = float(p.value)
            except (TypeError, ValueError):
                pass
        return out

    def _write_cif(self):
        from pdf_fitting.models.topas_supercell_pdf import TopasSupercellPdf, write_sequence_cif

        model = self._model()
        if model is None:
            return
        seq, ok = QtWidgets.QInputDialog.getInt(self, "Sequence", "Sequence to write (0 = first):",
                                                0, 0, max(model.number_of_sequences - 1, 0))
        if not ok:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Write sequence CIF", self._start_dir(),
                                                        "CIF (*.cif)")
        if not path:
            return
        try:
            eng = TopasSupercellPdf(model, r_max=5.0, verbose=False)
            write_sequence_cif(eng, path, self._values(), sequence=seq,
                               run_number=int(self._section().get("run_number", 0) or 0))
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Write CIF", str(exc))
            return
        if self.win is not None:
            self.win.statusBar().showMessage(f"Written {path}", 5000)

    def _update_inp(self):
        from pdf_fitting.models.topas_stacking_export import update_topas_inp

        model = self._model()
        if model is None:
            return
        source = model.source if model.source and os.path.isfile(model.source) else ""
        if not source:
            source, _ = QtWidgets.QFileDialog.getOpenFileName(self, "TOPAS INP to update", self._start_dir(),
                                                              "TOPAS input (*.inp)")
            if not source:
                return
        stem = os.path.splitext(os.path.basename(source))[0]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Write updated TOPAS INP", os.path.join(os.path.dirname(source), stem + "_hklpdf.inp"),
            "TOPAS input (*.inp)")
        if not path:
            return
        if os.path.abspath(path) == os.path.abspath(source):
            QtWidgets.QMessageBox.warning(self, "Update TOPAS INP", "Choose a new file name (the original is kept).")
            return
        names = {p.name for p in model.prms if not p.is_equation}
        values = {k: v for k, v in self._values().items() if k in names}
        try:
            out = update_topas_inp(source, path, values, number_of_sequences=model.number_of_sequences,
                                   stacks_per_sequence=model.stacks_per_sequence)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Update TOPAS INP", str(exc))
            return
        QtWidgets.QMessageBox.information(self, "Update TOPAS INP",
                                          f"Written {out}\n({len(values)} prm value(s) updated).")

    def _export_inp(self):
        from pdf_fitting.models.topas_stacking_export import write_topas_inp

        model = self._model()
        if model is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export TOPAS INP", self._start_dir(),
                                                        "TOPAS input (*.inp)")
        if not path:
            return
        data = ""
        if self.dataset is not None and self.dataset.data_file:
            data = os.path.splitext(os.path.basename(self.dataset.data_file))[0] + ".xye"
        try:
            written = write_topas_inp(model, path, values=self._values(), data_file=data or "your_data.xye",
                                      run_number=int(self._section().get("run_number", 0) or 0))
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Export TOPAS INP", str(exc))
            return
        QtWidgets.QMessageBox.information(self, "Export TOPAS INP", "Written:\n" + "\n".join(written))
