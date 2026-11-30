"""
Graphical DIFFaX / TOPAS stacking editor.

Layers, transitions (probability + dx/dy/h as numbers or expressions), grid
variables (TOPAS #list grid) and prm declarations, with a live check of the
probability rows and a TOPAS-like text view.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from pdf_fitting.models.diffax_stacking import (
    DiffaxLayer,
    DiffaxModel,
    DiffaxParameter,
    DiffaxTransition,
    DiffaxVariable,
    expression_names,
    topas_d023_template,
    two_layer_random_template,
)

OK_COLOR = "#15803d"
BAD_COLOR = "#b91c1c"

HELP = (
    "<b>Layers</b>: one row per layer label (A, A0, B …); the layer type picks the atoms "
    "(empty = the whole structure).<br>"
    "<b>Transitions</b>: like TOPAS <i>Transition(A) to B = P_alt*f_slip; a_add = dx_AB; …</i> "
    "or DIFFaX <i>LAYER A → B: probability, Rx Ry Rz</i>. Probability uses only grid variables; "
    "dx, dy (fractions of a, b) and h (Å) may use grid variables and phase parameters.<br>"
    "<b>Grid variables</b>: ticked ones are scanned by <i>Refine grid search</i> (every combination), "
    "the others keep their value.<br>"
    "<b>Parameters (prm)</b>: phase parameters used by dx/dy/h; missing ones are created with this "
    "start value, refine flag and limits, then you edit them like any other parameter."
)


def _item(text: str, editable: bool = True) -> QtWidgets.QTableWidgetItem:
    it = QtWidgets.QTableWidgetItem(str(text))
    if not editable:
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


def _num(text: str, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return default


class DiffaxEditorDialog(QtWidgets.QDialog):
    """Edit a DiffaxModel; ``model()`` returns the result after exec()."""

    def __init__(
        self,
        parent=None,
        *,
        model: Optional[DiffaxModel] = None,
        layer_types: Sequence[str] = (),
        current_parameters: Optional[Dict[str, float]] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Stacking model — DIFFaX / TOPAS transitions")
        self.resize(1250, 780)
        self._layer_types = [""] + [str(t) for t in layer_types if str(t)]
        self._current = dict(current_parameters or {})
        self._loading = False

        lay = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Heights (h) along:"))
        self.combo_frame = QtWidgets.QComboBox()
        self.combo_frame.addItem("the layer normal (DIFFaX)", "normal")
        self.combo_frame.addItem("the c axis (TOPAS generate_stack_sequences)", "c_axis")
        self.combo_frame.setToolTip(
            "TOPAS adds z along the (possibly tilted) c axis, so a transition with a_add = 0 "
            "still shifts the layer when alpha/beta ≠ 90°. Choose the c axis to reproduce TOPAS."
        )
        top.addWidget(self.combo_frame)
        top.addSpacing(16)
        top.addWidget(QtWidgets.QLabel("Start layer:"))
        self.combo_start = QtWidgets.QComboBox()
        top.addWidget(self.combo_start)
        top.addStretch(1)
        btn_tpl = QtWidgets.QToolButton()
        btn_tpl.setText("Templates")
        btn_tpl.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(btn_tpl)
        menu.addAction("TOPAS ModelD023 (P_alt × f_slip, A/A0/B/B0)", lambda: self._load(topas_d023_template()))
        menu.addAction("DIFFaX two layers, random A/B", lambda: self._load(two_layer_random_template()))
        menu.addAction("Empty", lambda: self._load(DiffaxModel(layers=[DiffaxLayer("A")])))
        btn_tpl.setMenu(menu)
        top.addWidget(btn_tpl)
        btn_help = QtWidgets.QToolButton()
        btn_help.setText("?")
        btn_help.clicked.connect(lambda: QtWidgets.QMessageBox.information(self, "DIFFaX / TOPAS stacking", HELP))
        top.addWidget(btn_help)
        lay.addLayout(top)

        split = QtWidgets.QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)

        # ---- left: layers, variables, parameters
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tbl_layers = self._table(["Layer", "Layer type"])
        ll.addWidget(self._group("Layers", self.tbl_layers, self._add_layer, self._remove_rows))
        self.tbl_vars = self._table(["Variable", "Value", "Grid", "Min", "Max", "Step"])
        self.lbl_grid = QtWidgets.QLabel()
        g = self._group("Grid variables (probabilities)", self.tbl_vars, self._add_variable, self._remove_rows)
        g.layout().addWidget(self.lbl_grid)
        ll.addWidget(g)
        self.tbl_prm = self._table(["prm", "Start value", "Refine", "Min", "Max", "Current"])
        gp = self._group("Parameters (prm) used by dx / dy / h", self.tbl_prm, self._add_parameter, self._remove_rows)
        btn_missing = QtWidgets.QPushButton("Declare missing")
        btn_missing.setToolTip("Add a prm row for every name used in dx/dy/h that is not declared yet.")
        btn_missing.clicked.connect(self._declare_missing)
        gp.layout().itemAt(gp.layout().count() - 1).layout().insertWidget(2, btn_missing)
        ll.addWidget(gp)
        split.addWidget(left)

        # ---- right: transitions, check, text
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.tbl_tr = self._table(["From", "To", "Probability", "dx (a)", "dy (b)", "h (Å)"])
        hdr = self.tbl_tr.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        for col, width in ((0, 70), (1, 70), (3, 90), (4, 90), (5, 80)):
            self.tbl_tr.setColumnWidth(col, width)
        gt = self._group("Transitions", self.tbl_tr, self._add_transition, self._remove_rows)
        btn_fill = QtWidgets.QPushButton("Add all from selected layer")
        btn_fill.setToolTip("Add a transition from the selected transition's source layer to every layer.")
        btn_fill.clicked.connect(self._fill_from_selected)
        gt.layout().itemAt(gt.layout().count() - 1).layout().insertWidget(2, btn_fill)
        rl.addWidget(gt, 3)
        self.lbl_check = QtWidgets.QLabel()
        self.lbl_check.setWordWrap(True)
        self.lbl_check.setTextFormat(Qt.RichText)
        rl.addWidget(self.lbl_check)
        self.txt = QtWidgets.QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        rl.addWidget(self._group("TOPAS-like view", self.txt), 2)
        split.addWidget(right)
        split.setSizes([480, 770])

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.cleared = False
        b_clear = bb.addButton("Stop using DIFFaX", QtWidgets.QDialogButtonBox.DestructiveRole)
        b_clear.setToolTip("Remove this definition; the generic Markov states stay as they are now.")
        b_clear.clicked.connect(self._clear)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        for t in (self.tbl_layers, self.tbl_vars, self.tbl_prm, self.tbl_tr):
            t.itemChanged.connect(self._changed)
        self.combo_frame.currentIndexChanged.connect(self._changed)
        self.combo_start.currentIndexChanged.connect(self._changed)

        self._load(model or topas_d023_template())

    # ------------------------------------------------------------------
    # widgets
    # ------------------------------------------------------------------
    @staticmethod
    def _table(headers: List[str]) -> QtWidgets.QTableWidget:
        t = QtWidgets.QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().setVisible(False)
        t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        t.horizontalHeader().setStretchLastSection(True)
        t.setAlternatingRowColors(True)
        return t

    def _group(self, title, widget, add: Optional[Callable] = None, remove: Optional[Callable] = None):
        box = QtWidgets.QGroupBox(title)
        v = QtWidgets.QVBoxLayout(box)
        v.addWidget(widget, 1)
        if add is not None:
            h = QtWidgets.QHBoxLayout()
            b_add = QtWidgets.QPushButton("Add")
            b_add.clicked.connect(add)
            b_rm = QtWidgets.QPushButton("Remove selected")
            b_rm.clicked.connect(lambda _=False, w=widget: remove(w))
            h.addWidget(b_add)
            h.addWidget(b_rm)
            h.addStretch(1)
            v.addLayout(h)
        return box

    def _layer_combo(self, table, row, col, names: Sequence[str], current: str):
        combo = QtWidgets.QComboBox()
        for n in names:
            combo.addItem(n if n else "(whole structure)", n)
        i = combo.findData(current)
        if i < 0 and current:
            combo.addItem(current, current)
            i = combo.count() - 1
        combo.setCurrentIndex(max(i, 0))
        combo.currentIndexChanged.connect(self._changed)
        table.setCellWidget(row, col, combo)

    def _check(self, table, row, col, value: bool):
        it = QtWidgets.QTableWidgetItem()
        it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
        it.setCheckState(Qt.Checked if value else Qt.Unchecked)
        table.setItem(row, col, it)

    # ------------------------------------------------------------------
    # load / read
    # ------------------------------------------------------------------
    def _load(self, model: DiffaxModel):
        self._loading = True
        try:
            self.combo_frame.setCurrentIndex(max(self.combo_frame.findData(model.frame), 0))
            self.tbl_layers.setRowCount(0)
            for l in model.layers:
                self._add_layer(l)
            self.tbl_vars.setRowCount(0)
            for v in model.variables:
                self._add_variable(v)
            self.tbl_prm.setRowCount(0)
            for p in model.parameters:
                self._add_parameter(p)
            self.tbl_tr.setRowCount(0)
            for t in model.transitions:
                self._add_transition(t)
            self._refresh_layer_choices(model.start_layer)
        finally:
            self._loading = False
        self._changed()

    def model(self) -> DiffaxModel:
        layers = []
        for r in range(self.tbl_layers.rowCount()):
            name = (self.tbl_layers.item(r, 0).text() if self.tbl_layers.item(r, 0) else "").strip()
            combo = self.tbl_layers.cellWidget(r, 1)
            if name:
                layers.append(DiffaxLayer(name, str(combo.currentData() or "") if combo else ""))
        variables = []
        for r in range(self.tbl_vars.rowCount()):
            txt = lambda c: self.tbl_vars.item(r, c).text() if self.tbl_vars.item(r, c) else ""  # noqa: E731
            name = txt(0).strip()
            if name:
                variables.append(DiffaxVariable(
                    name, _num(txt(1), 0.0), self.tbl_vars.item(r, 2).checkState() == Qt.Checked,
                    _num(txt(3), 0.0), _num(txt(4), 1.0), _num(txt(5), 0.05),
                ))
        parameters = []
        for r in range(self.tbl_prm.rowCount()):
            txt = lambda c: self.tbl_prm.item(r, c).text() if self.tbl_prm.item(r, c) else ""  # noqa: E731
            name = txt(0).strip()
            if name:
                parameters.append(DiffaxParameter(
                    name, _num(txt(1), 0.0), self.tbl_prm.item(r, 2).checkState() == Qt.Checked,
                    _num(txt(3)), _num(txt(4)),
                ))
        transitions = []
        for r in range(self.tbl_tr.rowCount()):
            src = self.tbl_tr.cellWidget(r, 0)
            dst = self.tbl_tr.cellWidget(r, 1)
            txt = lambda c: (self.tbl_tr.item(r, c).text() if self.tbl_tr.item(r, c) else "").strip()  # noqa: E731
            transitions.append(DiffaxTransition(
                str(src.currentData() or "") if src else "", str(dst.currentData() or "") if dst else "",
                txt(2) or "0", txt(3) or "0", txt(4) or "0", txt(5) or "0",
            ))
        return DiffaxModel(
            layers=layers, transitions=transitions, variables=variables, parameters=parameters,
            frame=str(self.combo_frame.currentData() or "normal"),
            start_layer=str(self.combo_start.currentData() or ""),
        )

    # ------------------------------------------------------------------
    # rows
    # ------------------------------------------------------------------
    def _layer_names(self) -> List[str]:
        out = []
        for r in range(self.tbl_layers.rowCount()):
            it = self.tbl_layers.item(r, 0)
            if it and it.text().strip():
                out.append(it.text().strip())
        return out

    def _add_layer(self, layer: Optional[DiffaxLayer] = None):
        if not isinstance(layer, DiffaxLayer):
            existing = set(self._layer_names())
            name = next(n for n in (chr(65 + i) for i in range(26)) if n not in existing)
            layer = DiffaxLayer(name)
        r = self.tbl_layers.rowCount()
        self.tbl_layers.insertRow(r)
        self.tbl_layers.setItem(r, 0, _item(layer.name))
        self._layer_combo(self.tbl_layers, r, 1, self._layer_types, layer.layer_type)
        if not self._loading:
            self._refresh_layer_choices()
            self._changed()

    def _add_variable(self, var: Optional[DiffaxVariable] = None):
        var = var if isinstance(var, DiffaxVariable) else DiffaxVariable(f"p{self.tbl_vars.rowCount() + 1}", 0.5, False)
        r = self.tbl_vars.rowCount()
        self.tbl_vars.insertRow(r)
        self.tbl_vars.setItem(r, 0, _item(var.name))
        self.tbl_vars.setItem(r, 1, _item(f"{var.value:g}"))
        self._check(self.tbl_vars, r, 2, var.scan)
        for c, v in ((3, var.minimum), (4, var.maximum), (5, var.step)):
            self.tbl_vars.setItem(r, c, _item(f"{v:g}"))
        if not self._loading:
            self._changed()

    def _add_parameter(self, p: Optional[DiffaxParameter] = None):
        p = p if isinstance(p, DiffaxParameter) else DiffaxParameter(f"prm{self.tbl_prm.rowCount() + 1}", 0.0)
        r = self.tbl_prm.rowCount()
        self.tbl_prm.insertRow(r)
        self.tbl_prm.setItem(r, 0, _item(p.name))
        self.tbl_prm.setItem(r, 1, _item(f"{p.value:.8g}"))
        self._check(self.tbl_prm, r, 2, p.refine)
        self.tbl_prm.setItem(r, 3, _item("" if p.minimum is None else f"{p.minimum:g}"))
        self.tbl_prm.setItem(r, 4, _item("" if p.maximum is None else f"{p.maximum:g}"))
        cur = self._current.get(p.name)
        self.tbl_prm.setItem(r, 5, _item("—" if cur is None else f"{float(cur):.8g}", editable=False))
        if not self._loading:
            self._changed()

    def _add_transition(self, t: Optional[DiffaxTransition] = None):
        names = self._layer_names()
        if not isinstance(t, DiffaxTransition):
            sel = self.tbl_tr.currentRow()
            src = self.tbl_tr.cellWidget(sel, 0).currentData() if sel >= 0 and self.tbl_tr.cellWidget(sel, 0) else None
            src = src or (names[0] if names else "A")
            t = DiffaxTransition(src, src, "0", "0", "0", "3.5")
        r = self.tbl_tr.rowCount()
        self.tbl_tr.insertRow(r)
        self._layer_combo(self.tbl_tr, r, 0, names, t.source)
        self._layer_combo(self.tbl_tr, r, 1, names, t.target)
        for c, v in ((2, t.probability), (3, t.dx), (4, t.dy), (5, t.h)):
            self.tbl_tr.setItem(r, c, _item(v))
        if not self._loading:
            self._changed()

    def _fill_from_selected(self):
        r = self.tbl_tr.currentRow()
        names = self._layer_names()
        src = self.tbl_tr.cellWidget(r, 0).currentData() if r >= 0 and self.tbl_tr.cellWidget(r, 0) else (names[0] if names else None)
        if not src:
            return
        have = {(self.tbl_tr.cellWidget(i, 0).currentData(), self.tbl_tr.cellWidget(i, 1).currentData())
                for i in range(self.tbl_tr.rowCount())}
        for dst in names:
            if (src, dst) not in have:
                self._add_transition(DiffaxTransition(src, dst, "0", "0", "0", "3.5"))

    def _declare_missing(self):
        m = self.model()
        declared = {p.name for p in m.parameters} | {v.name for v in m.variables}
        for name in m.parameter_names():
            if name not in declared:
                self._add_parameter(DiffaxParameter(name, float(self._current.get(name, 0.0) or 0.0)))

    def _remove_rows(self, table: QtWidgets.QTableWidget):
        rows = sorted({i.row() for i in table.selectedIndexes()} | ({table.currentRow()} if table.currentRow() >= 0 else set()), reverse=True)
        for r in rows:
            table.removeRow(r)
        if table is self.tbl_layers:
            self._refresh_layer_choices()
        self._changed()

    def _refresh_layer_choices(self, start: Optional[str] = None):
        names = self._layer_names()
        cur_start = start if start is not None else self.combo_start.currentData()
        self.combo_start.blockSignals(True)
        self.combo_start.clear()
        for n in names:
            self.combo_start.addItem(n, n)
        self.combo_start.setCurrentIndex(max(self.combo_start.findData(cur_start), 0))
        self.combo_start.blockSignals(False)
        for r in range(self.tbl_tr.rowCount()):
            for c in (0, 1):
                combo = self.tbl_tr.cellWidget(r, c)
                cur = combo.currentData() if combo else ""
                self._layer_combo(self.tbl_tr, r, c, names, cur)

    # ------------------------------------------------------------------
    # live check
    # ------------------------------------------------------------------
    def _changed(self, *_):
        if self._loading:
            return
        if self.sender() is self.tbl_layers:
            self._refresh_layer_choices()
        m = self.model()
        self.txt.setPlainText(m.syntax())
        n_grid = len(m.grid_points())
        self.lbl_grid.setText(f"Grid points: {n_grid}" + ("" if any(v.scan for v in m.variables) else " (no variable ticked: fixed probabilities)"))
        problems = m.validate()
        lines = []
        try:
            names, P = m.probability_matrix()
            for i, n in enumerate(names):
                s = P[i].sum()
                ok = abs(s - 1.0) < 1e-6
                lines.append(f"<span style='color:{OK_COLOR if ok else BAD_COLOR}'>{n}: Σp = {s:.4g}</span>")
        except Exception:  # noqa: BLE001
            pass
        bad_grid = 0
        if any(v.scan for v in m.variables) and not problems:
            bad_grid = sum(1 for values in m.grid_points() if m.validate(values))
        undeclared = [n for n in m.parameter_names() if n not in {p.name for p in m.parameters} and n not in self._current]
        text = "Rows at the current values: " + " · ".join(lines)
        if bad_grid:
            text += f"<br><span style='color:{BAD_COLOR}'>{bad_grid} grid point(s) give invalid probabilities and are skipped.</span>"
        if undeclared:
            text += f"<br><span style='color:{BAD_COLOR}'>Not declared and not a phase parameter: {', '.join(undeclared)} (use “Declare missing”).</span>"
        if problems:
            text += "<br>" + "<br>".join(f"<span style='color:{BAD_COLOR}'>{p}</span>" for p in problems)
        else:
            n_states = len(m.edges())
            text += f"<br><span style='color:{OK_COLOR}'>Valid: {len(m.layers)} layers, {n_states} transitions (= Markov states).</span>"
        self.lbl_check.setText(text)

    def _clear(self):
        self.cleared = True
        self.accept()

    def _accept(self):
        m = self.model()
        problems = m.validate()
        if problems:
            QtWidgets.QMessageBox.warning(self, "Stacking model", "\n".join(problems))
            return
        undeclared = [n for n in m.parameter_names() if n not in {p.name for p in m.parameters} and n not in self._current]
        if undeclared:
            QtWidgets.QMessageBox.warning(
                self, "Stacking model",
                "These names are used in dx/dy/h but are neither declared (prm) nor phase parameters:\n"
                + ", ".join(undeclared),
            )
            return
        self.accept()
