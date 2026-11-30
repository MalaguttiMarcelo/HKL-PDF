"""
Grid-search results of the project window.

* draw_grid_map: the Rwp map (heat map for two grid parameters, Rwp vs value
  for one, Rwp vs point for more), shared by the progress page and Results.
* TopasGridResults: Results tab of a TOPAS-stacking grid search — map, sortable
  table, the fit of any grid point (click the map or the table) and "Use this
  grid point".

The rows are stored in phase.sections["grid_results"] (saved with the
project); the fitted curves of each point are kept for the session.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .theme import tokens


def grid_names(points: List[Dict[str, float]]) -> List[str]:
    names: List[str] = []
    for g in points:
        for n in g or {}:
            if n not in names:
                names.append(n)
    return names


def fmt_grid(g: Dict[str, float]) -> str:
    return ", ".join(f"{n} = {v:g}" for n, v in (g or {}).items())


def draw_grid_map(fig, ax, points: List[Dict[str, float]], rwp, *, current: Optional[int] = None,
                  selected: Optional[int] = None, title: str = "Rwp map (%)"):
    """Draw the Rwp map on ax; returns the colorbar (or None) so the caller can remove it."""
    t = tokens()
    names = grid_names(points)
    z = np.array(rwp, float)
    have = np.isfinite(z)
    best = int(np.nanargmin(z)) if have.any() else None
    ax.set_title(title, fontsize=11, color=t["text"])
    cbar = None
    if len(names) == 2:
        xs = sorted({p.get(names[0]) for p in points if names[0] in p})
        ys = sorted({p.get(names[1]) for p in points if names[1] in p})
        Z = np.full((len(ys), len(xs)), np.nan)
        for p, v in zip(points, z):
            if names[0] in p and names[1] in p:
                Z[ys.index(p[names[1]]), xs.index(p[names[0]])] = v
        X, Y = np.meshgrid(xs, ys)
        mesh = ax.pcolormesh(X, Y, np.ma.masked_invalid(Z), shading="nearest", cmap="viridis_r")
        ax.scatter(X[~np.isfinite(Z)], Y[~np.isfinite(Z)], s=6, color=t["muted"], alpha=0.5)
        if have.any():
            cbar = fig.colorbar(mesh, ax=ax, label="Rwp (%)")
            cbar.ax.tick_params(labelsize=8, colors=t["muted"])
        if len(xs) * len(ys) <= 144:
            lo, hi = (np.nanmin(Z), np.nanmax(Z)) if have.any() else (0, 1)
            for (iy, ix), v in np.ndenumerate(Z):
                if v == v:
                    dark = (v - lo) / (hi - lo + 1e-12) > 0.5
                    ax.text(xs[ix], ys[iy], f"{v:.1f}", ha="center", va="center", fontsize=7,
                            color="white" if dark else "black")
        if best is not None:
            ax.plot(points[best][names[0]], points[best][names[1]], marker="*", ms=16, mfc="#f59e0b", mec="black")
        if selected is not None and 0 <= selected < len(points):
            ax.plot(points[selected].get(names[0]), points[selected].get(names[1]), marker="o", ms=16,
                    mfc="none", mec="#ec4899", mew=2.2)
        if current is not None and 0 <= current < len(points):
            ax.plot(points[current].get(names[0]), points[current].get(names[1]), marker="s", ms=14,
                    mfc="none", mec="#dc2626", mew=2)
        ax.set_xlabel(names[0], fontsize=9, color=t["muted"])
        ax.set_ylabel(names[1], fontsize=9, color=t["muted"])
        return cbar
    x = grid_x(points)
    ax.set_xlabel(names[0] if len(names) == 1 else "Grid point", fontsize=9, color=t["muted"])
    order = np.argsort(x)
    ok = order[have[order]]
    ax.plot(x[ok], z[ok], "-o", color="#1d4ed8", ms=4, lw=1.4)
    if best is not None:
        ax.plot(x[best], z[best], marker="*", ms=16, mfc="#f59e0b", mec="black", ls="none")
    if selected is not None and 0 <= selected < len(points) and have[selected]:
        ax.plot(x[selected], z[selected], marker="o", ms=14, mfc="none", mec="#ec4899", mew=2.2, ls="none")
    if current is not None and 0 <= current < len(points):
        ax.axvline(x[current], color="#dc2626", lw=1.5, ls="--")
    fin = x[np.isfinite(x)]
    if fin.size:
        pad = 0.5 * ((np.ptp(fin) / max(len(fin) - 1, 1)) or 1.0)
        ax.set_xlim(fin.min() - pad, fin.max() + pad)
    ax.set_ylabel("Rwp (%)", fontsize=9, color=t["muted"])
    return None


def grid_x(points: List[Dict[str, float]]) -> np.ndarray:
    names = grid_names(points)
    if len(names) == 1:
        return np.array([p.get(names[0], np.nan) for p in points], float)
    return np.arange(1, len(points) + 1, dtype=float)


def nearest_point(points: List[Dict[str, float]], x: float, y: float, ax) -> Optional[int]:
    """Grid point closest to a click (in axis-fraction units)."""
    names = grid_names(points)
    if not points:
        return None
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    if len(names) == 2:
        px = np.array([p.get(names[0], np.nan) for p in points], float)
        py = np.array([p.get(names[1], np.nan) for p in points], float)
        d = ((px - x) / (x1 - x0 or 1)) ** 2 + ((py - y) / (y1 - y0 or 1)) ** 2
    else:
        d = ((grid_x(points) - x) / (x1 - x0 or 1)) ** 2
    d = np.where(np.isfinite(d), d, np.inf)
    return int(np.argmin(d)) if np.isfinite(d).any() else None


class _NumItem(QtWidgets.QTableWidgetItem):
    def __lt__(self, other):
        try:
            return float(self.data(Qt.UserRole)) < float(other.data(Qt.UserRole))
        except (TypeError, ValueError):
            return super().__lt__(other)


class TopasGridResults(QtWidgets.QWidget):
    """Results of a TOPAS-stacking grid search: map, table, fit of any point."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.lbl = QtWidgets.QLabel()
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        self.fig = Figure(figsize=(10, 4), constrained_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumHeight(340)
        self.ax_map = self.fig.add_subplot(1, 2, 1)
        self.ax_fit = self.fig.add_subplot(1, 2, 2)
        self.canvas.mpl_connect("button_press_event", self._map_clicked)
        lay.addWidget(self.canvas, 3)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._table_selected)
        lay.addWidget(self.table, 2)
        row = QtWidgets.QHBoxLayout()
        self.btn_apply = QtWidgets.QPushButton("Use this grid point")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.setToolTip("Write this point's grid values and refined parameters into the phase, then calculate.")
        self.btn_apply.clicked.connect(self._apply)
        self.btn_best = QtWidgets.QPushButton("Show the best point")
        self.btn_best.clicked.connect(lambda: self.select(self._best()))
        self.btn_copy = QtWidgets.QPushButton("Copy table")
        self.btn_copy.clicked.connect(self._copy)
        for b in (self.btn_apply, self.btn_best, self.btn_copy):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.rows: List[Dict[str, Any]] = []
        self.curves: Dict[int, Dict[str, Any]] = {}
        self.selected: Optional[int] = None
        self.on_apply: Optional[Callable[[Dict[str, Any]], None]] = None
        self._cbar = None
        self._dataset_id: Optional[str] = None

    # ------------------------------------------------------------------
    def set_data(self, section: Dict[str, Any], curves: Optional[Dict[int, Dict[str, Any]]] = None,
                 dataset_id: Optional[str] = None):
        self.rows = [dict(r) for r in (section or {}).get("rows") or []]
        self.curves = dict(curves or {})
        self._dataset_id = dataset_id
        self.lbl.setText(self._summary(section))
        names = grid_names([r.get("grid") or {} for r in self.rows])
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(2 + len(names))
        self.table.setHorizontalHeaderLabels(["Point", *names, "Rwp (%)"])
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            vals = [r.get("point", i) + 1, *[(r.get("grid") or {}).get(n, np.nan) for n in names], r.get("rwp", np.nan)]
            for j, v in enumerate(vals):
                text = str(v) if j == 0 else (f"{v:.3f}" if j == len(vals) - 1 else f"{v:g}")
                if j == len(vals) - 1 and r.get("stopped"):
                    text += " (stopped)"
                it = _NumItem(text)
                it.setData(Qt.UserRole, float(v))
                it.setData(Qt.UserRole + 1, i)
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        self.table.blockSignals(False)
        self.selected = None
        self.select(self._best())

    def _summary(self, section) -> str:
        if not self.rows:
            return "No grid search has been run for this phase."
        b = self._best()
        best = self.rows[b] if b is not None else {}
        what = "each refined from the same starting values" if section.get("refined", True) else "calculated only"
        when = f" · {section.get('date')}" if section.get("date") else ""
        return (f"<b>{len(self.rows)}</b> grid point(s), {what}{when}. Best Rwp "
                f"<b>{best.get('rwp', float('nan')):.2f} %</b> at {fmt_grid(best.get('grid'))}. "
                "Click the map or a table row to see that point's fit.")

    def _best(self) -> Optional[int]:
        z = np.array([r.get("rwp", np.nan) for r in self.rows], float)
        return int(np.nanargmin(z)) if np.isfinite(z).any() else None

    def select(self, i: Optional[int]):
        if i is None or not 0 <= i < len(self.rows):
            self._redraw()
            return
        self.selected = i
        self.table.blockSignals(True)
        for k in range(self.table.rowCount()):
            it = self.table.item(k, 0)
            if it is not None and it.data(Qt.UserRole + 1) == i:
                self.table.selectRow(k)
                self.table.scrollToItem(it)
                break
        self.table.blockSignals(False)
        self._redraw()

    def _table_selected(self):
        items = self.table.selectedItems()
        if items:
            self.select(int(items[0].data(Qt.UserRole + 1)))

    def _map_clicked(self, event):
        if event.inaxes is not self.ax_map or event.xdata is None:
            return
        pts = [r.get("grid") or {} for r in self.rows]
        i = nearest_point(pts, event.xdata, event.ydata if event.ydata is not None else 0.0, self.ax_map)
        if i is not None:
            self.select(i)

    def _redraw(self):
        t = tokens()
        if self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:  # noqa: BLE001
                pass
            self._cbar = None
        self.fig.set_facecolor(t["base"])
        for ax in (self.ax_map, self.ax_fit):
            ax.clear()
            ax.set_facecolor(t["base"])
            ax.tick_params(labelsize=9, colors=t["muted"])
            for spine in ax.spines.values():
                spine.set_color(t["border"])
        pts = [r.get("grid") or {} for r in self.rows]
        if self.rows:
            self._cbar = draw_grid_map(self.fig, self.ax_map, pts, [r.get("rwp", np.nan) for r in self.rows],
                                       selected=self.selected)
        self._draw_fit(t)
        self.btn_apply.setEnabled(self.selected is not None and bool(self.rows[self.selected].get("params")))
        self.canvas.draw_idle()

    def _draw_fit(self, t):
        ax = self.ax_fit
        i = self.selected
        if i is None:
            ax.set_title("Fit of the selected grid point", fontsize=11, color=t["text"])
            return
        r = self.rows[i]
        ax.set_title(f"Point {r.get('point', i) + 1}: {fmt_grid(r.get('grid'))} · Rwp {r.get('rwp', np.nan):.2f} %",
                     fontsize=10, color=t["text"])
        curves = self.curves.get(int(r.get("point", i))) or {}
        if not curves:
            ax.text(0.5, 0.5, "The fit of this point is not in memory\n(grid search from an earlier session).\n"
                    "\"Use this grid point\" applies it and calculates.",
                    ha="center", va="center", transform=ax.transAxes, color=t["muted"], fontsize=9)
            return
        key = self._dataset_id if self._dataset_id in curves else next(iter(curves))
        rr, ge, gf = (np.asarray(v, float) for v in curves[key])
        off = 1.2 * (np.nanmax(ge) - np.nanmin(ge)) * 0.5 if ge.size else 0.0
        ax.plot(rr, ge, ".", ms=2.5, color=t["text"], label="G(r) data")
        ax.plot(rr, gf, "-", lw=1.2, color="#dc2626", label="G(r) model")
        ax.plot(rr, ge - gf - off, "-", lw=0.9, color="#16a34a", label="difference (offset)")
        ax.axhline(-off, color=t["border"], lw=0.7)
        ax.set_xlabel("r (Å)", fontsize=9, color=t["muted"])
        ax.set_ylabel("G(r)", fontsize=9, color=t["muted"])
        ax.legend(fontsize=8, loc="upper right")

    def _apply(self):
        if self.selected is None or self.on_apply is None:
            return
        self.on_apply(dict(self.rows[self.selected]))

    def _copy(self):
        names = grid_names([r.get("grid") or {} for r in self.rows])
        lines = ["\t".join(["Point", *names, "Rwp"])]
        for i, r in enumerate(self.rows):
            lines.append("\t".join([str(r.get("point", i) + 1),
                                    *[f"{(r.get('grid') or {}).get(n, np.nan):g}" for n in names],
                                    f"{r.get('rwp', np.nan):.4f}"]))
        QtWidgets.QApplication.clipboard().setText("\n".join(lines))
