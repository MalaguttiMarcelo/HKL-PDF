"""
P-grid heat map of a DIFFaX / TOPAS-style grid search (e.g. P_alt x f_slip).

Each cell is the best Rwp found at that pair of grid-variable values (best
over every other searched quantity), annotated like the TOPAS grid figures;
the best cell is starred. Clicking a cell selects its candidate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6 import QtCore, QtWidgets

from .plots import MplPlot


def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


class ProbabilityHeatmap(QtWidgets.QWidget):
    candidateSelected = QtCore.Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("x:"))
        self.combo_x = QtWidgets.QComboBox()
        bar.addWidget(self.combo_x)
        bar.addWidget(QtWidgets.QLabel("y:"))
        self.combo_y = QtWidgets.QComboBox()
        bar.addWidget(self.combo_y)
        self.chk_values = QtWidgets.QCheckBox("Show Rwp values")
        self.chk_values.setChecked(True)
        bar.addWidget(self.chk_values)
        bar.addStretch(1)
        self.lbl = QtWidgets.QLabel()
        bar.addWidget(self.lbl)
        lay.addLayout(bar)
        self.plot = MplPlot(title="")
        lay.addWidget(self.plot, 1)
        self.empty = QtWidgets.QLabel(
            "No DIFFaX / TOPAS grid results yet.\n"
            "Tick two grid variables (e.g. P_alt and f_slip) in the DIFFaX stacking editor "
            "and run Refine grid search."
        )
        self.empty.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(self.empty)

        self._rows: List[Dict[str, Any]] = []
        self._cells: Dict[Tuple[float, float], Dict[str, Any]] = {}
        self._axes_values: Tuple[np.ndarray, np.ndarray] = (np.zeros(0), np.zeros(0))
        self._cbar = None
        self.title = "probability grid"

        self.combo_x.currentIndexChanged.connect(self._redraw)
        self.combo_y.currentIndexChanged.connect(self._redraw)
        self.chk_values.toggled.connect(self._redraw)
        self.plot.canvas.mpl_connect("button_press_event", self._on_click)

    # ------------------------------------------------------------------
    def set_rows(self, rows: List[Dict[str, Any]]) -> None:
        self._rows = [r for r in rows or [] if r.get("diffax_values")]
        names: List[str] = []
        for r in self._rows:
            for n in r["diffax_values"]:
                if n not in names:
                    names.append(n)
        varying = [
            n for n in names
            if len({round(_f(r["diffax_values"].get(n)), 10) for r in self._rows}) > 1
        ]
        for combo, default_index in ((self.combo_x, 0), (self.combo_y, 1)):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for n in varying:
                combo.addItem(n, n)
            index = combo.findData(current)
            if index < 0:
                index = min(default_index, combo.count() - 1)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self._redraw()

    # ------------------------------------------------------------------
    def _redraw(self, *_):
        xname = self.combo_x.currentData()
        yname = self.combo_y.currentData()
        ok = bool(self._rows and xname)
        self.plot.setVisible(ok)
        self.empty.setVisible(not ok)
        if not ok:
            self.lbl.setText("")
            return
        if not yname or yname == xname:
            yname = None

        best: Dict[Tuple[float, float], Dict[str, Any]] = {}
        for r in self._rows:
            rwp = _f(r.get("rwp"))
            if not np.isfinite(rwp):
                continue
            x = round(_f(r["diffax_values"].get(xname)), 10)
            y = round(_f(r["diffax_values"].get(yname)), 10) if yname else 0.0
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            if (x, y) not in best or rwp < _f(best[(x, y)].get("rwp"), np.inf):
                best[(x, y)] = r
        self._cells = best
        xs = np.array(sorted({k[0] for k in best}))
        ys = np.array(sorted({k[1] for k in best}))
        self._axes_values = (xs, ys)

        fig, ax = self.plot.fig, self.plot.ax
        if self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:  # noqa: BLE001
                pass
            self._cbar = None
        ax.clear()
        if not best:
            self.plot.canvas.draw_idle()
            return

        grid = np.full((ys.size, xs.size), np.nan)
        for (x, y), r in best.items():
            grid[np.searchsorted(ys, y), np.searchsorted(xs, x)] = _f(r.get("rwp"))
        (bx, by), brow = min(best.items(), key=lambda kv: _f(kv[1].get("rwp"), np.inf))
        brwp = _f(brow.get("rwp"))

        masked = np.ma.masked_invalid(grid)
        # A few failed fits must not wash out the scale: clip at the 98th percentile.
        vmin = float(np.nanmin(grid))
        vmax = float(np.nanpercentile(grid, 98)) if np.isfinite(grid).sum() > 10 else float(np.nanmax(grid))
        if vmax <= vmin:
            vmax = float(np.nanmax(grid)) if np.nanmax(grid) > vmin else vmin + 1e-6
        im = ax.imshow(
            masked, origin="lower", aspect="auto", cmap="coolwarm", interpolation="nearest",
            extent=self._extent(xs, ys), vmin=vmin, vmax=vmax,
        )
        self._cbar = fig.colorbar(im, ax=ax, extend="max" if vmax < np.nanmax(grid) else "neither")
        self._cbar.set_label(r"$R_\mathrm{wp}$ (%)")
        ax.plot([bx], [by], marker="*", markersize=16, color="gold", markeredgecolor="black", zorder=5)

        n_cells = int(np.isfinite(grid).sum())
        if self.chk_values.isChecked() and n_cells <= 2500:
            lo, hi = np.nanmin(grid), np.nanmax(grid)
            span = (hi - lo) or 1.0
            size = max(3.0, min(9.0, 260.0 / max(xs.size, 1)))
            for (x, y), r in best.items():
                v = _f(r.get("rwp"))
                t = (v - lo) / span
                ax.text(
                    x, y, f"{v:.3f}", ha="center", va="center", fontsize=size,
                    color="white" if (t < 0.18 or t > 0.82) else "black",
                )

        ax.set_xlabel(xname)
        ax.set_ylabel(yname or "")
        if not yname:
            ax.set_yticks([])
        best_text = f"{xname}={bx:.4f}" + (f", {yname}={by:.4f}" if yname else "")
        ax.set_title(
            f"{self.title}\ncompleted points: {len(self._rows)} | best: {best_text}, Rwp={brwp:.4f}%",
            fontsize=10,
        )
        self.lbl.setText(f"{n_cells} grid cells")
        self.plot.canvas.draw_idle()

    @staticmethod
    def _extent(xs: np.ndarray, ys: np.ndarray):
        def edges(v):
            if v.size == 1:
                return v[0] - 0.5, v[0] + 0.5
            d = np.diff(v)
            return v[0] - d[0] / 2, v[-1] + d[-1] / 2

        x0, x1 = edges(xs)
        y0, y1 = edges(ys)
        return (x0, x1, y0, y1)

    def _on_click(self, event) -> None:
        if event.inaxes is not self.plot.ax or event.xdata is None or not self._cells:
            return
        xs, ys = self._axes_values
        if xs.size == 0:
            return
        x = xs[np.argmin(np.abs(xs - event.xdata))]
        y = ys[np.argmin(np.abs(ys - event.ydata))] if ys.size else 0.0
        row = self._cells.get((x, y))
        if row is not None:
            self.candidateSelected.emit(row)
