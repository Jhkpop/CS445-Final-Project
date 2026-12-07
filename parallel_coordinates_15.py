#!/usr/bin/env python3
"""
Interactive Parallel Coordinates Viewer
=======================================
Built with tkinter (GUI) + matplotlib (plotting). Requires numpy (a matplotlib
dependency), so no extra installs are needed.

Features
--------
* Load any CSV (numeric columns become axes, text columns can be used for color)
  or use the built-in sample dataset.
* Show / hide axes, re-order them (Up / Down), invert individual axes.
* Color lines by a categorical or numeric column, choose the colormap.
* Per-axis min-max normalization or one shared scale for every axis.
* Adjustable opacity and line width.
* Click a data point (or any line belonging to it) to select that row: its lines
  turn black and 1.2x wider, and its values are listed in the side panel. Click
  it again, or click empty space, to deselect. Only rows that pass the current
  brushes can be picked.
* Zoom with the scroll wheel (centred on the cursor, zooming out fully restores
  the default view) and pan by dragging with the right mouse button. A right
  click without dragging on an axis still clears that axis' brush.
* No value sits on the bottom of an axis: the bottom is extended one data unit
  below the lowest value (a minimum of 0 gives an axis bottom of -1). On an
  inverted axis the end that is at the bottom, the maximum, is extended instead.
* Starts in a maximised window ("windowed full screen", title bar kept). F11
  switches to true fullscreen and back; Escape leaves fullscreen mode.
* Drag an axis up or down: press on the axis line itself (within a few pixels)
  and move the mouse. The whole axis (line, ticks, title, brush and its values)
  slides vertically, and every line, fan and intersection dot follows. In the two
  paired layouts the two axes that share a line move together; switching from
  plain parallel coordinates to a paired layout snaps the right axis of each
  merged pair to the left one's position (they become one line). This takes
  priority over selecting a data point at the axis, so a plain click on the axis
  line selects nothing. "Reset axis positions" puts all axes back.
* Axes are taken in consecutive pairs: (1,2), (3,4), (5,6), ... For each pair:
  - "Fan to origin": every value on the left axis is joined by a dotted line to
    the base (origin) of the right axis.
  - "Reverse fan": every value on the right axis is joined by a dotted line to
    the base (origin) of the left axis.
  - "Intersection points": each row's two fan lines cross at one point, which
    is marked with a dot. Everything follows the coloring and brushing.
  In the two paired layouts, if the number of visible axes is odd, the last axis
  (and its values) is duplicated so that every axis has a partner; the copy is
  labeled "<domain name> dup". Plain parallel coordinates never duplicates.
* Three layout buttons (the active one is grayed out):
  - "Parallel coordinates": ordinary, uncombined axes. No fans, no dots.
  - "Represented paired parallel coordinates": axes (2,3), (4,5), (6,7), ... share
    one vertical axis (first axis' ticks on the left, second axis' ticks on the
    right) so the fan pairs (1,2), (3,4), (5,6) ... chain together. The original
    lines, the fans and the intersection dots are drawn. Brushing works on either
    half of a shared axis.
  - "Paired parallel coordinates": the same layout, but the original lines and the
    fans are hidden; only the intersection dots and a line per row joining its
    dots are drawn: pair (1,2) -> pair (3,4) -> pair (5,6) -> ...

Run:  python parallel_coordinates.py
"""

import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

NONE_LABEL = "(none)"
AXIS_GRAB_PX = 8       # pixels either side of an axis line that grab it for dragging
PICK_TOLERANCE = 6      # pixels: how close a click must be to a row's lines or dots
ZOOM_STEP = 0.85       # view size multiplier per scroll notch (zoom in)
MAX_ZOOM = 40.0        # how far in you can zoom (relative to the default view)
PAN_THRESHOLD = 4      # pixels a right-button press must move to count as a pan
MODE_PC = "pc"          # parallel coordinates (uncombined axes)
MODE_RPPC = "rppc"      # represented paired parallel coordinates (combined axes)
MODE_PPC = "ppc"        # paired parallel coordinates (combined axes + dot-to-dot lines)
MODE_LABELS = [
    (MODE_PC, "Parallel coordinates"),
    (MODE_RPPC, "Represented paired\nparallel coordinates"),
    (MODE_PPC, "Paired parallel\ncoordinates"),
]
CMAPS = ["viridis", "plasma", "inferno", "turbo", "coolwarm", "RdYlBu_r", "Spectral", "cividis"]
BRUSH_TOLERANCE = 0.12      # how close (in axis units) a click must be to an axis
N_TICKS = 5


# --------------------------------------------------------------------------- #
# Data handling
# --------------------------------------------------------------------------- #
class Dataset:
    """Holds numeric columns (float arrays) and categorical columns (string lists)."""

    def __init__(self, numeric, categorical, name="dataset"):
        self.numeric = numeric            # dict: name -> np.ndarray
        self.categorical = categorical    # dict: name -> list[str]
        self.name = name

    @property
    def n_rows(self):
        return len(next(iter(self.numeric.values())))

    @classmethod
    def from_csv(cls, path):
        with open(path, newline="", encoding="utf-8-sig") as f:
            sample = f.read(4096)
            f.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel
            rows = [r for r in csv.reader(f, dialect) if r]

        if len(rows) < 2:
            raise ValueError("The file needs a header row and at least one data row.")

        header = [h.strip() or f"col{i}" for i, h in enumerate(rows[0])]
        body = [r for r in rows[1:] if len(r) >= len(header)]
        raw = {h: [r[i].strip() for r in body] for i, h in enumerate(header)}

        numeric, categorical = {}, {}
        for h, values in raw.items():
            try:
                numeric[h] = np.array([float(v) if v != "" else np.nan for v in values])
            except ValueError:
                categorical[h] = values

        if len(numeric) < 2:
            raise ValueError("Need at least two numeric columns to draw parallel coordinates.")

        # Drop rows containing missing numeric values
        keep = np.all(np.column_stack(list(numeric.values())) == np.column_stack(list(numeric.values())), axis=1)
        if not keep.all():
            numeric = {k: v[keep] for k, v in numeric.items()}
            categorical = {k: [x for x, ok in zip(v, keep) if ok] for k, v in categorical.items()}

        return cls(numeric, categorical, name=path.replace("\\", "/").split("/")[-1])

    @classmethod
    def sample(cls):
        """Iris-like synthetic data (3 species x 50 samples)."""
        rng = np.random.default_rng(0)
        specs = {
            "setosa":     ([5.0, 3.4, 1.5, 0.25], [0.35, 0.38, 0.17, 0.10]),
            "versicolor": ([5.9, 2.8, 4.3, 1.30], [0.50, 0.31, 0.47, 0.20]),
            "virginica":  ([6.6, 3.0, 5.5, 2.00], [0.60, 0.32, 0.55, 0.27]),
        }
        blocks, species = [], []
        for sp, (mean, sd) in specs.items():
            blocks.append(np.abs(rng.normal(mean, sd, size=(50, 4))))
            species += [sp] * 50
        data = np.vstack(blocks)
        names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        numeric = {n: data[:, i] for i, n in enumerate(names)}
        return cls(numeric, {"species": species}, name="sample (iris-like)")


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
class ParallelCoordinatesApp:
    def __init__(self, root):
        self.root = root
        root.title("Parallel Coordinates Viewer")
        root.geometry("1250x720")
        root.resizable(True, True)

        self.is_fullscreen = False
        root.bind("<F11>", self.toggle_fullscreen)
        root.bind("<Escape>", self.exit_fullscreen)

        self.ds = None
        self.order = []             # axis order (all numeric names)
        self.visible = set()        # names currently shown
        self.inverted = set()       # names with flipped direction
        self.brushes = {}           # name -> (lo, hi) in normalized display coords [0, 1]

        # drawing state used by mouse interaction
        self.ax = None
        self.view = None            # (base x limits, xlim, ylim) while zoomed, else None
        self.offsets = {}           # axis name -> vertical offset (in axis heights) from dragging
        self.col_off = [0.0]        # offset of each drawn column
        self.col_keys = []          # key of each drawn column in self.offsets
        self.axis_drag = None       # state while an axis is being dragged vertically
        self.pan = None             # right-button press state: dict while pressed
        self.selected_row = None    # index of the clicked (highlighted) data row
        self.geom = None            # (segments (S,2,2), row index (S,)) used for click picking
        self.drawn_cols = []
        self.drag = None            # (col_index, start_y, patch)
        self.mode = MODE_PC         # layout mode, see MODE_* constants
        self.col_pos = []           # x position of each drawn column
        self.col_side = []          # -1 / +1 = left / right half of a combined axis, 0 = alone

        # tk variables
        self.color_by = tk.StringVar(value=NONE_LABEL)
        self.cmap = tk.StringVar(value="viridis")
        self.normalize = tk.BooleanVar(value=False)
        self.alpha = tk.DoubleVar(value=0.6)
        self.linewidth = tk.DoubleVar(value=1.2)
        self.status = tk.StringVar(value="")

        self._build_ui()
        self.set_dataset(Dataset.sample())
        self._maximize_window()

    def _maximize_window(self):
        """Start in a maximised window (title bar kept) - 'windowed full screen'."""
        try:
            self.root.state("zoomed")                   # Windows / macOS
        except tk.TclError:
            try:
                self.root.attributes("-zoomed", True)   # most Linux window managers
            except tk.TclError:
                w, h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
                self.root.geometry(f"{w}x{h}+0+0")

    # ------------------------------------------------------------------ UI --
    def _build_ui(self):
        # Top navigation bar: file loading and window display controls.
        nav_bar = ttk.Frame(self.root, padding=(10, 6))
        nav_bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(
            nav_bar, text="Parallel Coordinates Viewer",
            font=("TkDefaultFont", 11, "bold")
        ).pack(side=tk.LEFT, padx=(0, 16))

        ttk.Button(nav_bar, text="Load CSV…", command=self.load_csv).pack(
            side=tk.LEFT, padx=3
        )
        self.fullscreen_btn = ttk.Button(
            nav_bar, text="Enter Fullscreen (F11)", command=self.toggle_fullscreen
        )
        self.fullscreen_btn.pack(side=tk.RIGHT, padx=3)

        ttk.Separator(self.root, orient=tk.HORIZONTAL).pack(fill=tk.X)

        # Main content area: controls on the left and the plot on the right.
        content = ttk.Frame(self.root)
        content.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        panel = ttk.Frame(content, padding=8, width=320)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        panel.pack_propagate(False)

        # Axes list
        ttk.Label(panel, text="Axes  (double-click = show/hide)").pack(anchor=tk.W)
        lb_frame = ttk.Frame(panel)
        lb_frame.pack(fill=tk.X)
        self.listbox = tk.Listbox(
            lb_frame, height=10, exportselection=False, activestyle="none"
        )
        sb = ttk.Scrollbar(lb_frame, command=self.listbox.yview)
        self.listbox.config(yscrollcommand=sb.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.bind("<Double-Button-1>", lambda e: self.toggle_visible())

        # Arrange axis controls in a compact 2x2 grid.
        btns = ttk.Frame(panel)
        btns.pack(fill=tk.X, pady=4)
        axis_buttons = (
            ("Move Up", lambda: self.move(-1), 0, 0),
            ("Move Down", lambda: self.move(1), 0, 1),
            ("Show / Hide Axis", self.toggle_visible, 1, 0),
            ("Invert Axis", self.invert_axis, 1, 1),
        )
        for text, cmd, row, column in axis_buttons:
            button = ttk.Button(btns, text=text, command=cmd)
            button.grid(row=row, column=column, sticky="ew", padx=2, pady=2)
        btns.columnconfigure(0, weight=1, uniform="axis_controls")
        btns.columnconfigure(1, weight=1, uniform="axis_controls")

        # Keep all coordinate-layout choices together in one labeled group.
        mode_group = ttk.LabelFrame(panel, text="Coordinate Layout", padding=6)
        mode_group.pack(fill=tk.X, pady=(6, 2))
        self.mode_btns = {}
        for mode, text in MODE_LABELS:
            btn = ttk.Button(
                mode_group, text=text, command=lambda m=mode: self.set_mode(m)
            )
            btn.pack(fill=tk.X, pady=2)
            self.mode_btns[mode] = btn
        self._update_mode_buttons()

        ttk.Separator(panel).pack(fill=tk.X, pady=8)

        # Color
        ttk.Label(panel, text="Color by").pack(anchor=tk.W)
        self.color_box = ttk.Combobox(
            panel, textvariable=self.color_by, state="readonly"
        )
        self.color_box.pack(fill=tk.X)
        self.color_box.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        ttk.Label(
            panel, text="Colormap (numeric coloring)"
        ).pack(anchor=tk.W, pady=(6, 0))
        cmap_box = ttk.Combobox(
            panel, textvariable=self.cmap, values=CMAPS, state="readonly"
        )
        cmap_box.pack(fill=tk.X)
        cmap_box.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        ttk.Separator(panel).pack(fill=tk.X, pady=8)

        # Style
        ttk.Checkbutton(
            panel, text="Normalize each axis", variable=self.normalize,
            command=self.structural_change
        ).pack(anchor=tk.W)

        ttk.Label(panel, text="Opacity").pack(anchor=tk.W, pady=(6, 0))
        ttk.Scale(
            panel, from_=0.02, to=1.0, variable=self.alpha,
            command=lambda v: self.redraw()
        ).pack(fill=tk.X)
        ttk.Label(panel, text="Line width").pack(anchor=tk.W, pady=(6, 0))
        ttk.Scale(
            panel, from_=0.3, to=4.0, variable=self.linewidth,
            command=lambda v: self.redraw()
        ).pack(fill=tk.X)

        ttk.Separator(panel).pack(fill=tk.X, pady=8)
        ttk.Button(
            panel, text="Clear brushes", command=self.clear_brushes
        ).pack(fill=tk.X)
        ttk.Button(
            panel, text="Reset axis positions", command=self.reset_offsets
        ).pack(fill=tk.X, pady=(2, 0))
        ttk.Label(
            panel, text="Brush: drag on an axis.\nRight-click an axis to clear it.\nDrag an axis line to move it up/down.\nScroll to zoom, right-drag to pan.",
            foreground="#555"
        ).pack(anchor=tk.W, pady=6)
        ttk.Label(
            panel, textvariable=self.status, wraplength=280, foreground="#222"
        ).pack(anchor=tk.W)

        # Plot area
        plot_frame = ttk.Frame(content)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)

    def toggle_fullscreen(self, event=None):
        """Toggle between fullscreen and a normal resizable window."""
        self.is_fullscreen = not self.is_fullscreen
        self.root.attributes("-fullscreen", self.is_fullscreen)
        self.fullscreen_btn.config(
            text=("Exit Fullscreen (F11)" if self.is_fullscreen
                  else "Enter Fullscreen (F11)")
        )
        return "break"

    def exit_fullscreen(self, event=None):
        """Leave fullscreen mode when Escape is pressed."""
        if self.is_fullscreen:
            self.is_fullscreen = False
            self.root.attributes("-fullscreen", False)
            self.fullscreen_btn.config(text="Enter Fullscreen (F11)")
        return "break"

    # ---------------------------------------------------------- data/state --
    def load_csv(self):
        path = filedialog.askopenfilename(
            title="Open CSV", filetypes=[("CSV / text", "*.csv *.tsv *.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.set_dataset(Dataset.from_csv(path))
        except Exception as exc:
            messagebox.showerror("Could not load file", str(exc))

    def set_dataset(self, ds):
        self.ds = ds
        self.order = list(ds.numeric.keys())
        self.visible = set(self.order)
        self.inverted.clear()
        self.brushes.clear()
        self.selected_row = None
        self.offsets.clear()
        self.axis_drag = None
        self.mode = MODE_PC
        self._update_mode_buttons()

        options = [NONE_LABEL] + list(ds.categorical) + list(ds.numeric)
        self.color_box["values"] = options
        if ds.categorical:
            self.color_by.set(next(iter(ds.categorical)))
        else:
            self.color_by.set(self.order[0])

        self.refresh_listbox(select=0)
        self.redraw()

    def refresh_listbox(self, select=None):
        self.listbox.delete(0, tk.END)
        for name in self.order:
            box = "☑" if name in self.visible else "☐"
            flip = "  ↕" if name in self.inverted else ""
            self.listbox.insert(tk.END, f"{box} {name}{flip}")
        if select is not None and self.order:
            select = max(0, min(select, len(self.order) - 1))
            self.listbox.selection_set(select)
            self.listbox.see(select)

    def selected_index(self):
        sel = self.listbox.curselection()
        return sel[0] if sel else None

    def structural_change(self):
        """Any change that alters axis coordinates invalidates existing brushes."""
        self.brushes.clear()
        self.redraw()

    def toggle_visible(self):
        i = self.selected_index()
        if i is None:
            return
        name = self.order[i]
        self.visible.symmetric_difference_update({name})
        self.refresh_listbox(select=i)
        self.structural_change()

    def invert_axis(self):
        i = self.selected_index()
        if i is None:
            return
        name = self.order[i]
        self.inverted.symmetric_difference_update({name})
        self.refresh_listbox(select=i)
        self.structural_change()

    def move(self, step):
        i = self.selected_index()
        if i is None:
            return
        j = i + step
        if not 0 <= j < len(self.order):
            return
        self.order[i], self.order[j] = self.order[j], self.order[i]
        self.refresh_listbox(select=j)
        self.structural_change()

    @property
    def combined(self):
        return self.mode != MODE_PC

    def set_mode(self, mode):
        self.mode = mode
        self._update_mode_buttons()
        self.redraw()

    def _update_mode_buttons(self):
        for mode, btn in self.mode_btns.items():
            btn.config(state=tk.DISABLED if mode == self.mode else tk.NORMAL)

    def layout_positions(self, m):
        """x position and side (-1 / 0 / +1) for each of m visible columns.

        Uncombined: column k sits at x = k.  Combined: columns (1,2), (3,4), ... (0-based)
        share one x, i.e. axes 2+3, 4+5, ... in 1-based numbering.
        """
        if not self.combined:
            return list(range(m)), [0] * m
        pos, side = [0], [0]
        for k in range(1, m):
            pos.append((k + 1) // 2)
            if k % 2 == 1:
                side.append(-1 if k + 1 < m else 0)    # first of a combined pair (or a lone last axis)
            else:
                side.append(1)                          # second of a combined pair
        return pos, side

    def _brush_box(self, j):
        """(x0, width) of the brush rectangle for drawn column j."""
        x, sd = self.col_pos[j], self.col_side[j]
        if sd < 0:
            return x - 0.14, 0.14
        if sd > 0:
            return x, 0.14
        return x - 0.07, 0.14

    def clear_brushes(self):
        self.brushes.clear()
        self.redraw()

    def reset_offsets(self):
        """Put every dragged axis back to its original vertical position."""
        self.offsets.clear()
        self.redraw()

    # ------------------------------------------------------------- drawing --
    def compute_layout(self, cols):
        """Return (Y normalized to [0,1] for display, lo, span) for the visible columns."""
        X = np.column_stack([self.ds.numeric[c] for c in cols])
        if self.normalize.get():
            lo, hi = X.min(axis=0), X.max(axis=0)
        else:
            lo = np.full(X.shape[1], X.min())
            hi = np.full(X.shape[1], X.max())
        lo, hi = lo.astype(float), hi.astype(float)
        # Pad the end of each axis that lands at the bottom of the display by one data
        # unit, so no value sits on the bottom (a minimum of 0 gives an axis bottom of -1;
        # on an inverted axis the maximum is at the bottom, so that end is raised by 1).
        for j, c in enumerate(cols):
            if c in self.inverted:
                hi[j] += 1.0
            else:
                lo[j] -= 1.0
        span = hi - lo
        Y = (X - lo) / span
        for j, c in enumerate(cols):
            if c in self.inverted:
                Y[:, j] = 1.0 - Y[:, j]
        return Y, lo, span

    def build_colors(self):
        """Return (rgba array, legend handles or None, ScalarMappable or None)."""
        n = self.ds.n_rows
        key = self.color_by.get()
        alpha = float(self.alpha.get())

        if key in self.ds.categorical:
            values = self.ds.categorical[key]
            cats = sorted(set(values))
            palette = colormaps["tab10" if len(cats) <= 10 else "tab20"]
            lookup = {c: palette(i % palette.N) for i, c in enumerate(cats)}
            rgba = np.array([to_rgba(lookup[v], alpha) for v in values])
            handles = [Line2D([0], [0], color=lookup[c], lw=3, label=c) for c in cats]
            return rgba, handles, None

        if key in self.ds.numeric:
            v = self.ds.numeric[key]
            norm = Normalize(vmin=v.min(), vmax=v.max() if v.max() > v.min() else v.min() + 1)
            cmap = colormaps[self.cmap.get()]
            rgba = cmap(norm(v))
            rgba[:, 3] = alpha
            return rgba, None, ScalarMappable(norm=norm, cmap=cmap)

        return np.tile(to_rgba("#1f77b4", alpha), (n, 1)), None, None

    def build_segments(self, Y, xpos=None):
        n, m = Y.shape
        xpos = np.arange(m, dtype=float) if xpos is None else np.asarray(xpos, dtype=float)
        return np.stack([np.broadcast_to(xpos, (n, m)), Y], axis=2)

    def brush_mask(self, Y, cols):
        mask = np.ones(len(Y), dtype=bool)
        for j, c in enumerate(cols):
            if c in self.brushes:
                lo, hi = self.brushes[c]
                mask &= (Y[:, j] >= lo) & (Y[:, j] <= hi)
        return mask

    def redraw(self):
        if self.ds is None:
            return
        self.fig.clf()
        cols = [c for c in self.order if c in self.visible]
        self.drag = None
        self.pan = None

        if len(cols) < 2:
            self.ax = None
            self.fig.text(0.5, 0.5, "Show at least two axes", ha="center", va="center",
                          fontsize=14, color="gray")
            self.status.set("")
            self.canvas.draw_idle()
            return

        # In the paired layouts axes are used in pairs: with an odd number of axes,
        # duplicate the last axis (same name, same values) so that every axis has a
        # partner. Plain parallel coordinates (button 1) never duplicates.
        dup_last = self.mode != MODE_PC and len(cols) % 2 == 1
        if dup_last:
            cols = cols + [cols[-1]]
        self.drawn_cols = cols

        Y, lo, span = self.compute_layout(cols)
        rgba, handles, mappable = self.build_colors()
        m = len(cols)
        pos, side = self.layout_positions(m)
        self.col_pos, self.col_side = pos, side
        # Vertical offsets from dragging axes; brushing/selection logic uses the raw Y,
        # everything that is drawn uses Yd = Y + offset.
        keys = [c + "\0dup" if dup_last and j == m - 1 else c for j, c in enumerate(cols)]
        self.col_keys = keys                # the duplicate axis moves independently
        if self.mode != MODE_PC:
            # Merged axes share one line: the right axis of every merged pair snaps to the
            # position of the left one (left has priority), so they read as a single line.
            for j in range(1, m):
                if side[j] > 0:
                    left = self.offsets.get(keys[j - 1], 0.0)
                    if left:
                        self.offsets[keys[j]] = left
                    else:
                        self.offsets.pop(keys[j], None)
        off = np.array([self.offsets.get(k, 0.0) for k in keys])
        self.col_off = list(off)
        Yd = Y + off
        segments = self.build_segments(Yd, pos)
        mask = self.brush_mask(Y, cols)

        # Figure layout (manual so legend / colorbar never collide with the plot)
        bottom = 0.14 if handles else 0.06
        width = 0.86 if mappable else 0.94
        ax = self.fig.add_axes([0.03, bottom, width, 0.80 - (bottom - 0.06)])
        self.ax = ax

        lw = float(self.linewidth.get())
        sel_colors = rgba[mask]
        if self.brushes:
            sel_colors = sel_colors.copy()
            sel_colors[:, 3] = np.maximum(sel_colors[:, 3], 0.8)
        # Geometry of every drawn line / dot of the rows that pass the brushes, kept for
        # picking by mouse click (data coordinates).
        geom_segs, geom_rows = [], []

        def add_geom(seg, row_mask):
            rows = np.nonzero(row_mask)[0]
            if len(rows):
                geom_segs.append(seg[rows])
                geom_rows.append(rows)

        if self.mode != MODE_PPC:       # paired parallel coordinates hides the original lines
            for k in range(m - 1):
                add_geom(segments[:, k:k + 2, :], mask)
            if (~mask).any():
                ax.add_collection(LineCollection(segments[~mask], colors=(0.7, 0.7, 0.7, 0.15),
                                                 linewidths=lw * 0.8, zorder=1))
            ax.add_collection(LineCollection(segments[mask], colors=sel_colors,
                                             linewidths=lw * (1.2 if self.brushes else 1.0), zorder=2))

        # Axes, labels and ticks (a combined axis shows the first column's ticks on its
        # left and the second column's ticks on its right)
        for x0 in sorted(set(pos)):
            offs = [off[j] for j in range(m) if pos[j] == x0]
            ax.plot([x0, x0], [min(offs), max(offs) + 1.0], color="black", lw=1.6,
                    zorder=4, solid_capstyle="butt")
        titles = {}
        for j, c in enumerate(cols):
            x0, sd = pos[j], side[j]
            name = c + (" dup" if dup_last and j == m - 1 else "")
            name += " ↕" if c in self.inverted else ""
            titles.setdefault(x0, []).append(name)
            for t in np.linspace(0, 1, N_TICKS):
                frac = 1 - t if c in self.inverted else t
                value = lo[j] + frac * span[j]
                ty = t + off[j]
                if sd < 0:
                    ax.plot([x0 - 0.05, x0], [ty, ty], color="black", lw=1, zorder=4)
                    tx, ha = x0 - 0.04, "right"
                elif sd > 0:
                    ax.plot([x0, x0 + 0.05], [ty, ty], color="black", lw=1, zorder=4)
                    tx, ha = x0 + 0.04, "left"
                else:
                    ax.plot([x0 - 0.025, x0 + 0.025], [ty, ty], color="black", lw=1, zorder=4)
                    tx, ha = x0 + 0.04, "left"
                ax.text(tx, ty, f"{value:.3g}", ha=ha, va="center", fontsize=7,
                        color="#333", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        for x0, names in titles.items():
            top = max(off[j] for j in range(m) if pos[j] == x0) + 1.0
            ax.text(x0, top + 0.07, "  |  ".join(names), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")        # title rides on top of its axis

        # Fans and intersection points, repeated for each consecutive pair of visible axes:
        # (axis 0, axis 1), (axis 2, axis 3), (axis 4, axis 5), ...
        # For a pair (j, j+1) with normalized values a (left axis) and b (right axis):
        #   fan A: (j, a)   -> (j+1, 0)  =>  y = a * (1 - t)      t = x - j
        #   fan B: (j+1, b) -> (j, 0)    =>  y = b * t
        #   a(1 - t) = b t               =>  t = a / (a + b),  y = a b / (a + b)
        # A trailing unpaired axis (odd number of visible axes) gets no fan.
        n_rows = len(Y)
        dots = []                       # per pair: (x array, y array) of intersection points
        fans, revs, links = [], [], []  # per-pair line arrays, kept to draw the selected row
        for j in range(0, m - 1, 2):
            a, b = Y[:, j], Y[:, j + 1]

            if self.mode == MODE_RPPC:
                fan = np.zeros((n_rows, 2, 2))
                fan[:, 0, 0] = pos[j]        # left axis x
                fan[:, 0, 1] = a + off[j]   # each row's value on the left axis
                fan[:, 1, 0] = pos[j + 1]    # right axis x
                fan[:, 1, 1] = off[j + 1]   # origin of the right axis
                fans.append(fan)
                add_geom(fan, mask)
                if (~mask).any():
                    ax.add_collection(LineCollection(fan[~mask], colors=(0.7, 0.7, 0.7, 0.15),
                                                     linewidths=lw * 0.8, linestyles="dashed", zorder=1))
                ax.add_collection(LineCollection(fan[mask], colors=sel_colors,
                                                 linewidths=lw, linestyles="dashed", zorder=2))

            if self.mode == MODE_RPPC:
                rev = np.zeros((n_rows, 2, 2))
                rev[:, 0, 0] = pos[j + 1]    # right axis x
                rev[:, 0, 1] = b + off[j + 1]   # each row's value on the right axis
                rev[:, 1, 0] = pos[j]        # left axis x
                rev[:, 1, 1] = off[j]       # origin of the left axis
                revs.append(rev)
                add_geom(rev, mask)
                if (~mask).any():
                    ax.add_collection(LineCollection(rev[~mask], colors=(0.7, 0.7, 0.7, 0.15),
                                                     linewidths=lw * 0.8, linestyles="dashdot", zorder=1))
                ax.add_collection(LineCollection(rev[mask], colors=sel_colors,
                                                 linewidths=lw, linestyles="dashdot", zorder=2))

            denom = a + b
            ok = denom > 0              # a = b = 0: both lines lie on the base, no single point
            safe = np.where(ok, denom, 1.0)
            tt = a / safe               # same fraction along x whatever the offsets are
            px = np.where(ok, pos[j] + (pos[j + 1] - pos[j]) * tt, np.nan)
            py = np.where(ok, off[j] * (1 - tt) + tt * (b + off[j + 1]), np.nan)
            dots.append((px, py))
            if self.mode != MODE_PC:
                dot_seg = np.stack([np.column_stack([px, py])] * 2, axis=1)   # zero-length segment
                add_geom(dot_seg, mask & ok)

            if self.mode != MODE_PC:    # no intersection dots in plain parallel coordinates
                sel = mask & ok
                uns = ~mask & ok
                if uns.any():
                    ax.scatter(px[uns], py[uns], s=14, color=(0.7, 0.7, 0.7, 0.3),
                               edgecolors="none", zorder=3)
                pc = sel_colors[ok[mask]].copy()
                pc[:, 3] = np.maximum(pc[:, 3], 0.9)
                ax.scatter(px[sel], py[sel], s=26, color=pc, edgecolors="black",
                           linewidths=0.5, zorder=5)

        # Paired parallel coordinates: join each row's intersection dots across pairs,
        # i.e. dot of (x1,x2) -> dot of (x3,x4) -> dot of (x5,x6) -> ...
        if self.mode == MODE_PPC and len(dots) > 1:
            row_colors = rgba.copy()
            if self.brushes:
                row_colors[:, 3] = np.maximum(row_colors[:, 3], 0.8)
            for (x0, y0), (x1, y1) in zip(dots, dots[1:]):
                link = np.stack([np.column_stack([x0, y0]), np.column_stack([x1, y1])], axis=1)
                good = np.isfinite(link).all(axis=(1, 2))   # skip rows without a dot
                links.append(link)
                add_geom(link, mask & good)
                uns = ~mask & good
                sel = mask & good
                if uns.any():
                    ax.add_collection(LineCollection(link[uns], colors=(0.7, 0.7, 0.7, 0.15),
                                                     linewidths=lw * 0.8, zorder=3))
                if sel.any():
                    ax.add_collection(LineCollection(link[sel], colors=row_colors[sel],
                                                     linewidths=lw * 1.4, zorder=4.5))

        # Brush rectangles
        for j, c in enumerate(cols):
            if c in self.brushes:
                b_lo, b_hi = self.brushes[c]
                bx, bw = self._brush_box(j)
                ax.add_patch(Rectangle((bx, b_lo + off[j]), bw, b_hi - b_lo, fc="#ff7f0e",
                                       ec="#d35400", alpha=0.35, lw=1.2, zorder=6))

        self.geom = (np.concatenate(geom_segs), np.concatenate(geom_rows)) if geom_segs else None

        # Selected row: black and 1.2x wider than it would otherwise be drawn
        r = self.selected_row
        if r is not None and not 0 <= r < n_rows:
            r = self.selected_row = None
        if r is not None:
            black = "black"
            if self.mode != MODE_PPC:
                ax.plot(segments[r, :, 0], segments[r, :, 1], color=black, zorder=8,
                        lw=lw * (1.2 if self.brushes else 1.0) * 1.2)
            for arr in fans:
                ax.plot(arr[r, :, 0], arr[r, :, 1], color=black, ls="--", lw=lw * 1.2, zorder=8)
            for arr in revs:
                ax.plot(arr[r, :, 0], arr[r, :, 1], color=black, ls="-.", lw=lw * 1.2, zorder=8)
            for arr in links:
                if np.isfinite(arr[r]).all():
                    ax.plot(arr[r, :, 0], arr[r, :, 1], color=black, lw=lw * 1.4 * 1.2, zorder=8)
            if self.mode != MODE_PC:
                for px, py in dots:
                    if np.isfinite(px[r]):
                        ax.scatter([px[r]], [py[r]], s=26 * 1.2, color=black, zorder=9)

        base_x, base_y = self._base_limits()
        ax.set_xlim(*base_x)
        ax.set_ylim(*base_y)
        if self.axis_drag is not None:
            ax.set_xlim(*self.axis_drag["xlim"])    # frozen while an axis is being dragged
            ax.set_ylim(*self.axis_drag["ylim"])
        elif self.view is not None and self.view[0] == base_x:
            ax.set_xlim(*self.view[1])          # keep the current zoom / pan
            ax.set_ylim(*self.view[2])
        else:
            self.view = None                    # layout changed: back to the default view
        ax.axis("off")

        if handles:
            self.fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6),
                            frameon=False, title=self.color_by.get())
        if mappable:
            cax = self.fig.add_axes([0.94, bottom, 0.015, 0.74])
            self.fig.colorbar(mappable, cax=cax, label=self.color_by.get())

        status = (f"{self.ds.name}\n{int(mask.sum())} of {len(mask)} lines selected"
                  + ("" if self.brushes else "  (no brushes)"))
        if self.selected_row is not None:
            status += f"\nSelected row {self.selected_row + 1}:"
            shown = [c for c in self.order if c in self.visible]
            for c in shown[:12]:
                status += f"\n  {c} = {self.ds.numeric[c][self.selected_row]:.6g}"
            if len(shown) > 12:
                status += f"\n  ... (+{len(shown) - 12} more)"
        self.status.set(status)
        self.canvas.draw_idle()

    # --------------------------------------------------------- interaction --
    def _axis_hit(self, event):
        if self.ax is None or event.inaxes is not self.ax or event.xdata is None:
            return None
        x = event.xdata
        for j, (p, sd) in enumerate(zip(self.col_pos, self.col_side)):
            if sd < 0:
                lo_x, hi_x = p - BRUSH_TOLERANCE, p
            elif sd > 0:
                lo_x, hi_x = p, p + BRUSH_TOLERANCE
            else:
                lo_x, hi_x = p - BRUSH_TOLERANCE, p + BRUSH_TOLERANCE
            if lo_x <= x <= hi_x:
                return j
        return None

    def _base_limits(self):
        """Default (unzoomed) x and y limits of the plot."""
        offs = self.col_off or [0.0]
        return ((-0.35, max(self.col_pos) + 0.55),
                (min(0.0, min(offs)) - 0.04, max(1.0, max(offs) + 1.0) + 0.06))

    @staticmethod
    def _clamp_range(lo, hi, base_lo, base_hi):
        """Shift (lo, hi) so that it stays inside (base_lo, base_hi)."""
        size = min(hi - lo, base_hi - base_lo)
        lo = min(max(lo, base_lo), base_hi - size)
        return lo, lo + size

    def _apply_view(self, xlim, ylim):
        base_x, base_y = self._base_limits()
        xlim = self._clamp_range(*xlim, *base_x)
        ylim = self._clamp_range(*ylim, *base_y)
        full = (xlim[1] - xlim[0] >= (base_x[1] - base_x[0]) * 0.999 and
                ylim[1] - ylim[0] >= (base_y[1] - base_y[0]) * 0.999)
        if full:                                # fully zoomed out = default view
            self.view = None
            xlim, ylim = base_x, base_y
        else:
            self.view = (base_x, xlim, ylim)
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        self.canvas.draw_idle()

    def on_scroll(self, event):
        if self.ax is None or event.inaxes is not self.ax or event.xdata is None:
            return
        step = getattr(event, "step", 0) or (1 if event.button == "up" else -1)
        factor = ZOOM_STEP ** step              # scroll up zooms in, down zooms out
        base_x, base_y = self._base_limits()
        new = []
        for (lo, hi), centre, (b_lo, b_hi) in ((self.ax.get_xlim(), event.xdata, base_x),
                                               (self.ax.get_ylim(), event.ydata, base_y)):
            size = min(max((hi - lo) * factor, (b_hi - b_lo) / MAX_ZOOM), b_hi - b_lo)
            new_lo = centre - (centre - lo) / (hi - lo) * size   # keep the cursor's point fixed
            new.append((new_lo, new_lo + size))
        self._apply_view(*new)

    def _pick_row(self, event):
        """Row whose drawn lines / dots are closest to the click (within PICK_TOLERANCE px)."""
        if self.ax is None or self.geom is None or event.x is None:
            return None
        seg, rows = self.geom
        pts = self.ax.transData.transform(seg.reshape(-1, 2)).reshape(-1, 2, 2)
        p = np.array([event.x, event.y], dtype=float)
        a, b = pts[:, 0], pts[:, 1]
        ab = b - a
        denom = (ab ** 2).sum(axis=1)
        t = np.where(denom > 0, ((p - a) * ab).sum(axis=1) / np.where(denom > 0, denom, 1.0), 0.0)
        nearest = a + ab * np.clip(t, 0.0, 1.0)[:, None]
        dist = np.hypot(*(p - nearest).T)
        k = int(np.argmin(dist))
        return int(rows[k]) if dist[k] <= PICK_TOLERANCE else None

    def _select_at(self, event):
        """Select the row under the click (click it again, or empty space, to deselect)."""
        row = self._pick_row(event)
        self.selected_row = None if row is None or row == self.selected_row else row
        self.redraw()

    def _members(self, j):
        """Drawn columns that share an axis line with column j (itself, or its merged partner)."""
        return [k for k, x in enumerate(self.col_pos) if x == self.col_pos[j]]

    def _axis_grab(self, event):
        """Index of the axis line under the click (within AXIS_GRAB_PX), or None."""
        if self.ax is None or event.inaxes is not self.ax or event.x is None:
            return None
        for j, x0 in enumerate(self.col_pos):
            if self.col_side[j] > 0:        # second half of a shared line: covered by the first
                continue
            px = self.ax.transData.transform((x0, 0.0))[0]
            offs = [self.col_off[k] for k in self._members(j)]
            if (abs(event.x - px) <= AXIS_GRAB_PX
                    and min(offs) - 0.03 <= event.ydata <= max(offs) + 1.03):
                return j
        return None

    def on_press(self, event):
        if event.button == 3:
            # Right button: drag pans; a click without dragging clears that axis' brush.
            if self.ax is not None and event.inaxes is self.ax:
                self.pan = {"x": event.x, "y": event.y, "xlim": self.ax.get_xlim(),
                            "ylim": self.ax.get_ylim(), "moved": False,
                            "hit": self._axis_hit(event)}
            return
        if event.button == 1:
            g = self._axis_grab(event)          # dragging an axis beats brushing and selecting
            if g is not None:
                y0, y1 = self.ax.get_ylim()
                keys = [self.col_keys[k] for k in self._members(g)]     # merged axes move together
                self.axis_drag = {"start": {k: self.offsets.get(k, 0.0) for k in keys},
                                  "y": event.y, "moved": False,
                                  "ppu": self.ax.bbox.height / (y1 - y0),   # pixels per unit
                                  "xlim": self.ax.get_xlim(), "ylim": (y0, y1)}
                return
        j = self._axis_hit(event)
        if j is None:
            if event.button == 1 and self.ax is not None and event.inaxes is self.ax:
                self._select_at(event)
            return
        if event.button == 1:
            o = self.offsets.get(self.col_keys[j], 0.0)
            y = float(np.clip(event.ydata - o, 0, 1))
            bx, bw = self._brush_box(j)
            patch = Rectangle((bx, y + o), bw, 0, fc="#ff7f0e", ec="#d35400",
                              alpha=0.35, lw=1.2, zorder=6)
            self.ax.add_patch(patch)
            self.drag = (j, y, patch)

    def on_motion(self, event):
        if self.axis_drag is not None:
            ad = self.axis_drag
            dy = event.y - ad["y"]
            if not ad["moved"] and abs(dy) < 3:
                return
            ad["moved"] = True
            for k, start in ad["start"].items():
                self.offsets[k] = start + dy / ad["ppu"]
            self.redraw()
            return
        if self.pan is not None:
            dx, dy = event.x - self.pan["x"], event.y - self.pan["y"]
            if not self.pan["moved"] and max(abs(dx), abs(dy)) < PAN_THRESHOLD:
                return
            self.pan["moved"] = True
            (x_lo, x_hi), (y_lo, y_hi) = self.pan["xlim"], self.pan["ylim"]
            box = self.ax.bbox
            shift_x = -dx / box.width * (x_hi - x_lo)       # dragging right moves the view left
            shift_y = -dy / box.height * (y_hi - y_lo)      # pixel y grows upwards, as does data y
            self._apply_view((x_lo + shift_x, x_hi + shift_x), (y_lo + shift_y, y_hi + shift_y))
            return
        if self.drag is None or event.ydata is None:
            return
        j, y0, patch = self.drag
        o = self.offsets.get(self.col_keys[j], 0.0)
        y1 = float(np.clip(event.ydata - o, 0, 1))
        patch.set_y(min(y0, y1) + o)
        patch.set_height(abs(y1 - y0))
        self.canvas.draw_idle()

    def on_release(self, event):
        if self.axis_drag is not None:
            moved = self.axis_drag["moved"]
            self.axis_drag = None
            if moved:
                self.redraw()                   # unfreeze the view so it fits the new positions
            return
        if self.pan is not None:
            pan, self.pan = self.pan, None
            if not pan["moved"] and pan["hit"] is not None:     # plain right click
                self.brushes.pop(self.drawn_cols[pan["hit"]], None)
                self.redraw()
            return
        if self.drag is None:
            return
        j, y0, _ = self.drag
        name = self.drawn_cols[j]
        y1 = y0 if event.ydata is None else float(
            np.clip(event.ydata - self.offsets.get(self.col_keys[j], 0.0), 0, 1))
        lo, hi = sorted((y0, y1))
        if hi - lo < 0.01:                  # a simple click
            row = self._pick_row(event)
            if row is not None:             # on a data point: select / deselect that row
                self.selected_row = None if row == self.selected_row else row
            else:                           # elsewhere on the axis: remove its brush
                self.brushes.pop(name, None)
        else:
            self.brushes[name] = (lo, hi)
        self.drag = None
        self.redraw()


def main():
    root = tk.Tk()
    ParallelCoordinatesApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
