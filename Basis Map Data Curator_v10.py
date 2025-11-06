"""
Basis Map Data Curator

A graphical tool to extract voxel values from a 3D DICOM series (basis map),
with interactive 2D ROI definition and flexible, multi-column
CSV (.csv) export for histogram analysis, including a 
parameter text file (.txt).

Exporting is handled on a background thread to keep the GUI responsive.
"""
import os
import re
import csv
import json
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, simpledialog
import threading

try:
    # Optional, for drag-and-drop file loading
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except Exception:
    DND_AVAILABLE = False

import numpy as np
import pydicom
import pandas as pd  # Used for multi-column export (now to CSV)
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle, Circle

# ---------------- Utils ----------------

def parse_energy_from_header(header):
    """Best-effort parse of energy text from the series description."""
    try:
        desc = header.get("SeriesDescription", "")
        m = re.search(r'(\d+\.?\d*)\s*keV', desc, re.IGNORECASE)
        if m:
            return f"{float(m.group(1)):.1f} keV"
    except Exception:
        pass
    return "Unknown Energy"


def apply_wl(img, low, high, invert=False):
    """Apply window/level and return an 8-bit image. Supports MONOCHROME1 inversion."""
    if high <= low + 1e-9:
        out = np.full(img.shape, 128, dtype=np.uint8)
    else:
        img = np.clip(img, low, high)
        out = ((img - low) / (high - low) * 255.0).astype(np.uint8)
    if invert:
        out = 255 - out
    return out


def get_axis_sort_key(ds):
    """Prefer ImagePositionPatient along slice axis (z), then InstanceNumber."""
    ipp = getattr(ds, 'ImagePositionPatient', None)
    if isinstance(ipp, (list, tuple)) and len(ipp) == 3:
        try:
            return float(ipp[2])
        except Exception:
            pass
    try:
        return float(getattr(ds, 'InstanceNumber', 0))
    except Exception:
        return 0.0


# ---------------- ROI Model ----------------

class ROI:
    """Simplified 2D ROI model."""
    def __init__(self, label, cy, cx, radius):
        self.label = str(label)
        self.cy = float(cy)
        self.cx = float(cx)
        self.radius = float(radius)
        # drawing cache
        self._artist = None

    def to_dict(self):
        return {
            'label': self.label,
            'cy': self.cy,
            'cx': self.cx,
            'radius': self.radius,
        }

    @staticmethod
    def from_dict(d):
        return ROI(d['label'], d['cy'], d['cx'], d['radius'])


# ---------------- Analyzer Controller ----------------

class DicomAnalyzerController:
    def __init__(self, master, on_any_change):
        self.master = master

        # Data
        self.volume = None      # shape [Z, Y, X] (Simplified to 3D)
        self.headers = None     # list of pydicom datasets, length Z
        self.energy_text = "N/A"
        
        # Store loaded path
        self.loaded_dicom_path = None 

        # Geometry
        self.pixel_spacing = (None, None)  # (row, col) in mm
        self.slice_thickness = None        # mm

        # Photometric inversion flag (e.g., MONOCHROME1)
        self._invert = False

        # State
        self.active_slice = 0

        # Window/Level (in current units of displayed plane)
        self.window = 1.0
        self.level = 0.5

        # ROIs
        self.rois = []
        self.selected_roi_index = None

        # Cached artists
        self.img_artist = None
        
        # Throttles for GUI responsiveness
        self._roi_list_refresh_pending = False
        self._hist_refresh_pending = False # New for histogram
        
        self.apply_thresh_to_view_var = tk.BooleanVar(value=False) # variable for threshold application to view

        # ---- Layout: Left controls and Right visualization ----
        self.left = tk.Frame(master)
        self.left.grid(row=0, column=0, sticky='nsew', padx=(6, 4), pady=6)
        self.right = tk.Frame(master)
        self.right.grid(row=0, column=1, sticky='nsew', padx=(4, 6), pady=6)
        
        master.grid_columnconfigure(0, weight=1) # Left frame
        master.grid_columnconfigure(1, weight=4) # Right frame
        master.grid_rowconfigure(0, weight=1)

        self._build_controls()
        self._build_visualization()

    # ---------------- UI Builders ----------------
    def _build_controls(self):
        # File/Output
        grp_file = ttk.LabelFrame(self.left, text='Files')
        grp_file.pack(fill='x', pady=(0, 6))
        
        # Use grid for file group to add labels
        grp_file.grid_columnconfigure(0, weight=1)
        grp_file.grid_columnconfigure(1, weight=1)

        # Load Basis Map Button
        ttk.Button(grp_file, text='Load Basis Map', command=self._browse_for_dicom).grid(row=0, column=0, padx=4, pady=4, sticky='ew')
        
        # Load Basis Map Path Label
        self.loaded_dicom_path_var = tk.StringVar(value='No folder loaded')
        ttk.Label(grp_file, textvariable=self.loaded_dicom_path_var, wraplength=280, 
                  font=('Helvetica', 8, 'italic'), foreground='gray').grid(row=1, column=0, padx=6, pady=(0, 4), sticky='w')

        # Select Output Folder Button
        ttk.Button(grp_file, text='Select Output Folder', command=self._select_output_dir).grid(row=0, column=1, padx=4, pady=4, sticky='ew')
        
        # Select Output Folder Path Label
        self.output_dir_var = tk.StringVar(value='No folder selected')
        ttk.Label(grp_file, textvariable=self.output_dir_var, wraplength=280, 
                  font=('Helvetica', 8, 'italic'), foreground='gray').grid(row=1, column=1, padx=6, pady=(0, 4), sticky='w')


        # WL/HU
        grp_wl = ttk.LabelFrame(self.left, text='Window / Level')
        grp_wl.pack(fill='x', pady=(0, 6))
        ttk.Label(grp_wl, text='Window').grid(row=0, column=0, padx=4, pady=4)
        self.var_window = tk.DoubleVar(value=self.window)
        spw = tk.Spinbox(grp_wl, textvariable=self.var_window, width=10, from_=1e-6, to=1e9, increment=0.1,
                         command=self._spin_window_commit, format="%.4f")
        spw.grid(row=0, column=1, padx=4, pady=4)
        spw.bind('<Return>', lambda e: self._spin_window_commit())
        spw.bind('<FocusOut>', lambda e: self._spin_window_commit())
        spw.bind('<Tab>', lambda e: self._spin_window_commit())

        ttk.Label(grp_wl, text='Level').grid(row=0, column=2, padx=4, pady=4)
        self.var_level = tk.DoubleVar(value=self.level)
        spl = tk.Spinbox(grp_wl, textvariable=self.var_level, width=10, from_=-1e9, to=1e9, increment=0.1,
                         command=self._spin_level_commit, format="%.4f")
        spl.grid(row=0, column=3, padx=4, pady=4)
        spl.bind('<Return>', lambda e: self._spin_level_commit())
        spl.bind('<FocusOut>', lambda e: self._spin_level_commit())
        spl.bind('<Tab>', lambda e: self._spin_level_commit())

        ttk.Button(grp_wl, text='Reset WL', command=self._reset_wl).grid(row=0, column=4, padx=8, pady=4)

        # Navigation: Slice
        grp_nav = ttk.LabelFrame(self.left, text='Navigation')
        grp_nav.pack(fill='x', pady=(0, 6))
        # Slice controls
        ttk.Label(grp_nav, text='Slice').grid(row=0, column=0, padx=4, pady=4)
        self.slice_spin = tk.Spinbox(grp_nav, from_=0, to=0, width=8, command=self._commit_slice)
        self.slice_spin.grid(row=0, column=1, padx=4, pady=4)
        # Add bindings for keyboard and focus events on spinbox
        self.slice_spin.bind('<Return>', lambda e: self._commit_slice())
        self.slice_spin.bind('<FocusOut>', lambda e: self._commit_slice())
        self.slice_spin.bind('<Tab>', lambda e: self._commit_slice())
        
        self.slice_slider = tk.Scale(grp_nav, from_=0, to=0, orient=tk.HORIZONTAL, command=self._on_slice_slide, length=220)
        self.slice_slider.grid(row=0, column=2, padx=4, pady=4, sticky='ew')
        grp_nav.grid_columnconfigure(2, weight=1)
        
        # Bind click events to deselect ROI
        grp_nav.bind('<Button-1>', lambda e: self._deselect_roi())
        self.slice_spin.bind('<Button-1>', lambda e: self._deselect_roi())
        self.slice_slider.bind('<Button-1>', lambda e: self._deselect_roi())

        # ROI Presets
        grp_preset = ttk.LabelFrame(self.left, text='ROI Presets')
        grp_preset.pack(fill='x', pady=(0, 6))

        # Use grid for preset group to add labels
        grp_preset.grid_columnconfigure(0, weight=1)
        grp_preset.grid_columnconfigure(1, weight=1)
        
        ttk.Button(grp_preset, text='Load ROI(s) Preset', command=self._load_preset).grid(row=0, column=0, padx=4, pady=4, sticky='ew')
        ttk.Button(grp_preset, text='Save Current ROI(s) as Preset', command=self._save_preset).grid(row=0, column=1, padx=4, pady=4, sticky='ew')
        
        self.loaded_preset_path_var = tk.StringVar(value='No preset loaded')
        ttk.Label(grp_preset, textvariable=self.loaded_preset_path_var, wraplength=500, 
                  font=('Helvetica', 8, 'italic'), foreground='gray').grid(row=1, column=0, columnspan=2, padx=6, pady=(0, 4), sticky='w')


        # ROI actions and list
        grp_roi = ttk.LabelFrame(self.left, text='ROIs')
        grp_roi.pack(fill='both', expand=True, pady=(0, 6))
        btns = tk.Frame(grp_roi)
        btns.pack(fill='x')
        ttk.Button(btns, text='Add ROI', command=self._add_roi).pack(side='left', padx=4, pady=4)
        ttk.Button(btns, text='Delete Selected ROI', command=self._delete_selected_roi).pack(side='left', padx=4)
        # Renamed per request: clearer action text
        ttk.Button(btns, text='Delete all ROIs', command=self._clear_rois).pack(side='left', padx=4)

        self.roi_list = tk.Listbox(grp_roi, height=6)
        self.roi_list.pack(fill='both', expand=True, padx=6, pady=4)
        self.roi_list.bind('<<ListboxSelect>>', lambda e: self._on_roi_select())

        # Active ROI Editors
        grp_edit = ttk.LabelFrame(self.left, text='Active ROI (2D)')
        grp_edit.pack(fill='x', pady=(0, 6))
        labels = ['Label', 'Center X', 'Center Y', 'Radius']
        for i, t in enumerate(labels):
            ttk.Label(grp_edit, text=t).grid(row=i, column=0, padx=4, pady=2, sticky='e')
        self.var_roi_label = tk.StringVar()
        self.ent_label = ttk.Entry(grp_edit, textvariable=self.var_roi_label)
        self.ent_label.grid(row=0, column=1, padx=4, pady=2, sticky='ew')
        self.var_roi_cx = tk.DoubleVar(value=0.0)
        self.var_roi_cy = tk.DoubleVar(value=0.0)
        self.var_roi_radius = tk.DoubleVar(value=10.0)
        
        self.spin_cx = tk.Spinbox(grp_edit, textvariable=self.var_roi_cx, from_=-1e6, to=1e6, increment=1.0, width=10, 
                                  command=self._apply_roi_edits, format="%.4f")
        self.spin_cx.grid(row=1, column=1, padx=4, pady=2, sticky='w')
        self.spin_cx.bind('<Return>', lambda e: self._apply_roi_edits())
        self.spin_cx.bind('<FocusOut>', lambda e: self._apply_roi_edits())
        self.spin_cx.bind('<Tab>', lambda e: self._apply_roi_edits())
        
        self.spin_cy = tk.Spinbox(grp_edit, textvariable=self.var_roi_cy, from_=-1e6, to=1e6, increment=1.0, width=10, 
                                  command=self._apply_roi_edits, format="%.4f")
        self.spin_cy.grid(row=2, column=1, padx=4, pady=2, sticky='w')
        self.spin_cy.bind('<Return>', lambda e: self._apply_roi_edits())
        self.spin_cy.bind('<FocusOut>', lambda e: self._apply_roi_edits())
        self.spin_cy.bind('<Tab>', lambda e: self._apply_roi_edits())
        
        self.spin_radius = tk.Spinbox(grp_edit, textvariable=self.var_roi_radius, from_=0.1, to=1e6, increment=1.0, width=10, 
                                      command=self._apply_roi_edits, format="%.4f")
        self.spin_radius.grid(row=3, column=1, padx=4, pady=2, sticky='w')
        self.spin_radius.bind('<Return>', lambda e: self._apply_roi_edits())
        self.spin_radius.bind('<FocusOut>', lambda e: self._apply_roi_edits())
        self.spin_radius.bind('<Tab>', lambda e: self._apply_roi_edits())

        grp_edit.grid_columnconfigure(1, weight=1)
        self.ent_label.bind('<FocusOut>', lambda e: self._apply_roi_edits())
        self.ent_label.bind('<Return>', lambda e: self._apply_roi_edits())
        
        # --- NEW: Global Export Parameters ---
        grp_global = ttk.LabelFrame(self.left, text='Global Export Parameters')
        grp_global.pack(fill='x', pady=(0, 6))
        
        f1 = ttk.Frame(grp_global)
        f1.pack(fill='x', padx=4, pady=4)
        ttk.Label(f1, text='Start Slice:').pack(side='left')
        self.global_start_slice_var = tk.IntVar(value=1)
        self.global_start_slice_spin = tk.Spinbox(f1, textvariable=self.global_start_slice_var, from_=1, to=1, width=8)
        self.global_start_slice_spin.pack(side='left', padx=5)
        self.global_start_slice_spin.bind('<Return>', lambda e: self._on_global_slice_change())
        self.global_start_slice_spin.bind('<FocusOut>', lambda e: self._on_global_slice_change())
        self.global_start_slice_spin.bind('<Tab>', lambda e: self._on_global_slice_change())
        
        ttk.Label(f1, text='End Slice:').pack(side='left', padx=10)
        self.global_end_slice_var = tk.IntVar(value=1)
        self.global_end_slice_spin = tk.Spinbox(f1, textvariable=self.global_end_slice_var, from_=1, to=1, width=8)
        self.global_end_slice_spin.pack(side='left', padx=5)
        self.global_end_slice_spin.bind('<Return>', lambda e: self._on_global_slice_change())
        self.global_end_slice_spin.bind('<FocusOut>', lambda e: self._on_global_slice_change())
        self.global_end_slice_spin.bind('<Tab>', lambda e: self._on_global_slice_change())
        
        f2 = ttk.Frame(grp_global)
        f2.pack(fill='x', padx=4, pady=4)
        ttk.Label(f2, text='Exclusion Threshold (>):').pack(side='left')
        self.global_threshold_var = tk.StringVar(value='') # Start empty
        self.global_threshold_entry = ttk.Entry(f2, textvariable=self.global_threshold_var, width=12)
        self.global_threshold_entry.pack(side='left', padx=5)
                
        self.thresh_check = ttk.Checkbutton(f2, text="Apply to View", variable=self.apply_thresh_to_view_var, command=self._on_threshold_commit)
        self.thresh_check.pack(side='left', padx=5)

        ttk.Label(f2, text='(in mg/mL)').pack(side='left', fill='x')

        self.global_threshold_entry.bind('<Return>', lambda e: self._on_threshold_commit())
        self.global_threshold_entry.bind('<FocusOut>', lambda e: self._on_threshold_commit())

        # Export
        grp_exp = ttk.LabelFrame(self.left, text='Export')
        grp_exp.pack(fill='x', pady=(0, 6))

        # Updated button text for CSV
        ttk.Button(grp_exp, text='Export Voxel Magnitudes (mg/mL)', command=self._export_histogram_data).pack(side='left', padx=4, pady=4)
        
        ttk.Button(grp_exp, text='Export Current Slice as PNG', command=self._export_png).pack(side='left', padx=4, pady=4)


    def _build_visualization(self):
        # Fill the right frame with a vertical PanedWindow
        self.right.grid_rowconfigure(0, weight=1)
        self.right.grid_columnconfigure(0, weight=1)
        self.pw = ttk.Panedwindow(self.right, orient='vertical')
        self.pw.grid(row=0, column=0, sticky='nsew')

        # Two panes
        self.img_container = ttk.Frame(self.pw)
        self.hist_container = ttk.Frame(self.pw)

        # Image canvas in top pane
        self.fig_img, self.ax_img = plt.subplots(1, 1, facecolor='black')
        self.ax_img.axis('off')
        self.ax_img.set_facecolor("#000000")
        self.canvas_img = FigureCanvasTkAgg(self.fig_img, master=self.img_container)
        self.canvas_img.get_tk_widget().pack(fill='both', expand=True)

        # Optional drop zone overlay
        if DND_AVAILABLE:
            drop_parent = self.canvas_img.get_tk_widget()  # parent to the image canvas widget
            self.drop_zone = tk.Frame(drop_parent, bg='gray20')
            self.drop_zone.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.drop_zone.drop_target_register(DND_FILES)
            self.drop_zone.dnd_bind('<<Drop>>', lambda e: self._on_drop(e))
            
            # Create a centered frame for the label and button
            center_frame = tk.Frame(self.drop_zone, bg='gray20')
            center_frame.place(relx=0.5, rely=0.5, anchor='center')
            
            lbl = tk.Label(center_frame, text='Drag and Drop a Basis Map or Click to Load One',
                        bg='gray20', fg='white', font=('Helvetica', 14))
            lbl.pack(pady=10)
            ttk.Button(center_frame, text='Load Basis Map', 
                      command=self._browse_for_dicom).pack(pady=5)
        else:
            self.drop_zone = None

        # Histogram canvas in bottom pane
        self.fig_hist, self.ax_hist = plt.subplots()
        self.ax_hist.set_xlabel('Value')
        self.ax_hist.set_ylabel('Count')
        self.hist_band = None
        self.line_low = None
        self.line_high = None
        self.canvas_hist = FigureCanvasTkAgg(self.fig_hist, master=self.hist_container)
        self.hist_widget = self.canvas_hist.get_tk_widget()
        self.hist_widget.pack(fill='both', expand=True)

        # Add only the image pane now. Defer histogram until data loads.
        self.pw.add(self.img_container, weight=4)  # 4/5 image
        self._hist_added = False

        self._y_scale = 1.0

        # Bind interactions
        self._mpl_cids = (
            self.fig_hist.canvas.mpl_connect('button_press_event', self._on_hist_press),
            self.fig_hist.canvas.mpl_connect('motion_notify_event', self._on_hist_move),
            self.fig_hist.canvas.mpl_connect('button_release_event', self._on_hist_release),
            self.fig_hist.canvas.mpl_connect('scroll_event', self._on_hist_scroll),
        )
        self.fig_img.canvas.mpl_connect('button_press_event', self._on_img_press)
        self.fig_img.canvas.mpl_connect('motion_notify_event', self._on_img_move)
        self.fig_img.canvas.mpl_connect('button_release_event', self._on_img_release)
        self.fig_img.canvas.mpl_connect('scroll_event', self._on_img_scroll)
        self.fig_img.canvas.mpl_connect('figure_enter_event',
                                        lambda e: self.canvas_img.get_tk_widget().focus_set())

    # ---------------- Data Loading ----------------

    def _on_drop(self, event):
        path = event.data.strip('{}')
        if os.path.isdir(path):
            self._load_folder(path)
        else:
            messagebox.showerror('Invalid Drop', 'Drop a folder containing material basis map DICOM images.')

    def _browse_for_dicom(self):
        # Use the last-loaded DICOM path as the initialdir if available, otherwise cwd
        initial = self._get_initial_dir(self.loaded_dicom_path)
        folder = filedialog.askdirectory(title='Select Material Basis Map Folder', initialdir=initial)
        if folder:
            self._load_folder(folder)

    def _load_folder(self, folder):
        try:
            files = []
            for f in os.listdir(folder):
                # Simple check for .dcm, but pydicom can read files without extension
                if f.lower().endswith('.dcm'):
                    files.append(os.path.join(folder, f))
                # Try reading files with no extension
                elif '.' not in f:
                     files.append(os.path.join(folder, f))
            
            if not files:
                raise FileNotFoundError('No DICOM files (.dcm or no extension) found.')

            # ---- NEW 1-PASS LOGIC: Read all file data first ----
            all_data = []
            for f in files:
                try:
                    # Read the *entire* file with force=True, no stop_before_pixels
                    ds = pydicom.dcmread(f, force=True) 
                    if 'PixelData' in ds: # Ensure it's an image
                        key = get_axis_sort_key(ds)
                        all_data.append((key, ds))
                except Exception:
                    continue # Skip non-dicom files
            
            if not all_data:
                # This is the error you were seeing. It will now be caught correctly
                # if no files are valid DICOM images.
                raise FileNotFoundError('No valid DICOM image files found.')

            # Sort all loaded data by the sort key
            all_data.sort(key=lambda pair: pair[0])
            
            # Now, self.headers is the sorted list of full pydicom datasets
            self.headers = [ds for key, ds in all_data]

            first = self.headers[0]
            # Photometric check (MONOCHROME1 means invert later)
            photometric = getattr(first, 'PhotometricInterpretation', 'MONOCHROME2') or 'MONOCHROME2'
            self._invert = (str(photometric).upper() == 'MONOCHROME1')

            # Image shape via Rows/Columns
            Y = int(getattr(first, 'Rows', 0) or 0)
            X = int(getattr(first, 'Columns', 0) or 0)
            if Y <= 0 or X <= 0:
                raise RuntimeError('Invalid image size reported in DICOM headers.')

            Z = len(self.headers)
            # --- Simplified to 3D Volume ---
            vol = np.zeros((Z, Y, X), dtype=np.float32)

            # Spacing
            ps = getattr(first, 'PixelSpacing', None)
            if ps and len(ps) == 2:
                self.pixel_spacing = (float(ps[0]), float(ps[1]))
            else:
                self.pixel_spacing = (None, None)
            # Slice thickness fallback to SpacingBetweenSlices if needed
            self.slice_thickness = float(getattr(first, 'SliceThickness', getattr(first, 'SpacingBetweenSlices', 0)) or 0)
            
            # ---- NEW 2nd PASS: Build volume from already-loaded data ----
            for zi, ds in enumerate(self.headers):
                pa = ds.pixel_array
                if pa.ndim != 2:
                    raise RuntimeError(f'Expected 2D image, got {pa.ndim}D for file {ds.filename}')
                if pa.shape != (Y, X):
                    raise RuntimeError(f'Inconsistent image size for file {ds.filename}')

                slope = float(getattr(ds, 'RescaleSlope', 1))
                inter = float(getattr(ds, 'RescaleIntercept', 0))
                
                # Store scaled 2D frame
                vol[zi] = pa.astype(np.float32) * slope + inter

            vol = vol * 1000.0 # convert from g/mL to mg/mL
            
            self.volume = vol
            # self.headers is already set

            # Set loaded path
            self.loaded_dicom_path = os.path.abspath(folder)
            self.loaded_dicom_path_var.set(self.loaded_dicom_path)

            # Clear other UI state and revert defaults when a new basis map is loaded
            # - clear any existing ROIs and preset path
            # - reset output folder and threshold UI
            self.rois.clear()
            self.selected_roi_index = None
            self._refresh_roi_list()
            self._populate_roi_editor(clear=True)
            # Clear any loaded ROI preset path (user expects fresh state)
            try:
                self.loaded_preset_path_var.set('')
            except Exception:
                pass
            # Reset output folder and threshold settings to defaults
            try:
                self.output_dir_var.set('No folder selected')
            except Exception:
                pass
            try:
                self.global_threshold_var.set('')
                self.apply_thresh_to_view_var.set(False)
            except Exception:
                pass
            
            # Reset navigation ranges (1-based UI)
            self.active_slice = 0
            self.slice_slider.config(from_=1, to=max(Z, 1))
            self.slice_spin.config(from_=1, to=max(Z, 1))
            self.slice_spin.delete(0, 'end'); self.slice_spin.insert(0, '1')

            # --- Configure Global Export Controls ---
            self.global_start_slice_spin.config(from_=1, to=max(Z, 1))
            self.global_end_slice_spin.config(from_=1, to=max(Z, 1))
            self.global_start_slice_var.set(1)
            self.global_end_slice_var.set(max(Z, 1))
            # ---

            # Auto WL from current plane percentiles
            sl = self._get_current_plane()
            p5, p995 = np.percentile(sl, [5, 99.5])
            self._set_wl_from_low_high(float(p5), float(p995))

            if self.drop_zone is not None:
                self.drop_zone.place_forget()
            # Show histogram pane when data is loaded
            if not self._hist_added:
                self.pw.add(self.hist_container, weight=1)  # 1/5 histogram
                self._hist_added = True
                # Set sash to ~80% image / 20% histogram
                self.master.update_idletasks()
                try:
                    total = self.pw.winfo_height()
                    if total > 0:
                        self.pw.sashpos(0, int(total * 0.80))
                except Exception:
                    pass

            self.redraw(full=True)
            self.fig_hist.canvas.draw()

        except Exception as e:
            messagebox.showerror('Load Error', str(e))
            # If load fails, reset volume to ensure clean state
            self.volume = None
            self.headers = None

            # Clear paths on failure
            self.loaded_dicom_path = None
            self.loaded_dicom_path_var.set('Load failed')
            
            if getattr(self, "_hist_added", False):
                try:
                    self.pw.forget(self.hist_container)
                except Exception:
                    pass
                self._hist_added = False

            if self.drop_zone:
                self.drop_zone.place(relx=0, rely=0, relwidth=1, relheight=1) # Show dropzone
            self.redraw(full=True)

    # ---------------- WL/HU ----------------
    
    def _low_high_from_wl(self):
        low = self.level - self.window / 2.0
        high = self.level + self.window / 2.0
        return low, high

    def _set_wl_from_low_high(self, low, high):
        eps = 1e-9
        if high <= low + eps:
            high = low + eps
        self.window = float(high - low)
        self.level = float((high + low) / 2.0)
        self._sync_spins_from_state()

    def _sync_spins_from_state(self):
        self.var_window.set(round(self.window, 4))
        self.var_level.set(round(self.level, 4))

    def _spin_window_commit(self):
        try:
            w = float(self.var_window.get())
        except Exception:
            return
        w = max(w, 1e-9)
        self.window = w
        self.redraw(full=True)

    def _spin_level_commit(self):
        try:
            l = float(self.var_level.get())
        except Exception:
            return
        self.level = l
        self.redraw(full=True)

    def _reset_wl(self):
        if self.volume is None:
            return
        sl = self._get_current_plane()
        p5, p995 = np.percentile(sl, [5, 99.5])
        self._set_wl_from_low_high(float(p5), float(p995))
        self.redraw(full=True)

    def _on_threshold_commit(self, _=None):
        """Triggers a full redraw when threshold visualization settings change."""
        if self.volume is None:
            return
        # We only need to trigger a redraw. The _get_current_plane
        # function will handle the logic of applying the threshold.
        self.redraw(full=True)

    # ---------------- Navigation ----------------

    def _commit_slice(self):
        if self.volume is None:
            return
        try:
            idx1 = int(self.slice_spin.get())
        except Exception:
            return
        Z = self.volume.shape[0]
        idx1 = int(np.clip(idx1, 1, Z))
        self.active_slice = idx1 - 1
        self.slice_slider.set(idx1)
        self.redraw(full=True) # Spinbox commit is a full, slow redraw
        self._refresh_roi_list() # Update stats immediately

    def _on_slice_slide(self, _=None):
        # Fast redraw logic
        req1 = int(self.slice_slider.get())
        self.active_slice = req1 - 1
        self.slice_spin.delete(0, 'end'); self.slice_spin.insert(0, str(req1))
        
        self._draw_image(quick=True) # Fast image-only update
        self._schedule_roi_list_refresh() # Debounced list update
        self._schedule_hist_refresh() # Debounced histogram update

    # ---------------- Image/Histogram Drawing ----------------

    def _get_current_plane(self):
        if self.volume is None:
            return None

        # Get the original slice data
        sl = self.volume[self.active_slice]

        if self.apply_thresh_to_view_var.get():
            try:
                thresh_str = self.global_threshold_var.get()
                threshold = float(thresh_str) if thresh_str else None

                if threshold is not None:
                    # Create a copy to avoid modifying the original data
                    sl = sl.copy()
                    # Find the minimum value in the *original* plane
                    # This will be our new "blacked out" value
                    blackout_val = np.min(sl) 
                    sl[sl < threshold] = blackout_val
            except Exception:
                pass # Ignore invalid threshold text, just show original
        
        return sl
    
    def _draw_image(self, quick=False):
        if not quick:
            self.ax_img.clear()
        self.ax_img.axis('off')
        self.ax_img.set_facecolor("#000000")
        if self.volume is None:
            # Draw placeholder text if no volume
            self.ax_img.text(0.5, 0.5, 'Load a material basis map DICOM series to begin', 
                             color='gray', ha='center', va='center', 
                             transform=self.ax_img.transAxes)
            if not quick:
                self.fig_img.canvas.draw_idle()
            return
            
        sl = self._get_current_plane()
        if sl is None: return # safety check
        
        low, high = self._low_high_from_wl()
        disp = apply_wl(sl, low, high, invert=self._invert)
        
        if not quick or self.img_artist is None:
            self.img_artist = self.ax_img.imshow(disp, cmap='gray')
        else:
            self.img_artist.set_data(disp)
        
        self.ax_img.set_title(f"Slice {self.active_slice+1}  |  W {self.window:.3g}  L {self.level:.3g} (mg/mL)",
                              color='white', fontsize=10)
        self._draw_rois()
        if not quick:
            self.fig_img.tight_layout()
        self.fig_img.canvas.draw_idle()

    def _draw_histogram(self):
        self.ax_hist.clear()
        if self.volume is None:
            self.ax_hist.set_xlabel('Value'); self.ax_hist.set_ylabel('Count')
            self.fig_hist.canvas.draw_idle()
            return
            
        # 1. Get the ORIGINAL, unmodified slice data for range-finding
        sl_original = self.volume[self.active_slice].ravel()
        if sl_original.size == 0:
            # Handle empty slice
            self.ax_hist.set_xlabel('Value'); self.ax_hist.set_ylabel('Count')
            self.fig_hist.canvas.draw_idle()
            return

        # 2. Determine the data to be binned (data_to_hist)
        data_to_hist = sl_original # Default
        
        if self.apply_thresh_to_view_var.get():
            try:
                thresh_str = self.global_threshold_var.get()
                threshold = float(thresh_str) if thresh_str else None
                
                if threshold is not None:
                    # Filter the data: keep only values *above* the threshold
                    data_to_hist = sl_original[sl_original > threshold]
            except Exception:
                pass # On error, just use original data

        low, high = self._low_high_from_wl()

        # 3. Get histogram range from the ORIGINAL data
        vmin_data, vmax_data = np.percentile(sl_original, [0.5, 99.5])
        final_min = min(vmin_data, low)
        final_max = max(vmax_data, high)
        rng = float(final_max - final_min) if final_max > final_min else 1.0
        pad = 0.05 * rng
        xmin, xmax = final_min - pad, final_max + pad
        
        # Handle case where all values are identical
        if abs(xmin - xmax) < 1e-9:
             xmin -= 0.5
             xmax += 0.5

        # 4. Define the specific bin size and create bin edges
        bin_size = 0.05  # 0.05 mg/mL bin size
        
        # Create an array of bin edges from xmin to xmax
        bin_edges = np.arange(xmin, xmax + bin_size, bin_size)
        
        if len(bin_edges) < 2:
            bin_edges = np.array([xmin, xmax])
            
        # 5. Plot using the new bin_edges
        if data_to_hist.size > 0:
            counts, _bins, _ = self.ax_hist.hist(data_to_hist, bins=bin_edges, color='red', alpha=0.7)
            ymax = counts.max() if counts.size else 1.0
        else:
            # Handle case where filter removes all data
            counts, _bins, _ = self.ax_hist.hist([], bins=bin_edges) # Draw empty hist
            ymax = 1.0

        ymax = max(ymax, 1.0)
        self.ax_hist.set_ylim(0.0, ymax * self._y_scale)

        self.line_low = self.ax_hist.axvline(low, linestyle='-', linewidth=2, color='blue')
        self.line_high = self.ax_hist.axvline(high, linestyle='-', linewidth=2, color='blue')
        self.hist_band = Rectangle((low, 0), max(high - low, 1e-9), 1, transform=self.ax_hist.get_xaxis_transform(), 
                                   alpha=0.2, color='blue')
        self.ax_hist.add_patch(self.hist_band)
        self.ax_hist.set_xlim(xmin, xmax)
        self.ax_hist.set_title('Histogram (Current Slice)')
        self.ax_hist.set_xlabel('Voxel Concentration (mg/mL)')
        self.ax_hist.set_ylabel('Voxel Count')
        self.fig_hist.subplots_adjust(top=0.98, bottom=0.22, left=0.10, right=0.98)
        self.fig_hist.canvas.draw_idle()

    def redraw(self, full=True, quick_image=False):
        # Modified redraw logic
        # quick_image=True: Use fast set_data()
        # quick_image=False: Use slower clear()+imshow()
        # full=True: Redraw histogram
        # full=False: Only update WL lines
        self._draw_image(quick=quick_image)
        if full:
            self._draw_histogram()
        else:
            self._update_hist_artists()


    # ---------------- Histogram interactions ----------------

    def _on_hist_press(self, event):
        if event.inaxes != self.ax_hist or self.volume is None or event.xdata is None:
            return
        x = event.xdata
        low, high = self._low_high_from_wl()
        tol = 0.01 * (self.ax_hist.get_xlim()[1] - self.ax_hist.get_xlim()[0])
        dist_low = abs(x - low); dist_high = abs(x - high)
        if dist_low <= tol and dist_low <= dist_high:
            self._drag_mode = 'low'
        elif dist_high <= tol and dist_high < dist_low:
            self._drag_mode = 'high'
        elif low < x < high:
            self._drag_mode = 'band'
            center = (low + high) / 2.0
            self._band_offset = x - center
        else:
            self._drag_mode = 'low' if dist_low < dist_high else 'high'

    def _on_hist_move(self, event):
        if getattr(self, '_drag_mode', None) is None or event.inaxes != self.ax_hist or self.volume is None or event.xdata is None:
            return
        x = event.xdata
        xmin, xmax = self.ax_hist.get_xlim()
        low, high = self._low_high_from_wl()
        eps = 1e-9
        if self._drag_mode == 'low':
            low = float(np.clip(x, xmin, high - eps))
        elif self._drag_mode == 'high':
            high = float(np.clip(x, low + eps, xmax))
        elif self._drag_mode == 'band':
            width = max(high - low, eps)
            center_target = np.clip(x - self._band_offset, xmin + width/2, xmax - width/2)
            low = center_target - width/2
            high = center_target + width/2
        self._set_wl_from_low_high(low, high)
        self._update_hist_artists()
        self._draw_image(quick=True) # Use quick draw

    def _on_hist_release(self, _event):
        if getattr(self, '_drag_mode', None) is None:
            return
        self._drag_mode = None
        self._band_offset = 0.0
        self.redraw(full=True, quick_image=True) # Full redraw but with quick_image

    def _on_hist_scroll(self, event):
        if event.inaxes != self.ax_hist:
            return
        factor = 1.25 if getattr(event, 'button', None) == 'up' else 0.8
        self._y_scale = float(np.clip(getattr(self, '_y_scale', 1.0) * factor, 0.05, 100.0))
        self._draw_histogram()

    def _update_hist_artists(self):
        if self.volume is None:
            return
        low, high = self._low_high_from_wl()
        if self.line_low is not None:
            self.line_low.set_xdata([low, low])
        if self.line_high is not None:
            self.line_high.set_xdata([high, high])
        if self.hist_band is not None:
            self.hist_band.set_x(low)
            self.hist_band.set_width(max(high - low, 1e-9))
        self.fig_hist.canvas.draw_idle()

    # ---------------- Image interactions and ROI ----------------

    def _draw_rois(self):
        # First, clear ALL Circle patches from the axes
        for patch in self.ax_img.patches[:]:  # Create a copy of the list to modify it
            if isinstance(patch, Circle):
                patch.remove()

        # Then clear artists from ROI objects
        for roi in self.rois:
            roi._artist = None  # Just clear the reference, we already removed the patches
            
        if self.volume is None:
            return

        for i, roi in enumerate(self.rois):
            ec = 'red' if i == self.selected_roi_index else 'blue'
            artist = Circle((roi.cx, roi.cy), roi.radius, fill=False, linewidth=1.5, color=ec)
            self.ax_img.add_patch(artist)
            roi._artist = artist

    def _image_to_data(self, event):
        if event.xdata is None or event.ydata is None:
            return None, None
        return float(event.xdata), float(event.ydata)

    def _on_img_press(self, event):
        # Force focus away from any text/spin box
        self.master.focus_set()

        if event.inaxes != self.ax_img or self.volume is None:
            return
        x, y = self._image_to_data(event)
        if x is None:
            return
            
        # Select ROI if clicking inside
        clicked = None
        for i, roi in enumerate(self.rois):
            if (roi.cx - x)**2 + (roi.cy - y)**2 <= roi.radius**2:
                clicked = i
                break
        
        # Deselect if clicking outside all ROIs
        if clicked is None:
            self._deselect_roi()
            return
        
        if clicked is not None:
            self.selected_roi_index = clicked
            self._populate_roi_editor()

            self.redraw(full=False, quick_image=True) # Fast redraw
            # Start drag
            self._roi_dragging = True
            self._drag_offset = (x - self.rois[clicked].cx, y - self.rois[clicked].cy)
        else:
            self._roi_dragging = False

    def _on_img_move(self, event):
        if not getattr(self, '_roi_dragging', False) or self.selected_roi_index is None:
            return
        x, y = self._image_to_data(event)
        if x is None:
            return
        roi = self.rois[self.selected_roi_index]
        dx, dy = self._drag_offset
        roi.cx = float(x - dx)
        roi.cy = float(y - dy)
        self._clamp_roi_to_image(roi)
        self._populate_roi_editor(update_fields=True)
        self._draw_image(quick=True) # Fast redraw
        # Keep ROI list stats updating while dragging (debounced)
        self._schedule_roi_list_refresh()

    def _on_img_release(self, _event):
        if getattr(self, '_roi_dragging', False):
            self._roi_dragging = False
            self._populate_roi_editor()  # Update spinboxes after drag
            # Final immediate stats refresh
            self._refresh_roi_list()

    def _on_img_scroll(self, _event):
        # Placeholder (reserved for future zoom)
        pass

    # ---------------- ROI CRUD ----------------

    def _add_roi(self):
        if self.volume is None:
            return
        h, w = self.volume.shape[-2:]
        cx = w / 2
        cy = h / 2
        radius = 10.0  # Fixed 10-pixel radius
        roi = ROI(f'ROI {len(self.rois)+1}', cy, cx, radius)
        self.rois.append(roi)
        self.selected_roi_index = len(self.rois) - 1
        self._refresh_roi_list()
        self._populate_roi_editor()
        self.redraw(full=False, quick_image=True) # Fast redraw

    def _delete_selected_roi(self):
        if self.selected_roi_index is None:
            return
        del self.rois[self.selected_roi_index]
        self.selected_roi_index = None
        self._refresh_roi_list()
        self._populate_roi_editor(clear=True)
        # If no ROIs remain, clear any recorded preset filepath (keep UI consistent)
        if not self.rois:
            try:
                self.loaded_preset_path_var.set('')
            except Exception:
                pass
        self.redraw(full=True, quick_image=True) # Full redraw

    def _clear_rois(self):
        self.rois.clear()
        self.selected_roi_index = None
        self._refresh_roi_list()
        self._populate_roi_editor(clear=True)
        # Clear preset filepath when deleting all ROIs
        try:
            self.loaded_preset_path_var.set('')
        except Exception:
            pass
        self.redraw(full=True, quick_image=True) # Full redraw

    def _roi_current_slice_stats(self, roi):
        """Return mean/std for current slice only, for listbox display."""
        if self.volume is None:
            return ""
        H, W = self.volume.shape[-2:]
        yy, xx = np.ogrid[:H, :W]
        mask2d = (xx - roi.cx)**2 + (yy - roi.cy)**2 <= roi.radius**2
        plane = self._get_current_plane()
        if plane is None:
            return ""
        v = plane[mask2d]
        if v.size == 0:
            return "(No pixels)"
        
        mean = float(np.mean(v))
        std = float(np.std(v, ddof=1)) if v.size > 1 else 0.0
        # Use 'g' for general, compact formatting
        return f"[Mean (mg/mL): {mean:.3g}, Std. Dev. (mg/mL): {std:.3g}]"

    def _refresh_roi_list(self):
        self.roi_list.delete(0, 'end')
        for i, roi in enumerate(self.rois):
            # Get simple stats from *current* slice only for display
            stats = self._roi_current_slice_stats(roi)
            self.roi_list.insert(
                'end',
                f"{i+1}: {roi.label} {stats}"
            )

        if self.selected_roi_index is not None and self.selected_roi_index < self.roi_list.size():
            self.roi_list.selection_set(self.selected_roi_index)
            self.roi_list.activate(self.selected_roi_index)
            self.roi_list.see(self.selected_roi_index)


    def _on_roi_select(self):
        if not self.roi_list.curselection():
            return
        idx = int(self.roi_list.curselection()[0])
        self.selected_roi_index = idx
        self._populate_roi_editor()
        self.redraw(full=False, quick_image=True) # Fast redraw

    def _populate_roi_editor(self, update_fields=True, clear=False):
        if clear or self.selected_roi_index is None:
            self.var_roi_label.set('')
            self.var_roi_cx.set(0.0)
            self.var_roi_cy.set(0.0)
            self.var_roi_radius.set(0.0)
            return
        
        if update_fields:
            roi = self.rois[self.selected_roi_index]
            self.var_roi_label.set(roi.label)
            self.var_roi_cx.set(round(roi.cx, 4))
            self.var_roi_cy.set(round(roi.cy, 4))
            self.var_roi_radius.set(round(roi.radius, 4))

    def _apply_roi_edits(self):
        if self.selected_roi_index is None:
            return
        roi = self.rois[self.selected_roi_index]
        roi.label = self.var_roi_label.get()
        roi.cx = float(self.var_roi_cx.get())
        roi.cy = float(self.var_roi_cy.get())
        roi.radius = max(0.1, float(self.var_roi_radius.get()))
        self._clamp_roi_to_image(roi)
        self._refresh_roi_list()
        self.redraw(full=False, quick_image=True) # Fast redraw

    # ---------------- Export ----------------

    def _load_preset(self):
        if self.volume is None:
            messagebox.showinfo('No data', 'Load a material basis map DICOM series first.')
            return
        # Default initial directory uses previously loaded preset path or the loaded DICOM folder
        initial = self._get_initial_dir(self.loaded_preset_path_var.get() or self.loaded_dicom_path)
        path = filedialog.askopenfilename(
            title='Load ROI Preset',
            filetypes=[('JSON files', '*.json'), ('All files', '*.*')],
            initialdir=initial
        )
        if not path:
            return
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError('Invalid preset format')
            self.rois = [ROI.from_dict(d) for d in data]
            self.selected_roi_index = None
            self._refresh_roi_list()
            self._populate_roi_editor(clear=True)
            self.redraw(full=True)

            # Set path label on success
            self.loaded_preset_path_var.set(os.path.abspath(path))
            
        except Exception as e:
            messagebox.showerror('Load Error', str(e))
            # Set path label on failure
            self.loaded_preset_path_var.set('Load failed')

    def _save_preset(self):
        if not self.rois:
            messagebox.showinfo('No ROIs', 'Create at least one ROI first.')
            return
        # Default to last preset folder or loaded DICOM path or output dir
        initial = self._get_initial_dir(self.loaded_preset_path_var.get() or self.loaded_dicom_path or self.output_dir_var.get())
        path = filedialog.asksaveasfilename(
            title='Save ROI Preset',
            defaultextension='.json',
            filetypes=[('JSON files', '*.json'), ('All files', '*.*')],
            initialdir=initial
        )
        if not path:
            return
        try:
            data = [roi.to_dict() for roi in self.rois]
            with open(path, 'w') as f:
                json.dump(data, f, indent=2)
            messagebox.showinfo('Success', 'ROI preset saved successfully.')
        except Exception as e:
            messagebox.showerror('Save Error', str(e))

    def _select_output_dir(self):
        # Default to the current output dir if set, otherwise try loaded DICOM path
        initial = self._get_initial_dir(self.output_dir_var.get() if self.output_dir_var.get() and self.output_dir_var.get() != 'No folder selected' else self.loaded_dicom_path)
        d = filedialog.askdirectory(title='Select Output Folder', initialdir=initial)
        if d:
            self.output_dir_var.set(d) # This var is now displayed by a label

    # Heavily modified export function
    def _export_histogram_data(self):
        """Gathers parameters from the UI and starts a worker thread for CSV/TXT export."""
        if self.volume is None:
            messagebox.showinfo('No data', 'Load a material basis map DICOM series first.')
            return
        
        outdir = self.output_dir_var.get()
        if not outdir or outdir == 'No folder selected':
            messagebox.showinfo('Output folder required', 'Select an output folder first.')
            self._select_output_dir() # Prompt user
            outdir = self.output_dir_var.get()
            if not outdir or outdir == 'No folder selected': # Check again
                return
        
        # Change to .csv
        path = filedialog.asksaveasfilename(
            title='Export Histogram Data (will save multiple files)',
            defaultextension='.csv',
            filetypes=[('CSV files', '*.csv'), ('All files', '*.*')],
            initialdir=self._get_initial_dir(outdir if outdir and outdir != 'No folder selected' else self.loaded_dicom_path)
        )
        if not path:
            return

        try:
            # 1. Read parameters from GUI
            start_z_idx = int(self.global_start_slice_var.get()) - 1 # 0-indexed
            end_z_idx = int(self.global_end_slice_var.get()) - 1   # 0-indexed
            if end_z_idx < start_z_idx:
                start_z_idx, end_z_idx = end_z_idx, start_z_idx
                
            thresh_str = self.global_threshold_var.get()
            threshold = float(thresh_str) if thresh_str else None

            Z, H, W = self.volume.shape
            start_z_idx = max(0, start_z_idx)
            end_z_idx = min(Z - 1, end_z_idx)

        except Exception as e:
            messagebox.showerror('Invalid Parameters', f'Please check your slice or threshold inputs:\n{e}')
            return
            
        # --- Show progress/info dialog ---
        prog_win = tk.Toplevel(self.master)
        prog_win.title("Exporting...")
        prog_win.transient(self.master)
        prog_win.grab_set() 
        prog_win.geometry("300x100")
        ttk.Label(prog_win, text="Processing and exporting data...").pack(pady=20)
        prog_bar = ttk.Progressbar(prog_win, mode='indeterminate')
        prog_bar.pack(fill='x', padx=20)
        prog_bar.start(10)
        self.master.update_idletasks()
        
        # --- Start the worker thread ---
        thread = threading.Thread(
            target=self._perform_export_work,
            # Pass self.loaded_dicom_path
            args=(path, start_z_idx, end_z_idx, threshold, self.volume, self.rois, prog_win, self.loaded_dicom_path)
        )
        thread.daemon = True
        thread.start()

    # Complete rewrite of worker thread for CSV/TXT
    def _perform_export_work(self, path, start_z, end_z, threshold, volume, rois, prog_win, loaded_dicom_path):
        """
        [WORKER THREAD] Performs all heavy data processing and file saving.
        Saves one .txt file for parameters and multiple .csv files for data.
        """
        try:
            # --- 1. Define base path for all files ---
            # path = "C:/user/data/my_export.csv"
            # base_path = "C:/user/data/my_export"
            base_path = os.path.splitext(path)[0]
            
            # --- 2. Prepare Parameter Data (as a string) ---
            # Build parameter name/value pairs for inclusion in both TXT and CSV
            params_pairs = []  # list of (name, value)
            params_pairs.append(("Source Basis Map Folder", loaded_dicom_path if loaded_dicom_path else 'N/A'))
            params_pairs.append(("Start Slice", str(start_z + 1)))
            params_pairs.append(("End Slice", str(end_z + 1)))
            params_pairs.append(("Threshold (mg/mL)", str(threshold) if threshold is not None else 'N/A'))

            # Add ROI-specific entries
            for i, roi in enumerate(rois):
                params_pairs.append((f"ROI {i+1} Label", roi.label))
                params_pairs.append((f"ROI {i+1} Center X (px)", f"{roi.cx:.4f}"))
                params_pairs.append((f"ROI {i+1} Center Y (px)", f"{roi.cy:.4f}"))
                params_pairs.append((f"ROI {i+1} Radius (px)", f"{roi.radius:.4f}"))

            # Prepare TXT contents from pairs (human-readable)
            params_lines = ["Export Parameters", "================="]
            for name, val in params_pairs:
                params_lines.append(f"{name}: {val}")
            params_str = "\n".join(params_lines)
            
            # --- 3. Prepare Voxel Data (as a dictionary) ---
            Z, H, W = volume.shape
            export_data = {}
            
            if threshold is not None:
                export_data['Full_Volume_With_Threshold'] = volume[volume > threshold].ravel()
            else:
                export_data['Full_Volume_With_Threshold'] = np.array([])

            slice_volume = volume[start_z:end_z+1]
            
            if threshold is not None:
                export_data['Slice_Range_With_Threshold'] = slice_volume[slice_volume > threshold].ravel()
            else:
                export_data['Slice_Range_With_Threshold'] = np.array([])
                
            yy, xx = np.ogrid[:H, :W]
            for i, roi in enumerate(rois):
                clean_label = re.sub(r'[^A-Za-z0-9_]+', '_', roi.label)
                col_name = f'ROI_{i+1}_{clean_label}_Slice_Range_With_Threshold'
                mask2d = (xx - roi.cx)**2 + (yy - roi.cy)**2 <= roi.radius**2
                
                roi_data_in_range = slice_volume[:, mask2d]
                
                if threshold is not None:
                    voxels = roi_data_in_range[roi_data_in_range > threshold].ravel()
                else:
                    voxels = roi_data_in_range.ravel()
                
                export_data[col_name] = voxels

            # --- 4. Write to Files ---
            
            # Note: parameters are now saved inside the combined CSV; no separate TXT file will be written.
            
            # --- B. Write combined DATA .csv file ---
            # Create a single DataFrame where each column is one dataset.
            # Columns may have different lengths; pandas will pad with NaN.
            df_dict = {}
            for col_name, voxel_data in export_data.items():
                # Ensure voxel_data is a 1D array-like
                try:
                    arr = np.asarray(voxel_data).ravel()
                except Exception:
                    arr = np.array([])
                # Create a Series; empty arrays become empty Series (float dtype)
                if arr.size == 0:
                    s = pd.Series(dtype=float)
                else:
                    s = pd.Series(arr)
                df_dict[col_name] = s

            # Use the exact path the user provided for the CSV output (no "combined" suffix)
            out_csv_path = path
            if df_dict:
                df_combined = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in df_dict.items()]))
            else:
                # No data to save: create an empty dataframe
                df_combined = pd.DataFrame()

            # Incorporate parameters into the combined CSV as the first two columns
            params_df = pd.DataFrame(params_pairs, columns=['Parameter', 'Value'])

            # Ensure both dataframes have the same number of rows by reindexing/padding with NaN
            num_param_rows = len(params_df)
            num_data_rows = len(df_combined) if not df_combined.empty else 0
            max_rows = max(num_param_rows, num_data_rows, 1)

            params_df = params_df.reindex(range(max_rows)).reset_index(drop=True)
            # Create a blank separator column (empty header) between params and data
            sep_df = pd.DataFrame({ '': [np.nan] * max_rows })

            if df_combined.empty:
                # Create empty frame with correct columns so concat works
                final_df = pd.concat([params_df, sep_df, pd.DataFrame(index=range(max_rows))], axis=1)
            else:
                df_combined = df_combined.reindex(range(max_rows)).reset_index(drop=True)
                final_df = pd.concat([params_df, sep_df, df_combined], axis=1)

            # Save final CSV (parameters in first two columns)
            final_df.to_csv(out_csv_path, index=False)

            # --- 5. Schedule SuccessCallback on Main Thread ---
            # Pass the output csv path to the success message
            self.master.after(0, self._on_export_success, out_csv_path, prog_win)

        except Exception as e:
            # --- 6. Schedule Error Callback on Main Thread ---
            self.master.after(0, self._on_export_error, e, prog_win)

    def _on_export_success(self, csv_path, prog_win):
        """[MAIN THREAD] Callback on successful export.

        Reports the CSV path (parameters are embedded in the CSV).
        """
        try:
            prog_win.destroy() # Close the progress window
        except: pass
        messagebox.showinfo('Success', f'Data exported to CSV.\n\nCSV:\n{csv_path}')

    def _on_export_error(self, e, prog_win):
        """[MAIN THREAD] Callback on export failure."""
        try:
            prog_win.destroy() # Close the progress window
        except: pass
        messagebox.showerror('Export Error', f'An unexpected error occurred:\n{e}')


    def _export_png(self):
        if self.volume is None:
            messagebox.showinfo('No data', 'Load a material basis map DICOM series first.')
            return
        outdir = self.output_dir_var.get()
        if not outdir or outdir == 'No folder selected':
            messagebox.showinfo('Output folder required', 'Select an output folder first.')
            return
        low, high = self._low_high_from_wl()
        img = self._get_current_plane()
        disp = apply_wl(img, low, high, invert=self._invert)
        # Choose sensible initial directory for the save dialog
        initial = self._get_initial_dir(outdir if outdir and outdir != 'No folder selected' else self.loaded_dicom_path)
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG', '*.png')], initialdir=initial, title='Save current slice as PNG')
        if not path:
            return
        try:
            plt.imsave(path, disp, cmap='gray')
            messagebox.showinfo('Saved', f'PNG saved to\n{path}')
        except Exception as e:
            messagebox.showerror('Save Error', str(e))

    # ---------------- Keyboard bindings ----------------

    def bind_keys(self, root):
        # Arrow keys will either move slices or ROI depending on selection state
        root.bind('<Left>', lambda e: self._handle_arrow_key('left'))
        root.bind('<Right>', lambda e: self._handle_arrow_key('right'))
        root.bind('<Up>', lambda e: self._handle_arrow_key('up'))
        root.bind('<Down>', lambda e: self._handle_arrow_key('down'))
        
        # Shift + arrows for larger ROI movements
        root.bind('<Shift-Left>', lambda e: self._nudge_roi(dx=-1, dy=0))
        root.bind('<Shift-Right>',lambda e: self._nudge_roi(dx=+1, dy=0))
        root.bind('<Shift-Up>',   lambda e: self._nudge_roi(dx=0, dy=-1))
        root.bind('<Shift-Down>', lambda e: self._nudge_roi(dx=0, dy=+1))
        
        # Control + Shift + arrows for even larger ROI movements
        root.bind('<Control-Shift-Left>', lambda e: self._nudge_roi(dx=-5, dy=0))
        root.bind('<Control-Shift-Right>',lambda e: self._nudge_roi(dx=+5, dy=0))
        root.bind('<Control-Shift-Up>',   lambda e: self._nudge_roi(dx=0, dy=-5))
        root.bind('<Control-Shift-Down>', lambda e: self._nudge_roi(dx=0, dy=+5))
        
        # Delete key to remove selected ROI
        root.bind('<Delete>', lambda e: self._delete_selected_roi())
        
        # Escape key to deselect ROI
        root.bind('<Escape>', lambda e: self._deselect_roi())

    def _bump_slice(self, delta):
        if self.volume is None:
            return
        Z = self.volume.shape[0]
        new1 = int(np.clip(self.active_slice + 1 + delta, 1, Z))
        self.active_slice = new1 - 1

        # Fast redraw logic
        self.slice_slider.set(new1)
        self.slice_spin.delete(0, 'end'); self.slice_spin.insert(0, str(new1))
        
        self._draw_image(quick=True) # Fast image-only update
        self._schedule_hist_refresh() # Debounced histogram update
        self._schedule_roi_list_refresh() # Debounced list update

    def _nudge_roi(self, dx=0, dy=0):
        if self.selected_roi_index is None:
            return
        roi = self.rois[self.selected_roi_index]
        roi.cx += dx
        roi.cy += dy
        self._clamp_roi_to_image(roi)
        self.var_roi_cx.set(round(roi.cx, 4))
        self.var_roi_cy.set(round(roi.cy, 4))
        self._draw_image(quick=True) # Fast redraw
        # Keep list stats in sync during nudges
        self._schedule_roi_list_refresh()

    def _handle_arrow_key(self, direction):
        """Handle arrow key press based on whether an ROI is selected."""
        if self.selected_roi_index is not None:
            # Move ROI by 0.2 pixels
            if direction == 'left':
                self._nudge_roi(dx=-0.2, dy=0)
            elif direction == 'right':
                self._nudge_roi(dx=0.2, dy=0)
            elif direction == 'up':
                self._nudge_roi(dx=0, dy=-0.2)
            elif direction == 'down':
                self._nudge_roi(dx=0, dy=0.2)
        else:
            # Navigate slices only when no ROI is selected
            if direction in ['left', 'up']:
                self._bump_slice(-1)
            elif direction in ['right', 'down']:
                self._bump_slice(1)

    def _deselect_roi(self):
        """Deselect the current ROI and update the UI."""
        if self.selected_roi_index is not None:
            self.selected_roi_index = None
            self.roi_list.selection_clear(0, 'end')
            self._populate_roi_editor(clear=True)
            self.redraw(full=False, quick_image=True)
            
    # ---------------- Helpers ----------------

    @staticmethod
    def _clamp(v, lo, hi):
        return int(max(lo, min(hi, v)))

    def _clamp_roi_to_image(self, roi: ROI):
        if self.volume is None:
            return
        H, W = self.volume.shape[-2:]
        # Clamp radius
        roi.radius = max(0.1, min(roi.radius, max(H, W)))
        # Clamp center inside image
        roi.cx = float(np.clip(roi.cx, 0, W - 1))
        roi.cy = float(np.clip(roi.cy, 0, H - 1))

    def _get_initial_dir(self, path_candidate):
        """Return a sensible initialdir for file dialogs.

        If path_candidate is a directory, return it. If it's a file, return its dirname.
        If it's empty or invalid, return the current working directory.
        """
        try:
            if not path_candidate:
                return os.getcwd()
            p = os.path.abspath(path_candidate)
            if os.path.isdir(p):
                return p
            if os.path.isfile(p):
                return os.path.dirname(p)
        except Exception:
            pass
        return os.getcwd()

    def _global_pointer_down(self, event):
        try:
            event.widget.focus_set()
        except Exception:
            self.master.winfo_toplevel().focus_set()

    def _schedule_roi_list_refresh(self, delay_ms=150): # Default delay
        """Debounced refresh so dragging doesn't spam the UI."""
        if self._roi_list_refresh_pending:
            return
        self._roi_list_refresh_pending = True
        self.master.after(delay_ms, self._do_roi_list_refresh)

    def _do_roi_list_refresh(self):
        self._roi_list_refresh_pending = False
        if self.volume is None: # Check if volume was unloaded
            return
        self._refresh_roi_list()

    def _on_global_slice_change(self, _=None):
        """Handle changes to global start/end slice spinboxes."""
        if self.volume is None:
            return
        try:
            start = max(1, min(int(self.global_start_slice_var.get()), self.volume.shape[0]))
            end = max(start, min(int(self.global_end_slice_var.get()), self.volume.shape[0]))
            self.global_start_slice_var.set(start)
            self.global_end_slice_var.set(end)
        except ValueError:
            # Reset to current slice if invalid
            self.global_start_slice_var.set(self.active_slice + 1)
            self.global_end_slice_var.set(self.active_slice + 1)

    # New debounced functions for histogram
    def _schedule_hist_refresh(self, delay_ms=150):
        """Debounced refresh for histogram."""
        if self._hist_refresh_pending:
            return
        self._hist_refresh_pending = True
        self.master.after(delay_ms, self._do_hist_refresh)

    def _do_hist_refresh(self):
        self._hist_refresh_pending = False
        if self.volume is None:
            return
        self._draw_histogram()

# ---------------- Main App ----------------

class DicomAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Basis Map Data Curator')
        self.root.geometry('1400x900')
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)

        self.main = tk.Frame(self.root)
        self.main.grid(row=0, column=0, sticky='nsew')
        self.main.grid_columnconfigure(0, weight=0)
        self.main.grid_columnconfigure(1, weight=1)
        self.main.grid_rowconfigure(0, weight=1)

        self.ctrl = DicomAnalyzerController(self.main, on_any_change=self._on_any_change)
        self.ctrl.bind_keys(self.root)

        # Commit spinbox/entry edits on any click outside
        self.root.bind_all('<Button-1>', lambda e: self.ctrl._global_pointer_down(e), add='+')

    def _on_any_change(self):
        pass # Not used

    def _on_close(self):
        plt.close(self.ctrl.fig_img)
        plt.close(self.ctrl.fig_hist)
        self.root.destroy()


# ---------------- Main ----------------

def main():
    if DND_AVAILABLE:
        # Use tkinterdnd2's Tk object if available
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
        print("Note: tkinterdnd2 not found. Drag-and-drop will be disabled.")
        print("Install with: pip install tkinterdnd2")
        
    app = DicomAnalyzerApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()