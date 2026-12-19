"""Desktop test bench for selecting PKLot inputs and running the shared pipeline."""
from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import customtkinter as ctk
import numpy as np

from src.gui_runner import ParkingRunner, RunResult, RunSettings, save_prediction
from src.visualization.render import render_occupancy_overlay


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKGROUND = "#f3f6fa"
SURFACE = "#ffffff"
TEXT = "#182735"
MUTED = "#63758a"
BORDER = "#e4eaf0"
ACCENT = "#159a7c"
ACCENT_HOVER = "#087d63"


class ImagePreview(ctk.CTkFrame):
    """Display a scaled copy; inference always uses the original image."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, fg_color=SURFACE, corner_radius=0)
        self.image: np.ndarray | None = None
        self.fit = True
        self.zoom_factor = 1.0
        self.on_zoom: Callable[[float], None] | None = None
        self._scale = 1.0
        self._origin = (0, 0)
        self._photo: tk.PhotoImage | None = None
        self._render_key: tuple | None = None
        self._resize_id: str | None = None
        self.canvas = tk.Canvas(self, background="#f7f9fc", highlightthickness=0)
        self.horizontal = ctk.CTkScrollbar(self, orientation="horizontal", command=self.canvas.xview, height=10)
        self.vertical = ctk.CTkScrollbar(self, orientation="vertical", command=self.canvas.yview, width=10)
        self.canvas.configure(xscrollcommand=self.horizontal.set, yscrollcommand=self.vertical.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas.bind("<Configure>", lambda event: self._schedule_redraw())
        self.canvas.bind("<MouseWheel>", self._wheel_zoom)
        self.canvas.bind("<ButtonPress-1>", lambda event: self.canvas.scan_mark(event.x, event.y))
        self.canvas.bind("<B1-Motion>", lambda event: self.canvas.scan_dragto(event.x, event.y, gain=1))

    def set_zoom(self, factor: float | None, anchor: tuple[int, int] | None = None) -> None:
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        anchor_x, anchor_y = anchor or (width // 2, height // 2)
        image_x = (self.canvas.canvasx(anchor_x) - self._origin[0]) / self._scale
        image_y = (self.canvas.canvasy(anchor_y) - self._origin[1]) / self._scale
        self.fit = factor is None
        if factor is not None:
            self.zoom_factor = max(0.1, min(4.0, factor))
        self.redraw()
        if not self.fit and self.image is not None and self.winfo_ismapped():
            total_width = max(width, round(self.image.shape[1] * self._scale))
            total_height = max(height, round(self.image.shape[0] * self._scale))
            self.canvas.xview_moveto((self._origin[0] + image_x * self._scale - anchor_x) / total_width)
            self.canvas.yview_moveto((self._origin[1] + image_y * self._scale - anchor_y) / total_height)

    def _wheel_zoom(self, event: tk.Event) -> str:
        if self.image is not None and event.delta:
            factor = max(0.1, min(4.0, self._scale * (1.2 if event.delta > 0 else 1 / 1.2)))
            self.set_zoom(factor, (event.x, event.y))
            if self.on_zoom is not None:
                self.on_zoom(factor)
        return "break"

    def _schedule_redraw(self) -> None:
        if self._resize_id is not None:
            self.after_cancel(self._resize_id)
        self._resize_id = self.after(65, self._finish_resize)

    def _finish_resize(self) -> None:
        self._resize_id = None
        self.redraw()

    def set_image(self, image: np.ndarray | None, *, preserve_view: bool = False) -> None:
        horizontal_position = self.canvas.xview()[0]
        vertical_position = self.canvas.yview()[0]
        self.image = image
        self._render_key = None
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self.redraw()
        if preserve_view:
            self.canvas.xview_moveto(horizontal_position)
            self.canvas.yview_moveto(vertical_position)

    def redraw(self) -> None:
        if not self.winfo_ismapped():
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.fit:
            self.horizontal.grid_remove()
            self.vertical.grid_remove()
        else:
            self.horizontal.grid(row=1, column=0, sticky="ew")
            self.vertical.grid(row=0, column=1, sticky="ns")
        self.canvas.delete("all")
        if self.image is None:
            self._photo = None
            self.canvas.configure(scrollregion=(0, 0, width, height))
            center_x, center_y = width // 2, height // 2
            self.canvas.create_oval(center_x - 27, center_y - 82, center_x + 27, center_y - 28, fill="#e2f4ee", outline="")
            self.canvas.create_text(center_x, center_y - 55, text="P", fill=ACCENT, font=("Segoe UI", 22, "bold"))
            self.canvas.create_text(center_x, center_y + 3, text="Your parking scene, decoded.", fill=TEXT, font=("Segoe UI", 16, "bold"))
            self.canvas.create_text(center_x, center_y + 36, text="Choose an image and run a prediction to get started.", fill=MUTED, font=("Segoe UI", 10))
            return
        original_height, original_width = self.image.shape[:2]
        scale = min(max(width - 16, 1) / original_width, max(height - 16, 1) / original_height) if self.fit else self.zoom_factor
        self._scale = scale
        displayed_width = max(1, round(original_width * scale))
        displayed_height = max(1, round(original_height * scale))
        render_key = (id(self.image), displayed_width, displayed_height)
        if render_key != self._render_key:
            displayed = cv2.resize(self.image, (displayed_width, displayed_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            encoded, buffer = cv2.imencode(".png", displayed)
            if not encoded:
                return
            self._photo = tk.PhotoImage(master=self.canvas, data=base64.b64encode(buffer).decode("ascii"))
            self._render_key = render_key
        x = max(0, (width - displayed_width) // 2)
        y = max(0, (height - displayed_height) // 2)
        self._origin = (x, y)
        self.canvas.configure(cursor="" if self.fit else "fleur")
        self.canvas.create_image(x, y, image=self._photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, max(width, displayed_width), max(height, displayed_height)))

    def destroy(self) -> None:
        if self._resize_id is not None:
            self.after_cancel(self._resize_id)
        super().destroy()


class ParkingApp:
    def __init__(self, root: tk.Tk | tk.Toplevel, runner: ParkingRunner | None = None) -> None:
        self.root = root
        self.runner = runner or ParkingRunner()
        self.result: RunResult | None = None
        self._events: Queue[tuple[str, RunResult | str]] = Queue()
        self._busy = False
        self._closed = False
        self._focus_mode = False
        self._details_expanded = False
        self._controls: list = []
        self._file_buttons: list[tuple[tk.StringVar, ctk.CTkButton, str]] = []
        ctk.set_appearance_mode("light")
        self.root.title("Parking Studio — Semantic Parking Detector")
        width = min(1380, self.root.winfo_screenwidth() - 100)
        height = min(860, self.root.winfo_screenheight() - 130)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(1000, 640)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        if isinstance(root, (ctk.CTk, ctk.CTkToplevel)):
            root.configure(fg_color=BACKGROUND)
        else:
            root.configure(background=BACKGROUND)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Parking.Treeview", rowheight=29, font=("Segoe UI", 9), background=SURFACE, fieldbackground=SURFACE, foreground=TEXT, borderwidth=0)
        style.layout("Parking.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        style.configure("Parking.Treeview.Heading", font=("Segoe UI", 9), background="#f7f9fc", foreground=MUTED, relief="flat", borderwidth=0, padding=(8, 8))
        style.map("Parking.Treeview", background=[("selected", "#e2f4ee")], foreground=[("selected", ACCENT_HOVER)])
        style.map("Parking.Treeview.Heading", background=[("active", "#f7f9fc")])

        self.image_path = tk.StringVar()
        self.xml_path = tk.StringVar()
        self.model_path = tk.StringVar(value=str(PROJECT_ROOT / "models" / "yolo11n.pt"))
        self.conf = tk.StringVar(value="0.15")
        self.method = tk.StringVar(value="center")
        self.threshold = tk.StringVar(value="0.15")
        self.imgsz = tk.StringVar(value="1920")
        self.device = tk.StringVar(value="cpu")
        self.zoom = tk.StringVar(value="Fit to window")
        self.status = tk.StringVar(value="Ready. Choose a PKLot image; a matching XML is selected automatically when available.")
        self.summary = tk.StringVar(value="No prediction yet")
        self.only_differences = tk.BooleanVar(value=False)
        self.show_boxes = tk.BooleanVar(value=False)
        self.metrics = {key: tk.StringVar(value="—") for key in ("vehicles", "occupied", "free", "differences")}
        self._build()
        self.root.bind("<Escape>", lambda event: self._toggle_focus() if self._focus_mode else None)
        self.root.bind("<F11>", lambda event: self._toggle_focus())
        for variable in (self.image_path, self.xml_path, self.model_path, self.conf, self.method,
                         self.threshold, self.imgsz, self.device):
            variable.trace_add("write", self._inputs_changed)
        self.method.trace_add("write", self._rule_changed)
        self._rule_changed()
        self._poll_id = root.after(100, self._poll)

    def _build(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = ctk.CTkFrame(self.root, fg_color="transparent")
        self.header = header
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=26, pady=(22, 18))
        ctk.CTkLabel(header, text="P", width=44, height=44, corner_radius=12, fg_color=ACCENT, text_color="white", font=("Segoe UI", 26, "bold")).pack(side="left", padx=(0, 12))
        title = ctk.CTkFrame(header, fg_color="transparent")
        title.pack(side="left")
        ctk.CTkLabel(title, text="Parking Studio", font=("Segoe UI", 23, "bold"), text_color=TEXT, height=28).pack(anchor="w")
        ctk.CTkLabel(title, text="SEMANTIC PARKING DETECTOR", font=("Segoe UI", 10), text_color=MUTED, height=16).pack(anchor="w")
        self.state_badge = ctk.CTkLabel(header, text="●  Ready", fg_color="#e2f4ee", text_color=ACCENT_HOVER, corner_radius=14, width=106, height=30, font=("Segoe UI", 12))
        self.state_badge.pack(side="right")
        ctk.CTkLabel(header, text="Local inference", text_color=MUTED, font=("Segoe UI", 12)).pack(side="right", padx=18)

        setup = ctk.CTkFrame(self.root, fg_color=SURFACE, corner_radius=18, border_width=1, border_color=BORDER, width=300)
        self.setup_panel = setup
        setup.grid(row=1, column=0, sticky="nsew", padx=(24, 18), pady=(0, 8))
        setup.rowconfigure(1, weight=1)
        setup.columnconfigure(0, weight=1)
        ctk.CTkLabel(setup, text="Run setup", font=("Segoe UI", 18, "bold"), text_color=TEXT, anchor="w").grid(row=0, column=0, sticky="ew", padx=22, pady=(20, 12))
        sidebar = ctk.CTkScrollableFrame(setup, width=254, corner_radius=0, fg_color=SURFACE, scrollbar_button_color="#dce4eb", scrollbar_button_hover_color="#b9c9d3")
        sidebar.grid(row=1, column=0, sticky="nsew", padx=(18, 12))
        ctk.CTkLabel(sidebar, text="01  /  SOURCE FILES", height=18, font=("Segoe UI", 11, "bold"), text_color=MUTED).pack(anchor="w", pady=(0, 8))
        self._file_field(sidebar, "Parking image", self.image_path, self._browse_image, "Choose an image…")
        self._file_field(sidebar, "Annotation", self.xml_path, self._browse_xml, "Choose PKLot XML…")
        self._file_field(sidebar, "Model weights", self.model_path, self._browse_model, "Choose YOLO weights…")
        ctk.CTkFrame(sidebar, height=1, fg_color=BORDER).pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(sidebar, text="02  /  DETECTION", height=18, font=("Segoe UI", 11, "bold"), text_color=MUTED).pack(anchor="w", pady=(0, 8))
        self._threshold_field(sidebar, "YOLO confidence", self.conf, "Filter uncertain vehicle detections")
        ctk.CTkLabel(sidebar, text="Occupancy rule", text_color=TEXT, font=("Segoe UI", 12)).pack(anchor="w")
        rule_control = ctk.CTkComboBox(sidebar, variable=self.method, values=["center", "overlap"],
                                       height=34, corner_radius=8, border_width=1, border_color=BORDER,
                                       fg_color="#f8fafc", button_color=BORDER, button_hover_color="#cbd7df",
                                       text_color=TEXT, font=("Segoe UI", 12))
        rule_control.pack(fill="x", pady=(4, 8))
        self._controls.append(rule_control)
        self.coverage_controls = self._threshold_field(
            sidebar, "Space coverage (overlap only)", self.threshold,
            "Minimum fraction of a space covered by vehicle boxes",
        )
        options = ctk.CTkFrame(sidebar, fg_color="transparent")
        options.pack(fill="x", pady=(0, 10))
        options.columnconfigure((0, 1), weight=1)
        for column, label, variable, values in (
            (0, "Inference size", self.imgsz, ["320", "640", "960", "1280", "1920"]),
            (1, "Device", self.device, ["cpu", "auto", "0"]),
        ):
            ctk.CTkLabel(options, text=label, text_color=TEXT, font=("Segoe UI", 12)).grid(row=0, column=column, sticky="w", padx=(0, 8))
            control = ctk.CTkComboBox(options, variable=variable, values=values, width=116, height=34, corner_radius=8, border_width=1, border_color=BORDER, fg_color="#f8fafc", button_color=BORDER, button_hover_color="#cbd7df", text_color=TEXT, font=("Segoe UI", 12))
            control.grid(row=1, column=column, sticky="ew", padx=(0, 8), pady=(4, 0))
            self._controls.append(control)
        actions = ctk.CTkFrame(setup, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", padx=22, pady=(12, 18))
        actions.columnconfigure(0, weight=1)
        self.progress = ctk.CTkProgressBar(actions, mode="indeterminate", height=4, fg_color="#e2f4ee", progress_color=ACCENT)
        self.progress.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        self.progress.grid_remove()
        self.run_button = ctk.CTkButton(actions, text="Run prediction   →", height=44, corner_radius=10, fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="white", font=("Segoe UI", 13, "bold"), command=self._run)
        self.run_button.grid(row=1, column=0, sticky="ew")
        self.save_button = ctk.CTkButton(actions, text="Export prediction + JSON", height=36, corner_radius=10, fg_color=SURFACE, border_width=1, border_color=BORDER, text_color=ACCENT_HOVER, text_color_disabled="#afbbc5", hover_color="#edf8f3", font=("Segoe UI", 12), command=self._save, state="disabled")
        self.save_button.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        content = ctk.CTkFrame(self.root, fg_color="transparent")
        self.content_panel = content
        content.grid(row=1, column=1, sticky="nsew", padx=(0, 24), pady=(0, 8))
        content.columnconfigure(0, weight=1)
        content.rowconfigure(2, weight=1)
        metrics_row = ctk.CTkFrame(content, fg_color="transparent")
        self.metrics_panel = metrics_row
        metrics_row.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        metrics_row.columnconfigure((0, 1, 2, 3), weight=1, uniform="metric")
        for column, key, title, color in (
            (0, "vehicles", "Vehicles", "#4082d5"), (1, "occupied", "Occupied", "#dc7957"),
            (2, "free", "Available", ACCENT), (3, "differences", "Differences", "#b89037"),
        ):
            card = ctk.CTkFrame(metrics_row, fg_color=SURFACE, border_width=1, border_color=BORDER, corner_radius=14)
            card.grid(row=0, column=column, sticky="ew", padx=(0, 10 if column < 3 else 0))
            ctk.CTkLabel(card, text=title, height=18, text_color=MUTED, font=("Segoe UI", 11), anchor="w").pack(fill="x", padx=16, pady=(7, 0))
            ctk.CTkLabel(card, textvariable=self.metrics[key], height=28, text_color=color, font=("Segoe UI", 24, "bold"), anchor="w").pack(fill="x", padx=16, pady=(0, 7))
        preview_card = ctk.CTkFrame(content, fg_color=SURFACE, corner_radius=16, border_width=1, border_color=BORDER)
        preview_card.grid(row=2, column=0, sticky="nsew")
        preview_card.columnconfigure(0, weight=1)
        preview_card.rowconfigure(1, weight=1)
        toolbar = ctk.CTkFrame(preview_card, fg_color="transparent")
        toolbar.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 0))
        ctk.CTkLabel(toolbar, text="Scene analysis", font=("Segoe UI", 15, "bold"), text_color=TEXT).pack(side="left")
        self.focus_button = ctk.CTkButton(toolbar, text="Expand scene  ↗", width=132, height=30, corner_radius=8, fg_color="#e2f4ee", hover_color="#d1ecdf", text_color=ACCENT_HOVER, font=("Segoe UI", 11), command=self._toggle_focus)
        self.focus_button.pack(side="right", padx=(10, 0))
        zoom_control = ctk.CTkComboBox(toolbar, values=["Fit to window", "50%", "75%", "100%", "150%", "200%", "300%", "400%"], variable=self.zoom, width=122, height=30, corner_radius=8, border_width=1, border_color=BORDER, fg_color="#f8fafc", button_color=BORDER, button_hover_color="#cbd7df", text_color=TEXT, font=("Segoe UI", 11), state="readonly", command=lambda value: self._redraw())
        zoom_control.pack(side="right")
        self.notebook = ctk.CTkTabview(preview_card, fg_color=SURFACE, corner_radius=12, anchor="w", segmented_button_fg_color="#f3f6fa", segmented_button_selected_color="#dff3ea", segmented_button_selected_hover_color="#ceecde", segmented_button_unselected_color="#f3f6fa", segmented_button_unselected_hover_color="#e7edf3", text_color=TEXT, command=self._redraw)
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 2))
        self.previews: dict[str, ImagePreview] = {}
        for name in ("Prediction", "Original", "Geometry", "Ground truth"):
            page = self.notebook.add(name)
            page.rowconfigure(0, weight=1)
            page.columnconfigure(0, weight=1)
            preview = ImagePreview(page)
            preview.grid(row=0, column=0, sticky="nsew")
            self.previews[name] = preview
            preview.on_zoom = lambda factor, source=preview: self._preview_zoomed(source, factor)
        legend = ctk.CTkFrame(preview_card, fg_color="transparent")
        legend.grid(row=2, column=0, sticky="ew", padx=18, pady=(3, 10))
        for label, color in (("●  Free", ACCENT), ("●  Occupied", "#d66f50")):
            ctk.CTkLabel(legend, text=label, text_color=color, font=("Segoe UI", 11)).pack(side="left", padx=(0, 18))
        ctk.CTkSwitch(legend, text="Vehicle boxes", variable=self.show_boxes, command=self._refresh_overlay, font=("Segoe UI", 11), text_color="#4082d5", progress_color="#4082d5", switch_width=30, switch_height=16).pack(side="left")
        self.scene_info = ctk.CTkLabel(legend, text="Original image coordinates", text_color=MUTED, font=("Segoe UI", 10))
        self.scene_info.pack(side="right")
        details = ctk.CTkFrame(content, fg_color=SURFACE, corner_radius=14, border_width=1, border_color=BORDER)
        self.details_panel = details
        details.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        details_header = ctk.CTkFrame(details, fg_color="transparent")
        details_header.pack(fill="x", padx=18, pady=(10, 6))
        ctk.CTkLabel(details_header, text="Space inspection", text_color=TEXT, font=("Segoe UI", 14, "bold")).pack(side="left")
        self.details_button = ctk.CTkButton(details_header, text="Show table  ↓", width=104, height=28, corner_radius=8, fg_color="#f3f6fa", hover_color="#e7edf3", text_color=TEXT, font=("Segoe UI", 11), command=self._toggle_details)
        self.details_button.pack(side="right")
        ctk.CTkSwitch(details_header, text="Only differences", variable=self.only_differences, command=self._populate_table, font=("Segoe UI", 11), text_color=MUTED, progress_color=ACCENT, button_color="white", button_hover_color="#e8eef2", width=130, switch_width=30, switch_height=16).pack(side="right", padx=14)
        table_frame = ctk.CTkFrame(details, fg_color=SURFACE)
        self.table_panel = table_frame
        columns = ("id", "prediction", "reference", "check")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", height=3, style="Parking.Treeview")
        for column, title in zip(columns, ("Space ID", "Prediction", "XML reference", "Comparison")):
            self.table.heading(column, text=title)
            self.table.column(column, width=100 if column == "id" else 150, anchor="center")
        self.table.tag_configure("different", foreground="#bf6a45", background="#fff9f4")
        self.table.tag_configure("unknown", foreground=MUTED)
        scrollbar = ctk.CTkScrollbar(table_frame, orientation="vertical", command=self.table.yview, width=10, height=80, button_color="#dce4eb")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="x", expand=True)
        scrollbar.pack(side="right", fill="y")
        ctk.CTkLabel(self.root, textvariable=self.status, font=("Segoe UI", 10), text_color=MUTED, anchor="w", wraplength=1150).grid(row=2, column=0, columnspan=2, sticky="ew", padx=26, pady=(0, 10))

    def _file_field(self, parent: tk.Misc, label: str, variable: tk.StringVar, command: Callable[[], None], placeholder: str) -> None:
        ctk.CTkLabel(parent, text=label, height=20, text_color=TEXT, font=("Segoe UI", 12)).pack(anchor="w")
        button = ctk.CTkButton(parent, text=Path(variable.get()).name if variable.get() else placeholder, anchor="w", height=36, corner_radius=9, border_width=1, border_color=BORDER, fg_color="#f8fafc", hover_color="#eff4f8", text_color="#526678", font=("Segoe UI", 12), command=command)
        button.pack(fill="x", pady=(3, 8))
        self._file_buttons.append((variable, button, placeholder))
        self._controls.append(button)

    def _threshold_field(self, parent: tk.Misc, label: str, variable: tk.StringVar,
                         hint: str) -> tuple[ctk.CTkEntry, ctk.CTkSlider]:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x")
        ctk.CTkLabel(row, text=label, text_color=TEXT, font=("Segoe UI", 12)).pack(side="left")
        entry = ctk.CTkEntry(row, textvariable=variable, width=56, height=28, corner_radius=7, border_width=1, border_color=BORDER, fg_color="#f8fafc", text_color=ACCENT_HOVER, font=("Segoe UI", 12), justify="center")
        entry.pack(side="right")
        slider = ctk.CTkSlider(parent, from_=0.01, to=1, number_of_steps=99, height=16, fg_color="#e8eef3", progress_color=ACCENT, button_color=ACCENT, button_hover_color=ACCENT_HOVER, command=lambda value: variable.set(f"{value:.2f}"))
        slider.set(float(variable.get()))
        slider.pack(fill="x", pady=(7, 0))
        ctk.CTkLabel(parent, text=hint, height=16, text_color=MUTED, font=("Segoe UI", 10), anchor="w").pack(fill="x", pady=(0, 8))

        def sync_slider(*args: object) -> None:
            try:
                value = float(variable.get())
                if 0 < value <= 1:
                    slider.set(value)
            except ValueError:
                pass

        variable.trace_add("write", sync_slider)
        self._controls.extend((entry, slider))
        return entry, slider

    def _rule_changed(self, *args: object) -> None:
        state = "normal" if self.method.get() == "overlap" and not self._busy else "disabled"
        for control in self.coverage_controls:
            control.configure(state=state)

    def _browse_image(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Select parking image", initialdir=PROJECT_ROOT / "data" / "raw",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if path:
            self.image_path.set(path)
            annotation = Path(path).with_suffix(".xml")
            self.xml_path.set(str(annotation) if annotation.is_file() else "")

    def _browse_xml(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Select PKLot XML", filetypes=[("XML annotations", "*.xml")],
            initialdir=Path(self.image_path.get()).parent if self.image_path.get() else PROJECT_ROOT / "data" / "raw",
        )
        if path:
            self.xml_path.set(path)

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Select YOLO weights", initialdir=PROJECT_ROOT / "models",
            filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")],
        )
        if path:
            self.model_path.set(path)

    def _inputs_changed(self, *args: object) -> None:
        had_result = self.result is not None
        self.result = None
        for variable, button, placeholder in self._file_buttons:
            button.configure(text=Path(variable.get()).name if variable.get() else placeholder)
        for variable in self.metrics.values():
            variable.set("—")
        self.state_badge.configure(text="●  Ready", fg_color="#e2f4ee", text_color=ACCENT_HOVER)
        self.scene_info.configure(text="Original image coordinates")
        self.summary.set("Inputs changed — run prediction to refresh the results")
        self.status.set("Ready. Results will use the current input files and settings.")
        self.save_button.configure(state="disabled")
        if had_result:
            for preview in self.previews.values():
                preview.set_image(None)
        self._populate_table()

    def _run(self) -> None:
        if self._busy:
            return
        try:
            settings = RunSettings(
                Path(self.image_path.get().strip()).expanduser(),
                Path(self.xml_path.get().strip()).expanduser(),
                Path(self.model_path.get().strip()).expanduser(),
                conf=float(self.conf.get()),
                threshold=float(self.threshold.get()) if self.method.get() == "overlap" else None,
                imgsz=int(self.imgsz.get()), device=self.device.get().strip(),
                method=self.method.get(),
            )
            settings.validate()
        except (ValueError, OSError) as error:
            messagebox.showerror("Check run settings", str(error), parent=self.root)
            return
        self._inputs_changed()
        self._busy = True
        self.run_button.configure(state="disabled", text="Analyzing scene…")
        self.state_badge.configure(text="●  Running", fg_color="#e8f0fc", text_color="#4082d5")
        for control in self._controls:
            control.configure(state="disabled")
        self.summary.set("Running prediction…")
        self.status.set("Loading inputs and model, then detecting vehicles. The first run may take longer.")
        self.progress.grid()
        self.progress.start()
        Thread(target=self._worker, args=(settings,), daemon=True).start()

    def _worker(self, settings: RunSettings) -> None:
        try:
            self._events.put(("success", self.runner.run(settings)))
        except Exception as error:
            self._events.put(("error", f"{type(error).__name__}: {error}"))

    def _poll(self) -> None:
        if self._closed:
            return
        try:
            kind, payload = self._events.get_nowait()
        except Empty:
            pass
        else:
            self._busy = False
            self.progress.stop()
            self.progress.grid_remove()
            self.run_button.configure(state="normal", text="Run prediction   →")
            for control in self._controls:
                control.configure(state="normal")
            self._rule_changed()
            if kind == "success" and isinstance(payload, RunResult):
                self._show_result(payload)
            else:
                self.summary.set("Prediction failed")
                self.state_badge.configure(text="●  Error", fg_color="#fff0e9", text_color="#bf6a45")
                self.status.set(str(payload))
                messagebox.showerror("Prediction failed", str(payload), parent=self.root)
        self._poll_id = self.root.after(100, self._poll)

    def _show_result(self, result: RunResult) -> None:
        self.result = result
        if self.show_boxes.get():
            result.views["Prediction"] = render_occupancy_overlay(
                result.views["Original"], result.spaces, result.statuses,
                result.vehicles, show_boxes=True,
            )
        occupied = sum(result.statuses.values())
        differences = sum(result.statuses[key] != value for key, value in result.ground_truth.items())
        unknown = len(result.statuses.keys() - result.ground_truth.keys())
        for key, value in (
            ("vehicles", len(result.vehicles)), ("occupied", occupied),
            ("free", len(result.statuses) - occupied), ("differences", differences),
        ):
            self.metrics[key].set(str(value))
        self.state_badge.configure(text="●  Complete", fg_color="#e2f4ee", text_color=ACCENT_HOVER)
        height, width = result.views["Original"].shape[:2]
        self.scene_info.configure(text=f"{width} × {height}  ·  {len(result.spaces)} spaces  ·  {unknown} unknown")
        self.summary.set(
            f"{len(result.vehicles)} vehicles  ·  {occupied} occupied / {len(result.statuses) - occupied} free"
            f"  ·  {differences} differences  ·  {unknown} unknown labels"
        )
        for name, image in result.views.items():
            self.previews[name].set_image(image)
        self.save_button.configure(state="normal")
        self._populate_table()
        rule = (f"overlap {result.settings.threshold:g}" if result.settings.method == "overlap"
                else "center")
        self.status.set(
            f"Completed: {result.settings.image_path.name}  ·  {result.settings.model_path.name}"
            f"  ·  conf {result.settings.conf:g} / {rule}"
            f"  ·  {result.elapsed_ms:.0f} ms total  ·  Unknown XML labels are excluded from comparison."
        )

    def _populate_table(self) -> None:
        self.table.delete(*self.table.get_children())
        if self.result is None:
            return
        for space in self.result.spaces:
            key = str(space["id"])
            prediction = self.result.statuses[key]
            reference = self.result.ground_truth.get(key)
            comparison = "Unknown" if reference is None else ("Match" if prediction == reference else "Different")
            if self.only_differences.get() and comparison == "Match":
                continue
            self.table.insert(
                "", "end", values=(
                    key, "OCCUPIED" if prediction else "FREE",
                    "Unknown" if reference is None else ("OCCUPIED" if reference else "FREE"), comparison,
                ), tags=("different" if comparison == "Different" else "unknown" if reference is None else "match",),
            )

    def _redraw(self) -> None:
        factor = None if self.zoom.get() == "Fit to window" else float(self.zoom.get().rstrip("%")) / 100
        for preview in self.previews.values():
            preview.set_zoom(factor)

    def _refresh_overlay(self) -> None:
        if self.result is None:
            return
        result = self.result
        result.views["Prediction"] = render_occupancy_overlay(
            result.views["Original"], result.spaces, result.statuses,
            result.vehicles, show_boxes=self.show_boxes.get(),
        )
        self.previews["Prediction"].set_image(result.views["Prediction"], preserve_view=True)

    def _preview_zoomed(self, source: ImagePreview, factor: float) -> None:
        self.zoom.set(f"{factor * 100:.0f}%")
        for preview in self.previews.values():
            if preview is not source:
                preview.fit = False
                preview.zoom_factor = factor

    def _toggle_details(self) -> None:
        self._details_expanded = not self._details_expanded
        if self._details_expanded:
            self.table_panel.pack(fill="x", padx=12, pady=(0, 12))
        else:
            self.table_panel.pack_forget()
        self.details_button.configure(text="Hide table  ↑" if self._details_expanded else "Show table  ↓")

    def _toggle_focus(self) -> None:
        self._focus_mode = not self._focus_mode
        if self._focus_mode:
            for panel in (self.header, self.setup_panel, self.metrics_panel, self.details_panel):
                panel.grid_remove()
            self.content_panel.grid_configure(column=0, columnspan=2, padx=16, pady=(10, 8))
        else:
            for panel in (self.header, self.setup_panel, self.metrics_panel, self.details_panel):
                panel.grid()
            self.content_panel.grid_configure(column=1, columnspan=1, padx=(0, 24), pady=(0, 8))
        self.focus_button.configure(text="Back to setup  ↙" if self._focus_mode else "Expand scene  ↗")

    def _save(self) -> None:
        if self.result is None or self._busy:
            return
        output = filedialog.asksaveasfilename(
            parent=self.root, title="Save prediction and JSON metadata", initialdir=PROJECT_ROOT / "outputs",
            initialfile=f"{self.result.settings.image_path.stem}_prediction.png", defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg")],
        )
        if output:
            try:
                image_path, metadata_path = save_prediction(self.result, output)
            except (ValueError, OSError, cv2.error) as error:
                messagebox.showerror("Could not save prediction", str(error), parent=self.root)
            else:
                self.status.set(f"Saved prediction: {image_path}  ·  Run metadata: {metadata_path.name}")

    def close(self) -> None:
        self._closed = True
        self.root.after_cancel(self._poll_id)
        self.root.destroy()


def main() -> None:
    root = ctk.CTk()
    ParkingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
