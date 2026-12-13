import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageTk

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import (
    DEFAULT_CONF, DEFAULT_CENTRAL_ZONE, DEFAULT_IMGSZ, DEFAULT_STRIDE,
    DEFAULT_YOLO_MODEL, DEFAULT_LSTM_MODEL, DEFAULT_QDRANT_URL, DEFAULT_QDRANT_COLLECTION,
    EMBEDDING_DIM, FEATURE_DIM, VAL_DIR, TRAIN_DIR, LOCAL_STORE_DIR,
)
from core.drawing import draw_pose
from core.embedder import GaitEmbedder
from core.vector_store import make_store

BG = "#0b1119"
PANEL = "#121b26"
CARD = "#172331"
FIELD = "#0e1721"
TEXT = "#e6eef7"
MUTED = "#8fa3b8"
ACCENT = "#4cd6c2"
DANGER = "#d06b78"


class GaitApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("soloWork v2 — 18-point gait embeddings")
        self.geometry("1280x860")
        self.minsize(1120, 760)
        self.configure(bg=BG)
        self.protocol("WM_DELETE_WINDOW", self.destroy)

        self.q = queue.Queue()
        self.embedder = None
        self.current_result = None
        self.store = None
        self.store_mode_cache = None
        self.store_key = None
        self.busy = False
        self._last_preview = None
        self._last_progress = 0.0

        self._default_video = next(iter(sorted(VAL_DIR.glob("*.mp4"))), "")
        self.video_var = tk.StringVar(value=str(self._default_video))
        self.embedding_mode = tk.StringVar(value="stats")
        self.stride_var = tk.StringVar(value=str(DEFAULT_STRIDE))
        self.conf_var = tk.StringVar(value=str(DEFAULT_CONF))
        self.central_zone_var = tk.BooleanVar(value=DEFAULT_CENTRAL_ZONE)
        self.name_var = tk.StringVar()
        self.desc_var = tk.StringVar()
        self.search_video_var = tk.StringVar(value=str(self._default_video))
        self.topk_var = tk.StringVar(value="5")
        self.store_mode_var = tk.StringVar(value="local")
        self.qdrant_url_var = tk.StringVar(value=DEFAULT_QDRANT_URL)
        self.yolo_path_var = tk.StringVar(value=str(DEFAULT_YOLO_MODEL))
        self.lstm_path_var = tk.StringVar(value=str(DEFAULT_LSTM_MODEL))
        self.imgsz_var = tk.StringVar(value=str(DEFAULT_IMGSZ))
        self.status_var = tk.StringVar(value="Готово")

        self._style()
        self._build_ui()
        self.after(80, self._poll_queue)

    # ---------- UI ----------
    def _style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=BG, foreground=TEXT)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("Title.TLabel", background=BG, foreground=TEXT,
                        font=("Segoe UI", 18, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=MUTED,
                        font=("Segoe UI", 9))
        style.configure("Accent.TLabel", background=BG, foreground=ACCENT,
                        font=("Segoe UI", 10, "bold"))
        style.configure("TButton", background=CARD, foreground=TEXT, padding=7,
                        borderwidth=0, focusthickness=0)
        style.map("TButton", background=[("active", "#22384b"), ("disabled", "#1a232e")],
                  foreground=[("disabled", "#6f7e8f")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#06201c",
                        font=("Segoe UI", 9, "bold"))
        style.map("Accent.TButton", background=[("active", "#7be8d8")])
        style.configure("Danger.TButton", background="#5e2e38", foreground="#ffd7dc")
        style.configure("TEntry", fieldbackground=FIELD, foreground=TEXT,
                        insertcolor=TEXT, padding=5)
        style.configure("TCombobox", fieldbackground=FIELD, background=FIELD,
                        foreground=TEXT, arrowcolor=TEXT, selectbackground=CARD,
                        selectforeground=TEXT)
        style.map("TCombobox",
                  fieldbackground=[("readonly", FIELD), ("disabled", FIELD)],
                  foreground=[("readonly", TEXT), ("disabled", MUTED)],
                  background=[("readonly", FIELD), ("active", CARD)],
                  arrowcolor=[("readonly", TEXT), ("disabled", MUTED)])
        style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 4, 0, 0))
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED,
                        padding=(16, 8), font=("Segoe UI", 9))
        style.map("TNotebook.Tab",
                  background=[("selected", CARD)], foreground=[("selected", TEXT)])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=24, borderwidth=0)
        style.configure("Treeview.Heading", background=CARD, foreground=TEXT,
                        font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", "#22505a")])
        style.configure("Horizontal.TProgressbar", background=ACCENT,
                        troughcolor=FIELD, borderwidth=0)
        style.configure("TCheckbutton", background=BG, foreground=TEXT)
        style.map("TCheckbutton", background=[("active", BG)],
                  foreground=[("selected", TEXT), ("!selected", TEXT), ("disabled", MUTED)])

    def _build_ui(self):
        header = ttk.Frame(self)
        header.pack(fill="x", padx=18, pady=(14, 6))
        ttk.Label(header, text="soloWork v2", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="  18 точек · 54D признаки · LSTM/статистика · cosine search",
                  style="Sub.TLabel").pack(side="left", padx=(8, 0), pady=(5, 0))
        ttk.Label(header, textvariable=self.status_var, style="Accent.TLabel").pack(side="right")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=18, pady=6)
        self._build_process_tab()
        self._build_search_tab()
        self._build_base_tab()
        self._build_settings_tab()

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=18, pady=(0, 10))
        self.progress = ttk.Progressbar(bottom, mode="determinate", maximum=100)
        self.progress.pack(side="left", fill="x", expand=True)
        ttk.Label(bottom, text="Модель: 18 keypoints · 54D · stats/LSTM", style="Sub.TLabel").pack(side="right", padx=(12, 0))

    def _card(self, parent):
        frame = ttk.Frame(parent, style="Card.TFrame", padding=12)
        return frame

    def _build_process_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Обработка")

        top = self._card(tab)
        top.pack(fill="x", pady=(8, 4))
        ttk.Label(top, text="Видео", style="Muted.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(top, textvariable=self.video_var).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(top, text="Обзор…", command=self._browse_video).grid(row=0, column=2, padx=4)
        self.process_btn = ttk.Button(top, text="Обработать", style="Accent.TButton",
                                      command=self._start_process)
        self.process_btn.grid(row=0, column=3, padx=(8, 0))
        top.columnconfigure(1, weight=1)

        opts = self._card(tab)
        opts.pack(fill="x", pady=4)
        ttk.Label(opts, text="Эмбеддинг:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Combobox(opts, textvariable=self.embedding_mode, values=["stats", "lstm"],
                     width=8, state="readonly").grid(row=0, column=1, padx=(4, 18))
        ttk.Label(opts, text="stride:", style="Muted.TLabel").grid(row=0, column=2, sticky="w")
        ttk.Entry(opts, textvariable=self.stride_var, width=5).grid(row=0, column=3, padx=(4, 18))
        ttk.Label(opts, text="conf:", style="Muted.TLabel").grid(row=0, column=4, sticky="w")
        ttk.Entry(opts, textvariable=self.conf_var, width=6).grid(row=0, column=5, padx=(4, 18))
        tk.Checkbutton(opts, text="центральная зона 25-75%",
                       variable=self.central_zone_var, bg=PANEL, fg=TEXT,
                       selectcolor=FIELD, activebackground=PANEL,
                       activeforeground=TEXT, highlightthickness=0,
                       bd=0).grid(row=0, column=6, padx=(0, 12))

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=6)
        left = self._card(body)
        left.pack(side="left", fill="both", expand=True)
        self.preview_label = tk.Label(left, text="Кадр не загружен", bg="#070c12", fg=MUTED,
                                      width=64, height=20)
        self.preview_label.pack(fill="both", expand=True)

        right = self._card(body)
        right.pack(side="left", fill="both", padx=(8, 0))
        ttk.Label(right, text="Результат", style="Accent.TLabel").pack(anchor="w")
        self.info_text = tk.Text(right, width=42, height=16, bg=FIELD, fg=TEXT,
                                 insertbackground=TEXT, relief="flat", wrap="word",
                                 font=("Consolas", 9))
        self.info_text.pack(fill="both", expand=True, pady=(6, 8))
        self.info_text.configure(state="disabled")

        reg = self._card(tab)
        reg.pack(fill="x", pady=(4, 4))
        ttk.Label(reg, text="Имя записи:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(reg, textvariable=self.name_var).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Label(reg, text="Описание:", style="Muted.TLabel").grid(row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Entry(reg, textvariable=self.desc_var).grid(row=0, column=3, sticky="ew", padx=6)
        self.register_btn = ttk.Button(reg, text="Зарегистрировать эмбеддинг",
                                       style="Accent.TButton", state="disabled",
                                       command=self._register_current)
        self.register_btn.grid(row=0, column=4, padx=(12, 0))
        reg.columnconfigure(1, weight=1)
        reg.columnconfigure(3, weight=1)

    def _build_search_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Поиск")
        top = self._card(tab)
        top.pack(fill="x", pady=(8, 4))
        ttk.Label(top, text="Query-видео:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.search_video_var).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(top, text="Обзор…", command=self._browse_search_video).grid(row=0, column=2, padx=4)
        ttk.Label(top, text="top-k:", style="Muted.TLabel").grid(row=0, column=3, sticky="w", padx=(14, 0))
        ttk.Entry(top, textvariable=self.topk_var, width=5).grid(row=0, column=4, padx=4)
        self.search_btn = ttk.Button(top, text="Найти похожие", style="Accent.TButton",
                                     command=self._start_search)
        self.search_btn.grid(row=0, column=5, padx=(12, 0))
        top.columnconfigure(1, weight=1)

        frame = self._card(tab)
        frame.pack(fill="both", expand=True, pady=6)
        self.results_tree = ttk.Treeview(frame, columns=("rank", "score", "name", "video"),
                                         show="headings", height=18)
        for col, text, width in [("rank", "#", 40), ("score", "Cosine", 90),
                                 ("name", "Имя", 220), ("video", "Видео", 650)]:
            self.results_tree.heading(col, text=text)
            self.results_tree.column(col, width=width, anchor="w")
        self.results_tree.pack(fill="both", expand=True)

    def _build_base_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="База")
        top = self._card(tab)
        top.pack(fill="x", pady=(8, 4))
        ttk.Label(top, text="Хранилище:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Combobox(top, textvariable=self.store_mode_var, values=["local", "qdrant"],
                     width=9, state="readonly").grid(row=0, column=1, padx=6)
        ttk.Label(top, text="Qdrant URL:", style="Muted.TLabel").grid(row=0, column=2, sticky="w")
        ttk.Entry(top, textvariable=self.qdrant_url_var, width=30).grid(row=0, column=3, padx=6)
        ttk.Button(top, text="Обновить", command=self._refresh_base).grid(row=0, column=4, padx=4)
        ttk.Button(top, text="Индексировать папку…", command=self._index_folder).grid(row=0, column=5, padx=4)
        ttk.Button(top, text="Очистить", style="Danger.TButton",
                   command=self._clear_store).grid(row=0, column=6, padx=4)
        self.store_count_var = tk.StringVar(value="Записей: 0")
        ttk.Label(top, textvariable=self.store_count_var, style="Muted.TLabel").grid(row=0, column=7, padx=(12, 0))
        top.columnconfigure(3, weight=1)

        frame = self._card(tab)
        frame.pack(fill="both", expand=True, pady=6)
        self.base_tree = ttk.Treeview(frame, columns=("id", "name", "description", "video"),
                                      show="headings", height=20)
        for col, text, width in [("id", "ID", 120), ("name", "Имя", 220),
                                 ("description", "Описание", 260), ("video", "Видео", 550)]:
            self.base_tree.heading(col, text=text)
            self.base_tree.column(col, width=width, anchor="w")
        self.base_tree.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.base_tree.yview)
        scroll.pack(side="right", fill="y")
        self.base_tree.configure(yscrollcommand=scroll.set)
        btns = ttk.Frame(tab)
        btns.pack(fill="x", pady=(0, 4))
        ttk.Button(btns, text="Удалить выбранное", style="Danger.TButton",
                   command=self._delete_selected).pack(side="left")

    def _build_settings_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Настройки")
        card = self._card(tab)
        card.pack(fill="x", pady=(8, 4))
        rows = [
            ("YOLO-модель:", self.yolo_path_var, self._browse_yolo),
            ("LSTM-модель:", self.lstm_path_var, self._browse_lstm),
        ]
        for r, (label, var, cmd) in enumerate(rows):
            ttk.Label(card, text=label, style="Muted.TLabel").grid(row=r, column=0, sticky="w", pady=4)
            ttk.Entry(card, textvariable=var).grid(row=r, column=1, sticky="ew", padx=6, pady=4)
            ttk.Button(card, text="Обзор…", command=cmd).grid(row=r, column=2, padx=4)
        card.columnconfigure(1, weight=1)

        card2 = self._card(tab)
        card2.pack(fill="x", pady=4)
        ttk.Label(card2, text="imgsz:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(card2, textvariable=self.imgsz_var, width=7).grid(row=0, column=1, padx=6)
        ttk.Label(card2, text="Режим эмбеддинга:", style="Muted.TLabel").grid(row=0, column=2, padx=(18, 0))
        ttk.Combobox(card2, textvariable=self.embedding_mode, values=["stats", "lstm"],
                     width=9, state="readonly").grid(row=0, column=3, padx=6)
        ttk.Button(card2, text="Применить", command=self._apply_settings).grid(row=0, column=4, padx=(18, 0))
        ttk.Button(card2, text="Проверить модели", command=self._check_models).grid(row=0, column=5, padx=6)

        info = self._card(tab)
        info.pack(fill="both", expand=True, pady=4)
        text = tk.Text(info, bg=FIELD, fg=TEXT, insertbackground=TEXT, relief="flat",
                       wrap="word", font=("Segoe UI", 9))
        text.pack(fill="both", expand=True)
        text.insert("1.0",
            "Методы проекта:\n"
            "• новая YOLO-модель: 18 keypoints;\n"
            "• 54-мерный признак кадра: 36 координат + 12 углов + 6 длин;\n"
            "• режим stats: mean+std по последовательности, 108 → 128D;\n"
            "• режим lstm: 128D LSTM-эмбеддинг;\n"
            "• регистрация и поиск по cosine similarity;\n"
            "• local store без Docker или Qdrant по URL.\n\n"
            "Для быстрого теста можно выбрать видео из Dataset/BULGAKOV/Dataset2/val.")
        text.configure(state="disabled")

    # ---------- Actions ----------
    def _browse_video(self):
        path = filedialog.askopenfilename(filetypes=[("Видео", "*.mp4 *.avi *.mov *.mkv"), ("Все файлы", "*.*")])
        if path:
            self.video_var.set(path)

    def _browse_search_video(self):
        path = filedialog.askopenfilename(filetypes=[("Видео", "*.mp4 *.avi *.mov *.mkv"), ("Все файлы", "*.*")])
        if path:
            self.search_video_var.set(path)

    def _browse_yolo(self):
        path = filedialog.askopenfilename(filetypes=[("YOLO", "*.pt *.onnx"), ("Все файлы", "*.*")])
        if path:
            self.yolo_path_var.set(path)

    def _browse_lstm(self):
        path = filedialog.askopenfilename(filetypes=[("LSTM", "*.pth"), ("Все файлы", "*.*")])
        if path:
            self.lstm_path_var.set(path)

    def _collect_config(self):
        try:
            stride = max(1, int(float(self.stride_var.get())))
            conf = float(self.conf_var.get())
        except ValueError:
            raise ValueError("stride/conf должны быть числами")
        imgsz = int(float(self.imgsz_var.get() or DEFAULT_IMGSZ))
        return {
            "yolo": self.yolo_path_var.get(),
            "lstm": self.lstm_path_var.get(),
            "imgsz": imgsz,
            "stride": stride,
            "conf": conf,
            "mode": self.embedding_mode.get(),
            "central": bool(self.central_zone_var.get()),
        }

    def _make_embedder(self, cfg):
        if self.embedder is None or self.embedder.yolo_path != cfg["yolo"] \
                or self.embedder.lstm_path != cfg["lstm"] \
                or self.embedder.imgsz != cfg["imgsz"] or self.embedder.conf != cfg["conf"]:
            self.embedder = GaitEmbedder(cfg["yolo"], cfg["lstm"],
                                         imgsz=cfg["imgsz"], conf=cfg["conf"])
        return self.embedder

    def _start_process(self):
        path = self.video_var.get().strip()
        if not path or not Path(path).exists():
            messagebox.showwarning("Нет файла", "Выберите видеофайл")
            return
        if self.busy:
            return
        self._set_busy(True, "Обработка видео…")
        self.current_result = None
        self.register_btn.configure(state="disabled")
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showerror("Параметры", str(exc))
            self._set_busy(False, "Ошибка параметров")
            return
        threading.Thread(target=self._process_worker, args=(path, cfg), daemon=True).start()

    def _process_worker(self, path, cfg):
        try:
            embedder = self._make_embedder(cfg)
            self.q.put(("status", "Загрузка YOLO…"))
            embedder.load_yolo()
            if cfg["mode"] == "lstm":
                self.q.put(("status", "Загрузка LSTM…"))
                embedder.load_lstm()
            last_t = [0.0]

            def progress(done, total):
                now = time.time()
                if now - last_t[0] > 0.25:
                    last_t[0] = now
                    self.q.put(("progress", done, total))

            def preview(frame, kps, feature, idx, count, debug):
                try:
                    annotated = draw_pose(frame, kps, cfg["conf"])
                    annotated = cv2.resize(annotated, (640, 360))
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    try:
                        self.q.put_nowait(("preview", rgb))
                    except queue.Full:
                        pass
                except Exception:
                    pass

            result = embedder.process_video(
                path, mode=cfg["mode"], stride=cfg["stride"], conf_thr=cfg["conf"],
                central_zone=cfg["central"], preview_cb=preview, progress_cb=progress,
            )
            self.q.put(("processed", result))
        except Exception as exc:
            self.q.put(("error", str(exc)))

    def _register_current(self):
        if self.current_result is None:
            messagebox.showwarning("Нет данных", "Сначала обработайте видео")
            return
        try:
            mode = getattr(self.current_result, "mode", self.embedding_mode.get())
            store = self._get_store(mode)
            name = self.name_var.get().strip() or Path(self.current_result.video_path).stem
            desc = self.desc_var.get().strip()
            uid = uuid4().hex
            store.add(
                [uid], [self.current_result.embedding],
                [{"name": name, "description": desc,
                  "video": self.current_result.video_path,
                  "mode": mode,
                  "created": datetime.now().isoformat(timespec="seconds")}],
            )
            self._set_status(f"Зарегистрировано: {name}")
            self._refresh_base()
        except Exception as exc:
            messagebox.showerror("Ошибка регистрации", str(exc))

    def _start_search(self):
        path = self.search_video_var.get().strip()
        if not path or not Path(path).exists():
            messagebox.showwarning("Нет файла", "Выберите query-видео")
            return
        if self.busy:
            return
        try:
            top_k = max(1, int(self.topk_var.get()))
        except ValueError:
            messagebox.showwarning("top-k", "Некорректное значение top-k")
            return
        self._set_busy(True, "Поиск…")
        try:
            cfg = self._collect_config()
            store = self._get_store()
        except Exception as exc:
            messagebox.showerror("Параметры", str(exc))
            self._set_busy(False, "Ошибка")
            return
        threading.Thread(target=self._search_worker, args=(path, top_k, cfg, store), daemon=True).start()

    def _search_worker(self, path, top_k, cfg, store):
        try:
            embedder = self._make_embedder(cfg)
            embedder.load_yolo()
            if cfg["mode"] == "lstm":
                embedder.load_lstm()
            result = embedder.process_video(
                path, mode=cfg["mode"], stride=cfg["stride"], conf_thr=cfg["conf"],
                central_zone=cfg["central"],
            )
            hits = store.search(result.embedding, top_k=top_k)
            self.q.put(("search_done", (result, hits)))
        except Exception as exc:
            self.q.put(("error", str(exc)))

    def _get_store(self, emb_mode=None):
        mode = self.store_mode_var.get()
        emb_mode = emb_mode or self.embedding_mode.get()
        key = (mode, emb_mode)
        if self.store is None or self.store_key != key:
            collection = DEFAULT_QDRANT_COLLECTION + "_" + emb_mode
            local_dir = Path(LOCAL_STORE_DIR) / emb_mode
            self.store = make_store(mode, qdrant_url=self.qdrant_url_var.get(),
                                    collection=collection, local_dir=local_dir)
            self.store_key = key
        return self.store

    def _refresh_base(self):
        try:
            store = self._get_store()
            items = store.list()
            self.base_tree.delete(*self.base_tree.get_children())
            for item in items:
                m = item.get("metadata") or {}
                self.base_tree.insert("", "end", iid=str(item["id"]),
                                      values=(item["id"], m.get("name", ""),
                                              m.get("description", ""), m.get("video", "")))
            self.store_count_var.set(f"Записей: {len(items)}")
        except Exception as exc:
            self._set_status("База недоступна")
            messagebox.showerror("База", str(exc))

    def _delete_selected(self):
        sel = self.base_tree.selection()
        if not sel:
            return
        try:
            self._get_store().delete(list(sel))
            self._refresh_base()
        except Exception as exc:
            messagebox.showerror("Удаление", str(exc))

    def _clear_store(self):
        if not messagebox.askyesno("Очистка", "Удалить все записи из базы?"):
            return
        try:
            self._get_store().clear()
            self._refresh_base()
        except Exception as exc:
            messagebox.showerror("Очистка", str(exc))

    def _index_folder(self):
        folder = filedialog.askdirectory(title="Папка с видео")
        if not folder or self.busy:
            return
        self._set_busy(True, "Пакетная индексация…")
        try:
            cfg = self._collect_config()
            store = self._get_store()
        except Exception as exc:
            messagebox.showerror("Параметры", str(exc))
            self._set_busy(False, "Ошибка")
            return
        threading.Thread(target=self._index_worker, args=(folder, cfg, store), daemon=True).start()

    def _index_worker(self, folder, cfg, store):
        try:
            files = sorted(Path(folder).glob("*.mp4"))
            embedder = self._make_embedder(cfg)
            embedder.load_yolo()
            if cfg["mode"] == "lstm":
                embedder.load_lstm()
            for i, video in enumerate(files, 1):
                self.q.put(("status", f"Индексация {i}/{len(files)}: {video.name}"))
                try:
                    result = embedder.process_video(
                        video, mode=cfg["mode"], stride=cfg["stride"],
                        conf_thr=cfg["conf"], central_zone=cfg["central"],
                    )
                    store.add([uuid4().hex], [result.embedding], [{
                        "name": video.stem, "description": "batch",
                        "video": str(video), "mode": cfg["mode"],
                        "created": datetime.now().isoformat(timespec="seconds")}])
                except Exception as exc:
                    self.q.put(("status", f"Пропуск {video.name}: {exc}"))
            self.q.put(("store_changed", None))
        except Exception as exc:
            self.q.put(("error", str(exc)))

    def _apply_settings(self):
        self.embedder = None
        self._set_status("Настройки применены")

    def _check_models(self):
        if self.busy:
            return
        self._set_busy(True, "Проверка моделей…")
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showerror("Параметры", str(exc))
            self._set_busy(False, "Ошибка параметров")
            return
        threading.Thread(target=self._check_worker, args=(cfg,), daemon=True).start()

    def _check_worker(self, cfg):
        try:
            embedder = self._make_embedder(cfg)
            embedder.load()
            rng = np.random.default_rng(0)
            seq = rng.normal(size=(20, FEATURE_DIM)).astype(np.float32)
            e_stats = embedder.embed_sequence(seq, mode="stats")
            e_lstm = embedder.embed_sequence(seq, mode="lstm")
            msg = (f"YOLO: OK\nLSTM: OK\nfeature_dim: {FEATURE_DIM}\n"
                   f"stats embedding: {e_stats.shape} norm={np.linalg.norm(e_stats):.4f}\n"
                   f"lstm embedding: {e_lstm.shape} norm={np.linalg.norm(e_lstm):.4f}")
            self.q.put(("info", msg))
        except Exception as exc:
            self.q.put(("error", str(exc)))

    # ---------- Queue ----------
    def _poll_queue(self):
        try:
            for _ in range(40):
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "status":
                    self._set_status(msg[1])
                elif kind == "progress":
                    done, total = msg[1], msg[2]
                    pct = (100.0 * done / total) if total else 0
                    self.progress["value"] = pct
                elif kind == "preview":
                    self._show_preview(msg[1])
                elif kind == "processed":
                    self._on_processed(msg[1])
                elif kind == "search_done":
                    self._on_search_done(msg[1])
                elif kind == "store_changed":
                    self._refresh_base()
                elif kind == "info":
                    self._text_info(msg[1])
                    self._set_busy(False, "Проверка завершена")
                elif kind == "error":
                    self._set_busy(False, "Ошибка")
                    messagebox.showerror("Ошибка", msg[1])
        except queue.Empty:
            pass
        self.after(60, self._poll_queue)

    def _show_preview(self, rgb):
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(img)
        self._last_preview = photo
        self.preview_label.configure(image=photo, text="")

    def _on_processed(self, result):
        self.current_result = result
        self.progress["value"] = 100
        self.register_btn.configure(state="normal")
        self._set_busy(False, f"Готово: {result.used_frames} кадров")
        self.name_var.set(Path(result.video_path).stem)
        lines = [
            f"Видео: {Path(result.video_path).name}",
            f"Кадров использовано: {result.used_frames} / {result.total_frames}",
            f"Последовательность: {result.sequence.shape}",
            f"Эмбеддинг: {result.embedding.shape}, norm={np.linalg.norm(result.embedding):.4f}",
            f"Режим: {getattr(result, 'mode', self.embedding_mode.get())}",
            "",
        ]
        angles = result.debug.get("angles", {})
        if angles:
            lines.append("Углы (град):")
            for k in ["L_elbow", "R_elbow", "L_knee", "R_knee", "L_hip", "R_hip",
                      "L_ankle", "R_ankle", "L_foot", "R_foot"]:
                if k in angles:
                    lines.append(f"  {k:10s}: {np.degrees(angles[k]):7.1f}")
        lengths = result.debug.get("lengths", {})
        if lengths:
            lines.append("Длины (норм.):")
            for k, v in lengths.items():
                lines.append(f"  {k:13s}: {v:.3f}")
        lines.append("")
        lines.append("Первые значения 54D:")
        vec = result.sequence[0]
        lines.append("  " + ", ".join(f"{v:+.3f}" for v in vec[:8]))
        self._text_info("\n".join(lines))

    def _on_search_done(self, payload):
        result, hits = payload
        self.results_tree.delete(*self.results_tree.get_children())
        for i, hit in enumerate(hits, 1):
            meta = hit.get("metadata") or {}
            self.results_tree.insert("", "end", values=(
                i, f"{hit.get('score', 0):.4f}", meta.get("name", ""), meta.get("video", "")))
        self._set_busy(False, f"Найдено: {len(hits)}")
        self.progress["value"] = 100

    def _text_info(self, text):
        self.info_text.configure(state="normal")
        self.info_text.delete("1.0", "end")
        self.info_text.insert("1.0", text)
        self.info_text.configure(state="disabled")

    def _set_status(self, text):
        self.status_var.set(text)

    def _set_busy(self, busy, status=None):
        self.busy = busy
        state = "disabled" if busy else "normal"
        for btn in [self.process_btn, self.search_btn, self.register_btn]:
            btn.configure(state=state)
        if busy:
            self.progress["value"] = 0
        if status:
            self._set_status(status)


if __name__ == "__main__":
    app = GaitApp()
    app.mainloop()
