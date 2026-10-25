"""
Preeclampsia Screening Monitor  -  live multi-sensor edition
=============================================================
Same hardware and same serial stream as the Vascular Stiffness Monitor v5:
ESP32 + MAX30102 (PPG) + Grove GSR + MPU6050  ->  USB serial  ->  this app.

What it does, continuously and in real time:
  * streams all three sensors and plots them live (or runs a DEMO scenario)
  * cancels motion artifacts from the PPG with the MPU6050 (adaptive NLMS filter)
  * extracts HRV, pulse-waveform, vascular-stiffness proxy, SpO2 and GSR/stress
  * turns them into a Preeclampsia Screening Index (PSI, 0-100)
  * combines the PSI with what the sensors CANNOT see - a cuff blood-pressure
    reading, gestational age, risk factors and symptoms you enter - into ONE
    transparent decision (GOOD / ATTENTION / ALERT / HOLD STILL ...)
  * shows ONE headline answer at the top: preeclampsia likely? YES / NO + estimated chance
  * lets a local LLM (Qwen via Ollama) explain the status - it never changes it

Layout: only three tabs -  1) Live Signals (graphs left, extracted features right)
                           2) Decision & Log
                           3) AI Chat + Pregnancy Profile

Honesty note: educational demo, NOT a medical device. A finger sensor cannot
measure blood pressure or urine protein; the PSI only flags a risk PATTERN.
Preeclampsia can develop within hours - confirm with a validated BP reading.

Run:   python preeclampsia_monitor.py
Needs: preeclampsia_dsp.py, sim_source_pe.py + the unchanged vascular-project
       files (stiffness_dsp.py, multisensor_dsp.py, sensor_hub.py, sim_source.py,
       ollama_client.py) in the same folder.
"""

import collections
import json
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import serial.tools.list_ports as list_ports
except ImportError:
    list_ports = None

import multisensor_dsp as md
import ollama_client
import preeclampsia_dsp as pdsp
import sensor_hub
import sim_source_pe

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
AI_PERSONA_NAME = "DoctorMaternal"
DEMO_SOURCE_NAME = "DEMO (no hardware)"
ANALYSIS_PERIOD_MS = 500
DISPLAY_S = 10.0          # seconds shown in the PPG / noise / motion plots
DISPLAY_LAG_S = 0.8       # newest samples are trimmed (zero-phase filter edge effects)
GSR_DISPLAY_S = 45.0
AI_AUTO_PERIOD_S = 60

# soft / muted palette (less bright than the first version)
COLOR_DARK = "#6B3B52"
COLOR_MED = "#A8647F"
COLOR_LIGHT = "#E6D3DB"
COLOR_BG = "#F6F1F3"
COLOR_WHITE = "#FFFFFF"
COLOR_ACCENT = "#C79AAB"      # beat markers
COLOR_GOOD = "#5B8A68"
COLOR_WARN = "#C28F52"
COLOR_BAD = "#A95A57"
COLOR_GRAY = "#8C969C"
COLOR_GSR = "#76628F"
STATUS_COLORS = {"GOOD": COLOR_GOOD, "ATTENTION": COLOR_WARN, "ALERT": COLOR_BAD,
                 "HOLD STILL": "#6F7F88", "NO FINGER": "#6F7F88", "WARMING UP": COLOR_GRAY}
LOGO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mother_child_header.png")

HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pe_history.json")
DEMO_SCENARIOS = {"Random": None, "Normal pregnancy": "normal", "Borderline": "borderline",
                  "Preeclampsia-like": "preeclampsia"}
# example clinical data to pair with each demo scenario ("Load demo example values" button)
DEMO_EXAMPLES = {
    "normal":       {"weeks": 32, "risk": [], "symptoms": [], "bp": (112, 70)},
    "borderline":   {"weeks": 34, "risk": ["first_pregnancy", "age35"], "symptoms": [], "bp": (134, 86)},
    "preeclampsia": {"weeks": 35, "risk": ["first_pregnancy", "chronic_htn"], "symptoms": ["swelling"],
                     "bp": (152, 98)},
}

PRESET_EXPLAIN = ("Explain my current live status: what the sensors show, why the program decided "
                  "what it did, how my blood pressure and symptoms (if entered) fit in, possible "
                  "contributing factors, and what I should do next.")
PRESET_AUTO = ("Give a brief 3-sentence update on my live status and mention anything that changed "
               "recently.")


# --------------------------------------------------------------------------
# Background workers
# --------------------------------------------------------------------------
class AnalysisThread(threading.Thread):
    def __init__(self, snap, out_q):
        super().__init__(daemon=True)
        self.snap, self.out_q = snap, out_q

    def run(self):
        try:
            self.out_q.put(md.analyze_window(self.snap))
        except Exception as e:  # never let a DSP hiccup kill the live view
            self.out_q.put({"ok": False, "msg": f"Analysis error: {e}"})


class OllamaStreamThread(threading.Thread):
    def __init__(self, messages, model, host, out_q, options=None):
        super().__init__(daemon=True)
        self.messages, self.model, self.host = messages, model, host
        self.out_q, self.options = out_q, options

    def run(self):
        try:
            for piece in ollama_client.chat_stream(self.messages, model=self.model, host=self.host,
                                                   options=self.options):
                self.out_q.put(("chunk", piece))
            self.out_q.put(("done", None))
        except ollama_client.OllamaError as e:
            self.out_q.put(("error", str(e)))
        except Exception as e:
            self.out_q.put(("error", f"Unexpected error: {e}"))


class OllamaModelsThread(threading.Thread):
    def __init__(self, host, out_q):
        super().__init__(daemon=True)
        self.host, self.out_q = host, out_q

    def run(self):
        try:
            self.out_q.put(("models", ollama_client.list_models(host=self.host)))
        except ollama_client.OllamaError as e:
            self.out_q.put(("models_error", str(e)))
        except Exception as e:
            self.out_q.put(("models_error", f"Unexpected error: {e}"))


# --------------------------------------------------------------------------
# Main application
# --------------------------------------------------------------------------
class MonitorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Preeclampsia Screening Monitor - live multi-sensor")
        self.geometry("%dx%d+0+0" % (min(1360, self.winfo_screenwidth() - 20), min(940, self.winfo_screenheight() - 90)))
        self.minsize(900, 600)
        self.configure(bg=COLOR_BG)

        self.hub = sensor_hub.SensorHub()
        self.source = None
        self._old_source = None
        self.analysis_q = queue.Queue()
        self.analysis_busy = False
        self.ollama_q = queue.Queue()

        self.latest = None
        self.profile = pdsp.new_profile()
        self.smoother = pdsp.PsiSmoother()
        self.history = self._load_history()
        self._loading_profile = False
        self.decision = pdsp.make_decision(None, self.profile)
        self.trend = collections.deque(maxlen=600)    # (t, hr, spo2, tonic, scr, index)
        self.chat_history = []
        self.ai_busy = False
        self._ai_got_text = False
        self._ai_partial = ""
        self._last_auto_ai = time.time()
        self._feat_counter = 0
        self._last_decision_text = ""
        self._last_status = None
        self._logged_msgs = set()
        self._shade = {}
        self.current_bpm = 70
        self._error_shown = None

        self._setup_style()
        self._build_ui()
        self._refresh_ports()
        self._show_history()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(ANALYSIS_PERIOD_MS, self._analysis_tick)
        self.after(100, self._poll_analysis)
        self.after(80, self._poll_ollama)
        self.after(1000, self._status_tick)
        self.after(1200, self._check_ollama)

    # ------------------------------------------------------------------ style
    def _setup_style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure("TFrame", background=COLOR_BG)
        st.configure("TLabelframe", background=COLOR_BG)
        st.configure("TLabelframe.Label", background=COLOR_BG, foreground=COLOR_DARK,
                     font=("Segoe UI", 10, "bold"))
        st.configure("TLabel", background=COLOR_BG, foreground=COLOR_DARK, font=("Segoe UI", 10))
        st.configure("Header.TLabel", background=COLOR_DARK, foreground=COLOR_WHITE, font=("Segoe UI", 18, "bold"))
        st.configure("SubHeader.TLabel", background=COLOR_DARK, foreground=COLOR_LIGHT, font=("Segoe UI", 9))
        st.configure("VName.TLabel", background=COLOR_WHITE, foreground=COLOR_MED, font=("Segoe UI", 8, "bold"))
        st.configure("VVal.TLabel", background=COLOR_WHITE, foreground=COLOR_DARK, font=("Segoe UI", 15, "bold"))
        st.configure("VUnit.TLabel", background=COLOR_WHITE, foreground=COLOR_DARK, font=("Segoe UI", 8))
        st.configure("TButton", background=COLOR_MED, foreground=COLOR_WHITE, font=("Segoe UI", 10, "bold"),
                     padding=5, borderwidth=0)
        st.map("TButton", background=[("active", COLOR_DARK), ("disabled", COLOR_LIGHT)])
        st.configure("TCheckbutton", background=COLOR_BG, foreground=COLOR_DARK)
        st.configure("Treeview", background=COLOR_WHITE, fieldbackground=COLOR_WHITE, foreground=COLOR_DARK,
                     rowheight=21, font=("Segoe UI", 9))
        st.configure("Treeview.Heading", background=COLOR_MED, foreground=COLOR_WHITE, font=("Segoe UI", 9, "bold"))
        st.configure("TNotebook", background=COLOR_BG)
        st.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(12, 4))

    # --------------------------------------------------------------------- UI
    def _build_ui(self):
        header = tk.Frame(self, bg=COLOR_DARK, height=76)
        header.pack(fill="x")
        header.pack_propagate(False)
        self.logo_img = None
        try:
            self.logo_img = tk.PhotoImage(file=LOGO_FILE)       # mother & child (transparent PNG)
            tk.Label(header, image=self.logo_img, bg=COLOR_DARK).pack(side="left", padx=(16, 8), pady=4)
            self.iconphoto(True, self.logo_img)
        except tk.TclError:
            pass                                                # logo missing -> app still works
        tb = tk.Frame(header, bg=COLOR_DARK)
        tb.pack(side="left", pady=6)
        ttk.Label(tb, text="Preeclampsia Screening Monitor", style="Header.TLabel").pack(anchor="w")
        ttk.Label(tb, text="Pregnancy risk-pattern screening: PPG + GSR + MPU6050 + your BP & symptoms - educational demo, not a medical device",
                  style="SubHeader.TLabel").pack(anchor="w")

        # controls
        ctl = ttk.Frame(self, padding=(8, 6))
        ctl.pack(fill="x")
        ttk.Label(ctl, text="Source:").pack(side="left")
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(ctl, textvariable=self.port_var, width=24)
        self.port_combo.pack(side="left", padx=4)
        ttk.Button(ctl, text="Refresh", command=self._refresh_ports).pack(side="left")
        self.connect_btn = ttk.Button(ctl, text="Connect", command=self._connect)
        self.connect_btn.pack(side="left", padx=(10, 2))
        self.disconnect_btn = ttk.Button(ctl, text="Disconnect", command=self._disconnect)
        self.disconnect_btn.pack(side="left", padx=2)
        self.disconnect_btn.state(["disabled"])
        self.rec_btn = ttk.Button(ctl, text="Record CSV", command=self._toggle_record)
        self.rec_btn.pack(side="left", padx=(10, 2))
        ttk.Label(ctl, text="Demo scenario:").pack(side="left", padx=(14, 2))
        self.scn_var = tk.StringVar(value="Random")
        ttk.Combobox(ctl, textvariable=self.scn_var, width=17, state="readonly",
                     values=list(DEMO_SCENARIOS)).pack(side="left")
        self.status_var = tk.StringVar(value="Idle. Choose a serial port (or DEMO) and press Connect.")
        ttk.Label(ctl, textvariable=self.status_var).pack(side="left", padx=12)

        self.sim_var = tk.StringVar(value="")
        self.sim_label = tk.Label(self, textvariable=self.sim_var, bg=COLOR_WARN, fg=COLOR_WHITE,
                                  font=("Segoe UI", 9, "bold"))
        # packed only when something is simulated (see _status_tick)

        # top row: outcome card (preeclampsia YES / NO + chance)  |  decision banner
        top = tk.Frame(self, bg=COLOR_BG)
        top.pack(fill="x", padx=8, pady=(2, 4))
        top.columnconfigure(1, weight=1)
        oc = tk.Frame(top, bg=COLOR_WHITE, highlightbackground=COLOR_LIGHT, highlightthickness=2)
        oc.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(oc, text="PREECLAMPSIA?  (screening estimate)", bg=COLOR_WHITE, fg=COLOR_MED,
                 font=("Segoe UI", 8, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(4, 0))
        self.out_answer = tk.Label(oc, text="--", bg=COLOR_WHITE, fg=COLOR_GRAY, font=("Segoe UI", 28, "bold"),
                                   width=4)
        self.out_answer.grid(row=1, column=0, rowspan=2, padx=(10, 4))
        self.out_chance = tk.Label(oc, text="chance: waiting for data", bg=COLOR_WHITE, fg=COLOR_DARK,
                                   font=("Segoe UI", 11, "bold"), anchor="w")
        self.out_chance.grid(row=1, column=1, sticky="w", padx=(0, 10))
        self.out_bar = tk.Canvas(oc, width=210, height=12, bg=COLOR_LIGHT, highlightthickness=0)
        self.out_bar.grid(row=2, column=1, sticky="w", padx=(0, 10), pady=(0, 2))
        self.out_fill = self.out_bar.create_rectangle(0, 0, 0, 12, fill=COLOR_GRAY, width=0)
        self.out_note = tk.Label(oc, text="", bg=COLOR_WHITE, fg=COLOR_DARK, font=("Segoe UI", 8),
                                 wraplength=330, justify="left", anchor="w")
        self.out_note.grid(row=3, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 4))

        bn = tk.Frame(top, bg=COLOR_GRAY)
        bn.grid(row=0, column=1, sticky="nsew")
        self.banner = tk.Label(bn, text="WARMING UP  -  not connected", bg=COLOR_GRAY, fg=COLOR_WHITE,
                               font=("Segoe UI", 15, "bold"), pady=6, wraplength=900)
        self.banner.pack(fill="x", expand=True)
        self.banner_sub = tk.Label(bn, text="", bg=COLOR_GRAY, fg=COLOR_WHITE, font=("Segoe UI", 9),
                                   pady=2, wraplength=900)
        self.banner_sub.pack(fill="x", expand=True)
        self.banner_frame = bn

        # vital tiles
        tiles = ttk.Frame(self, padding=(6, 0))
        tiles.pack(fill="x")
        self.vals, self.units = {}, {}
        defs = [("hr", "HEART RATE", "bpm"), ("spo2", "SpO2 (approx)", "%"), ("rmssd", "RMSSD", "ms"),
                ("vasc", "VASCULAR PROXY", "/100"), ("psi", "PE SCREEN (PSI)", "/100"),
                ("gsr", "SKIN COND.", "uS"), ("motion", "MOTION", "g RMS"),
                ("bp", "CUFF BP (entered)", "mmHg"), ("rel", "RELIABILITY", "%")]
        for key, name, unit in defs:
            card = tk.Frame(tiles, bg=COLOR_WHITE, highlightbackground=COLOR_LIGHT, highlightthickness=2)
            card.pack(side="left", expand=True, fill="both", padx=3, pady=3)
            ttk.Label(card, text=name, style="VName.TLabel").pack(pady=(4, 0))
            v = ttk.Label(card, text="--", style="VVal.TLabel")
            v.pack()
            u = ttk.Label(card, text=unit, style="VUnit.TLabel")
            u.pack(pady=(0, 4))
            self.vals[key], self.units[key] = v, u

        # notebook
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(2, 6))
        self._build_live_tab()          # 1) graphs (left) + extracted features (right)
        self._build_decision_tab()      # 2) decision & log
        self._build_chat_profile_tab()  # 3) pregnancy profile (left) + AI chat (right)

    def _build_live_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Live Signals & Features")
        pw = ttk.PanedWindow(tab, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left, right = ttk.Frame(pw), ttk.Frame(pw)
        pw.add(left, weight=3)
        pw.add(right, weight=2)
        self.live_pw = pw
        self._sash_on_map(pw, 0.58)
        self.fig = Figure(figsize=(7, 6.3), dpi=100)
        self.ax_ppg = self.fig.add_subplot(4, 1, 1)
        self.ax_nc = self.fig.add_subplot(4, 1, 2)
        self.ax_gsr = self.fig.add_subplot(4, 1, 3)
        self.ax_mot = self.fig.add_subplot(4, 1, 4)

        (self.l_ppg,) = self.ax_ppg.plot([], [], color=COLOR_DARK, lw=1.4)
        (self.l_peaks,) = self.ax_ppg.plot([], [], "o", color=COLOR_ACCENT, ms=4)
        self.ax_ppg.set_title("MAX30102 PPG - motion-cancelled, with detected beats", fontsize=9, color=COLOR_DARK)

        (self.l_before,) = self.ax_nc.plot([], [], color=COLOR_LIGHT, lw=1.0, label="before (band-passed PPG)")
        (self.l_after,) = self.ax_nc.plot([], [], color=COLOR_DARK, lw=1.3, label="after (adaptive filter, MPU6050 reference)")
        self.ax_nc.set_title("Noise cancellation - shaded = MPU6050 says 'moving'", fontsize=9, color=COLOR_DARK)
        self.ax_nc.legend(loc="upper right", fontsize=7)

        (self.l_gsr,) = self.ax_gsr.plot([], [], color=COLOR_GSR, lw=0.9, alpha=0.45, label="conductance")
        (self.l_tonic,) = self.ax_gsr.plot([], [], color=COLOR_GSR, lw=1.8, label="tonic level")
        (self.l_scr,) = self.ax_gsr.plot([], [], "v", color=COLOR_BAD, ms=5, label="SCR peaks")
        self.ax_gsr.set_title("Grove GSR - skin conductance (uS)", fontsize=9, color=COLOR_DARK)
        self.ax_gsr.legend(loc="upper left", fontsize=7, ncol=3)

        (self.l_acc,) = self.ax_mot.plot([], [], color=COLOR_WARN, lw=1.2)
        self.ax_mot.axhline(md.MOTION_STILL_G, color=COLOR_GOOD, lw=0.8, ls="--")
        self.ax_mot.axhline(md.MOTION_HEAVY_G, color=COLOR_BAD, lw=0.8, ls="--")
        self.ax_mot.set_title("MPU6050 dynamic acceleration (g) - green/red lines = light/heavy motion limits",
                              fontsize=9, color=COLOR_DARK)
        self.ax_mot.set_xlabel("seconds before now (display lags ~0.8 s: zero-phase filtering)", fontsize=8)
        for ax in (self.ax_ppg, self.ax_nc, self.ax_gsr, self.ax_mot):
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.25)
        self.fig.tight_layout(pad=1.2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # right half: extracted features
        ttk.Label(right, text="Extracted features", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=6, pady=(4, 0))
        tf = ttk.Frame(right)
        tf.pack(fill="both", expand=True, padx=2, pady=2)
        self.tree = ttk.Treeview(tf, columns=("value",), show="tree headings")
        self.tree.heading("#0", text="Feature")
        self.tree.heading("value", text="Value")
        self.tree.column("#0", width=250)
        self.tree.column("value", width=250)
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)

    def _sash_on_map(self, pw, frac):
        """Place the divider the first time the pane becomes visible (hidden tabs have width 1)."""
        def once(_e=None):
            pw.unbind("<Map>", fid)
            pw.after(60, lambda: self._set_sash(pw, frac))
        fid = pw.bind("<Map>", once, add="+")

    def _set_sash(self, pw, frac):
        try:
            pw.update_idletasks()
            pw.sashpos(0, int(pw.winfo_width() * frac))
        except tk.TclError:
            pass

    def _build_decision_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Decision & Log")
        self.decision_text = scrolledtext.ScrolledText(tab, height=16, font=("Segoe UI", 10), wrap="word")
        self.decision_text.pack(fill="both", expand=True, padx=4, pady=(4, 2))
        ttk.Label(tab, text="Event log").pack(anchor="w", padx=6)
        self.log_box = scrolledtext.ScrolledText(tab, height=10, font=("Consolas", 9), wrap="word")
        self.log_box.pack(fill="both", expand=True, padx=4, pady=(0, 4))

    def _build_chat_profile_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text=f"AI Chat & Pregnancy Profile")
        pw = ttk.PanedWindow(tab, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left, right = ttk.Frame(pw), ttk.Frame(pw)
        pw.add(left, weight=1)
        pw.add(right, weight=1)
        self._sash_on_map(pw, 0.57)
        # left: profile inside a scrollable area (it is taller than the window)
        cv = tk.Canvas(left, bg=COLOR_BG, highlightthickness=0, width=520)
        vsb = ttk.Scrollbar(left, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(cv)
        win = cv.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.bind("<Configure>", lambda e: cv.itemconfigure(win, width=e.width))
        def _wheel(e):
            cv.yview_scroll(int(-1 * (e.delta / 120)) if e.delta else (-1 if e.num == 4 else 1), "units")
        cv.bind("<Enter>", lambda e: (cv.bind_all("<MouseWheel>", _wheel), cv.bind_all("<Button-4>", _wheel),
                                      cv.bind_all("<Button-5>", _wheel)))
        cv.bind("<Leave>", lambda e: (cv.unbind_all("<MouseWheel>"), cv.unbind_all("<Button-4>"),
                                      cv.unbind_all("<Button-5>")))
        self._build_profile_panel(inner)
        self._build_ai_panel(right)

    def _build_ai_panel(self, tab):
        ttk.Label(tab, text=f"{AI_PERSONA_NAME}  (Ollama / Qwen)", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=6, pady=(4, 0))
        top = ttk.Frame(tab, padding=4)
        top.pack(fill="x")
        ttk.Label(top, text="Host:").pack(side="left")
        self.host_var = tk.StringVar(value=ollama_client.DEFAULT_HOST)
        ttk.Entry(top, textvariable=self.host_var, width=20).pack(side="left", padx=4)
        ttk.Label(top, text="Model:").pack(side="left", padx=(6, 0))
        self.model_var = tk.StringVar(value=ollama_client.DEFAULT_MODEL)
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, width=16)
        self.model_combo.pack(side="left", padx=4)
        ttk.Button(top, text="Check", command=self._check_ollama).pack(side="left", padx=4)
        top2 = ttk.Frame(tab, padding=(4, 0))
        top2.pack(fill="x")
        self.ollama_status = tk.StringVar(value="Ollama not checked yet.")
        ttk.Label(top2, textvariable=self.ollama_status).pack(side="left", padx=4)

        self.ai_chat = scrolledtext.ScrolledText(tab, font=("Segoe UI", 10), wrap="word", height=5)
        self.ai_chat.tag_config("you", foreground=COLOR_DARK, font=("Segoe UI", 10, "bold"))
        self.ai_chat.tag_config("ai", foreground="#3F6B4A")
        self.ai_chat.tag_config("sys", foreground=COLOR_BAD, font=("Segoe UI", 9, "italic"))

        row = ttk.Frame(tab, padding=(4, 0))
        self.explain_btn = ttk.Button(row, text="Explain live status", command=lambda: self._send_ai(PRESET_EXPLAIN))
        self.explain_btn.pack(side="left")
        ttk.Button(row, text="Clear chat", command=self._clear_chat).pack(side="left", padx=6)
        self.auto_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text=f"Auto-comment every {AI_AUTO_PERIOD_S} s",
                        variable=self.auto_var).pack(side="left", padx=8)

        row2 = ttk.Frame(tab, padding=4)
        # bottom rows are packed FIRST so they are always visible; the chat box takes the leftover space
        row2.pack(side="bottom", fill="x")
        row.pack(side="bottom", fill="x")
        self.ai_chat.pack(fill="both", expand=True, padx=4, pady=4)
        self.ai_entry = ttk.Entry(row2)
        self.ai_entry.pack(side="left", fill="x", expand=True)
        self.ai_entry.bind("<Return>", lambda e: self._send_ai())
        self.send_btn = ttk.Button(row2, text="Send", command=self._send_ai)
        self.send_btn.pack(side="left", padx=(6, 0))

    # --------------------------------------------------------- pregnancy profile tab
    def _build_profile_panel(self, tab):
        wrap = ttk.Frame(tab, padding=6)
        wrap.pack(fill="both", expand=True)
        for c in range(2):
            wrap.columnconfigure(c, weight=1, uniform="col")
        ttk.Label(wrap, text="Pregnancy profile (entered by you - the sensors cannot measure these)",
                  font=("Segoe UI", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", padx=4)

        # ---- details + risk factors
        c0 = ttk.LabelFrame(wrap, text="Pregnancy details", padding=8)
        c0.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        r = ttk.Frame(c0)
        r.pack(anchor="w")
        ttk.Label(r, text="Gestational age:").pack(side="left")
        self.weeks_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.weeks_var, width=6).pack(side="left", padx=4)
        ttk.Label(r, text="weeks").pack(side="left")
        ttk.Label(c0, text="Risk factors (tick all that apply):").pack(anchor="w", pady=(8, 2))
        self.risk_vars = {}
        for key, (label, _pts) in pdsp.RISK_FACTORS.items():
            v = tk.BooleanVar(value=False)
            self.risk_vars[key] = v
            ttk.Checkbutton(c0, text=label, variable=v).pack(anchor="w")

        # ---- blood pressure
        c1 = ttk.LabelFrame(wrap, text="Blood pressure (validated upper-arm cuff)", padding=8)
        c1.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=4, pady=4)
        r = ttk.Frame(c1)
        r.pack(anchor="w")
        self.sys_var, self.dia_var = tk.StringVar(), tk.StringVar()
        ttk.Label(r, text="Systolic").pack(side="left")
        ttk.Entry(r, textvariable=self.sys_var, width=5).pack(side="left", padx=(4, 10))
        ttk.Label(r, text="Diastolic").pack(side="left")
        ttk.Entry(r, textvariable=self.dia_var, width=5).pack(side="left", padx=(4, 6))
        ttk.Label(r, text="mmHg").pack(side="left")
        r2 = ttk.Frame(c1)
        r2.pack(anchor="w", pady=6)
        ttk.Button(r2, text="Save BP reading", command=self._save_bp).pack(side="left")
        ttk.Button(r2, text="Clear BP", command=self._clear_bp).pack(side="left", padx=6)
        self.bp_info = tk.StringVar(value="No BP entered.")
        ttk.Label(c1, textvariable=self.bp_info, wraplength=520, justify="left",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=4)
        ttk.Label(c1, wraplength=520, justify="left", text=(
            "This sensor set CANNOT measure blood pressure - and BP >= 140/90 after 20 weeks is the key "
            "criterion for preeclampsia. Measure seated, back supported, feet flat, rested 5 minutes, cuff "
            "at heart level, no talking. Readings older than 24 h are ignored by the alerts.")).pack(anchor="w")

        # ---- symptoms
        c2 = ttk.LabelFrame(wrap, text="Symptoms today", padding=8)
        c2.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)
        self.sym_vars = {}
        for key, (label, tier, _ph) in pdsp.SYMPTOMS.items():
            v = tk.BooleanVar(value=False)
            self.sym_vars[key] = v
            ttk.Checkbutton(c2, text=label + ("   [urgent]" if tier == "urgent" else ""),
                            variable=v).pack(anchor="w")
        ttk.Button(c2, text="Clear all symptoms", command=self._clear_symptoms).pack(anchor="w", pady=(8, 0))

        # ---- history
        c3 = ttk.LabelFrame(wrap, text="Session history (a rising trend matters more than one value)",
                            padding=8)
        c3.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=4, pady=4)
        bar = ttk.Frame(c3)
        bar.pack(fill="x")
        ttk.Button(bar, text="Save this session", command=self._save_session).pack(side="left")
        ttk.Button(bar, text="Load demo example values", command=self._load_demo_example).pack(side="left", padx=6)
        ttk.Button(bar, text="Clear history", command=self._clear_history).pack(side="left")
        self.history_box = scrolledtext.ScrolledText(c3, height=7, width=40, font=("Consolas", 9), wrap="none")
        self.history_box.pack(fill="both", expand=True, pady=(6, 0))

        # changes take effect immediately
        self.weeks_var.trace_add("write", lambda *a: self._profile_changed())
        for v in list(self.risk_vars.values()) + list(self.sym_vars.values()):
            v.trace_add("write", lambda *a: self._profile_changed())

    def _rebuild_profile(self):
        try:
            w = float(self.weeks_var.get().strip())
            weeks = w if 0 < w <= 45 else None
        except ValueError:
            weeks = None
        self.profile["weeks"] = weeks
        self.profile["risk"] = {k for k, v in self.risk_vars.items() if v.get()}
        self.profile["symptoms"] = {k for k, v in self.sym_vars.items() if v.get()}

    def _profile_changed(self):
        if self._loading_profile:
            return
        self._rebuild_profile()
        self._refresh_decision()

    def _hist(self):
        sim = bool(self.hub.simulated)          # never mix demo sessions with real ones
        return [r for r in self.history if bool(r.get("simulated")) == sim]

    def _refresh_decision(self):
        self.decision = pdsp.make_decision(self.latest, self.profile, psi_smooth=self.smoother.value(),
                                           history=self._hist())
        self._update_banner()
        self._update_vitals(self.latest or {})
        self._update_decision_tab()
        self._update_bp_info()

    def _update_bp_info(self):
        bp = self.profile.get("bp")
        if not bp:
            self.bp_info.set("No BP entered.")
            return
        cls = pdsp.classify_bp(bp["sys"], bp["dia"])
        nice = {"severe": "SEVERE range", "hypertensive": "raised (>=140/90)", "borderline": "borderline",
                "normal": "normal range"}[cls]
        self.bp_info.set(f"Saved {bp['sys']:.0f}/{bp['dia']:.0f} mmHg at "
                         f"{time.strftime('%H:%M', time.localtime(bp['ts']))}  ->  {nice}")

    def _save_bp(self):
        try:
            s, dd = float(self.sys_var.get()), float(self.dia_var.get())
        except ValueError:
            messagebox.showinfo("Blood pressure", "Enter numbers for systolic and diastolic.")
            return
        if not (60 <= s <= 260 and 30 <= dd <= 160 and s > dd):
            messagebox.showinfo("Blood pressure", "Those values look implausible (systolic must be above "
                                "diastolic, e.g. 118 / 76). Please re-check the cuff reading.")
            return
        self.profile["bp"] = {"sys": s, "dia": dd, "ts": time.time()}
        self._log(f"BP entered: {s:.0f}/{dd:.0f} mmHg")
        self._refresh_decision()

    def _clear_bp(self):
        self.profile["bp"] = None
        self.sys_var.set("")
        self.dia_var.set("")
        self._refresh_decision()

    def _clear_symptoms(self):
        self._loading_profile = True
        try:
            for v in self.sym_vars.values():
                v.set(False)
        finally:
            self._loading_profile = False
        self._rebuild_profile()
        self._refresh_decision()
        self._log("Reported symptoms cleared")

    # ---- history (JSON file next to the script)
    @staticmethod
    def _load_history():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_history(self):
        try:
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=1)
        except Exception as e:
            self._log(f"Could not write history: {e}")

    def _show_history(self):
        self.history_box.delete("1.0", "end")
        if not self.history:
            self.history_box.insert("end", "No saved sessions yet. Take a clean measurement, then press "
                                           "'Save this session' once a day (same time, same posture).\n")
            return
        self.history_box.insert("end", f"{'date':17s} {'weeks':>5s} {'PSI':>5s} {'HR':>5s} {'BP':>9s}  status\n")
        for r in self.history[-30:]:
            self.history_box.insert(
                "end", f"{r.get('date', '?'):17s} {('%.0f' % r['weeks']) if r.get('weeks') else '-':>5s} "
                       f"{r.get('psi', 0):5.0f} {('%.0f' % r['hr']) if r.get('hr') else '-':>5s} "
                       f"{r.get('bp') or '-':>9s}  {r.get('status', '')}"
                       f"{'  [DEMO]' if r.get('simulated') else ''}\n")

    def _save_session(self):
        d = self.decision
        if d.get("psi") is None:
            messagebox.showinfo("Nothing to save", "Take a clean measurement first (the PSI needs ~12 s of "
                                "still data with a finger on the sensor).")
            return
        h = self.latest["hrv"] if self.latest and self.latest.get("ok") else None
        bp = self.profile.get("bp")
        self.history.append({
            "ts": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), "weeks": self.profile.get("weeks"),
            "psi": round(d["psi"], 1), "hr": round(h["hr_bpm"]) if h else None,
            "bp": f"{bp['sys']:.0f}/{bp['dia']:.0f}" if bp else None, "status": d["status"],
            "simulated": bool(self.hub.simulated)})
        self._write_history()
        self._show_history()
        self._refresh_decision()
        self._log("Session saved to history")

    def _clear_history(self):
        if self.history and messagebox.askyesno("Clear history", "Delete all saved sessions?"):
            self.history = []
            self._write_history()
            self._show_history()
            self._refresh_decision()

    def _load_demo_example(self):
        scn = getattr(self.source, "scenario", None)
        if scn is None:
            messagebox.showinfo("Demo example", "Start the DEMO source first - the example values match the "
                                "running demo scenario.")
            return
        ex = DEMO_EXAMPLES[scn]
        self._loading_profile = True
        try:
            self.weeks_var.set(str(ex["weeks"]))
            for k, v in self.risk_vars.items():
                v.set(k in ex["risk"])
            for k, v in self.sym_vars.items():
                v.set(k in ex["symptoms"])
            self.sys_var.set(str(ex["bp"][0]))
            self.dia_var.set(str(ex["bp"][1]))
        finally:
            self._loading_profile = False
        self._rebuild_profile()
        self.profile["bp"] = {"sys": float(ex["bp"][0]), "dia": float(ex["bp"][1]), "ts": time.time()}
        self._log(f"Loaded DEMO example clinical values for scenario '{scn}'")
        self._refresh_decision()

    # ----------------------------------------------------------- small helpers
    def _log(self, msg):
        self.log_box.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        self.log_box.see("end")

    def _set_val(self, key, value, fmt="{:.0f}"):
        self.vals[key].config(text="--" if value is None else fmt.format(value))

    @staticmethod
    def _fit_ylim(ax, arrays, pad=0.15, min_span=1e-6, floor=None):
        arrs = [a for a in arrays if a is not None and len(a)]
        if not arrs:
            return
        lo = min(float(np.min(a)) for a in arrs)
        hi = max(float(np.max(a)) for a in arrs)
        span = max(hi - lo, min_span)
        lo, hi = lo - pad * span, hi + pad * span
        if floor is not None:
            lo = min(lo, floor)
        ax.set_ylim(lo, hi)

    def _shade_motion(self, ax, key, t, mask):
        for art in self._shade.get(key, []):
            try:
                art.remove()
            except Exception:
                pass
        self._shade[key] = []
        if mask is not None and len(t) and np.any(mask):
            coll = ax.fill_between(t, 0, 1, where=mask, transform=ax.get_xaxis_transform(),
                                   color=COLOR_WARN, alpha=0.2, lw=0)
            self._shade[key].append(coll)

    # ------------------------------------------------------------ connection
    def _refresh_ports(self):
        ports = [p.device for p in list_ports.comports()] if list_ports else []
        self.port_combo["values"] = ports + [DEMO_SOURCE_NAME]
        if not self.port_var.get():
            self.port_var.set(ports[0] if ports else DEMO_SOURCE_NAME)

    def _connect(self):
        if self.source is not None:
            return
        choice = self.port_var.get().strip()
        if not choice:
            messagebox.showinfo("Choose a source", "Select a serial port or the DEMO source first.")
            return
        if self._old_source is not None and self._old_source.is_alive():
            self._old_source.join(2.0)           # make sure the COM port was released
        self.hub.clear()
        self.latest = None
        self.trend.clear()
        self.smoother.clear()
        self.analysis_busy = False
        self._error_shown = None
        if choice == DEMO_SOURCE_NAME:
            scn = DEMO_SCENARIOS.get(self.scn_var.get())
            self.source = sim_source_pe.PEDemoSource(self.hub, scenario=scn,
                                                     stress=None if scn is None else False)
        else:
            self.source = sensor_hub.SerialSource(choice, self.hub)
        self.source.start()
        self.connect_btn.state(["disabled"])
        self.disconnect_btn.state(["!disabled"])
        self.status_var.set(f"Connecting to {choice} ...")
        self._log(f"Connecting to {choice}")

    def _disconnect(self):
        if self.source is None:
            return
        self.source.stop()
        self._old_source, self.source = self.source, None
        if self.hub.recording:
            self._toggle_record()
        self.connect_btn.state(["!disabled"])
        self.disconnect_btn.state(["disabled"])
        self.status_var.set("Disconnected.")
        self._log("Disconnected")

    def _toggle_record(self):
        if self.hub.recording:
            self.hub.stop_recording()
            self.rec_btn.config(text="Record CSV")
            self._log("Recording stopped")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile=time.strftime("session_%Y%m%d_%H%M%S.csv"))
        if path:
            self.hub.start_recording(path)
            self.rec_btn.config(text="Stop recording")
            self._log(f"Recording raw samples to {path}")

    def _on_close(self):
        try:
            if self.source:
                self.source.stop()
            self.hub.stop_recording()
        finally:
            self.destroy()

    # --------------------------------------------------------------- timers
    def _status_tick(self):
        try:
            hub = self.hub
            if hub.error and hub.error != self._error_shown:
                self._error_shown = hub.error
                self._log("ERROR: " + hub.error)
                if self.source is not None:
                    self._disconnect()
                messagebox.showerror("Connection problem", hub.error)
            if self.source is not None and not hub.error:
                if hub.total == 0:
                    self.status_var.set("Connected - waiting for data (is main.py running on the ESP32?)")
                elif time.time() - hub.last_rx > 3:
                    self.status_var.set("No data for 3 s - check the USB cable / firmware")
                else:
                    self.status_var.set(f"LIVE  {hub.rate_hz():.0f} Hz  |  {hub.total} samples")
            for m in list(hub.messages):
                if m not in self._logged_msgs:
                    self._logged_msgs.add(m)
                    self._log("ESP32: " + m)
            # simulated-channel banner
            if hub.simulated and self.source is not None:
                names = {"ppg": "MAX30102", "gsr": "Grove GSR", "mpu": "MPU6050"}
                txt = "  SIMULATED DATA: " + ", ".join(names.get(s, s) for s in sorted(hub.simulated)) + \
                      "  - synthetic test signals, not a real person  "
                self.sim_var.set(txt)
                if not self.sim_label.winfo_ismapped():
                    self.sim_label.pack(fill="x", padx=8, pady=(2, 0), before=self.banner_frame.master)
            elif self.sim_label.winfo_ismapped():
                self.sim_label.pack_forget()
            # optional periodic AI commentary
            if (self.auto_var.get() and not self.ai_busy and self.latest and self.latest.get("ok")
                    and time.time() - self._last_auto_ai >= AI_AUTO_PERIOD_S):
                self._last_auto_ai = time.time()
                self._send_ai(PRESET_AUTO, auto=True)
        finally:
            self.after(1000, self._status_tick)

    def _analysis_tick(self):
        try:
            if self.source is not None and not self.analysis_busy and self.hub.total > 200:
                self.analysis_busy = True
                AnalysisThread(self.hub.snapshot(), self.analysis_q).start()
        finally:
            self.after(ANALYSIS_PERIOD_MS, self._analysis_tick)

    def _poll_analysis(self):
        try:
            while True:
                res = self.analysis_q.get_nowait()
                self.analysis_busy = False
                self._apply_result(res)
        except queue.Empty:
            pass
        self.after(100, self._poll_analysis)

    # ------------------------------------------------------- applying results
    def _apply_result(self, res):
        self.latest = res
        if res.get("ok"):
            self.smoother.update(res, self.profile)
        self.decision = pdsp.make_decision(res, self.profile, psi_smooth=self.smoother.value(),
                                           history=self._hist())
        self._update_banner()
        self._update_vitals(res)
        if res.get("ok"):
            h = res["hrv"]
            if h:
                self.current_bpm = h["hr_bpm"]
            g = res["gsr"]
            self.trend.append((time.time(), h["hr_bpm"] if h else None, res.get("spo2"),
                               g.get("level_us") if g.get("has") else None,
                               g.get("scr_rate") if g.get("has") else None, res.get("index"),
                               self.decision.get("psi")))
            self._update_live_plots(res)
            self._feat_counter += 1
            if self._feat_counter % 4 == 1:
                self._update_features(res)
        self._update_decision_tab()
        st = self.decision["status"]
        if st != self._last_status:
            self._log(f"Decision -> {st}: {self.decision['headline']}")
            self._last_status = st
    def _update_banner(self):
        d = self.decision
        color = STATUS_COLORS.get(d["status"], COLOR_GRAY)
        self.banner.config(text=f"{d['status']}  -  {d['headline']}", bg=color)
        sub = f"Reliability {d['reliability']:.0f}%   |   Stress estimate: {d['stress']}"
        bp = self.profile.get("bp")
        if bp:
            sub += f"   |   BP {bp['sys']:.0f}/{bp['dia']:.0f}"
        if d["actions"]:
            sub += f"   |   Next: {d['actions'][0]}"
        if d.get("symptoms"):
            sub += f"   |   Reported: {', '.join(d['symptoms'])}"
        self.banner_sub.config(text=sub, bg=color)
        self.banner_frame.config(bg=color)
        self._update_outcome()

    def _update_outcome(self):
        oc = self.decision.get("outcome") or {}
        chance = oc.get("chance")
        if chance is None:
            ans, col, txt = "--", COLOR_GRAY, "chance: waiting for data"
            frac = 0.0
        else:
            ans = oc["answer"]
            col = COLOR_BAD if ans == "YES" else (COLOR_WARN if oc["level"] == "Borderline" else COLOR_GOOD)
            txt = f"chance ~{chance:.0f} %  ({oc['level']})"
            frac = chance / 100.0
        self.out_answer.config(text=ans, fg=col)
        self.out_chance.config(text=txt)
        self.out_bar.coords(self.out_fill, 0, 0, int(210 * frac), 12)
        self.out_bar.itemconfig(self.out_fill, fill=col)
        note = oc.get("note", "")
        if oc.get("chance") is not None:
            note = f"Basis: {oc['confidence']}. " + note
        self.out_note.config(text=note)
    def _update_vitals(self, res):
        ok = res.get("ok")
        h = res.get("hrv") if ok else None
        g = res.get("gsr", {}) if ok else {}
        d = self.decision
        self._set_val("hr", h["hr_bpm"] if h else None)
        self._set_val("spo2", res.get("spo2") if ok else None, "{:.1f}")
        self._set_val("rmssd", h["rmssd_ms"] if h else None)
        self._set_val("vasc", res.get("index") if ok else None)
        psi = d.get("psi") if ok else None
        self._set_val("psi", psi)
        self.units["psi"].config(text=f"/100  {d['psi_level']}" if psi is not None else "/100")
        col = {"Low": COLOR_GOOD, "Moderate": COLOR_WARN, "Elevated": COLOR_BAD}.get(d["psi_level"])
        self.vals["psi"].config(foreground=col if (psi is not None and col) else COLOR_DARK)
        self._set_val("gsr", g.get("level_us") if g.get("has") else None, "{:.1f}")
        if ok and res["motion"]["has"]:
            self.vals["motion"].config(text=res["motion"]["level"])
            self.units["motion"].config(text=f"{res['motion']['acc_rms_g']:.3f} g RMS")
        else:
            self.vals["motion"].config(text="--")
            self.units["motion"].config(text="g RMS")
        bp = self.profile.get("bp")
        if bp:
            cls = pdsp.classify_bp(bp["sys"], bp["dia"])
            self.vals["bp"].config(text=f"{bp['sys']:.0f}/{bp['dia']:.0f}",
                                   foreground={"severe": COLOR_BAD, "hypertensive": COLOR_BAD,
                                               "borderline": COLOR_WARN, "normal": COLOR_GOOD}[cls])
            self.units["bp"].config(text="mmHg (manual)")
        else:
            self.vals["bp"].config(text="--", foreground=COLOR_DARK)
            self.units["bp"].config(text="mmHg (enter it)")
        self._set_val("rel", d["reliability"] if ok else None)
    def _update_live_plots(self, res):
        t = res["t"]
        lag = DISPLAY_LAG_S
        sel = (t >= -(DISPLAY_S + lag)) & (t <= -lag)
        ts = t[sel]
        xlim = (-(DISPLAY_S + lag), -lag)
        clean, before = res["ppg_clean"][sel], res["ir_bp"][sel]
        mot = res["motion_arr"]

        self.l_ppg.set_data(ts, clean)
        pk = res["peaks"]
        pk = pk[sel[pk]] if len(pk) else pk
        self.l_peaks.set_data(t[pk], res["ppg_clean"][pk])
        self.l_before.set_data(ts, before)
        self.l_after.set_data(ts, clean)
        self._shade_motion(self.ax_nc, "nc", ts, mot["mask"][sel])
        self.l_acc.set_data(ts, mot["dyn_mag"][sel])
        for ax in (self.ax_ppg, self.ax_nc, self.ax_mot):
            ax.set_xlim(*xlim)
        self._fit_ylim(self.ax_ppg, [clean], min_span=50)
        self._fit_ylim(self.ax_nc, [before, clean], min_span=50)
        top = max(0.2, 1.2 * float(np.max(mot["dyn_mag"][sel]))) if len(ts) else 0.2
        self.ax_mot.set_ylim(0, top)

        g = res["gsr"]
        if g.get("has"):
            gt = g["t"]
            gs = gt >= -GSR_DISPLAY_S
            self.l_gsr.set_data(gt[gs], g["g"][gs])
            self.l_tonic.set_data(gt[gs], g["tonic"][gs])
            idx = g["scr_idx"]
            idx = idx[gs[idx]] if len(idx) else idx
            self.l_scr.set_data(gt[idx], g["g"][idx])
            self.ax_gsr.set_xlim(-GSR_DISPLAY_S, 0)
            self._fit_ylim(self.ax_gsr, [g["g"][gs]], min_span=0.3)
            self.ax_gsr.set_title(f"Grove GSR - skin conductance (uS)   tonic {g['level_us']:.2f}   "
                                  f"{g['scr_rate']:.1f} SCR/min   arousal: {g['arousal']}"
                                  + ("" if g["contact"] else "   [CHECK ELECTRODE CONTACT]"),
                                  fontsize=9, color=COLOR_DARK)
        else:
            for ln in (self.l_gsr, self.l_tonic, self.l_scr):
                ln.set_data([], [])
            self.ax_gsr.set_title("Grove GSR - no data yet (needs ~10 s)", fontsize=9, color=COLOR_DARK)
        if res.get("reduction_db") is not None:
            self.ax_nc.set_title(f"Noise cancellation - motion-segment noise reduced by "
                                 f"{res['reduction_db']:.1f} dB (shaded = moving)", fontsize=9, color=COLOR_DARK)
        self.canvas.draw_idle()

    def _row(self, name, value="", parent=""):
        return self.tree.insert(parent, "end", text=name, values=(value,), open=True)

    def _update_features(self, res):
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        d = self.decision
        n = self._row("Preeclampsia Screening Index (PSI) - heuristic")
        if d.get("psi") is not None:
            self._row("PSI (smoothed over ~12 s)", f"{d['psi']:.0f} / 100  ->  {d['psi_level']}", n)
            for k, v in d["psi_parts"].items():
                self._row(f"   {k} component", f"{100 * v['score']:.0f} %   (weight {100 * v['weight']:.0f} %)", n)
            ctx = pdsp.context_score(self.profile)
            self._row("   risk-factor bonus", f"+{pdsp.CONTEXT_MAX_POINTS * ctx:.0f} points", n)
        else:
            self._row("PSI", "not available yet", n)
        n = self._row("Entered clinical data (not measured by the sensors)")
        wk = self.profile.get("weeks")
        self._row("Gestational age", f"{wk:.0f} weeks" if wk else "not entered", n)
        bp = self.profile.get("bp")
        self._row("Cuff blood pressure", f"{bp['sys']:.0f}/{bp['dia']:.0f} mmHg -> "
                  f"{pdsp.classify_bp(bp['sys'], bp['dia'])}" if bp else "not entered", n)
        self._row("Risk factors", ", ".join(pdsp.RISK_FACTORS[k][0] for k in sorted(self.profile["risk"]))
                  or "none", n)
        self._row("Symptoms", ", ".join(pdsp.symptom_labels(sorted(self.profile["symptoms"]))) or "none", n)
        h, m, q = res["hrv"], res["morph"], res["quality"]
        n = self._row("HRV (MAX30102)")
        if h:
            self._row("Heart rate", f"{h['hr_bpm']:.1f} bpm", n)
            self._row("SDNN", f"{h['sdnn_ms']:.1f} ms", n)
            self._row("RMSSD", f"{h['rmssd_ms']:.1f} ms", n)
            self._row("pNN50", f"{h['pnn50_pct']:.1f} %", n)
        n = self._row("Pulse waveform morphology")
        if m:
            self._row("Pulse amplitude", f"{m['amplitude']:.0f}", n)
            self._row("Rise / fall time", f"{m['rise_time_ms']:.0f} / {m['fall_time_ms']:.0f} ms", n)
            if m["pulse_width_ms"] is not None:
                self._row("Pulse width (half amplitude)", f"{m['pulse_width_ms']:.0f} ms", n)
            self._row("Pulse area", f"{m['pulse_area']:.0f}", n)
            self._row("Max rising / falling slope", f"{m['max_rise_slope']:.0f} / {m['max_fall_slope']:.0f} units/s", n)
        n = self._row("Vascular / reflection features")
        if m and m.get("augmentation_index") is not None:
            self._row("Dicrotic notch position", f"{m['notch_frac'] * 100:.1f} % of falling segment", n)
            self._row("Augmentation index (proxy)", f"{m['augmentation_index']:.3f}", n)
            self._row("Vascular stiffness proxy", f"{res['index']:.0f} / 100  ->  {res['category']}", n)
        else:
            self._row("Notch / augmentation index", "not detected in this window", n)
        n = self._row("Signal quality & noise cancellation")
        self._row("SNR", f"{q['snr_db']:.1f} dB" if q["snr_db"] is not None else "n/a", n)
        self._row("Beat-detection quality", f"{q['beat_quality_pct']:.0f} %" if q["beat_quality_pct"] is not None else "n/a", n)
        self._row("Motion-segment noise reduction",
                  f"{res['reduction_db']:.1f} dB" if res.get("reduction_db") is not None else "no motion in window", n)
        n = self._row("SpO2 (approximate, uncalibrated)")
        self._row("Estimated SpO2", f"{res['spo2']:.1f} %" if res.get("spo2") is not None else "n/a", n)
        mo = res["motion"]
        n = self._row("Motion (MPU6050)")
        if mo["has"]:
            self._row("Level", mo["level"], n)
            self._row("Dynamic acceleration (last 5 s)", f"{mo['acc_rms_g']:.3f} g RMS", n)
            self._row("Gyro (last 5 s)", f"{mo['gyr_rms_dps']:.1f} deg/s RMS", n)
            self._row("Window spent moving", f"{mo['pct_moving']:.0f} %", n)
        else:
            self._row("MPU6050", "no data", n)
        g = res["gsr"]
        n = self._row("Skin conductance (Grove GSR)")
        if g.get("has"):
            self._row("Tonic level", f"{g['level_us']:.2f} uS", n)
            self._row("Responses (SCR)", f"{g['scr_count']} in {g['window_s']:.0f} s  ({g['scr_rate']:.1f}/min)", n)
            self._row("Tonic trend", f"{g['slope_us_min']:+.2f} uS/min", n)
            self._row("Arousal", f"{g['arousal']} (score {g['arousal_score']:.0f}/100)", n)
            self._row("Electrode contact", "OK" if g["contact"] else "doubtful", n)
        else:
            self._row("GSR", "no data yet", n)

    def _update_decision_tab(self):
        d = self.decision
        lines = [f"STATUS: {d['status']}", d["headline"], "",
                 f"Reliability: {d['reliability']:.0f}%     Stress estimate: {d['stress']}"
                 + (f"     PSI: {d['psi']:.0f}/100 ({d['psi_level']})" if d.get("psi") is not None else ""),
                 "", "WHY:"]
        lines += [f"  - {r}" for r in d["reasons"]] or ["  - (nothing yet)"]
        lines += ["", "WHAT TO DO:"] + ([f"  - {a}" for a in d["actions"]] or ["  - (nothing yet)"])
        lines += ["", "HOW THE PROGRAM DECIDES (rule-based, transparent):",
                  "  1. Gate: no finger / heavy motion / too few clean beats -> no sensor verdict, only advice to fix the measurement.",
                  "  2. PSI (0-100) = vascular stiffness proxy 50% + autonomic (low HRV, high HR) 30% + GSR arousal 12% + SpO2 8%,",
                  "     plus up to +15 points for risk factors. <35 Low, 35-60 Moderate, >=60 Elevated. Smoothed over ~12 s.",
                  "  3. Sensors alone never raise an ALERT: an Elevated PSI -> ATTENTION + 'measure your BP with a cuff'.",
                  "  4. Cuff BP (entered by you): >=160/110 severe -> ALERT (emergency); >=140/90 -> ALERT (doctor today);",
                  "     130-139 / 80-89 -> ATTENTION. Readings older than 24 h are ignored.",
                  "  5. Urgent symptoms (severe headache, visual changes, upper abdominal pain, breathlessness, fewer baby",
                  "     movements, ...) -> ALERT. 'Watch' symptoms (swelling, mild headache, nausea) -> ATTENTION; with raised BP -> ALERT.",
                  "  6. Before 20 weeks the PSI is informational only (preeclampsia is diagnosed from 20 weeks).",
                  "  7. High GSR arousal lowers confidence (anxiety/cold fingers distort the pulse shape). A PSI that is 15+ points",
                  "     above your earlier saved sessions is flagged.",
                  "The Qwen/Ollama assistant explains this decision - it cannot change it."]
        text = "\n".join(lines)
        if text != self._last_decision_text:
            self._last_decision_text = text
            self.decision_text.delete("1.0", "end")
            self.decision_text.insert("end", text)
    # ----------------------------------------------------------------- Ollama
    def _check_ollama(self):
        self.ollama_status.set("Checking...")
        OllamaModelsThread(self.host_var.get().strip() or ollama_client.DEFAULT_HOST, self.ollama_q).start()

    def _ai_write(self, text, tag=None):
        self.ai_chat.insert("end", text, tag) if tag else self.ai_chat.insert("end", text)
        self.ai_chat.see("end")

    def _set_ai_busy(self, busy):
        self.ai_busy = busy
        state = ["disabled"] if busy else ["!disabled"]
        self.send_btn.state(state)
        self.explain_btn.state(state)

    def _trend_text(self):
        now = time.time()
        rows = [r for r in self.trend if now - r[0] <= 120]
        if len(rows) < 4:
            return ""

        def span(i, fmt):
            v = [r[i] for r in rows if r[i] is not None]
            return f"{fmt.format(np.mean(v))} (range {fmt.format(min(v))}-{fmt.format(max(v))})" if v else None
        parts = []
        for label, i, fmt in (("HR", 1, "{:.0f}"), ("SpO2", 2, "{:.1f}"), ("GSR tonic", 3, "{:.2f}"),
                              ("SCR/min", 4, "{:.1f}"), ("vascular index", 5, "{:.0f}"), ("PE screening index", 6, "{:.0f}")):
            s = span(i, fmt)
            if s:
                parts.append(f"{label} mean {s}")
        return f"over the last {now - rows[0][0]:.0f} s: " + "; ".join(parts)

    def _system_prompt(self):
        ctx = pdsp.build_ai_context(self.latest, self.decision, self.profile, self._trend_text(),
                                    self.hub.simulated, self._hist())
        return (
            f"You are {AI_PERSONA_NAME}, the AI assistant of a college biomedical signal-processing project "
            "that screens for PATTERNS associated with preeclampsia in pregnancy "
            "(ESP32 + MAX30102 pulse sensor + Grove GSR skin-conductance sensor + MPU6050 motion sensor). "
            "You are NOT a doctor and you never give a diagnosis.\n\n"
            "A deterministic program has ALREADY processed the live sensor stream and made the decision "
            "below. Never recompute, contradict or invent numbers; explain them.\n\n"
            "LIVE DATA\n" + ctx + "\n\n"
            "Key facts you must respect:\n"
            "- Preeclampsia means new high blood pressure (>=140/90) after 20 weeks, usually with protein in "
            "the urine or signs of organ involvement. These sensors can measure NEITHER blood pressure NOR "
            "urine protein. The Preeclampsia Screening Index only flags a pulse-wave/autonomic PATTERN.\n"
            "- If no recent cuff BP is listed, encourage a measurement with a validated upper-arm cuff "
            "(seated, rested 5 minutes) - it is the single most useful number.\n"
            "- Warning signs that need prompt medical help: severe or persistent headache, visual changes, "
            "pain in the upper right abdomen, sudden swelling of face/hands, shortness of breath, much "
            "reduced baby movements. Preeclampsia can worsen within hours, so a normal reading does not "
            "rule it out.\n\n"
            "How to answer:\n"
            "- Answer the user's actual question first.\n"
            "- Plain text only. No markdown: no ** or # symbols, no tables. Use short paragraphs or lines starting with '- '.\n"
            "- Default length 4-7 sentences; give a longer structured report only if asked.\n"
            "- Connect the sensors: motion lowers reliability, high GSR arousal (anxiety, cold fingers) can "
            "exaggerate the pulse-wave pattern, low HRV with a high heart rate suggests sympathetic "
            "activation, SpO2 here is uncalibrated.\n"
            "- You may name 2-3 POSSIBLE contributing factors for the pattern (e.g. anxiety, caffeine, "
            "dehydration, posture, cold hands, raised vascular resistance), clearly labelled as "
            "possibilities, not diagnoses, and say a doctor or midwife must confirm.\n"
            "- If the program status is HOLD STILL, NO FINGER or WARMING UP, explain how to fix the "
            "measurement instead of interpreting health.\n"
            "- If the status is ALERT, or the user reports warning symptoms or severe-range BP, clearly tell "
            "them to contact their doctor/maternity unit or emergency services now, whatever the sensors say.\n"
            "- If some channels are simulated, say briefly that the data is synthetic.\n"
            "- General wellness suggestions only; never medication names or doses.")
    def _send_ai(self, text=None, auto=False):
        if self.ai_busy:
            if not auto:
                self._ai_write("\n[Still answering the previous message - please wait.]\n", "sys")
            return
        if text is None:
            text = self.ai_entry.get().strip()
            if not text:
                return
            self.ai_entry.delete(0, "end")
        if not auto:
            found = pdsp.scan_symptom_text(text)
            new = [k for k in found if not self.sym_vars[k].get()]
            if new:
                for k in new:                       # ticking the box re-runs the decision
                    self.sym_vars[k].set(True)
                labels = ", ".join(pdsp.symptom_labels(new))
                urgent = any(pdsp.SYMPTOMS[k][1] == "urgent" for k in new)
                self._log(f"Symptoms reported in chat: {labels}")
                self._ai_write(f"\n[Program] Symptoms noted: {labels}. "
                               + ("Decision escalated to ALERT - please contact your doctor or maternity unit "
                                  "now; if severe, call emergency services.\n" if urgent else
                                  "Please report these to your doctor or midwife today.\n"), "sys")
        model = self.model_var.get().strip() or ollama_client.DEFAULT_MODEL
        host = self.host_var.get().strip() or ollama_client.DEFAULT_HOST
        self._ai_write("\n[Auto-update]\n" if auto else f"\nYou: {text}\n", "you")
        self.chat_history.append({"role": "user", "content": text})
        messages = [{"role": "system", "content": self._system_prompt()}] + self.chat_history[-10:]
        self._ai_partial, self._ai_got_text = "", False
        self._set_ai_busy(True)
        self._ai_write(f"{AI_PERSONA_NAME} ({model}): ", "ai")
        OllamaStreamThread(messages, model, host, self.ollama_q,
                           options={"temperature": 0.3, "num_predict": 700}).start()
    def _clear_chat(self):
        self.chat_history = []
        self.ai_chat.delete("1.0", "end")

    def _poll_ollama(self):
        try:
            for _ in range(40):
                kind, payload = self.ollama_q.get_nowait()
                if kind == "models":
                    self.model_combo["values"] = payload
                    if payload:
                        pick = ollama_client.pick_preferred_model(payload)
                        cur = self.model_var.get().strip()
                        if cur not in payload:
                            self.model_var.set(pick)
                        has_qwen = any("qwen" in m.lower() for m in payload)
                        self.ollama_status.set(f"Connected. {len(payload)} model(s)."
                                               + ("" if has_qwen else " No Qwen model found."))
                        if not has_qwen:
                            self._ai_write("[Setup] No Qwen model installed yet. In a terminal run:  "
                                           "ollama pull qwen2.5:7b   (or qwen3:8b), then click 'Check Ollama'. "
                                           f"Using '{self.model_var.get()}' for now.\n", "sys")
                    else:
                        self.ollama_status.set("Connected, but no models pulled (ollama pull qwen2.5:7b).")
                elif kind == "models_error":
                    self.ollama_status.set("Ollama not reachable - run: ollama serve")
                elif kind == "chunk":
                    piece = payload.replace("**", "")
                    self._ai_partial += piece
                    self._ai_got_text = True
                    self._ai_write(piece, "ai")
                elif kind == "done":
                    self._ai_write("\n")
                    if self._ai_got_text:
                        self.chat_history.append({"role": "assistant", "content": self._ai_partial.strip()})
                    elif self.chat_history and self.chat_history[-1]["role"] == "user":
                        self.chat_history.pop()
                    self._set_ai_busy(False)
                elif kind == "error":
                    self._ai_write(f"\n[Error] {payload}\n", "sys")
                    self.ollama_status.set("Error - see chat.")
                    if not self._ai_got_text and self.chat_history and self.chat_history[-1]["role"] == "user":
                        self.chat_history.pop()
                    elif self._ai_got_text:
                        self.chat_history.append({"role": "assistant", "content": self._ai_partial.strip()})
                    self._set_ai_busy(False)
        except queue.Empty:
            pass
        self.after(80, self._poll_ollama)


if __name__ == "__main__":
    app = MonitorApp()
    app.mainloop()
