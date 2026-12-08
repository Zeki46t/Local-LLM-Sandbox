import base64
import html as htmllib
import inspect
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import uuid
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import ollama
import requests
import streamlit as st
import streamlit.components.v1 as components
from faster_whisper import WhisperModel

import extras  # note taker, agent harness and streaming voice queue (extras.py)

# Hands-free listener: the browser finds the end of each utterance, Whisper transcribes it locally
vad_listener = components.declare_component("sandbox_vad", path=str(Path(__file__).parent / "vad_component"))

try:  # lets the background voice loader use Streamlit's cache without warnings
    from streamlit.runtime.scriptrunner import add_script_run_ctx
except Exception:
    add_script_run_ctx = None

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Local Sandbox", page_icon="🤖", layout="wide", initial_sidebar_state="expanded"
)

TTS_SAMPLE_RATE = 24000
TTS_VOICES = ["af_heart", "af_bella", "af_nicole", "bf_emma", "am_michael", "am_fenrir"]

# Uploads: images go to vision models, audio is transcribed, everything else is read as text
IMAGE_EXTS = ["png", "jpg", "jpeg", "webp", "gif", "bmp"]
AUDIO_EXTS = ["mp3", "wav", "m4a", "ogg", "flac", "webm", "aac", "opus"]
DOC_EXTS = [
    "pdf", "docx", "txt", "md", "csv", "tsv", "json", "xml", "yaml", "yml", "toml", "ini", "log",
    "py", "js", "ts", "html", "css", "sql", "sh", "c", "cpp", "h", "java", "go", "rs",
]
UPLOAD_EXTS = IMAGE_EXTS + AUDIO_EXTS + DOC_EXTS
CONTEXT_SIZES = [4096, 8192, 16384, 32768]

# Performance: leave some cores free so the computer stays responsive while a model runs
CPU_CORES = max(2, os.cpu_count() or 4)
DEFAULT_THREADS = max(1, CPU_CORES - 2)
TTS_MAX_CHARS = 10000        # spoken replies are cut at a sentence end near this length
STREAM_UI_INTERVAL = 0.08   # seconds between on-screen updates while a reply streams

# Saved chats live here (set LLM_SANDBOX_DATA to put them somewhere else)
DATA_DIR = Path(os.environ.get("LLM_SANDBOX_DATA", Path.home() / ".local" / "share" / "local-llm-sandbox"))
CHAT_DIR = DATA_DIR / "chats"
INDEX_FILE = DATA_DIR / "index.json"
CHAT_ID_PATTERN = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")


# --- SERVER CONNECTION ---
class OllamaServerConnection:
    """Manages connections to multiple Ollama servers."""

    def __init__(self):
        self._current_server = "http://127.0.0.1:11434"

    @property
    def current_url(self):
        return st.session_state.get("server_url", self._current_server)

    @property
    def servers(self):
        """Get all available servers including local and custom saved ones."""
        if "saved_servers" not in st.session_state:
            st.session_state.saved_servers = ["http://127.0.0.1:11434"]

        # Discover other local Ollama instances on nearby ports
        try:
            for port_num in range(11430, 11450):
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(0.15)
                    result = sock.connect_ex(("127.0.0.1", port_num))
                    if result == 0:
                        url = f"http://127.0.0.1:{port_num}"
                        if url not in st.session_state.saved_servers:
                            st.session_state.saved_servers.append(url)
                    sock.close()
                except (socket.error, socket.timeout):
                    pass
        except Exception:
            pass

        curr = self.current_url
        if curr and curr not in st.session_state.saved_servers:
            st.session_state.saved_servers.append(curr)

        return list(st.session_state.saved_servers)

    def set_server(self, url):
        """Set current server URL and persist it in session state."""
        if url and (url.startswith("http://") or url.startswith("https://")):
            clean_url = url.rstrip("/")
            self._current_server = clean_url
            st.session_state.server_url = clean_url
            if "saved_servers" not in st.session_state:
                st.session_state.saved_servers = ["http://127.0.0.1:11434"]
            if clean_url not in st.session_state.saved_servers:
                st.session_state.saved_servers.append(clean_url)
            return True
        return False

    def test_connection(self, url, timeout=2):
        """Test if a server URL is reachable."""
        if not url:
            return False
        try:
            response = requests.get(f"{url.rstrip('/')}/api/tags", timeout=timeout)
            return response.status_code == 200 or response.status_code == 404
        except Exception:
            return False


ollama_server = OllamaServerConnection()


def get_ollama_client(server_url=None):
    """Get ollama client configured for the active server URL."""
    target = (server_url or ollama_server.current_url).rstrip("/")
    return ollama.Client(host=target)



# --- STYLING ---
st.markdown(
    """
    <style>
    :root {
        --bg: #0b0b0b; --panel: #101010; --raised: #171717; --line: #1f1f1f; --line2: #2c2c2c;
        --text: #ededed; --muted: #8a8a8a; --faint: #6b6b6b; --accent: #a78bfa; --ok: #4ade80;
        --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Liberation Serif", "DejaVu Serif", serif;
        --mono: "JetBrains Mono", "DejaVu Sans Mono", "Liberation Mono", monospace;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"],
    [data-testid="stToolbarActions"], [data-testid="stMainMenu"], .stAppDeployButton,
    [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarHeader"],
    [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {display: none !important;}
    [data-testid="stHeader"] {background: transparent; pointer-events: none;}

    /* Base */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background: var(--bg); color: var(--text);}
    [data-testid="stMainBlockContainer"], .block-container {
        max-width: none; padding: 84px 24px 7rem 24px;
    }

    /* Slim Icon-Only Left Rail (68px) */
    [data-testid="stSidebar"] {
        background: var(--panel) !important; border-right: 1px solid var(--line) !important;
        min-width: 68px !important; max-width: 68px !important; width: 68px !important;
        overflow: visible !important; z-index: 1000010 !important;
    }
    [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebarContent"],
    [data-testid="stSidebarUserContent"] {
        width: 68px !important; min-width: 68px !important; max-width: 68px !important;
        overflow: visible !important;
    }
    [data-testid="stSidebarUserContent"] {
        padding: 12px 0 76px 0 !important;
        display: flex !important; flex-direction: column !important; align-items: center !important;
    }
    [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {
        gap: 0.4rem !important; align-items: center !important; width: 68px !important;
    }
    [data-testid="stSidebarUserContent"] [data-testid="stElementContainer"] {
        width: 44px !important; display: flex !important; justify-content: center !important; margin: 0 auto !important;
    }

    /* Floating Open-Rail Button (shown when rail is closed) */
    .st-key-rail_open_float {
        position: fixed !important; top: 10px; left: 14px; z-index: 1000025 !important;
        width: 40px !important; height: 40px !important;
    }
    .st-key-rail_open_float button {
        width: 40px !important; height: 40px !important; min-height: 40px !important;
        padding: 0 !important; border-radius: 10px !important;
        background: transparent !important; background-color: transparent !important;
        border: 1px solid transparent !important; box-shadow: none !important;
        color: #d4d4d4 !important; font-size: 1.15rem !important;
        display: flex !important; align-items: center !important; justify-content: center !important;
    }
    .st-key-rail_open_float button:hover {
        background: #1b1b1f !important; border-color: var(--line2) !important; color: #fff !important;
    }
    .st-key-rail_open_float::after {
        content: "Open taskbar"; position: absolute; left: 48px; top: 50%; transform: translateY(-50%);
        background: #1c1c21; color: #f4f4f5; border: 1px solid #32323a;
        padding: 5px 10px; border-radius: 8px; font-family: system-ui, -apple-system, sans-serif;
        font-size: 0.76rem; font-weight: 500; white-space: nowrap;
        opacity: 0; pointer-events: none; transition: opacity 0.14s ease;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.6);
    }
    .st-key-rail_open_float:hover::after {opacity: 1;}

    /* Force ALL Left-Rail Buttons & Popovers to be 100% Transparent Until Hover */
    [data-testid="stSidebar"] .stButton,
    [data-testid="stSidebar"] [data-testid="stPopover"] {
        width: 44px !important; height: 44px !important; margin: 0 auto !important;
        background: transparent !important;
    }
    [data-testid="stSidebar"] button,
    [data-testid="stSidebar"] [data-testid="stPopover"] button,
    [data-testid="stSidebar"] [data-testid="stPopover"] > div > button {
        width: 44px !important; height: 44px !important; min-width: 44px !important; min-height: 44px !important;
        padding: 0 !important; margin: 0 !important; border-radius: 12px !important;
        background: transparent !important; background-color: transparent !important;
        border: none !important; outline: none !important; box-shadow: none !important;
        color: #d4d4d4 !important;
        display: flex !important; align-items: center !important; justify-content: center !important;
        transition: background-color 0.15s ease, color 0.15s ease;
    }
    [data-testid="stSidebar"] button > div,
    [data-testid="stSidebar"] [data-testid="stPopover"] button > div {
        display: flex !important; align-items: center !important; justify-content: center !important;
        width: 100% !important; height: 100% !important; margin: 0 !important; padding: 0 !important;
        background: transparent !important; gap: 0 !important;
    }
    [data-testid="stSidebar"] button p,
    [data-testid="stSidebar"] [data-testid="stPopover"] button p {
        font-size: 1.2rem !important; margin: 0 !important; padding: 0 !important; line-height: 1 !important;
        text-align: center !important;
    }

    /* Hover state: subtle pill background appears ONLY on hover */
    [data-testid="stSidebar"] button:hover,
    [data-testid="stSidebar"] button:focus-visible,
    [data-testid="stSidebar"] [data-testid="stPopover"] button:hover,
    [data-testid="stSidebar"] [data-testid="stPopover"] > div > button:hover {
        background: #1d1d22 !important; background-color: #1d1d22 !important;
        color: #ffffff !important; box-shadow: none !important;
    }

    /* Show Material Symbols cleanly in sidebar buttons & popovers */
    [data-testid="stSidebar"] [data-testid="stIconMaterial"] {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        font-size: 1.3rem !important;
        width: auto !important;
        height: auto !important;
        opacity: 1 !important;
        color: inherit !important;
    }

    /* Hide trailing dropdown chevrons on sidebar popovers & selectboxes */
    [data-testid="stSidebar"] [data-testid="stPopover"] button svg,
    [data-testid="stSidebar"] [data-testid="stPopover"] button [data-testid="stIconMaterial"] ~ [data-testid="stIconMaterial"],
    [data-testid="stSidebar"] [data-testid="stPopover"] button > div > *:not(:first-child),
    [data-testid="stPopover"] button > div > [data-testid="stIconMaterial"]:last-child:not(:first-child),
    [data-testid="stPopover"] button > div > svg:last-child,
    [data-baseweb="select"] svg,
    [data-baseweb="select"] [data-testid="stIconMaterial"],
    [data-baseweb="select"] [class*="indicator"] {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
        opacity: 0 !important;
    }

    /* Assistant Footer Action Row (Stats + Read Aloud Icon Side-by-Side) */
    [class*="st-key-aactions-"],
    [class*="st-key-aactions-"] > div,
    [class*="st-key-aactions-"] [data-testid="stVerticalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 8px !important;
        width: fit-content !important;
        height: 20px !important;
        min-height: 20px !important;
        max-height: 20px !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    [class*="st-key-aactions-"] {
        margin-top: 4px !important;
        margin-bottom: 10px !important;
    }
    [class*="st-key-aactions-"] [data-testid="stElementContainer"],
    [class*="st-key-btn_tts_"],
    [class*="st-key-btn_tts_"] > div {
        width: 20px !important;
        min-width: 20px !important;
        max-width: 20px !important;
        height: 20px !important;
        min-height: 20px !important;
        max-height: 20px !important;
        margin: 0 !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        flex: 0 0 20px !important;
    }
    [class*="st-key-btn_tts_"] button,
    [class*="st-key-btn_tts_"] button[kind="secondary"] {
        width: 20px !important;
        min-width: 20px !important;
        max-width: 20px !important;
        height: 20px !important;
        min-height: 20px !important;
        max-height: 20px !important;
        padding: 0 !important;
        margin: 0 !important;
        border-radius: 50% !important;
        border: 1px solid var(--line2) !important;
        background: #141417 !important;
        color: var(--muted) !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        line-height: 1 !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
        transition: color 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
    }
    [class*="st-key-btn_tts_"] button > div,
    [class*="st-key-btn_tts_"] button span {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 20px !important;
        height: 20px !important;
        margin: 0 !important;
        padding: 0 !important;
        gap: 0 !important;
        line-height: 1 !important;
    }
    [class*="st-key-btn_tts_"] button [data-testid="stIconMaterial"] {
        font-size: 12px !important;
        width: 12px !important;
        height: 12px !important;
        line-height: 12px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        color: inherit !important;
    }
    [class*="st-key-btn_tts_"] button:hover {
        color: var(--accent) !important;
        border-color: var(--accent) !important;
        background: #1c1926 !important;
    }
    
        [class*="st-key-btn_tts_"] button:hover {
        color: var(--accent) !important;
        border-color: var(--accent) !important;
        background: #1c1926 !important;
    }

        /* Line up the (i) stats badge with the read-aloud button */
    [class*="st-key-aactions-"] [data-testid="stVerticalBlock"],
    [class*="st-key-aactions-"] > div {
        align-items: center !important;
    }
    [class*="st-key-aactions-"] [data-testid="stElementContainer"] {
        align-self: center !important;
    }
    [class*="st-key-aactions-"] [data-testid="stMarkdownContainer"],
    [class*="st-key-aactions-"] [data-testid="stMarkdownContainer"] > div {
        display: flex !important;
        align-items: center !important;
        height: 20px !important;
        min-height: 20px !important;
        max-height: 20px !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1 !important;
    }
    [class*="st-key-aactions-"] [data-testid="stMarkdownContainer"] p {
        margin: 0 !important;
        line-height: 1 !important;
    }
    .gen-stats-bar,
    .gen-stats-wrap {
        height: 20px;
        line-height: 1;
    }
    
    /* Generation Stats Hover Icon & Tooltip */
    .gen-stats-bar {
        display: inline-flex;
        align-items: center;
        margin: 0;
    }
    .gen-stats-wrap {
        position: relative;
        display: inline-flex;
        align-items: center;
        cursor: default;
    }
    .gen-info-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 20px;
        height: 20px;
        border-radius: 50%;
        border: 1px solid var(--line2);
        background: #141417;
        color: var(--muted);
        font-family: var(--mono);
        font-size: 0.72rem;
        font-weight: 600;
        line-height: 1;
        transition: color 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
    }
    .gen-stats-wrap:hover .gen-info-icon {
        color: var(--accent);
        border-color: var(--accent);
        background: #1c1926;
    }
    .gen-stats-tooltip {
        position: absolute;
        left: 28px;
        bottom: 50%;
        transform: translateY(50%) translateX(-4px);
        background: #18181d;
        color: var(--text);
        border: 1px solid #32323a;
        border-radius: 10px;
        padding: 9px 12px;
        min-width: 210px;
        font-family: var(--mono);
        font-size: 0.7rem;
        line-height: 1.5;
        white-space: nowrap;
        opacity: 0;
        visibility: hidden;
        pointer-events: none;
        transition: opacity 0.15s ease, transform 0.15s ease, visibility 0.15s ease;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.7);
        z-index: 1000040;
    }
    .gen-stats-wrap:hover .gen-stats-tooltip {
        opacity: 1;
        visibility: visible;
        transform: translateY(50%) translateX(0);
    }
    .gen-stats-row {
        display: flex;
        justify-content: space-between;
        gap: 16px;
        color: var(--muted);
    }
    .gen-stats-row b {
        color: var(--text);
        font-weight: 600;
    }
    .gen-stats-row.accent b {
        color: var(--accent);
    }

    /* Active Voice Mode icon glow for Material Symbol */
    .st-key-rail_voice_active button,
    .st-key-rail_voice_active [data-testid="stIconMaterial"] {
        color: var(--accent) !important;
        filter: drop-shadow(0 0 8px rgba(167, 139, 250, 0.7));
    }
    [class*="st-key-rail_"]::after {
        position: absolute; left: 54px; top: 50%; transform: translateY(-50%);
        background: #1c1c21; color: #f4f4f5; border: 1px solid #32323a;
        padding: 5px 10px; border-radius: 8px; font-family: system-ui, -apple-system, sans-serif;
        font-size: 0.76rem; font-weight: 500; white-space: nowrap;
        opacity: 0; pointer-events: none; transition: opacity 0.14s ease, transform 0.14s ease;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.6); z-index: 1000050;
    }
    [class*="st-key-rail_"]:hover::after {
        opacity: 1; transform: translateY(-50%) translateX(2px);
    }
    .st-key-rail_close::after { content: "Close taskbar"; }
    .st-key-rail_new::after { content: "New chat"; }
    .st-key-rail_server::after { content: "Server connection"; }
    .st-key-rail_model::after { content: "Select model"; }
    .st-key-rail_manage::after { content: "Install / delete models"; }
    .st-key-rail_chats::after { content: "Saved chats"; }
    .st-key-rail_voice::after, .st-key-rail_voice_active::after { content: "Toggle Voice Mode"; }
    .st-key-rail_stop::after { content: "Stop app"; }
    .st-key-rail_notes::after { content: "Note taker"; }

    /* Bottom status dot & stop icon pinned on rail */
    .st-key-railfoot {
        position: fixed !important; bottom: 14px; left: 0; width: 68px !important;
        display: flex !important; flex-direction: column !important; align-items: center !important; gap: 8px;
        z-index: 1000015 !important;
    }
    .rail-dot {
        width: 8px; height: 8px; border-radius: 50%; background: var(--ok);
        box-shadow: 0 0 8px rgba(74, 222, 128, 0.5); margin: 0 auto;
    }
    .rail-dot.bad {background: #f87171; box-shadow: 0 0 8px rgba(248, 113, 113, 0.5);}

    /* Top Bar */
    .topbar {
        position: fixed; top: 0; left: 68px; right: 0; height: 60px; z-index: 50;
        display: flex; align-items: center; justify-content: space-between; padding: 0 68px 0 28px;
        background: rgba(11, 11, 11, 0.92); backdrop-filter: blur(8px);
        border-bottom: 1px solid var(--line);
        font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.1em; color: var(--muted);
        transition: left 0.2s ease, padding-left 0.2s ease;
    }
    .topbar.rail-hidden {
        left: 0 !important;
        padding-left: 64px !important;
    }
    .topbar-left {display: flex; align-items: center; gap: 10px;}
    .topbar-model {color: var(--text); font-weight: 600; font-size: 0.82rem; letter-spacing: 0.03em;}
    .topbar-pill {
        background: #17171a; border: 1px solid var(--line2); border-radius: 999px;
        padding: 2px 10px; font-size: 0.65rem; color: var(--accent);
    }
    .topbar-status {font-size: 0.72rem; color: var(--faint); letter-spacing: 0.03em;}

    /* Top-Right Three-Dot (⋮) Menu Button (transparent until hover) */
    .st-key-top_dots_menu {
        position: fixed !important; top: 10px; right: 16px; z-index: 1000020 !important;
        width: 40px !important; height: 40px !important;
    }
    .st-key-top_dots_menu button,
    .st-key-top_dots_menu [data-testid="stPopover"] button,
    .st-key-top_dots_menu [data-testid="stPopover"] > div > button {
        width: 40px !important; height: 40px !important; min-width: 40px !important; min-height: 40px !important;
        padding: 0 !important; border-radius: 10px !important;
        background: transparent !important; background-color: transparent !important;
        border: none !important; box-shadow: none !important; color: #d4d4d4 !important;
        display: flex !important; align-items: center !important; justify-content: center !important;
    }
    .st-key-top_dots_menu button p {
        font-size: 1.35rem !important; font-weight: 700 !important; margin: 0 !important; line-height: 1 !important;
    }
    .st-key-top_dots_menu button:hover,
    .st-key-top_dots_menu [data-testid="stPopover"] button:hover {
        background: #1d1d22 !important; background-color: #1d1d22 !important;
        color: #fff !important;
    }

    /* Popover Panel Styling */
    [data-testid="stPopoverBody"] {
        background: #141417 !important; border: 1px solid #2b2b31 !important;
        border-radius: 14px !important; min-width: 300px !important;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.7) !important;
    }
    [data-testid="stPopoverBody"] [data-baseweb="select"] > div,
    [data-testid="stPopoverBody"] input,
    [data-testid="stPopoverBody"] textarea {
        background: #0e0e11 !important; border-color: var(--line2) !important; color: var(--text) !important;
        border-radius: 8px !important; font-size: 0.84rem !important;
    }
    [data-testid="stPopoverBody"] .stButton > button,
    [data-testid="stPopoverBody"] [data-testid="stFormSubmitButton"] > button {
        width: 100%; border-radius: 8px; background: #1c1c21; border: 1px solid var(--line2);
        color: #e4e4e7; font-size: 0.82rem;
    }
    [data-testid="stPopoverBody"] .stButton > button:hover,
    [data-testid="stPopoverBody"] [data-testid="stFormSubmitButton"] > button:hover {
        background: #25252c; border-color: #3f3f46; color: #fff;
    }
    .pop-title {
        font-family: var(--mono); font-size: 0.68rem; letter-spacing: 0.12em;
        color: var(--muted); text-transform: uppercase; margin-bottom: 6px;
    }
    .mi-row {
        display: flex; justify-content: space-between; gap: 10px; padding: 6px 0; border-top: 1px solid var(--line);
        font-family: var(--mono); font-size: 0.68rem; letter-spacing: 0.06em; color: var(--faint);
    }
    .mi-row b {color: var(--text); font-weight: 600; text-align: right; word-break: break-all;}
    .manage-note {font-size: 0.74rem; color: var(--faint); line-height: 1.4; margin-top: 4px;}
    .manage-note a {color: var(--accent);}

    /* Center Chat Canvas */
    .st-key-center {max-width: 820px; margin: 0 auto; width: 100%;}
    .empty-hero {text-align: center; padding: 6rem 1rem 2rem 1rem;}
    .empty-title {font-family: var(--serif); font-size: 2.2rem; color: var(--text); margin-bottom: 0.4rem;}
    .empty-sub {font-size: 0.95rem; color: var(--muted);}

    /* Voice Mode Card */
    .voice-hub {
        background: linear-gradient(145deg, #161322 0%, #101012 100%);
        border: 1px solid #2e2647; border-radius: 16px; padding: 1.3rem 1.5rem;
        margin-bottom: 1.4rem; text-align: center;
    }
    .voice-hub-title {font-family: var(--serif); font-size: 1.35rem; color: var(--text); margin-bottom: 0.2rem;}
    .voice-hub-sub {font-size: 0.84rem; color: var(--muted); margin-bottom: 0.8rem;}
    .voice-badge {
        display: inline-block; font-family: var(--mono); font-size: 0.64rem; letter-spacing: 0.12em;
        color: var(--accent); border: 1px solid rgba(167, 139, 250, 0.35);
        padding: 3px 10px; border-radius: 999px; margin-bottom: 0.5rem;
    }

    /* Messages */
    .lbl-you {text-align: right; font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.12em; color: var(--faint); margin-bottom: 2px;}
    .lbl-ai {font-family: var(--mono); font-size: 0.66rem; letter-spacing: 0.1em; color: var(--accent); margin: 0.6rem 0 2px;}
    [class*="st-key-ubub-"] {
        background: var(--raised); border: 1px solid #262626; border-radius: 14px;
        padding: 10px 16px; width: fit-content; max-width: 80%; margin-left: auto;
    }
    [class*="st-key-ubub-"] p {margin: 0; color: var(--text);}
    [class*="st-key-ubub-"] code {background: #222; color: #cfcfcf; font-size: 0.78rem; padding: 2px 7px; border-radius: 6px;}
    [class*="st-key-ubub-"] img {border-radius: 8px;}
    [class*="st-key-arow-"] [data-testid="stMarkdownContainer"] p,
    [class*="st-key-arow-"] [data-testid="stMarkdownContainer"] li {
        font-family: var(--serif); font-size: 1.12rem; line-height: 1.65; color: var(--text);
    }

    /* Chat Input */
    [data-testid="stBottom"], [data-testid="stBottom"] > div {background: var(--bg);}
    [data-testid="stBottomBlockContainer"] {max-width: 820px; margin: 0 auto; padding-bottom: 0.4rem;}
    [data-testid="stBottom"]::after {
        content: "Enter to send · Shift + Enter for a new line · Responses are generated locally.";
        display: block; text-align: center; font-size: 0.72rem; color: var(--faint); padding: 0 0 14px;
    }
    [data-testid="stChatInput"] {background: #141416; border: 1px solid var(--line2); border-radius: 14px;}
    [data-testid="stChatInput"] textarea {color: var(--text);}
    [data-testid="stChatInputSubmitButton"] {background: var(--text); color: var(--bg); border-radius: 8px;}
    
    [class*="st-key-tts_play_"] button {
    padding: 3px 10px !important;
    min-height: 28px !important;
    font-size: 0.74rem !important;
    border-radius: 8px !important;
    background: #141417 !important;
    border: 1px solid var(--line2) !important;
    color: var(--muted) !important;
}
[class*="st-key-tts_play_"] button:hover {
    color: var(--accent) !important;
    border-color: var(--accent) !important;
}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- FUNCTIONS ---
def field(obj, name):
    """Read a field from a dict or an object, whichever it is."""
    try:
        return obj[name]
    except Exception:
        return getattr(obj, name, None)


def get_model_infos():
    """Return a list of {name, params, quant, family, size} for installed Ollama models."""
    infos = []
    server_url = ollama_server.current_url

    try:
        response = requests.get(f"{server_url}/api/tags", timeout=10)
        if response.status_code == 200:
            data = response.json()
            models = data.get("models", [])

            local_info = []
            try:
                client = get_ollama_client(server_url)
                res = client.list()
                local_info = field(res, "models") or []
            except Exception:
                pass

            for m in models:
                name = m.get("model") or m.get("name")
                if not name:
                    continue

                det = dict(m.get("details", {}))
                for l_item in local_info:
                    if (field(l_item, "model") or field(l_item, "name")) == name:
                        l_det = field(l_item, "details") or {}
                        for k in ("parameter_size", "quantization_level", "family"):
                            val = field(l_det, k)
                            if val:
                                det[k] = val
                        break

                infos.append({
                    "name": name,
                    "params": det.get("parameter_size", ""),
                    "quant": det.get("quantization_level", ""),
                    "family": det.get("family", ""),
                    "size": m.get("size", 0),
                })
    except Exception:
        pass

    if not infos and server_url != "http://127.0.0.1:11434":
        try:
            response = requests.get("http://127.0.0.1:11434/api/tags", timeout=3)
            if response.status_code == 200:
                for m in response.json().get("models", []):
                    name = m.get("model") or m.get("name")
                    det = m.get("details", {})
                    if name:
                        infos.append({
                            "name": name,
                            "params": det.get("parameter_size", ""),
                            "quant": det.get("quantization_level", ""),
                            "family": det.get("family", ""),
                            "size": m.get("size", 0),
                        })
        except Exception:
            pass

    return infos


@st.cache_resource
def load_whisper():
    return WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=max(1, CPU_CORES // 2))


def wav_to_float(raw):
    """Decode WAV bytes to mono 16 kHz float32, so PyAV is never used for the mic."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise wave.Error("only 16-bit WAV is read directly")
        rate = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        n = int(len(data) * 16000 / rate)
        data = np.interp(
            np.linspace(0, len(data) - 1, n), np.arange(len(data)), data
        ).astype(np.float32)
    return data


def decode_audio_bytes(raw):
    """WAV is read directly; mp3, m4a, ogg and the rest go through ffmpeg if it's installed."""
    try:
        return wav_to_float(raw)
    except (wave.Error, EOFError):
        pass
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "only WAV audio can be read without ffmpeg. Install it (Fedora: sudo dnf install ffmpeg-free) "
            "or upload a WAV file."
        )
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
        input=raw, capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("ffmpeg couldn't read that audio file: " + proc.stderr.decode(errors="replace")[:200])
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_bytes(raw):
    model = load_whisper()
    segments, _ = model.transcribe(decode_audio_bytes(raw))
    return " ".join(seg.text.strip() for seg in segments).strip()


def transcribe(audio_file):
    return transcribe_bytes(audio_file.getvalue())


def file_ext(name):
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def prepare_image(raw, max_side=1280):
    """Shrink big photos so vision models answer faster. Falls back to the original bytes."""
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        return buf.getvalue()
    except Exception:
        return raw


def extract_text(name, raw):
    """Pull readable text out of a PDF, Word file or plain text/code file."""
    ext = file_ext(name)
    if ext == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("PDF support needs pypdf (pip install pypdf)")
        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if ext == "docx":
        try:
            import docx
        except ImportError:
            raise RuntimeError("Word support needs python-docx (pip install python-docx)")
        document = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text for p in document.paragraphs).strip()
    return raw.decode("utf-8", errors="replace").strip()


def shorten(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated to fit the context window]"


def process_uploads(files, num_ctx):
    """Turn uploaded files into (attachments, images, extra_text, errors) for the model."""
    attachments, images, parts, errors = [], [], [], []
    text_files = [f for f in files if file_ext(f.name) not in IMAGE_EXTS]
    per_file = max(2000, int(num_ctx * 2.5 * 0.6) // max(1, len(text_files)))
    for f in files:
        raw = f.getvalue()
        ext = file_ext(f.name)
        try:
            if ext in IMAGE_EXTS:
                images.append(prepare_image(raw))
                attachments.append({"name": f.name, "kind": "image"})
            elif ext in AUDIO_EXTS:
                text = transcribe_bytes(raw)
                if not text:
                    errors.append(f"{f.name}: no speech found")
                    continue
                parts.append(f'[Transcript of audio file "{f.name}"]\n{shorten(text, per_file)}')
                attachments.append({"name": f.name, "kind": "audio"})
            else:
                text = extract_text(f.name, raw)
                if not text:
                    errors.append(f"{f.name}: no readable text found")
                    continue
                parts.append(f'[Attached file "{f.name}"]\n```\n{shorten(text, per_file)}\n```')
                attachments.append({"name": f.name, "kind": "file"})
        except Exception as e:
            errors.append(f"{f.name}: {e}")
    return attachments, images, "\n\n".join(parts), errors


@st.cache_data(ttl=60, show_spinner=False)
def has_vision(model_name, server_url):
    """True or False if Ollama reports it, None if it can't tell."""
    try:
        client = get_ollama_client(server_url)
        caps = field(client.show(model_name), "capabilities")
        if caps:
            return "vision" in caps
    except Exception:
        pass
    return None


@st.cache_resource
def load_tts():
    import torch
    from kokoro import KPipeline
    torch.set_num_threads(max(1, CPU_CORES // 2))
    return KPipeline(lang_code="a")


def clean_for_speech(text):
    """Strip markdown so the voice doesn't read out symbols."""
    text = re.sub(r"```.*?```", " Code block omitted. ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_#>~|]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def synthesize(text, voice):
    """Return WAV bytes for the given text, generated locally with Kokoro."""
    text = clean_for_speech(text)
    if not text:
        return None
    if len(text) > TTS_MAX_CHARS:
        cut = text[:TTS_MAX_CHARS]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = cut[: end + 1] if end > 200 else cut
    pipeline = load_tts()
    chunks = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipeline(text, voice=voice)]
    if not chunks:
        return None
    pcm = (np.clip(np.concatenate(chunks), -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# --- AUDIO PLAYER START ---
PLAYER_JS = """<script>
(function () {
  var token = "__TOKEN__", src = "data:audio/wav;base64,__B64__";

  function install() {
    var a = document.createElement("audio");
    a.id = "sandbox-audio";
    document.body.appendChild(a);
    var btn = document.createElement("button");
    btn.id = "sandbox-stop";
    btn.type = "button";
    btn.textContent = "⏹  Stop voice";
    btn.style.cssText = "display:none;position:fixed;right:24px;bottom:100px;z-index:1000002;" +
      "padding:9px 16px;border-radius:999px;border:1px solid #a78bfa;background:#161616;color:#ededed;" +
      "font:600 13px system-ui,sans-serif;cursor:pointer;box-shadow:0 4px 18px rgba(0,0,0,.55);";
    document.body.appendChild(btn);
    var show = function () { btn.style.display = "block"; };
    var hide = function () { btn.style.display = "none"; };
    ["play", "playing"].forEach(function (n) { a.addEventListener(n, show); });
    ["pause", "ended", "error"].forEach(function (n) { a.addEventListener(n, hide); });
    btn.addEventListener("click", function () { a.pause(); a.currentTime = 0; hide(); });
    window.__sbPlay = function (t, s) {
      var seen = window.__sbSeen || (window.__sbSeen = {});
      if (seen[t]) { return; }
      seen[t] = 1;
      a.src = s;
      var started = a.play();
      if (started && started.catch) { started.catch(hide); }
    };
  }

  var W;
  try { W = window.parent; void W.document; } catch (e) { W = null; }
  if (W) {
    if (!W.__sbPlay) {
      var el = W.document.createElement("script");
      el.textContent = "(" + install.toString() + ")();";
      W.document.head.appendChild(el);
    }
    if (W.__sbPlay) { W.__sbPlay(token, src); return; }
  }
  new Audio(src).play().catch(function () {});
})();
</script>"""


def play_hidden(wav_bytes):
    """Play audio through the shared player."""
    b64 = base64.b64encode(wav_bytes).decode()
    html = PLAYER_JS.replace("__TOKEN__", uuid.uuid4().hex).replace("__B64__", b64)
    components.html(html, height=0)
# --- AUDIO PLAYER END ---


# --- VOICE PRELOAD START ---
def _warm_up_voice(state):
    """Load speech-to-text and text-to-speech ahead of time."""
    try:
        model = load_whisper()
        list(model.transcribe(np.zeros(16000, dtype=np.float32))[0])
        state["stt"] = True
    except Exception as e:
        state["stt_error"] = str(e)
    try:
        pipeline = load_tts()
        for voice in TTS_VOICES:
            try:
                pipeline.load_voice(voice)
            except Exception:
                pass
        for _ in pipeline("Ready.", voice=TTS_VOICES[0]):
            pass
        state["tts"] = True
    except Exception as e:
        state["tts_error"] = str(e)
    state["done"] = True


@st.cache_resource
def start_voice_preload():
    state = {"done": False}
    if os.environ.get("LLM_SANDBOX_PRELOAD", "1") == "0":
        state["done"] = True
        return state
    thread = threading.Thread(target=_warm_up_voice, args=(state,), daemon=True, name="voice-preload")
    if add_script_run_ctx:
        try:
            add_script_run_ctx(thread)
        except Exception:
            pass
    thread.start()
    return state
# --- VOICE PRELOAD END ---


def esc(text):
    return htmllib.escape(str(text))


def model_label(name):
    return esc(name.split(":")[0].upper())


ATTACH_ICONS = {"image": "🖼️", "audio": "🎧", "file": "📄"}


def render_user(i, text, attachments=None, images=None):
    with st.container(key=f"urow-{i}"):
        st.markdown('<div class="lbl-you">YOU</div>', unsafe_allow_html=True)
        with st.container(key=f"ubub-{i}"):
            if text:
                st.markdown(text)
            if attachments:
                chips = "  ".join(f"`{ATTACH_ICONS.get(a['kind'], '📎')} {a['name']}`" for a in attachments)
                st.markdown(chips)
            for img in images or []:
                st.image(img, width=240)


def extract_gen_stats(final_chunk, elapsed_sec, model_name):
    """Extract token counts and timing metrics from Ollama's final stream chunk."""
    eval_count = field(final_chunk, "eval_count") or 0
    eval_dur_ns = field(final_chunk, "eval_duration") or 0
    prompt_count = field(final_chunk, "prompt_eval_count") or 0
    total_dur_ns = field(final_chunk, "total_duration") or 0
    load_dur_ns = field(final_chunk, "load_duration") or 0

    eval_sec = eval_dur_ns / 1e9 if eval_dur_ns else 0.0
    total_sec = (total_dur_ns / 1e9) if total_dur_ns else elapsed_sec
    load_sec = (load_dur_ns / 1e9) if load_dur_ns else 0.0
    tok_per_sec = (eval_count / eval_sec) if (eval_count and eval_sec > 0) else 0.0

    return {
        "model": model_name,
        "tok_per_sec": round(tok_per_sec, 1),
        "eval_count": int(eval_count),
        "prompt_count": int(prompt_count),
        "load_sec": round(load_sec, 2),
        "total_sec": round(total_sec, 2),
    }


def render_stats_badge(stats):
    """Return HTML for the hoverable (i) generation stats icon."""
    if not stats:
        return ""
    rows = []
    if stats.get("tok_per_sec"):
        rows.append(f'<div class="gen-stats-row accent"><span>SPEED</span><b>{stats["tok_per_sec"]:.1f} tok/s</b></div>')
    if stats.get("eval_count"):
        rows.append(f'<div class="gen-stats-row"><span>OUTPUT</span><b>{stats["eval_count"]:,} tokens</b></div>')
    if stats.get("prompt_count"):
        rows.append(f'<div class="gen-stats-row"><span>PROMPT</span><b>{stats["prompt_count"]:,} tokens</b></div>')
    if stats.get("load_sec"):
        rows.append(f'<div class="gen-stats-row"><span>LOAD</span><b>{stats["load_sec"]:.2f}s</b></div>')
    if stats.get("total_sec") is not None:
        rows.append(f'<div class="gen-stats-row"><span>TOTAL</span><b>{stats["total_sec"]:.2f}s</b></div>')
    if not rows:
        return ""
    return (
        '<div class="gen-stats-bar">'
        '<div class="gen-stats-wrap">'
        '<span class="gen-info-icon" aria-label="Generation stats">i</span>'
        f'<div class="gen-stats-tooltip">{"".join(rows)}</div>'
        '</div>'
        '</div>'
    )


def render_assistant(i, text, model, stats=None, voice="af_heart"):
    with st.container(key=f"arow-{i}"):
        st.markdown(f'<div class="lbl-ai">{model_label(model)}</div>', unsafe_allow_html=True)
        st.markdown(text)
        badge_html = render_stats_badge(stats)
        has_text = bool(text.strip())

        if badge_html or has_text:
            play_clicked = False
            with st.container(key=f"aactions-{i}"):
                if badge_html:
                    st.markdown(badge_html, unsafe_allow_html=True)
                if has_text:
                    play_clicked = st.button(
                        "",
                        icon=":material/volume_up:",
                        key=f"btn_tts_{i}",
                        help="Read aloud",
                    )

            if play_clicked:
                cache_key = f"{i}:{voice}:{hash(text)}"
                wav_bytes = st.session_state.msg_wavs.get(cache_key)
                if not wav_bytes:
                    try:
                        with st.spinner("Generating audio..."):
                            wav_bytes = synthesize(text, voice)
                        if wav_bytes:
                            st.session_state.msg_wavs[cache_key] = wav_bytes
                    except ImportError:
                        st.warning("Voice is off because Kokoro isn't installed.")
                    except Exception as e:
                        st.warning(f"Couldn't generate voice: {e}")
                if wav_bytes:
                    play_hidden(wav_bytes)


def normalize_model_name(name):
    name = name.strip()
    return name if ":" in name else f"{name}:latest"


def pull_model(name, bar, status):
    client = get_ollama_client()
    for p in client.pull(name, stream=True):
        text = field(p, "status") or ""
        total = field(p, "total")
        done = field(p, "completed")
        if total and done is not None:
            bar.progress(min(done / total, 1.0), text=text)
        else:
            status.caption(text)


def delete_model(name):
    try:
        client = get_ollama_client()
        client.delete(name)
        st.session_state.flash = f"Deleted {name}"
    except Exception as e:
        st.session_state.flash = f"Couldn't delete {name}: {e}"
    st.session_state.delete_confirm = False


# --- PERFORMANCE HELPERS ---
def unload_other_models(active_name):
    unloaded, was_loaded = [], False
    try:
        client = get_ollama_client()
        for m in field(client.ps(), "models") or []:
            name = field(m, "model") or field(m, "name")
            if not name:
                continue
            if name == active_name:
                was_loaded = True
            else:
                try:
                    client.generate(model=name, prompt="", keep_alive=0)
                    unloaded.append(name)
                except Exception:
                    pass
    except Exception:
        pass
    return unloaded, was_loaded


def free_ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return None


def ram_warning(model_name, size_bytes):
    if not size_bytes or ollama_server.current_url != "http://127.0.0.1:11434":
        return None
    free = free_ram_gb()
    need = size_bytes / 1e9 * 1.2 + 0.5
    if free is not None and free < need:
        return (
            f"Only {free:.1f} GB of RAM is free and {model_name} needs roughly {need:.1f} GB. "
            "Your computer may slow down or freeze while it loads."
        )
    return None


def build_history(messages, vision_ok, num_ctx):
    last_img = max((i for i, m in enumerate(messages) if m.get("images")), default=-1)
    entries = []
    for i, m in enumerate(messages):
        e = {"role": m["role"], "content": m.get("model_content", m["content"])}
        if vision_ok and i == last_img:
            e["images"] = m["images"]
        entries.append(e)
    budget = int(num_ctx * 2.5 * 0.65)
    kept, used = [], 0
    for e in reversed(entries):
        size = len(e["content"])
        if kept and used + size > budget:
            break
        kept.append(e)
        used += size
    kept.reverse()
    while len(kept) > 1 and kept[0]["role"] != "user":
        kept.pop(0)
    return kept, len(entries) - len(kept)


# --- SAVED CHATS ---
def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(DATA_DIR, 0o700)
    except OSError:
        pass
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def messages_to_json(messages):
    out = []
    for m in messages:
        item = {k: v for k, v in m.items() if k != "images"}
        if m.get("images"):
            item["images"] = [base64.b64encode(b).decode() for b in m["images"]]
        out.append(item)
    return out


def messages_from_json(items):
    out = []
    for m in items:
        m = dict(m)
        if m.get("images"):
            m["images"] = [base64.b64decode(s) for s in m["images"]]
        out.append(m)
    return out


def rebuild_index():
    index = {}
    for p in CHAT_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            index[d["id"]] = {
                "title": d.get("title", "Untitled"),
                "updated": d.get("updated", ""),
                "count": len(d.get("messages", [])),
                "model": d.get("model", ""),
            }
        except Exception:
            continue
    if index:
        try:
            _write_json(INDEX_FILE, index)
        except Exception:
            pass
    return index


def load_index():
    try:
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except Exception:
        return rebuild_index()


def make_title(messages):
    for m in messages:
        if m["role"] == "user":
            t = (m.get("content") or "").strip()
            if not t and m.get("attachments"):
                t = m["attachments"][0]["name"]
            t = " ".join(t.split())
            if t:
                return t[:48] + ("…" if len(t) > 48 else "")
    return "New chat"


def save_chat():
    if not st.session_state.get("save_history", True) or not st.session_state.messages:
        return
    try:
        if not st.session_state.chat_id:
            st.session_state.chat_id = (
                datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            )
        cid = st.session_state.chat_id
        now = datetime.now().isoformat(timespec="seconds")
        index = load_index()
        title = index.get(cid, {}).get("title") or make_title(st.session_state.messages)
        data = {
            "id": cid,
            "title": title,
            "updated": now,
            "model": st.session_state.selected_model,
            "messages": messages_to_json(st.session_state.messages),
        }
        _write_json(CHAT_DIR / f"{cid}.json", data)
        index[cid] = {
            "title": title,
            "updated": now,
            "count": len(st.session_state.messages),
            "model": st.session_state.selected_model,
        }
        _write_json(INDEX_FILE, index)
    except Exception as e:
        st.session_state.flash = f"Couldn't save chat: {e}"


def new_chat():
    st.session_state.messages = []
    st.session_state.chat_id = None
    st.session_state.msg_wavs = {}


def open_chat(cid):
    if not CHAT_ID_PATTERN.fullmatch(cid):
        return
    try:
        data = json.loads((CHAT_DIR / f"{cid}.json").read_text(encoding="utf-8"))
        st.session_state.messages = messages_from_json(data["messages"])
        st.session_state.chat_id = cid
        st.session_state.msg_wavs = {}
        if data.get("model"):
            st.session_state.selected_model = data["model"]
    except Exception as e:
        st.session_state.flash = f"Couldn't open that chat: {e}"


def delete_chat(cid):
    if not CHAT_ID_PATTERN.fullmatch(cid):
        return
    try:
        (CHAT_DIR / f"{cid}.json").unlink(missing_ok=True)
        index = load_index()
        index.pop(cid, None)
        _write_json(INDEX_FILE, index)
    except Exception as e:
        st.session_state.flash = f"Couldn't delete that chat: {e}"
    if st.session_state.get("chat_id") == cid:
        new_chat()


def format_when(iso):
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %H:%M")
    except Exception:
        return ""


def toggle_voice_mode():
    st.session_state.voice_mode = not st.session_state.voice_mode


@st.cache_resource
def note_holder():
    """Keeps the running recorder alive across Streamlit reruns."""
    return {"recorder": None}


def speak_text_now(text, voice):
    """Synthesize one sentence and queue it for playback in the browser."""
    try:
        wav_bytes = synthesize(text, voice)
    except ImportError:
        st.warning("Voice is off because Kokoro isn't installed.")
        return
    except Exception as e:
        st.warning(f"Couldn't generate voice: {e}")
        return
    if wav_bytes:
        components.html(extras.queue_html(wav_bytes=wav_bytes), height=0)


def render_notes_panel(model_name):
    holder = note_holder()
    rec = holder["recorder"]
    st.markdown('<div class="pop-title">Note Taker</div>', unsafe_allow_html=True)
    st.caption("Records your microphone and system audio, then writes notes with your local model. Nothing leaves this computer.")

    if rec is not None and rec.running:
        secs = int(rec.elapsed())
        st.markdown(f"**● Recording** · {secs // 60:02d}:{secs % 60:02d}")
        live = rec.transcript_text() or "Listening… the transcript updates every 30 seconds."
        st.markdown(live.replace("\n", "  \n"))
        if rec.error:
            st.caption(f"Transcription warning: {rec.error}")
        c1, c2 = st.columns(2)
        if c1.button("Refresh", key="note_refresh"):
            st.rerun()
        if c2.button("Stop", icon=":material/stop:", key="note_stop"):
            rec.stop()
            st.session_state.pending_note = rec.to_dict()
            holder["recorder"] = None
            st.rerun()
        return

    pending = st.session_state.get("pending_note")
    if pending:
        st.markdown("**Recording finished.**")
        title = st.text_input("Title", value=f"Meeting {datetime.now():%b %d %H:%M}", key="note_title")
        if st.button("Write notes", icon=":material/auto_awesome:", key="note_write"):
            with st.spinner("Writing notes..."):
                try:
                    notes_md = extras.generate_notes(
                        get_ollama_client(), model_name,
                        pending["transcript"] or "(no speech was detected)", 8192,
                    )
                except Exception as e:
                    st.error(f"Couldn't write notes: {e}")
                    notes_md = None
            if notes_md is not None:
                extras.save_note(title, notes_md, pending["transcript"], pending["seconds"])
                st.session_state.pending_note = None
                st.session_state.flash = "Notes saved"
                st.rerun()
        if st.button("Discard", key="note_discard"):
            st.session_state.pending_note = None
            st.rerun()
    elif st.button("Start recording", icon=":material/fiber_manual_record:", key="note_start"):
        try:
            rec = extras.NoteRecorder(extras.make_transcriber(load_whisper()))
            rec.start()
            holder["recorder"] = rec
            st.rerun()
        except Exception as e:
            st.error(str(e))

    st.divider()
    st.markdown('<div class="pop-title">Saved Notes</div>', unsafe_allow_html=True)
    saved = extras.list_notes()[:20]
    if not saved:
        st.caption("Finished meetings appear here.")
    for n in saved:
        with st.expander(f"{n.get('title', 'Untitled')} · {n.get('created', '')[:16].replace('T', ' ')}"):
            st.markdown(n.get("notes") or "_No notes._")
            st.markdown("**Transcript**")
            st.markdown((n.get("transcript") or "_empty_").replace("\n", "  \n"))
            st.button("Delete note", key=f"del_{n['id']}", on_click=extras.delete_note, args=(n["id"],))


# Start loading the voice models in the background
start_voice_preload()

# --- SESSION STATE ---
if "server_url" not in st.session_state:
    st.session_state.server_url = "http://127.0.0.1:11434"
# Always keep the selectbox state aligned with server_url BEFORE the widget renders
st.session_state.rail_server_select = st.session_state.server_url
if "chat_id" not in st.session_state:
    st.session_state.chat_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_model" not in st.session_state:
    st.session_state.selected_model = None
if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None
if "last_voice_mode_id" not in st.session_state:
    st.session_state.last_voice_mode_id = None
if "msg_wavs" not in st.session_state:
    st.session_state.msg_wavs = {}
if "voice_mode" not in st.session_state:
    st.session_state.voice_mode = False

infos = get_model_infos()
names = [m["name"] for m in infos]
if names and st.session_state.selected_model not in names:
    st.session_state.selected_model = names[0]
active = st.session_state.selected_model or "llama3"
active_info = next((m for m in infos if m["name"] == active), {})
info_map = {m["name"]: m for m in infos}

flash = st.session_state.pop("flash", None)
if flash:
    st.toast(flash)

# --- LEFT SLIM ICON RAIL ---
if "rail_open" not in st.session_state:
    st.session_state.rail_open = True


def toggle_rail():
    st.session_state.rail_open = not st.session_state.rail_open


# Hide sidebar via CSS when collapsed so our custom top-left button opens it back up cleanly
if not st.session_state.rail_open:
    st.markdown(
        "<style>[data-testid='stSidebar'] {display: none !important;}</style>",
        unsafe_allow_html=True,
    )
    with st.container(key="rail_open_float"):
        st.button("☰", key="btn_rail_open", on_click=toggle_rail)

# --- LEFT SLIM ICON RAIL ---
with st.sidebar:
    # 0. Upper-left Close Taskbar Button
    with st.container(key="rail_close"):
        st.button("", icon=":material/close:", key="btn_rail_close", on_click=toggle_rail)

    # 1. New Chat
    with st.container(key="rail_new"):
        st.button("", icon=":material/edit_square:", key="btn_rail_new", on_click=new_chat)

    # 2. Server Connection Dropdown Popover
    with st.container(key="rail_server"):
        with st.popover("", icon=":material/dns:"):
            st.markdown('<div class="pop-title">Ollama Server</div>', unsafe_allow_html=True)
            available_servers = ollama_server.servers

            if st.session_state.rail_server_select not in available_servers:
                st.session_state.rail_server_select = ollama_server.current_url

            def fmt_server(url):
                if url == "http://127.0.0.1:11434":
                    return "Local · 127.0.0.1:11434"
                short = url.replace("http://", "").replace("https://", "")
                ok = ollama_server.test_connection(url, timeout=1)
                return f"Remote · {short}" if ok else f"Offline · {short}"

            def on_server_dropdown_change():
                picked = st.session_state.rail_server_select
                if picked and picked != ollama_server.current_url:
                    ollama_server.set_server(picked)
                    st.session_state.flash = f"Switched to {picked}"

            st.selectbox(
                "Active Server",
                options=available_servers,
                format_func=fmt_server,
                key="rail_server_select",
                on_change=on_server_dropdown_change,
            )

            with st.form("server_form", clear_on_submit=True):
                new_server_url = st.text_input(
                    "Custom URL",
                    placeholder="http://192.168.1.100:11434",
                )
                submit_srv = st.form_submit_button("Connect Custom Server", icon=":material/lan:")
            if submit_srv:
                url = new_server_url.strip()
                if url and ollama_server.set_server(url):
                    ok = ollama_server.test_connection(url)
                    st.session_state.flash = (
                        f"Connected to {ollama_server.current_url}"
                        if ok
                        else f"Set to {ollama_server.current_url} (unreachable)"
                    )
                    st.rerun()
                else:
                    st.error("Use http:// or https://")

    # 3. Model Selection Dropdown Popover
    with st.container(key="rail_model"):
        with st.popover("", icon=":material/memory:"):
            st.markdown(f'<div class="pop-title">Select Model ({len(infos):02d})</div>', unsafe_allow_html=True)
            if names:
                def fmt_model(m_name):
                    meta = info_map.get(m_name, {})
                    tag = " · ".join(x for x in [meta.get("params"), meta.get("quant")] if x)
                    return f"{m_name} ({tag})" if tag else m_name

                picked_model = st.selectbox(
                    "Installed Models",
                    options=names,
                    index=names.index(active),
                    format_func=fmt_model,
                    key="rail_model_select",
                    label_visibility="collapsed",
                )
                if picked_model != st.session_state.selected_model:
                    st.session_state.selected_model = picked_model
                    st.rerun()
            else:
                st.error(f"No models found at {ollama_server.current_url}")
                st.caption("Start Ollama (`ollama serve`) or check your server URL.")

    # 4. Manage Models Popover
    with st.container(key="rail_manage"):
        with st.popover("", icon=":material/tune:"):
            st.markdown('<div class="pop-title">Install Model</div>', unsafe_allow_html=True)
            with st.form("pull_form", clear_on_submit=True):
                new_model = st.text_input(
                    "Model name", placeholder="e.g. llama3.2:3b", label_visibility="collapsed"
                )
                pull_clicked = st.form_submit_button("Pull Model", icon=":material/download:")
            st.markdown(
                '<div class="manage-note">Browse <a href="https://ollama.com/library" target="_blank">ollama.com/library</a></div>',
                unsafe_allow_html=True,
            )
            pulled = None
            if pull_clicked and new_model.strip():
                target = normalize_model_name(new_model)
                bar = st.progress(0.0, text=f"Starting {target}...")
                status = st.empty()
                try:
                    pull_model(target, bar, status)
                    pulled = target
                except Exception as e:
                    bar.empty()
                    st.error(f"Failed: {e}")
            if pulled:
                st.session_state.selected_model = pulled
                st.session_state.flash = f"Installed {pulled}"
                st.rerun()

            st.divider()
            st.markdown('<div class="pop-title">Delete Model</div>', unsafe_allow_html=True)
            if names:
                to_delete = st.selectbox(
                    "Model to delete", options=names, label_visibility="collapsed", key="delete_choice"
                )
                confirm = st.checkbox(f"Confirm delete {to_delete}", key="delete_confirm")
                st.button(
                    "Delete Model",
                    icon=":material/delete:",
                    disabled=not confirm,
                    on_click=delete_model,
                    args=(to_delete,),
                    key="delete_button",
                )
            else:
                st.caption("No models installed.")

    # 5. Saved Chats Dropdown Popover
    with st.container(key="rail_chats"):
        with st.popover("", icon=":material/forum:"):
            index = load_index()
            items = sorted(index.items(), key=lambda kv: kv[1].get("updated", ""), reverse=True)[:50]
            st.markdown(f'<div class="pop-title">Saved Chats ({len(index):02d})</div>', unsafe_allow_html=True)
            if not items:
                st.caption("Your saved conversations will appear here.")
            else:
                chat_ids = [None] + [cid for cid, _ in items]
                meta_map = {cid: meta for cid, meta in items}

                st.session_state.rail_chat_drop = (
                    st.session_state.chat_id
                    if st.session_state.chat_id in chat_ids
                    else None
                )

                def fmt_chat(cid):
                    if cid is None:
                        return "+ New / Current Session"
                    m = meta_map[cid]
                    when = format_when(m.get("updated", ""))
                    title = m.get("title", "Untitled")
                    return f"{title} ({when})" if when else title

                def on_chat_dropdown_change():
                    picked = st.session_state.rail_chat_drop
                    if picked != st.session_state.chat_id:
                        if picked is None:
                            new_chat()
                        else:
                            open_chat(picked)

                picked_chat = st.selectbox(
                    "Select conversation",
                    options=chat_ids,
                    format_func=fmt_chat,
                    key="rail_chat_drop",
                    label_visibility="collapsed",
                    on_change=on_chat_dropdown_change,
                )

                if picked_chat is not None:
                    st.button(
                        "Delete Selected Chat",
                        icon=":material/delete:",
                        key="rail_chat_del",
                        on_click=delete_chat,
                        args=(picked_chat,),
                    )

    # 5b. Note Taker (records mic + system audio, writes notes)
    with st.container(key="rail_notes"):
        with st.popover("", icon=":material/edit_note:"):
            render_notes_panel(active)

    # 6. Voice Mode Toggle Icon
    voice_key = "rail_voice_active" if st.session_state.voice_mode else "rail_voice"
    with st.container(key=voice_key):
        st.button("", icon=":material/mic:", key="btn_rail_voice", on_click=toggle_voice_mode)

    # Bottom Status Dot & Stop App Icon
    with st.container(key="railfoot"):
        dot_cls = "rail-dot" if infos else "rail-dot bad"
        st.markdown(f'<div class="{dot_cls}" title="Ollama status"></div>', unsafe_allow_html=True)
        with st.container(key="rail_stop"):
            if st.button("", icon=":material/power_settings_new:", key="stopapp"):
                os.kill(os.getpid(), signal.SIGTERM)


# --- TOP BAR + TOP-RIGHT THREE-DOT (⋮) DROPDOWN MENU ---
voice_mode = st.session_state.voice_mode
mode_pill = '<span class="topbar-pill">🎙️ VOICE MODE</span>' if voice_mode else ""
srv_short = ollama_server.current_url.replace("http://", "").replace("https://", "")
status_lbl = f"● {srv_short}" if infos else "○ offline"
topbar_cls = "topbar" if st.session_state.rail_open else "topbar rail-hidden"

st.markdown(
    f'<div class="{topbar_cls}">'
    f'<div class="topbar-left"><span class="topbar-model">{esc(active)}</span>{mode_pill}</div>'
    f'<div class="topbar-status">{esc(status_lbl)}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# Pinned Top-Right Three-Dot Dropdown
with st.container(key="top_dots_menu"):
    with st.popover("⋮"):
        st.markdown('<div class="pop-title">Voice & Mode</div>', unsafe_allow_html=True)
        st.toggle(
            "🎙️ Hands-Free Voice Mode",
            key="voice_mode",
        )
        tts_voice = st.selectbox("Voice profile", options=TTS_VOICES, index=0)
        st.caption("Use headphones so the mic doesn't hear the speakers and interrupt the voice.")

        st.divider()
        st.markdown('<div class="pop-title">Agent Harness</div>', unsafe_allow_html=True)
        st.toggle(
            "🛠️ Let the model use tools",
            key="harness_on",
            help="Read files and list folders. Works with tool-capable models such as Hermes, Qwen or Llama 3.1+.",
        )
        st.toggle(
            "⚠️ Allow shell commands",
            key="harness_shell",
            disabled=not st.session_state.get("harness_on", False),
            help="The model can run bash commands on this computer. Only turn this on for prompts you trust.",
        )
        if st.session_state.get("harness_on") and not extras.model_has_tools(get_ollama_client(), active):
            st.caption(f"{active} doesn't report tool support, so replies will be normal chat.")

        st.divider()
        st.markdown('<div class="pop-title">Model Specs</div>', unsafe_allow_html=True)
        vision = has_vision(active, ollama_server.current_url)
        spec_rows = [
            ("MODEL", active),
            ("SERVER", srv_short),
            ("PARAMS", active_info.get("params") or "—"),
            ("FORMAT", active_info.get("quant") or "—"),
            ("IMAGES", "supported" if vision else ("not supported" if vision is False else "unknown")),
        ]
        st.markdown(
            "".join(f'<div class="mi-row"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in spec_rows),
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown('<div class="pop-title">Runtime & Context</div>', unsafe_allow_html=True)
        num_ctx = st.selectbox(
            "Context window",
            options=CONTEXT_SIZES,
            index=1,
            format_func=lambda n: f"{n:,} tokens",
        )
        num_threads = st.selectbox(
            "CPU threads",
            options=list(range(1, CPU_CORES + 1)),
            index=DEFAULT_THREADS - 1,
            format_func=lambda t: f"{t} / {CPU_CORES} cores",
        )

        st.divider()
        st.markdown('<div class="pop-title">Prompt & History</div>', unsafe_allow_html=True)
        st.toggle(
            "💾 Save chats on this computer",
            value=True,
            key="save_history",
            help=f"Stored in {DATA_DIR}",
        )
        system_prompt = st.text_area(
            "System prompt",
            value="You are a helpful AI assistant running in a local sandbox.",
            height=110,
        )


# --- CENTER: VOICE HUB + CHAT HISTORY ---
center = st.container(key="center")
with center:
    voice_prompt = None
    if st.session_state.voice_mode:
        st.markdown(
            '<div class="voice-hub">'
            '<div class="voice-badge">● HANDS-FREE VOICE ACTIVE</div>'
            '<div class="voice-hub-title">Just talk</div>'
            f'<div class="voice-hub-sub">Speaking with <b>{esc(active)}</b> ({esc(tts_voice)}). Responses play back automatically.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        utterance = vad_listener(
            active=True,
            ack=st.session_state.get("vad_ack"),
            key="vad_turn",
            default=None,
        )
        if utterance and utterance.get("id") != st.session_state.get("last_vad_id"):
            st.session_state.last_vad_id = utterance["id"]
            st.session_state.vad_ack = utterance["id"]  # tells the browser we took it, so it listens again
            with st.spinner("Transcribing..."):
                spoken = transcribe_bytes(base64.b64decode(utterance["wav"]))
            if spoken:
                voice_prompt = spoken
            else:
                st.rerun()  # nothing usable: rerun so the browser starts listening again

    if not st.session_state.messages and not st.session_state.voice_mode:
        st.markdown(
            f'<div class="empty-hero">'
            f'<div class="empty-title">What can I help with?</div>'
            f'<div class="empty-sub">Running {esc(active)} locally on {esc(srv_short)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    for i, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            render_user(i, message["content"], message.get("attachments"), message.get("images"))
        else:
            render_assistant(
                i,
                message["content"],
                message.get("model", active),
                message.get("stats"),
                voice=tts_voice,
            )


# --- INPUT BAR ---
prompt = voice_prompt
uploads = []
chat_params = inspect.signature(st.chat_input).parameters
supports_audio_input = "accept_audio" in chat_params
supports_file_input = "accept_file" in chat_params

chat_kwargs = {}
if supports_audio_input:
    chat_kwargs.update(accept_audio=True, audio_sample_rate=16000)
if supports_file_input:
    chat_kwargs.update(accept_file="multiple", file_type=UPLOAD_EXTS)

if not prompt:
    if chat_kwargs:
        submission = st.chat_input("Ask anything...", **chat_kwargs)
        if submission:
            if isinstance(submission, str):
                prompt = submission
            else:
                prompt = field(submission, "text")
                uploads = list(field(submission, "files") or [])
                recording = field(submission, "audio")
                if not prompt and recording is not None:
                    with st.spinner("Transcribing..."):
                        prompt = transcribe(recording)
                    if not prompt:
                        st.warning("I couldn't hear anything in that recording.")
    else:
        prompt = st.chat_input("Ask anything...")

if not supports_file_input:
    if "uploader_n" not in st.session_state:
        st.session_state.uploader_n = 0
    with st.popover("📎"):
        fallback_files = st.file_uploader(
            "Attach files, photos or audio",
            type=UPLOAD_EXTS,
            accept_multiple_files=True,
            key=f"uploader-{st.session_state.uploader_n}",
        )
    uploads = list(fallback_files or [])

if not supports_audio_input and not st.session_state.voice_mode:
    with st.popover("🎤"):
        recording = st.audio_input("Record a message", label_visibility="collapsed")
    if recording is not None:
        audio_id = hash(recording.getvalue())
        if audio_id != st.session_state.last_audio_id:
            st.session_state.last_audio_id = audio_id
            with st.spinner("Transcribing..."):
                spoken_text = transcribe(recording)
            if spoken_text:
                prompt = spoken_text
            else:
                st.warning("I couldn't hear anything in that recording.")


# --- CORE LOGIC ---
if prompt or uploads:
    idx = len(st.session_state.messages)
    text = prompt or ""
    attachments, images, extra_text, upload_errors = [], [], "", []
    if uploads:
        with center, st.spinner("Reading attachments..."):
            attachments, images, extra_text, upload_errors = process_uploads(uploads, num_ctx)
        if not supports_file_input:
            st.session_state.uploader_n += 1

    if not text and not attachments and not images:
        with center:
            for err in upload_errors:
                st.warning(f"Couldn't read {err}")
        st.stop()

    model_text = text or "Please take a look at what I attached."
    if extra_text:
        model_text = f"{model_text}\n\n{extra_text}"
    vision_ok = has_vision(active, ollama_server.current_url) is not False
    if images and not vision_ok:
        model_text += f"\n\n[{len(images)} image(s) were attached, but this model can't view images.]"

    st.session_state.messages.append({
        "role": "user",
        "content": text,
        "model_content": model_text,
        "attachments": attachments,
        "images": images,
    })

    with center:
        render_user(idx, text, attachments, images)
        for err in upload_errors:
            st.warning(f"Couldn't read {err}")
        if images and not vision_ok:
            st.warning(
                f"{active} can't view images, so the photo was not sent. "
                "Pick a vision model (for example llama3.2-vision, gemma3 or qwen2.5vl) from Manage Models."
            )

        arow = st.container(key=f"arow-{idx + 1}")
        with arow:
            st.markdown(f'<div class="lbl-ai">{model_label(active)}</div>', unsafe_allow_html=True)
            note_slot = st.empty()
            response_placeholder = st.empty()
            stats_placeholder = st.empty()

        full_response = ""
        try:
            unloaded, was_loaded = unload_other_models(active)
            if unloaded:
                st.toast(f"Unloaded {', '.join(unloaded)} to free memory")
            if not was_loaded:
                response_placeholder.caption(
                    f"Loading {active}... the first reply after switching models is slower."
                )

            history, dropped = build_history(st.session_state.messages, vision_ok, num_ctx)
            notes = []
            if not was_loaded:
                warn = ram_warning(active, active_info.get("size", 0))
                if warn:
                    notes.append(("warning", warn))
            if dropped:
                notes.append(("caption", f"{dropped} older message(s) were left out to fit the context window."))
            if notes:
                with note_slot.container():
                    for kind, msg in notes:
                        getattr(st, kind)(msg)

            effective_sys_prompt = system_prompt
            if st.session_state.voice_mode:
                effective_sys_prompt += (
                    " You are currently in live Voice Mode. Keep your answers conversational, "
                    "concise, and easy to follow when read aloud. Avoid heavy markdown tables or long raw URLs."
                )

            chat_messages = [{"role": "system", "content": effective_sys_prompt}] + history
            client = get_ollama_client()
            gen_start = time.monotonic()
            voice_on = bool(st.session_state.voice_mode)
            use_harness = bool(st.session_state.get("harness_on")) and extras.model_has_tools(client, active)

            if use_harness:
                # Tool loop: the model may read files or run commands before it answers
                with arow:
                    tool_status = st.status("Working with tools…", expanded=True)

                def on_step(kind, text):
                    tool_status.write(f"🔧 {text}")

                full_response = extras.run_agent(
                    client, active, chat_messages,
                    allow_shell=bool(st.session_state.get("harness_shell")),
                    num_ctx=num_ctx, on_step=on_step,
                )
                tool_status.update(label="Used tools", state="complete", expanded=False)
                response_placeholder.markdown(full_response)
                gen_stats = None
                if voice_on and full_response.strip():
                    speak_text_now(full_response, tts_voice)
            else:
                stream = client.chat(
                    model=active,
                    messages=chat_messages,
                    stream=True,
                    options={"num_ctx": num_ctx, "num_thread": num_threads},
                )
                last_ui = 0.0
                final_chunk = None
                pending_speech = ""
                for chunk in stream:
                    final_chunk = chunk
                    msg_obj = field(chunk, "message")
                    piece = field(msg_obj, "content") if msg_obj else ""
                    if piece:
                        full_response += piece
                        if voice_on:
                            # Speak each finished sentence while the rest is still generating
                            pending_speech += piece
                            ready, pending_speech = extras.split_speakable(pending_speech)
                            for sentence in ready:
                                speak_text_now(sentence, tts_voice)
                    now = time.monotonic()
                    if now - last_ui >= STREAM_UI_INTERVAL:
                        response_placeholder.markdown(full_response + "▌")
                        last_ui = now
                if voice_on and pending_speech.strip():
                    speak_text_now(pending_speech, tts_voice)

                elapsed_sec = time.monotonic() - gen_start
                response_placeholder.markdown(full_response)
                gen_stats = extract_gen_stats(final_chunk, elapsed_sec, active)
                badge_html = render_stats_badge(gen_stats)
                if badge_html:
                    stats_placeholder.markdown(badge_html, unsafe_allow_html=True)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "model": active,
                    "stats": gen_stats,
                }
            )
        except Exception as e:
            with arow:
                st.error(f"Error connecting to Ollama ({ollama_server.current_url}): {e}")
                if images:
                    st.caption("If this model can't handle images, pick a vision model such as llama3.2-vision or gemma3.")

        save_chat()
        st.rerun()
