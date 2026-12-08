"""Extras for Local Sandbox: note taker, agent harness and streaming voice queue.

Everything here runs locally. Nothing is sent anywhere except to the Ollama server you already use.
"""
import base64
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
NOTE_CHUNK_SECONDS = 30          # how often the live transcript grows
MAX_TOOL_STEPS = 8               # agent loop budget per reply
MAX_TOOL_OUTPUT = 8000           # characters a tool result may add to the context

DATA_DIR = Path(os.environ.get("LLM_SANDBOX_DATA", Path.home() / ".local" / "share" / "local-llm-sandbox"))
NOTES_DIR = DATA_DIR / "notes"


def _get(obj, name, default=None):
    """Read a field from a dict or an object (ollama returns either, depending on version)."""
    try:
        return obj[name]
    except Exception:
        return getattr(obj, name, default)


def _content(resp):
    msg = _get(resp, "message")
    return _get(msg, "content") or ""


# ---------------------------------------------------------------------------
# NOTE TAKER (Granola-style): capture mic + system audio, transcribe in 30 s chunks,
# then write structured notes with the local model.
# ---------------------------------------------------------------------------
def make_transcriber(model):
    """Wrap a faster-whisper model in a plain function that takes float32 16 kHz audio."""
    def run(samples):
        segments, _ = model.transcribe(samples)
        return " ".join(seg.text.strip() for seg in segments).strip()
    return run


def pulse_sources():
    """Return (mic, monitor) for PulseAudio or PipeWire. The monitor is what the speakers play."""
    if not shutil.which("pactl"):
        return None, None
    try:
        mic = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=3).stdout.strip()
        sink = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return None, None
    return (mic or None), (f"{sink}.monitor" if sink else None)


class NoteRecorder:
    """Records in a background thread and keeps a timestamped transcript as it goes."""

    def __init__(self, transcribe):
        self.transcribe = transcribe
        self.segments = []            # [{"t": seconds, "text": str}]
        self.sources = []
        self.started = None
        self.ended = None
        self.error = None
        self._proc = None
        self._thread = None
        self._lock = threading.Lock()

    @property
    def running(self):
        return self._proc is not None and self.ended is None

    def elapsed(self):
        if self.started is None:
            return 0.0
        return (self.ended or time.monotonic()) - self.started

    def start(self):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Note taking needs ffmpeg (Fedora: sudo dnf install ffmpeg-free).")
        mic, monitor = pulse_sources()
        if not mic:
            raise RuntimeError("No microphone found. Is PulseAudio or PipeWire running?")
        args = [ffmpeg, "-v", "error", "-f", "pulse", "-i", mic]
        self.sources = [mic]
        if monitor:
            # Mix the microphone (you) with the system output (everyone else on the call)
            args += ["-f", "pulse", "-i", monitor,
                     "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0[a]",
                     "-map", "[a]"]
            self.sources.append(monitor)
        args += ["-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"]
        self._proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.started = time.monotonic()
        self._thread = threading.Thread(target=self._reader, daemon=True, name="note-reader")
        self._thread.start()
        return self.sources

    def stop(self):
        if self._proc is None or self.ended is not None:
            return
        self._proc.terminate()
        if self._thread:
            self._thread.join(timeout=120)
        self.ended = time.monotonic()

    def transcript_text(self):
        with self._lock:
            return "\n".join(f"[{int(s['t']) // 60:02d}:{int(s['t']) % 60:02d}] {s['text']}" for s in self.segments)

    def _add(self, offset, pcm_bytes):
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < SAMPLE_RATE or float(np.abs(samples).max()) < 0.01:
            return  # silence: whisper invents text for quiet audio, so skip it
        try:
            text = self.transcribe(samples)
        except Exception as e:
            self.error = str(e)
            return
        if text:
            with self._lock:
                self.segments.append({"t": offset, "text": text})

    def _reader(self):
        chunk_bytes = SAMPLE_RATE * 2 * NOTE_CHUNK_SECONDS
        buf, done = bytearray(), 0.0
        out = self._proc.stdout
        while True:
            data = out.read(4096)
            if not data:
                break  # ffmpeg exited (stop was pressed)
            buf.extend(data)
            while len(buf) >= chunk_bytes:
                self._add(done, bytes(buf[:chunk_bytes]))
                del buf[:chunk_bytes]
                done += NOTE_CHUNK_SECONDS
        if len(buf) > SAMPLE_RATE * 2:  # keep the last partial chunk if it is over a second
            self._add(done, bytes(buf))

    def to_dict(self):
        return {
            "transcript": self.transcript_text(),
            "seconds": round(self.elapsed()),
            "sources": self.sources,
            "error": self.error,
        }


def generate_notes(client, model, transcript, num_ctx):
    budget = int(num_ctx * 2.5 * 0.6)
    text = transcript if len(transcript) <= budget else transcript[-budget:]
    resp = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": (
                "You turn meeting transcripts into clear notes in Markdown. Use these sections when they apply: "
                "Summary, Key points, Decisions, Action items (with owner if the transcript names one), "
                "Open questions. Use only facts from the transcript, and say so if it is too short or unclear.")},
            {"role": "user", "content": text},
        ],
        stream=False,
        options={"num_ctx": num_ctx},
    )
    return _content(resp).strip()


def save_note(title, notes_md, transcript, seconds):
    NOTES_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    nid = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    data = {
        "id": nid, "title": title or "Untitled meeting", "created": datetime.now().isoformat(timespec="seconds"),
        "seconds": seconds, "notes": notes_md, "transcript": transcript,
    }
    path = NOTES_DIR / f"{nid}.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.chmod(path, 0o600)
    return data


def list_notes():
    if not NOTES_DIR.exists():
        return []
    items = []
    for p in NOTES_DIR.glob("*.json"):
        try:
            items.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return sorted(items, key=lambda d: d.get("created", ""), reverse=True)


def delete_note(nid):
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", nid or ""):
        (NOTES_DIR / f"{nid}.json").unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# AGENT HARNESS: lets a tool-capable model (Hermes, Qwen, Llama 3.1+ and similar via Ollama)
# read files, list folders and, if you allow it, run shell commands in a loop.
# ---------------------------------------------------------------------------
def model_has_tools(client, model):
    try:
        caps = _get(client.show(model), "capabilities") or []
        return "tools" in caps
    except Exception:
        return False


def tool_specs(allow_shell):
    specs = [
        {"type": "function", "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from this computer (first 20000 characters).",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        }},
        {"type": "function", "function": {
            "name": "list_dir",
            "description": "List the entries of a folder on this computer.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        }},
    ]
    if allow_shell:
        specs.append({"type": "function", "function": {
            "name": "run_shell",
            "description": "Run a bash command on this computer and return its output (60 second limit).",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        }})
    return specs


def run_tool(name, args, allow_shell):
    try:
        if name == "read_file":
            return Path(args["path"]).expanduser().read_text(encoding="utf-8", errors="replace")[:20000]
        if name == "list_dir":
            folder = Path(args.get("path") or ".").expanduser()
            return "\n".join(sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir()))[:5000]
        if name == "run_shell":
            if not allow_shell:
                return "Shell commands are turned off for this chat."
            proc = subprocess.run(["bash", "-lc", args["command"]], capture_output=True, text=True, timeout=60)
            output = (proc.stdout + proc.stderr)[-MAX_TOOL_OUTPUT:]
            return output or f"(no output, exit code {proc.returncode})"
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error: {e}"


def run_agent(client, model, messages, allow_shell, num_ctx, on_step=lambda kind, text: None):
    """Loop: ask the model, run any tool calls it makes, feed results back, until it answers."""
    specs = tool_specs(allow_shell)
    convo = list(messages)
    options = {"num_ctx": num_ctx}
    for _ in range(MAX_TOOL_STEPS):
        resp = client.chat(model=model, messages=convo, tools=specs, stream=False, options=options)
        msg = _get(resp, "message")
        content = _get(msg, "content") or ""
        calls = _get(msg, "tool_calls") or []
        if not calls:
            return content
        convo.append({"role": "assistant", "content": content, "tool_calls": [
            {"function": {"name": _get(_get(c, "function"), "name"), "arguments": _get(_get(c, "function"), "arguments") or {}}}
            for c in calls
        ]})
        for c in calls:
            fn = _get(c, "function")
            name = _get(fn, "name")
            args = _get(fn, "arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            on_step("tool", f"{name}({json.dumps(args, ensure_ascii=False)[:200]})")
            result = run_tool(name, args, allow_shell)
            convo.append({"role": "tool", "content": result[:MAX_TOOL_OUTPUT], "name": name})
    # Out of steps: ask for a final answer without tools
    convo.append({"role": "user", "content": "Stop using tools and give your final answer now."})
    resp = client.chat(model=model, messages=convo, stream=False, options=options)
    return _content(resp)


# ---------------------------------------------------------------------------
# VOICE: stream replies as sentences, queue them for playback, and stop when you talk.
# ---------------------------------------------------------------------------
def split_speakable(text):
    """Split streamed text into sentences that are ready to speak. Returns (ready, leftover)."""
    if text.count("```") % 2:  # inside an open code block: wait for it to close
        return [], text
    text = re.sub(r"```.*?```", " Code block omitted. ", text, flags=re.S)  # never read code aloud
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    if len(parts) < 2:
        return [], text
    ready = [p.strip() for p in parts[:-1] if p.strip()]
    return ready, parts[-1]


QUEUE_INSTALLER = """
(function () {
  if (window.__sbQueueReady) { return; }
  window.__sbQueueReady = true;
  var queue = [], playing = false;
  var a = document.createElement("audio");
  document.body.appendChild(a);
  var btn = document.createElement("button");
  btn.textContent = "\\u23F9  Stop voice";
  btn.style.cssText = "display:none;position:fixed;right:24px;bottom:100px;z-index:1000002;" +
    "padding:9px 16px;border-radius:999px;border:1px solid #a78bfa;background:#161616;color:#ededed;" +
    "font:600 13px system-ui,sans-serif;cursor:pointer;box-shadow:0 4px 18px rgba(0,0,0,.55);";
  document.body.appendChild(btn);
  function setUi() { btn.style.display = playing ? "block" : "none"; }
  function next() {
    if (!queue.length) { playing = false; setUi(); return; }
    playing = true; setUi();
    a.src = queue.shift();
    var p = a.play();
    if (p && p.catch) { p.catch(function () { next(); }); }
  }
  function stopAll() {
    queue.length = 0; a.pause(); a.removeAttribute("src"); playing = false; setUi();
  }
  a.addEventListener("ended", next);
  a.addEventListener("error", function () { if (playing) { next(); } });
  btn.addEventListener("click", stopAll);
  window.__sbEnqueue = function (src) { queue.push(src); if (!playing) { next(); } };
  window.__sbStopAll = stopAll;
  window.__sbIsPlaying = function () { return playing; };
  // Barge-in: sustained loud input from the microphone while we are talking stops playback.
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
      var AC = window.AudioContext || window.webkitAudioContext;
      var ctx = new AC();
      var analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      ctx.createMediaStreamSource(stream).connect(analyser);
      var buf = new Float32Array(analyser.fftSize), loud = 0;
      setInterval(function () {
        if (!playing) { loud = 0; return; }
        analyser.getFloatTimeDomainData(buf);
        var s = 0;
        for (var i = 0; i < buf.length; i++) { s += buf[i] * buf[i]; }
        loud = Math.sqrt(s / buf.length) > 0.06 ? loud + 50 : 0;
        if (loud >= 300) { loud = 0; stopAll(); }
      }, 50);
    }).catch(function () {});
  }
})();
"""


def queue_html(wav_bytes=None, stop=False):
    """HTML for components.html that installs the player once and then queues one clip (or stops)."""
    if stop:
        call = "if (W.__sbStopAll) { W.__sbStopAll(); }"
    else:
        src = "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode()
        call = f"W.__sbEnqueue({json.dumps(src)});"
    installer = json.dumps(QUEUE_INSTALLER)
    return (
        "<script>(function () {"
        "var W; try { W = window.parent; void W.document; } catch (e) { W = null; }"
        "if (!W) { return; }"
        "if (!W.__sbQueueReady) {"
        "  var el = W.document.createElement('script');"
        f"  el.textContent = {installer};"
        "  W.document.head.appendChild(el);"
        "}"
        f"{call}"
        "})();</script>"
    )
