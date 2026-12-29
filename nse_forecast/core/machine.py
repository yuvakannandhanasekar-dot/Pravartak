"""What the app runs on, and how much memory it uses. Only this computer is asked, and nothing that names the user or the computer is read."""
from __future__ import annotations
import ctypes, json, os, platform, shutil, subprocess, sys, threading, time, urllib.request
from functools import lru_cache
from importlib import metadata
from core import data, qwen

GB = 1024 ** 3
PACKAGES = ("streamlit", "pandas", "numpy", "scipy", "statsmodels", "lightgbm", "chromadb", "yfinance", "anthropic", "pyarrow")


def _nvidia(fields: str) -> list[list[str]]:
    """One list of values per NVIDIA graphics card, or nothing without one."""
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [[x.strip() for x in line.split(",")] for line in r.stdout.splitlines() if line.strip()] if r.returncode == 0 else []
    except (OSError, subprocess.SubprocessError): return []


def _registry(path: str, name: str) -> str | None:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k: return str(winreg.QueryValueEx(k, name)[0]).strip()
    except (ImportError, OSError): return None


def _ollama(path: str) -> dict:
    try:
        with urllib.request.urlopen(qwen.BASE + path, timeout=2) as r: return json.load(r)
    except (OSError, ValueError): return {}


@lru_cache(1)
def hardware() -> list[tuple]:
    """(item, value, unit) for the parts of this computer. They do not change while the app runs."""
    cpu, bios = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", r"HARDWARE\DESCRIPTION\System\BIOS"
    out = [("Computer maker", _registry(bios, "SystemManufacturer"), ""), ("Computer model", _registry(bios, "SystemProductName"), ""), ("Processor", _registry(cpu, "ProcessorNameString") or platform.processor(), ""),
           ("Processor base speed", _registry(cpu, "~MHz"), "MHz"), ("Logical processors", os.cpu_count(), ""), ("Architecture", platform.machine(), ""), ("Memory installed and usable", _round(system_memory()[0]), "GB")]
    display = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    chips = [_registry(rf"{display}\{i:04d}", "DriverDesc") for i in range(8)]; out += [(f"Graphics chip {n}", g, "") for n, g in enumerate(dict.fromkeys(filter(None, chips)), 1)]
    for name, total, driver in _nvidia("name,memory.total,driver_version"): out += [("Graphics card for the AI models", name, ""), ("Graphics memory installed", total, "MB"), ("Graphics driver", driver, "")]
    return [x for x in out if x[1] not in (None, "")]


@lru_cache(1)
def software() -> list[tuple]:
    out = [("Operating system", f"{platform.system()} {platform.release()}", ""), ("Operating system build", platform.version(), ""), ("Python", platform.python_version(), ""), ("Python build", "64-bit" if sys.maxsize > 2 ** 32 else "32-bit", "")]
    for p in PACKAGES:
        try: out.append((f"Package {p}", metadata.version(p), ""))
        except metadata.PackageNotFoundError: pass
    return out


def models(names: list[str]) -> list[tuple]:
    """Ollama's version, and the size and form of the models used."""
    out = [("Ollama", v, "")] if (v := _ollama("/api/version").get("version")) else []
    for m in _ollama("/api/tags").get("models", []):
        if m.get("name") not in names: continue
        d = m.get("details") or {}; n = m["name"]
        out += [(f"{n}: parameters", d.get("parameter_size"), ""), (f"{n}: compression", d.get("quantization_level"), ""), (f"{n}: file size", _round(m.get("size")), "GB"), (f"{n}: file format", d.get("format"), ""), (f"{n}: model family", d.get("family"), ""),
                (f"{n}: longest text it was built for", d.get("context_length"), "tokens"), (f"{n}: numbers per embedding", d.get("embedding_length") if "embedding" in (m.get("capabilities") or []) else None, ""), (f"{n}: version id", (m.get("digest") or "")[:12], "")]
    return [x for x in out if x[1] not in (None, "")]


def _round(b) -> float | None: return None if b is None else round(b / GB, 2)


def system_memory() -> tuple[int | None, int | None]:
    """(all, available) memory of the computer, in bytes."""
    if os.name == "nt":
        class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("total", "free", "ptotal", "pfree", "vtotal", "vfree", "ext")]
        m = M(); m.n = ctypes.sizeof(m); return (m.total, m.free) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else (None, None)
    try: page = os.sysconf("SC_PAGE_SIZE"); return page * os.sysconf("SC_PHYS_PAGES"), page * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError, AttributeError): return None, None


def app_memory() -> tuple[int | None, int | None]:
    """(now, highest since the app started) memory held by this app, in bytes."""
    if os.name == "nt":
        from ctypes import wintypes as w
        class C(ctypes.Structure): _fields_ = [("n", w.DWORD), ("faults", w.DWORD)] + [(x, ctypes.c_size_t) for x in ("peak", "now", "a", "b", "c", "d", "e", "f")]
        c = C(); c.n = ctypes.sizeof(c); k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = w.HANDLE; f = k.K32GetProcessMemoryInfo; f.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
        return (c.now, c.peak) if f(k.GetCurrentProcess(), ctypes.byref(c), c.n) else (None, None)
    try:
        import resource
        with open("/proc/self/statm") as s: now = int(s.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return now, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except (ImportError, OSError): return None, None


def _snapshot() -> dict:
    all_, free = system_memory(); now, top = app_memory(); g = _nvidia("memory.used,utilization.gpu,temperature.gpu")
    n = lambda x: round(float(x)) if x.replace(".", "", 1).isdigit() else None
    return {"app": _round(now), "app_top": _round(top), "used": _round(all_ - free) if all_ else None, "free": _round(free), "gpu": n(g[0][0]) if g else None, "gpu_busy": n(g[0][1]) if g else None, "gpu_heat": n(g[0][2]) if g else None}


class Watch:
    """Memory before, during (every 2 seconds) and after a question. Use it as `with Watch() as w:`, then w.rows()."""

    def __enter__(self):
        self.all = [_snapshot()]; self.cpu = time.process_time(); self.began = time.perf_counter(); self.stop = threading.Event(); self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start(); return self

    def _run(self):
        while not self.stop.wait(2): self.all.append(_snapshot())

    def __exit__(self, *a):
        self.cpu = time.process_time() - self.cpu; self.took = time.perf_counter() - self.began; self.stop.set(); self.thread.join(6); self.all.append(_snapshot()); self.held = _ollama("/api/ps").get("models", []); return False

    def rows(self) -> list[tuple]:
        a, b = self.all[0], self.all[-1]; top = lambda k: max((s[k] for s in self.all if s[k] is not None), default=None); low = min((s["free"] for s in self.all if s["free"] is not None), default=None)
        out = [("App memory before", a["app"], "GB"), ("App memory after", b["app"], "GB"), ("App memory, highest since the app started", b["app_top"], "GB"), ("Computer memory in use before", a["used"], "GB"), ("Computer memory in use after", b["used"], "GB"), ("Computer memory in use, highest seen", top("used"), "GB"), ("Computer memory free, lowest seen", low, "GB"),
               ("Graphics memory in use before", a["gpu"], "MB"), ("Graphics memory in use after", b["gpu"], "MB"), ("Graphics memory in use, highest seen", top("gpu"), "MB"), ("Graphics card load, highest seen", top("gpu_busy"), "%"), ("Graphics card temperature, highest seen", top("gpu_heat"), "°C"),
               ("Processor time used by the app", round(self.cpu, 2), "seconds"), ("Times memory was read", len(self.all), "")]
        for m in self.held:
            size, on = m.get("size") or 0, m.get("size_vram") or 0
            out += [(f"{m['name']}: memory held by the model", _round(size), "GB"), (f"{m['name']}: part on the graphics card", round(100 * on / size) if size else None, "%"), (f"{m['name']}: text length it was loaded for", m.get("context_length"), "tokens")]
        try: d = shutil.disk_usage(data.DATA); out += [("Disk space free", _round(d.free), "GB"), ("Disk size", _round(d.total), "GB")]
        except OSError: pass
        return [x for x in out if x[1] is not None]
