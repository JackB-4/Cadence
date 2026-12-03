"""Auto-detect Quaver & osu! (stable + lazer) installs on Windows and perform one-click mapset imports."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _is_process_running(exe_names: set[str]) -> bool:
    if sys.platform != "win32":
        return False
    try:
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        out = subprocess.check_output(
            ["tasklist", "/FO", "CSV", "/NH"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            startupinfo=si,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        low = {n.lower() for n in exe_names}
        for line in out.splitlines():
            if not line:
                continue
            name = line.split(",")[0].strip('"').lower()
            if name in low:
                return True
    except Exception:
        pass
    return False


def _steam_library_roots() -> list[Path]:
    roots: list[Path] = []
    candidates: list[Path] = [
        Path(r"C:\Program Files (x86)\Steam"),
        Path(r"C:\Program Files\Steam"),
    ]
    if sys.platform == "win32":
        try:
            import winreg
            for hive, sub in [
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam"),
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
            ]:
                try:
                    with winreg.OpenKey(hive, sub) as k:
                        for val_name in ("InstallPath", "SteamPath"):
                            try:
                                p_str, _ = winreg.QueryValueEx(k, val_name)
                                if p_str:
                                    candidates.append(Path(p_str))
                            except OSError:
                                pass
                except OSError:
                    pass
        except Exception:
            pass

    seen: set[str] = set()
    for c in candidates:
        try:
            rc = c.resolve()
        except Exception:
            continue
        if rc.exists() and str(rc).lower() not in seen:
            seen.add(str(rc).lower())
            roots.append(rc)
            vdf = rc / "steamapps" / "libraryfolders.vdf"
            if vdf.exists():
                try:
                    txt = vdf.read_text(encoding="utf-8", errors="ignore")
                    for m in re.finditer(r'"path"\s+"([^"]+)"', txt):
                        lp = Path(m.group(1).replace("\\\\", "\\"))
                        if lp.exists() and str(lp).lower() not in seen:
                            seen.add(str(lp).lower())
                            roots.append(lp)
                except Exception:
                    pass
    return roots


def detect_quaver() -> dict[str, Any]:
    for root in _steam_library_roots():
        qdir = root / "steamapps" / "common" / "Quaver"
        if (qdir / "Quaver.exe").exists() or (qdir / "Songs").exists():
            return {
                "installed": True,
                "dir": str(qdir),
                "exe": str(qdir / "Quaver.exe") if (qdir / "Quaver.exe").exists() else "",
                "downloads_dir": str(qdir / "Data" / "Downloads"),
                "songs_dir": str(qdir / "Songs"),
                "running": _is_process_running({"Quaver.exe"}),
            }
    return {"installed": False, "dir": "", "exe": "", "downloads_dir": "", "songs_dir": "", "running": False}


def detect_osu() -> dict[str, Any]:
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    roaming_app = Path(os.environ.get("APPDATA", ""))

    # 1. Check osu!lazer (Velopack / AppData install)
    lazer_exe = local_app / "osulazer" / "current" / "osu!.exe"
    lazer_data = roaming_app / "osu"
    lazer_found = lazer_exe.exists()

    # 2. Check osu!stable
    stable_candidates = [
        local_app / "osu!",
        Path(r"C:\osu!"),
        Path(r"D:\osu!"),
    ]
    if sys.platform == "win32":
        try:
            import winreg
            for sub in (r"osu!\shell\open\command", r"osulazer\shell\open\command", r"Applications\osu!.exe\shell\open\command"):
                try:
                    with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, sub) as k:
                        cmd, _ = winreg.QueryValueEx(k, "")
                        m = re.search(r'"([^"]+osu!\.exe)"', cmd, re.IGNORECASE)
                        if m:
                            p = Path(m.group(1))
                            if p.exists():
                                if "osulazer" in str(p).lower():
                                    lazer_exe = p
                                    lazer_found = True
                                else:
                                    stable_candidates.insert(0, p.parent)
                except OSError:
                    pass
        except Exception:
            pass

    stable_dir = None
    for sc in stable_candidates:
        if sc.exists() and ((sc / "osu!.exe").exists() or (sc / "Songs").exists()):
            stable_dir = sc
            break

    running = _is_process_running({"osu!.exe"})
    if lazer_found:
        return {
            "installed": True,
            "variant": "osu!lazer",
            "exe": str(lazer_exe),
            "songs_dir": str(stable_dir / "Songs") if stable_dir else "",
            "data_dir": str(lazer_data) if lazer_data.exists() else "",
            "stable_dir": str(stable_dir) if stable_dir else "",
            "running": running,
        }
    if stable_dir is not None:
        return {
            "installed": True,
            "variant": "osu!stable",
            "exe": str(stable_dir / "osu!.exe") if (stable_dir / "osu!.exe").exists() else "",
            "songs_dir": str(stable_dir / "Songs"),
            "data_dir": str(stable_dir),
            "stable_dir": str(stable_dir),
            "running": running,
        }
    return {"installed": False, "variant": "", "exe": "", "songs_dir": "", "data_dir": "", "stable_dir": "", "running": False}


def detect_installed_games() -> dict[str, Any]:
    return {"quaver": detect_quaver(), "osu": detect_osu()}


def import_to_quaver(qp_path: Path) -> dict[str, Any]:
    """Import a .qp map/mapset directly into Quaver (auto-copy to Data/Downloads + live IPC if running)."""
    qp_path = Path(qp_path).resolve()
    if not qp_path.exists():
        raise FileNotFoundError(f"Package not found: {qp_path}")
    info = detect_quaver()
    if not info["installed"]:
        return {
            "ok": False,
            "message": "Quaver installation was not auto-detected. Download the .qp file and drag it into Quaver.",
            "detected": info,
        }

    dl_dir = Path(info["downloads_dir"])
    dl_dir.mkdir(parents=True, exist_ok=True)
    dst = dl_dir / qp_path.name
    shutil.copy2(qp_path, dst)

    triggered_live = False
    if info["running"] and info["exe"] and Path(info["exe"]).exists():
        try:
            subprocess.Popen([info["exe"], str(dst)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            triggered_live = True
        except Exception:
            pass

    if triggered_live:
        msg = f"Imported directly into running Quaver ({qp_path.name})!"
    else:
        msg = f"Queued in Quaver ({dst.name}) — Quaver will import it automatically when opened!"
    return {"ok": True, "message": msg, "dest": str(dst), "live": triggered_live}


def import_to_osu(osz_path: Path) -> dict[str, Any]:
    """Import an .osz map/mapset directly into osu!lazer or osu!stable."""
    osz_path = Path(osz_path).resolve()
    if not osz_path.exists():
        raise FileNotFoundError(f"Package not found: {osz_path}")
    info = detect_osu()
    if not info["installed"]:
        return {
            "ok": False,
            "message": "osu! installation was not auto-detected. Download the .osz file and open it in osu!.",
            "detected": info,
        }

    variant = info["variant"]
    if variant == "osu!lazer" and info["exe"] and Path(info["exe"]).exists():
        # osu!lazer natively imports .osz passed on CLI (forwards via IPC if already open, or launches & imports)
        subprocess.Popen([info["exe"], str(osz_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {
            "ok": True,
            "variant": variant,
            "message": f"Sent {osz_path.name} directly to osu!lazer for instant import!",
            "dest": str(osz_path),
        }

    # osu!stable: copy directly into Songs\ and also notify running osu!.exe if open
    songs_dir = Path(info["songs_dir"])
    songs_dir.mkdir(parents=True, exist_ok=True)
    dst = songs_dir / osz_path.name
    shutil.copy2(osz_path, dst)
    if info["running"] and info["exe"] and Path(info["exe"]).exists():
        try:
            subprocess.Popen([info["exe"], str(dst)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
    return {
        "ok": True,
        "variant": variant,
        "message": f"Copied {dst.name} into osu!stable Songs folder (press F5 in osu! if already open)!",
        "dest": str(dst),
    }
