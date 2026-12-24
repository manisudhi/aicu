"""SUMO environment auto-detection and cross-platform binary/traci helpers."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def get_sumo_home() -> Path:
    """Auto-detect SUMO_HOME from installed eclipse-sumo package, env, or PATH."""
    try:
        import sumo  # type: ignore

        if hasattr(sumo, "SUMO_HOME"):
            p = Path(sumo.SUMO_HOME).resolve()
            if p.exists():
                os.environ["SUMO_HOME"] = str(p)
                return p
        p = Path(sumo.__file__).resolve().parent
        if p.exists():
            os.environ["SUMO_HOME"] = str(p)
            return p
    except ImportError:
        pass

    env_home = os.environ.get("SUMO_HOME")
    if env_home:
        p = Path(env_home).resolve()
        if p.exists():
            return p

    which_sumo = shutil.which("sumo")
    if which_sumo:
        p = Path(which_sumo).resolve().parent.parent
        os.environ["SUMO_HOME"] = str(p)
        return p

    raise RuntimeError(
        "Could not locate SUMO_HOME. Install eclipse-sumo via pip or set SUMO_HOME."
    )


def ensure_sumo_tools_on_path() -> Path:
    """Ensure SUMO_HOME is set and SUMO_HOME/tools is on sys.path."""
    sumo_home = get_sumo_home()
    tools_dir = sumo_home / "tools"
    if tools_dir.exists() and str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    return sumo_home


def get_binary(name: str) -> str:
    """Resolve a SUMO binary (e.g. 'netconvert', 'sumo', 'sumo-gui') cross-platform."""
    sumo_home = get_sumo_home()
    bin_dir = sumo_home / "bin"
    candidates = [name, f"{name}.exe"] if os.name == "nt" else [name]
    for cand in candidates:
        p = bin_dir / cand
        if p.exists():
            return str(p)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"SUMO binary '{name}' not found in {bin_dir} or PATH.")


def import_traci():
    """Import libsumo as traci, falling back to traci if libsumo is unavailable."""
    ensure_sumo_tools_on_path()
    try:
        import libsumo as traci  # type: ignore

        return traci, "libsumo"
    except (ImportError, OSError):
        import traci  # type: ignore

        return traci, "traci"


if __name__ == "__main__":
    home = ensure_sumo_tools_on_path()
    print(f"SUMO_HOME: {home}")
    print(f"netconvert: {get_binary('netconvert')}")
    print(f"sumo: {get_binary('sumo')}")
    _, backend = import_traci()
    print(f"TraCI backend: {backend}")
