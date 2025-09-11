import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv


def load_environment_vars() -> List[Path]:
    """Load .env from reliable locations with override so .env wins over system env.

    Search order (first existing paths are loaded; later loads can refine values):
    1) Current working directory/.env
    2) backend/.env (directory of this file)
    3) Project root/.env (parent of backend)

    Returns the list of .env paths that were actually loaded, in the order loaded.
    """
    loaded_paths: List[Path] = []

    backend_dir = Path(__file__).resolve().parent
    project_root = backend_dir.parent
    cwd = Path.cwd()

    candidates = [
        cwd / ".env",
        backend_dir / ".env",
        project_root / ".env",
    ]

    # Use override=True so values from .env replace any pre-existing OS env vars
    for path in candidates:
        if path.exists():
            load_dotenv(str(path), override=True)
            loaded_paths.append(path)

    return loaded_paths
