"""Released STRIDER models, and the folder they are downloaded to.

Each released model is a package file with a download address and a sha256 (`MODELS`); `fetch` downloads it on first
use and checks it.
"""

import os
from importlib.resources import files
from pathlib import Path

import pooch

__all__ = ["MODELS", "DEFAULT_MODEL", "TEST_MODEL", "model_dir", "model_path", "cached", "fetch", "name_of"]

# one entry per released package; the package itself states its format
MODELS: dict[str, dict[str, str]] = {
    "strider-15class": {
        "url": "https://github.com/Roman-Supernova-PIT/strider/releases/download/0.4.0/strider-15class-3.0.tar.gz",
        "sha256": "9412d5c163b3d6dccb32447e893fce957d152732db987537084778cdef26a6eb",
    },
}
DEFAULT_MODEL = "strider-15class"
# the bundled test model, whose results are placeholders
TEST_MODEL = "test"


def model_dir() -> Path:
    """Return the folder models are downloaded to: ``$STRIDER_MODEL_DIR``, or ``~/.cache/strider``."""
    return Path(os.environ.get("STRIDER_MODEL_DIR") or Path.home() / ".cache" / "strider").expanduser()


def model_path(name: str) -> Path:
    """Return the path the released model ``name`` is downloaded to, named with its version so releases never share
    a file."""
    entry = MODELS.get(name)
    return model_dir() / (entry["url"].rsplit("/", 1)[-1] if entry and entry.get("url") else f"{name}.tar.gz")


def cached(name: str) -> bool:
    """Return whether the released model ``name`` is downloaded in full, with the registry's sha256."""
    import hashlib

    path = model_path(name)
    if not path.is_file():
        return False
    with open(path, "rb") as package:
        return hashlib.file_digest(package, "sha256").hexdigest() == MODELS[name]["sha256"]


def name_of(package: str) -> str:
    """Return the name a model loads by, from its package's name and version (``strider-15class`` for
    ``strider-15class-3.0``); ``package`` itself if it is not a released model or the test model."""
    if fetch(TEST_MODEL).name == f"{package}.tar.gz":
        return TEST_MODEL
    return next((name for name, entry in MODELS.items() if entry["url"].endswith(f"/{package}.tar.gz")), package)


def fetch(name: str | None = None) -> Path:
    """Return the local path of a released model package, downloading it if needed.

    Parameters
    ----------
    name : str, optional
        A model name, as ``strider models`` lists them, or ``"test"`` for the bundled test model. If left out, the
        default model.

    Returns
    -------
    pathlib.Path
        The downloaded package.
    """
    if name == TEST_MODEL:
        return Path(str(files("strider") / "tests" / "data" / "strider-synthetic-test-2.0.tar.gz"))
    name = name or DEFAULT_MODEL
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; released models: {', '.join(MODELS)}")
    entry = MODELS[name]
    if len(entry.get("sha256", "")) != 64:
        raise ValueError(f"model {name!r} has no full sha256 in the registry, so it cannot be checked")
    path = model_path(name)
    return Path(pooch.retrieve(entry["url"], known_hash=f"sha256:{entry['sha256']}", fname=path.name, path=path.parent))
