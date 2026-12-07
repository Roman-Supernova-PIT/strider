"""Released STRIDER models, and the folder they are downloaded to.

Each released model is a package file with a download address, a sha256 and a size in bytes (`MODELS`); `fetch`
downloads it on first use and checks it.
"""

import os
from importlib.resources import files
from pathlib import Path

import pooch

__all__ = ["MODELS", "DEFAULT_MODEL", "TEST_MODEL", "model_dir", "model_path", "cached", "fetch", "name_of"]

# one entry per released package, which states its own format
MODELS: dict[str, dict[str, str | int]] = {
    "strider-15class": {
        "url": "https://github.com/Roman-Supernova-PIT/strider/releases/download/0.5.0/strider-15class-0.5.tar.gz",
        "sha256": "66dd6c6c35b0cd112ada640165ac07441d37d57104b7988a0b50443ed46ec90d",
        "size": 137962705,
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
    ``strider-15class-0.5``); ``package`` itself if it is not a released model or the test model."""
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

    Raises
    ------
    FileNotFoundError
        If the model file is not at its download address (HTTP 404); the message says how to place it by hand.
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
    try:
        found = pooch.retrieve(entry["url"], known_hash=f"sha256:{entry['sha256']}", fname=path.name, path=path.parent)
    except OSError as error:  # requests' HTTPError is an OSError
        if getattr(getattr(error, "response", None), "status_code", None) != 404:
            raise
        raise FileNotFoundError(
            f"the model file is not at {entry['url']}: its release may not be published yet, or this STRIDER names a "
            f"version that does not exist. To place the model by hand, copy {path.name} into {path.parent} (the "
            "folder STRIDER_MODEL_DIR names, or ~/.cache/strider)"
        ) from None
    return Path(found)
