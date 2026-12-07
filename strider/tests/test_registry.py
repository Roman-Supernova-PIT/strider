from pathlib import Path

import pooch
import pytest

from strider import registry


def test_model_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("STRIDER_MODEL_DIR", raising=False)
    assert registry.model_dir() == Path.home() / ".cache" / "strider"
    monkeypatch.setenv("STRIDER_MODEL_DIR", str(tmp_path))
    assert registry.model_path("m") == tmp_path / "m.tar.gz"
    monkeypatch.setenv("STRIDER_MODEL_DIR", "~/models")
    assert registry.model_dir() == Path.home() / "models"


def test_unknown_model(monkeypatch):
    monkeypatch.setattr(registry, "MODELS", {"m": {"url": "", "sha256": ""}})
    with pytest.raises(ValueError, match="unknown model 'no-such-model'; released models: m"):
        registry.fetch("no-such-model")


def test_fetch_checks_hash_and_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("STRIDER_MODEL_DIR", str(tmp_path))
    monkeypatch.setitem(registry.MODELS, "m", {"url": "https://example.org/m.tar.gz", "sha256": "ab" * 32})
    calls = []
    monkeypatch.setattr(pooch, "retrieve", lambda url, **kw: calls.append((url, kw)) or str(kw["path"] / kw["fname"]))
    assert registry.fetch("m") == tmp_path / "m.tar.gz"
    assert calls == [
        ("https://example.org/m.tar.gz", {"known_hash": "sha256:" + "ab" * 32, "fname": "m.tar.gz", "path": tmp_path})
    ]


def test_fetch_refuses_an_entry_without_a_full_sha256(monkeypatch):
    monkeypatch.setitem(registry.MODELS, "m", {"url": "https://example.org/m.tar.gz", "sha256": ""})
    with pytest.raises(ValueError, match="no full sha256"):
        registry.fetch("m")


def test_name_of_gives_the_name_a_model_loads_by():
    assert registry.name_of("strider-15class-0.5") == "strider-15class"
    assert registry.name_of("strider-15class-2.0") == "strider-15class-2.0"
    assert registry.name_of("strider-synthetic-test-2.0") == registry.TEST_MODEL
    assert registry.name_of("someone-else-2.0") == "someone-else-2.0"


def _http_error(status):
    import requests

    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} Client Error", response=response)


def test_a_model_file_not_at_its_address_says_how_to_place_it_by_hand(monkeypatch, tmp_path):
    monkeypatch.setenv("STRIDER_MODEL_DIR", str(tmp_path))
    monkeypatch.setitem(registry.MODELS, "m", {"url": "https://example.org/m-1.0.tar.gz", "sha256": "ab" * 32})

    def missing(url, **kw):
        raise _http_error(404)

    monkeypatch.setattr(pooch, "retrieve", missing)
    with pytest.raises(FileNotFoundError, match="not at https://example.org/m-1.0.tar.gz: its release") as found:
        registry.fetch("m")
    assert f"copy m-1.0.tar.gz into {tmp_path} (the folder STRIDER_MODEL_DIR names" in str(found.value)

    def failing(url, **kw):
        raise _http_error(503)

    monkeypatch.setattr(pooch, "retrieve", failing)
    with pytest.raises(OSError, match="503") as found:  # other failures as they are, for the network hint
        registry.fetch("m")
    assert not isinstance(found.value, FileNotFoundError)
