import shutil
from pathlib import Path

import pytest

from platefox import PlateRecognizer
from platefox.cli import main
from platefox.hub import PROFILES, catalog
from platefox.model_manager import ModelManager

SOURCE = Path("local/ua-models-v1")


def test_catalog_isolation():
    assert "views" not in catalog("ua-nano")["modern"]
    assert catalog("ua-balanced")["road"]["views"] == 5
    with pytest.raises(ValueError):
        catalog("../ua-auto")


def test_hub_offline_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "platefox.model_manager.urlopen",
        lambda *a, **kw: pytest.fail("Unexpected network"),
    )
    with pytest.raises(FileNotFoundError):
        ModelManager(tmp_path, offline=True, auto_download=True).install_profile(
            "ua-auto"
        )


@pytest.mark.skipif(not SOURCE.exists(), reason="Local model exports required")
def test_profiles_offline(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setattr(
        "platefox.model_manager.urlopen",
        lambda *a, **kw: pytest.fail("Unexpected network"),
    )
    manager = ModelManager(tmp_path, offline=True)
    for name in PROFILES:
        source = SOURCE
        files = [c["file"] for c in catalog(name).values()]
        if not all((SOURCE / f).exists() for f in files):
            # Profiles that mix releases: gather their files from all local release folders.
            source = tmp_path / "mixed"
            source.mkdir(exist_ok=True)
            for f in files:
                found = [p for p in SOURCE.parent.glob("ua-models-v*/" + f)]
                if not found:
                    pytest.skip("Local exports of every release required")
                shutil.copyfile(found[0], source / f)
        paths = manager.install_profile(name, source)
        assert set(paths) == set(PROFILES[name])
        with PlateRecognizer(
            model=name, offline=True, model_dir=tmp_path, device="cpu"
        ) as reader:
            assert reader.ocr.net.load()
    main(["models", "clear", "ua-balanced", "--model-dir", str(tmp_path)])
    main(["models", "verify", "ua-auto", "--model-dir", str(tmp_path)])
    cfg = catalog("ua-auto")["legacy"]
    path = tmp_path / cfg["sha256"] / cfg["file"]
    path.write_bytes(b"bad")
    with pytest.raises(FileNotFoundError):
        manager.install_profile("ua-auto")
    manager.install_profile("ua-1995", tmp_path / "mixed")
    manager.install_profile("ua-auto")


def test_pillow_rgb_and_bgr():
    from PIL import Image

    from platefox.preprocessing import read, read_bgr

    image = Image.new("RGBA", (12, 12), (10, 20, 30, 255))
    assert read(image).getpixel((0, 0)) == (10, 20, 30)
    pytest.importorskip("cv2")
    assert read_bgr(image)[0, 0].tolist() == [30, 20, 10]


def test_hub_fetch_integrity(tmp_path, monkeypatch):
    import hashlib
    import io

    data = b"test-content"
    cfg = {
        "schema": 1,
        "license": "test",
        "file": "reader.onnx",
        "bytes": len(data),
        "source": "https://example.org/reader.onnx",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    monkeypatch.setattr("platefox.hub.catalog", lambda name: {"modern": cfg})
    manager = ModelManager(tmp_path, auto_download=True)
    monkeypatch.setattr(
        "platefox.model_manager.urlopen", lambda *a, **kw: io.BytesIO(b"wrong")
    )
    with pytest.raises(ValueError, match="SHA256"):
        manager.install_profile("ua-balanced")
    monkeypatch.setattr(
        "platefox.model_manager.urlopen", lambda *a, **kw: io.BytesIO(data)
    )
    paths = manager.install_profile("ua-balanced")
    _, asset = manager.resolve(paths["modern"])
    asset.write_bytes(b"corrupt")
    manager.install_profile("ua-balanced")
    assert asset.read_bytes() == data
