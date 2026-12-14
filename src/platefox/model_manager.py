import hashlib
import json
import os
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

BUILTIN = Path(__file__).parent/"models"


def digest(path):
    """Compute SHA256 in constant memory."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def lock(path):
    """Use an OS lock so crashes release the download mutex."""
    with path.open("a+b") as fp:
        if os.name == "nt":
            import msvcrt
            fp.seek(0)
            for _ in range(1200):
                try:
                    msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise TimeoutError("model lock")
        else:
            import fcntl
            fcntl.flock(fp, fcntl.LOCK_EX)
        yield


class ModelManager:
    """Load bundled, custom or explicitly authorized remote assets."""
    def __init__(self, directory=None, offline=False, auto_download=False):
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))
        if os.name == "nt":
            base = Path(os.environ.get("LOCALAPPDATA", base))
        elif sys.platform == "darwin":
            base = Path.home()/"Library/Caches"
        self.root = Path(directory) if directory else base/"platevision"
        self.download = auto_download and not offline

    def resolve(self, manifest):
        """Verify a JSON manifest and resolve a compatible model file."""
        manifest = Path(manifest)
        cfg = json.loads(manifest.read_text(encoding="utf8"))
        if cfg["schema"] != 1:
            raise ValueError("Unsupported manifest schema")
        name = cfg["file"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.onnx", name):
            raise ValueError("Invalid asset name")
        path = manifest.parent/name
        if cfg["source"].startswith("https://"):
            path = self.fetch(cfg["source"], name, cfg["sha256"])
        elif not path.is_file() or digest(path) != cfg["sha256"]:
            raise ValueError(f"Missing or corrupt model: {name}")
        return cfg, path

    def fetch(self, url, name, sha):
        """Atomically download an asset with a trusted SHA256 pin."""
        if not re.fullmatch("[0-9a-f]{64}", sha) or Path(name).name != name or name in ("", "..", "."):
            raise ValueError("Invalid cache key")
        path = self.root/sha/name
        if path.exists() and digest(path) == sha:
            return path
        if not self.download or not url.startswith("https://"):
            raise FileNotFoundError(f"Missing or damaged {name}. Download disabled")
        path.parent.mkdir(parents=True, exist_ok=True)
        with lock(path.with_suffix(".lock")):
            if path.exists() and digest(path) == sha:
                return path
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                tmp = Path(temp.name)
            try:
                with urlopen(url, timeout=30) as response, tmp.open("wb") as out:
                    for chunk in iter(lambda: response.read(1048576), b""):
                        out.write(chunk)
                if digest(tmp) != sha:
                    raise ValueError("SHA256 mismatch")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        return path

    def install_profile(self, profile, source_dir=None):
        """Install pinned weights from the cache, an offline directory or HTTPS."""
        from .hub import catalog
        configs=catalog(profile)
        folder=self.root/profile
        paths={}
        for role,cfg in configs.items():
            if source_dir is not None:
                self._import_file(Path(source_dir)/cfg["file"],cfg)
            if cfg["license"]=="LicenseRef-Pending" and self.download:
                cached=self.root/cfg["sha256"]/cfg["file"]
                if not cached.is_file() or digest(cached)!=cfg["sha256"]:
                    raise FileNotFoundError("Public weights pending. Use models download with --from-dir")
            self.fetch(cfg["source"],cfg["file"],cfg["sha256"])
            paths[role]=folder/(role+".json")
        folder.mkdir(parents=True,exist_ok=True)
        with lock(folder/"install.lock"):
            for role,path in paths.items():
                data=json.dumps(configs[role],indent=2).encode()
                if path.is_file() and path.read_bytes()==data:
                    continue
                with tempfile.NamedTemporaryFile(dir=folder,delete=False) as fp:
                    tmp=Path(fp.name)
                try:
                    tmp.write_bytes(data)
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        return paths

    def _import_file(self, source, cfg):
        from shutil import copyfile
        path=self.root/cfg["sha256"]/cfg["file"]
        if not source.is_file() or source.stat().st_size!=cfg["bytes"]:
            raise ValueError(f"Missing or invalid {source.name}")
        path.parent.mkdir(parents=True,exist_ok=True)
        with lock(path.with_suffix(".lock")):
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fp:
                tmp=Path(fp.name)
            try:
                copyfile(source,tmp)
                if digest(tmp)!=cfg["sha256"]:
                    raise ValueError("SHA256 mismatch")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    def upstream(self, profile, trust_first_download=False, *, detector_only=False):
        """Resolve pinned assets. The legacy trust flag cannot disable checks."""
        configs = profile_configs(profile)
        folder = self.root / profile
        paths = [folder / "detector.json", folder / "ocr.json"]
        if detector_only:
            paths, configs = paths[:1], configs[:1]
        payloads = [json.dumps(cfg, indent=2).encode() for cfg in configs]
        if all(p.is_file() and p.read_bytes() == data for p, data in zip(paths, payloads)):
            return paths
        for cfg in configs:
            self.fetch(cfg["source"], cfg["file"], cfg["sha256"])
        folder.mkdir(parents=True, exist_ok=True)
        with lock(folder / "install.lock"):
            for path, data in zip(paths, payloads):
                with tempfile.NamedTemporaryFile(dir=folder, delete=False) as fp:
                    tmp = Path(fp.name)
                try:
                    tmp.write_bytes(data)
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        return paths


# Exact assets from CPU integration run 48959236593.
DETECTORS = {
    "nano": (384, "888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8"),
    "balanced": (512, "746fdd358ec110418775d7c9d8d07910d48b1a21471f92bf4421f6510d6daade"),
    "accurate": (640, "c3c1026ca7d0585dd88084d68182dd897113712fa734ae1557ca70174440c076"),
}


def profile_configs(profile: str) -> tuple[dict, dict]:
    """Return the two ONNX contracts without a GitHub API call or YAML dependency."""
    if profile not in DETECTORS:
        raise ValueError("Unknown model profile")
    size, pin = DETECTORS[profile]
    detector = f"yolo-v9-t-{size}-license-plates-end2end.onnx"
    if profile == "accurate":
        ocr = "cct_s_v1_global.onnx"
        ocr_pin = "5c95b3231fff415b05cb48a3a39fab7c009364c2ee441bef092e0162ab75ea74"
    else:
        ocr = "cct_xs_v1_global.onnx"
        ocr_pin = "c1ae2ae031b10f8ab7ed6e3cdaf8d9c753477e299dbad3579c8f705a7d882134"
    base = "https://github.com/ankandrew/"
    common = {"schema": 1, "license": "unverified", "color": "RGB"}
    return (
        dict(**common, file=detector, sha256=pin, version="assets",
             source=base+"open-image-models/releases/download/assets/"+detector,
             input="images", outputs=["output0"], size=[size, size], layout="NCHW",
             decoder="end2end", scale=1/255, format="xyxy", alphabet=""),
        dict(**common, file=ocr, sha256=ocr_pin, version="arg-plates",
             source=base+"fast-plate-ocr/releases/download/arg-plates/"+ocr,
             input="input", outputs=["Identity:0"], size=[128, 64], layout="NHWC",
             decoder="fixed", scale=1, format="probabilities", keep=False,
             alphabet="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_", pad="_"),
    )
