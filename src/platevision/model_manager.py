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

    def upstream(self, profile, trust_first_download=False):
        """Resolve experimental GitHub releases. Trust GitHub digests on first use."""
        if profile not in ("nano", "balanced", "accurate"):
            raise ValueError("Unknown model profile")
        folder = self.root/profile
        manifests = [folder/"detector.json", folder/"ocr.json"]
        if all(p.exists() for p in manifests):
            return manifests
        if not self.download:
            raise FileNotFoundError(f"Run platevision models download {profile}")
        import yaml
        folder.mkdir(parents=True, exist_ok=True)
        size = dict(nano=384, balanced=512, accurate=640)[profile]
        ocr = "cct_" + ("s" if profile=="accurate" else "xs") + "_v1_global"
        with lock(folder/"install.lock"):
            for path, repo, tag, stem in zip(manifests, ["open-image-models","fast-plate-ocr"],
                                              ["assets","arg-plates"],
                                              [f"yolo-v9-t-{size}-license-plates-end2end",ocr]):
                api = f"https://api.github.com/repos/ankandrew/{repo}/releases/tags/{tag}"
                with urlopen(api, timeout=20) as response:
                    assets = {a["name"]:a for a in json.load(response)["assets"]}

                def get_asset(name):
                    a = assets[name]
                    pins = {
                        "cct_s_v1_global.onnx":"5c95b3231fff415b05cb48a3a39fab7c009364c2ee441bef092e0162ab75ea74",
                        "cct_xs_v1_global.onnx":"c1ae2ae031b10f8ab7ed6e3cdaf8d9c753477e299dbad3579c8f705a7d882134",
                        ocr+"_plate_config.yaml":"8ade332ef026520a3360a7c154cc10be664bee25482f3997bce34a7007b4786e",
                    }
                    sha = pins.get(name) or (a.get("digest") or "").removeprefix("sha256:")
                    if not sha:
                        if not trust_first_download:
                            raise ValueError("No upstream digest. Review source before --trust-first-download")
                        url = a["browser_download_url"]
                        if not url.startswith("https://github.com/ankandrew/"):
                            raise ValueError("Unexpected release host")
                        with urlopen(url,timeout=30) as response:
                            data = response.read(a["size"]+1)
                        if len(data)!=a["size"]:
                            raise ValueError("Incomplete asset")
                        sha = hashlib.sha256(data).hexdigest()
                        target = self.root/sha/name
                        target.parent.mkdir(parents=True,exist_ok=True)
                        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as fp:
                            fp.write(data)
                        Path(fp.name).replace(target)
                    self.fetch(a["browser_download_url"], name, sha)
                    return a["browser_download_url"], sha

                url, sha = get_asset(stem+".onnx")
                cfg = dict(file=stem+".onnx", source=url, sha256=sha, schema=1, version=tag,
                           license="unverified", input=None, outputs=None, color="RGB",
                           size=[size,size], layout="NCHW", decoder="end2end", scale=1/255,
                           format="xyxy", alphabet="")
                if stem == ocr:
                    name = stem+"_plate_config.yaml"
                    _, pin = get_asset(name)
                    meta = yaml.safe_load((self.root/pin/name).read_bytes())
                    cfg.update(size=[meta["img_width"],meta["img_height"]], layout="NHWC",
                               color="RGB" if meta.get("image_color_mode")=="rgb" else "GRAY",
                               decoder="fixed", alphabet=meta["alphabet"], pad=meta["pad_char"],
                               scale=1, format="probabilities", keep=meta.get("keep_aspect_ratio",False))
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(cfg, indent=2))
                tmp.replace(path)
        return manifests
