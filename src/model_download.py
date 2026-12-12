"""Download the B1b checkpoint without committing a >100 MB binary to GitHub."""

from hashlib import sha256
from pathlib import Path
import os

FILE_ID = "1wFlgQmS8qwqlPXopZRvxHiSiMeSGj17r"
EXPECTED_SHA256 = "e4360c1c2936f49ebd9a67d8f580800cc0c9ec8aa8bf9806e064d994c52eb084"
RELATIVE_PATH = Path("DeepLabV3Plus_ResNet50") / "model.pth"


def _checksum(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_deeplab_checkpoint(model_dir):
    """Best-effort download at startup; never prevent the existing app from starting.

    Drive must allow downloads by the user/runtime running this application.
    Set DEEPLAB_AUTO_DOWNLOAD=0 to disable. Existing local files are not changed.
    """
    target = Path(model_dir) / RELATIVE_PATH
    if target.is_file():
        if _checksum(target) != EXPECTED_SHA256:
            print('DeepLabV3+ checkpoint checksum mismatch; replace the local file.', flush=True)
            return None
        return target
    if os.environ.get("DEEPLAB_AUTO_DOWNLOAD", "1").lower() in {"0", "false", "no"}:
        return None

    temporary = target.with_suffix(".pth.part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        import gdown

        print("Downloading DeepLabV3+ ResNet50 checkpoint from Google Drive...", flush=True)
        saved = gdown.download(id=FILE_ID, output=str(temporary), quiet=False)
        if not saved or not temporary.is_file():
            raise RuntimeError("Google Drive download returned no file")
        if _checksum(temporary) != EXPECTED_SHA256:
            raise ValueError("Checkpoint SHA256 mismatch; refusing to load it")
        temporary.replace(target)
        print(f"DeepLabV3+ checkpoint ready: {target}", flush=True)
        return target
    except Exception as exc:
        print(
            f"DeepLabV3+ download unavailable: {type(exc).__name__}: {exc}. "
            f"Manually download https://drive.google.com/file/d/{FILE_ID}/view "
            f"to {target} and click Quét lại.",
            flush=True,
        )
        return None
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
