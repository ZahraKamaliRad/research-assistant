"""Install the optional English OCR data for the local library."""
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / ".runtime"


def download(url, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == expected:
                return
    print("Downloading", target.name, flush=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        file = Path(temp) / "download"
        with urlopen(url, timeout=90) as response, file.open("wb") as out:
            while block := response.read(1024 * 1024):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {target.name}")
        file.replace(target)


def install():
    download("https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata",
             ROOT / "tessdata/eng.traineddata",
             "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2")
    print("English OCR is ready.")


if __name__ == "__main__":
    install()
