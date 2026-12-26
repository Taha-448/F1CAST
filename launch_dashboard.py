"""Start a local dashboard server or reopen the existing session."""
import ctypes
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs" / "dashboard.log"
URL = "http://127.0.0.1:8561/f1cast/"


def healthy():
    try:
        with urlopen(URL + "_stcore/health", timeout=1) as response:
            return response.read(32).strip() == b"ok"
    except OSError:
        return False


def launch():
    LOG.parent.mkdir(exist_ok=True)
    if not healthy():
        interpreter = Path(sys.executable).with_name("python.exe")
        with LOG.open("ab") as log:
            process = subprocess.Popen(
                [str(interpreter), "-m", "streamlit", "run", "dashboard.py",
                 "--server.address=127.0.0.1", "--server.port=8561",
                 "--server.baseUrlPath=f1cast", "--server.headless=true"],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        for _ in range(90):
            if healthy():
                break
            if process.poll() is not None:
                raise RuntimeError("The dashboard server stopped before it was ready.")
            time.sleep(.5)
        else:
            raise TimeoutError("The dashboard did not respond within 45 seconds.")
    if not webbrowser.open(URL):
        raise RuntimeError(f"Open {URL} in a web browser.")


if __name__ == "__main__":
    try:
        launch()
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(0, f"{exc}\n\nCheck {LOG}", "F1CAST", 16)
        raise

