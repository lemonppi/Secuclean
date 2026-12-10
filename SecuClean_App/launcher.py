"""SecuClean v2 실행기: 로컬 서버를 띄우고 준비되면 브라우저를 연다. 오류는 startup.log에 남긴다."""
import os
import sys
import runpy
import socket
import threading
import time
import traceback
import webbrowser
import multiprocessing
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
urlopen = build_opener(ProxyHandler({})).open


def available_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def wait_and_open(url, stop, timeout=120):
    deadline = time.monotonic() + timeout
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            with urlopen(url + '/_stcore/health', timeout=1) as response:
                ready = response.status == 200
        except OSError:
            ready = False
        if ready:
            print('Server ready: ' + url, flush=True)
            try:
                if not webbrowser.open(url):
                    print('Open the URL manually in your browser.', flush=True)
            except Exception:
                traceback.print_exc()
            return
        stop.wait(0.5)
    if not stop.is_set():
        print('Server did not become ready. See startup.log for details.', flush=True)


def main():
    root = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
    os.chdir(root)
    sys.path.insert(0, str(root))
    log_dir = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'SecuClean'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'startup.log'
    # Keep the console visible; also capture import and server errors in a file.
    class Tee:
        def __init__(self, console, log): self.console, self.log = console, log
        def write(self, s):
            if self.console is not None: self.console.write(s)
            self.log.write(s); self.log.flush(); return len(s)
        def flush(self):
            if self.console is not None: self.console.flush()
            self.log.flush()
        def __getattr__(self, key): return getattr(self.console or self.log, key)
    stop = threading.Event()
    original = sys.stdout, sys.stderr
    with log_path.open('w', encoding='utf-8', errors='replace') as log:
        sys.stdout, sys.stderr = Tee(original[0], log), Tee(original[1], log)
        try:
            print('SecuClean startup', time.ctime(), '\nRoot:', root, '\nLog:', log_path, flush=True)
            if not (root/'app.py').is_file(): raise FileNotFoundError(root/'app.py')
            from sc import bench, capture, data, detector, evaluate, leakage, models, prep, recommend, report, select, ui  # noqa: F401
            import altair  # noqa: F401
            import streamlit.web.cli
            port = available_port()
            url = f'http://127.0.0.1:{port}'
            print('Open manually if needed:', url, flush=True)
            threading.Thread(target=wait_and_open, args=(url, stop), daemon=True).start()
            sys.argv = ['streamlit', 'run', str(root/'app.py'), '--server.address=127.0.0.1', f'--server.port={port}', '--server.headless=true', '--server.fileWatcherType=none', '--browser.gatherUsageStats=false']
            streamlit.web.cli.main()
        except (Exception, SystemExit) as exc:
            if not isinstance(exc, SystemExit) or exc.code not in (0, None):
                traceback.print_exc()
                print('Startup failed. Log:', log_path, flush=True)
                raise
        finally:
            stop.set()
            sys.stdout, sys.stderr = original

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
