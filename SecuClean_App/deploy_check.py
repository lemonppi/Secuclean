"""설치 환경 점검. 모델 파일을 역직렬화하지 않는다."""
import hashlib
import importlib
import importlib.metadata as md
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARK = ROOT / '.venv' / 'secuclean-ready.txt'
PACKAGES = {'numpy': 'numpy', 'pandas': 'pandas', 'scikit-learn': 'sklearn', 'streamlit': 'streamlit',
            'altair': 'altair', 'pyarrow': 'pyarrow', 'threadpoolctl': 'threadpoolctl', 'joblib': 'joblib',
            'xgboost': 'xgboost', 'lightgbm': 'lightgbm', 'catboost': 'catboost'}
FILES = ['app.py'] + [f'sc/{m}.py' for m in ['data', 'capture', 'prep', 'select', 'models', 'evaluate', 'bench',
                                              'recommend', 'leakage', 'detector', 'report', 'ui']]


def fingerprint():
    return hashlib.sha256((ROOT / 'requirements.txt').read_bytes()).hexdigest()


def main():
    print('Python:', sys.version, 'bits:', struct.calcsize('P') * 8)
    good = sys.version_info[:2] >= (3, 11) and struct.calcsize('P') == 8
    for dist, module in PACKAGES.items():
        try:
            version = md.version(dist)
            importlib.import_module(module)
            print(dist, version)
        except Exception as exc:
            print('ERROR:', dist, repr(exc))
            good = False
    for f in FILES:
        ok = (ROOT / f).is_file()
        print(f, 'OK' if ok else 'MISSING')
        good &= ok
    if '--ready' in sys.argv:
        good &= MARK.is_file() and MARK.read_text().strip() == fingerprint()
    if '--mark' in sys.argv and good:
        MARK.write_text(fingerprint(), encoding='ascii')
    print('Environment:', 'OK' if good else 'FAILED')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
