"""Shared configuration and helpers for ML_HCMUS.ipynb (RRG-Mamba on Colab T4/L4)."""

import os
import sys
import psutil

BASE_DIR = '/content/drive/MyDrive/Lab03_RRG_Mamba'
REPO_DIR = f'{BASE_DIR}/RRG-Mamba'
RUNS_DIR = f'{BASE_DIR}/runs'
DATA_DIR = '/content/data/iu_xray'
WHL_L4 = f'{BASE_DIR}/wheels_l4'
MODEL_MD5 = '2da4bed3935a40ee83010e96f49e5086'


def ensure_drive() -> None:
    """Mount Google Drive in Colab if not already mounted."""
    if not os.path.exists('/content/drive/MyDrive'):
        from google.colab import drive
        drive.mount('/content/drive')


def find_procs(*keywords: str) -> list[int]:
    """Return PIDs of running processes whose command line contains all keywords."""
    pids = []
    for p in psutil.process_iter(['pid', 'cmdline']):
        cmd = ' '.join(p.info['cmdline'] or [])
        if all(kw in cmd for kw in keywords):
            pids.append(p.info['pid'])
    return pids


def enter_repo(clear_prefixes=('models', 'modules', 'vit', 'swintrans')) -> None:
    """Chdir into RRG-Mamba, prepend to sys.path, and clear cached module imports."""
    os.chdir(REPO_DIR)
    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)
    if clear_prefixes:
        for k in [k for k in list(sys.modules) if k.startswith(clear_prefixes)]:
            del sys.modules[k]


class CheckReport:
    """Collects and prints formatted ✅/❌/⏭️ status checks."""

    def __init__(self, width: int = 44):
        self.rows = []
        self.skipped = []
        self.width = width

    def chk(self, name: str, ok: bool, info='') -> bool:
        self.rows.append((name, bool(ok), info))
        return bool(ok)

    def skip(self, name: str, reason: str) -> None:
        self.skipped.append((name, reason))

    def print_summary(self, ok_msg: str, err_fmt: str) -> None:
        print('\n' + '=' * 70)
        for n, ok, info in self.rows:
            print('✅' if ok else '❌', f'{n:{self.width}s}', info)
        for n, reason in self.skipped:
            print('⏭️', f'{n:{self.width}s}', reason)
        err_cnt = sum(not ok for _, ok, _ in self.rows)
        print('=' * 70, '\nKẾT LUẬN:', ok_msg if err_cnt == 0 else err_fmt.format(err_cnt))
