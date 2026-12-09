"""Build causal-conv1d and mamba-ssm wheels specifically for NVIDIA L4 (sm_89)."""

import glob
import json
import os
import py_compile
import re
import shutil
import subprocess
import tarfile
import textwrap
import urllib.request

from scripts import BASE_DIR, WHL_L4, ensure_drive, find_procs

SRC_DIR = '/content/mamba_src_l4'
LOG_L4 = f'{WHL_L4}/build_mamba_l4.log'


def prepare_l4_sources() -> dict:
    """Download sdist from PyPI and patch setup.py for sm_89 and C++20."""
    shutil.rmtree(SRC_DIR, ignore_errors=True)
    os.makedirs(SRC_DIR, exist_ok=True)

    print('📥 Đang tải sdist từ PyPI...')
    for pkg in ['causal-conv1d', 'mamba-ssm']:
        info = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{pkg}/json'))
        ver = info['info']['version']
        sd = [u for u in info['urls'] if u['packagetype'] == 'sdist'][0]
        dst = f"{SRC_DIR}/{sd['filename']}"
        urllib.request.urlretrieve(sd['url'], dst)
        tarfile.open(dst).extractall(SRC_DIR, filter='data')
        print(f"  - Đã tải {pkg} {ver} ({sd['size'] / 1e6:.1f} MB)")

    pair = re.compile(r'\n([ \t]*)cc_flag\.append\("-gencode"\)\n[ \t]*cc_flag\.append\("arch=compute_(?!89\b)\d+[a-z]?,code=(?:sm|compute)_\d+[a-z]?"\)')
    dirs = {}
    for sp in sorted(glob.glob(f'{SRC_DIR}/*/setup.py')):
        s = open(sp).read()
        s2 = pair.sub(lambda m: f'\n{m.group(1)}pass', s)
        s2 = re.sub(r'(-std=|/std:)c\+\+17', r'\1c++20', s2)
        open(sp, 'w').write(s2)
        py_compile.compile(sp, doraise=True)
        d = os.path.dirname(sp)
        dirs[os.path.basename(d).split('-')[0]] = d
        archs = sorted(set(re.findall(r'arch=compute_\d+[a-z]?,code=\w+', s2)))
        print(f'✅ Đã vá {os.path.basename(d)}: arch còn lại: {archs}')
    return dirs


def start_l4_build() -> None:
    """Launch background compilation of causal-conv1d and mamba-ssm wheels for L4."""
    ensure_drive()

    dirs = {}
    for sp in glob.glob(f'{SRC_DIR}/*/setup.py'):
        d = os.path.dirname(sp)
        dirs[os.path.basename(d).split('-')[0]] = d
    assert 'causal_conv1d' in dirs and 'mamba_ssm' in dirs, 'Chưa có mã nguồn -> chạy prepare_l4_sources() trước!'

    subprocess.run('pip install -q ninja wheel packaging', shell=True, check=True)
    os.makedirs(WHL_L4, exist_ok=True)

    script_l4 = textwrap.dedent(f'''
        set -x; date
        export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS={os.cpu_count()} CAUSAL_CONV1D_FORCE_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE
        rm -rf /content/whl_tmp_l4; mkdir -p /content/whl_tmp_l4

        echo "--- Bắt đầu biên dịch causal-conv1d ---"
        pip wheel -v --no-build-isolation --no-deps {dirs["causal_conv1d"]} -w /content/whl_tmp_l4 || {{ echo EXIT=FAIL_causal; exit 1; }}
        pip install --no-deps /content/whl_tmp_l4/causal_conv1d-*.whl && cp /content/whl_tmp_l4/causal_conv1d-*.whl {WHL_L4}/
        date; echo "--- Đã xong causal-conv1d ---"

        echo "--- Bắt đầu biên dịch mamba-ssm ---"
        pip wheel -v --no-build-isolation --no-deps {dirs["mamba_ssm"]} -w /content/whl_tmp_l4 || {{ echo EXIT=FAIL_mamba; exit 1; }}
        pip install --no-deps /content/whl_tmp_l4/mamba_ssm-*.whl && cp /content/whl_tmp_l4/mamba_ssm-*.whl {WHL_L4}/
        [ -f {BASE_DIR}/requirements_colab.txt ] || pip freeze > {BASE_DIR}/requirements_colab.txt
        date; echo EXIT=OK
    ''')

    open(f'{WHL_L4}/build_mamba_l4.sh', 'w').write(script_l4)
    subprocess.Popen(f'nohup bash {WHL_L4}/build_mamba_l4.sh > {LOG_L4} 2>&1 &', shell=True)
    print('🚀 Đã kích hoạt tiến trình build nền cho L4!')
    print(f'📝 Log: {LOG_L4}')


def check_l4_build(tail_lines: int = 25) -> None:
    """Check L4 build progress, built wheels in Drive, and tail of build log."""
    ensure_drive()
    whls = sorted(glob.glob(f'{WHL_L4}/*.whl'))
    print(f'📦 Số wheel trong wheels_l4: {len(whls)}/2')
    for w in whls:
        print(f'   - {os.path.basename(w)} ({os.path.getsize(w) / 1e6:.2f} MB)')

    print('🔄 Trạng thái build:', 'ĐANG CHẠY nền' if find_procs('build_mamba_l4.sh') else 'ĐÃ DỪNG / CHƯA CHẠY')
    if os.path.exists(LOG_L4):
        print(f'\n--- {tail_lines} dòng cuối của build_mamba_l4.log ---')
        print(''.join(open(LOG_L4, encoding='utf-8', errors='replace').readlines()[-tail_lines:]))
    else:
        print('Chưa có file log:', LOG_L4)
