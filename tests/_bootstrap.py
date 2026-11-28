"""测试引导：在隔离模式（python -I）下把项目根加入 sys.path。

约定用 ``python -I -m unittest`` 运行，因此不能依赖 PYTHONPATH 或 cwd 注入；
测试包自身把项目根登记到 sys.path，保证不受当前工作目录影响。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
