"""Re-export utils.sampling_params."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
# 采样参数实现由顶层 utils 共享；改此处的导出路径不改变采样公式。
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils._loader import export_module  # noqa: E402

export_module(globals(), Path(__file__), "sampling_params", depth=2)
