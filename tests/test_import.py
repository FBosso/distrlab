"""The base package imports without torch (design R1).

Run: uv run --project examples/basic pytest -q tests/test_import.py
"""

import subprocess
import sys

# a None entry in sys.modules makes `import torch` fail, as if it were not installed
CODE = "import sys; sys.modules['torch'] = None; import distrlab; import distrlab.cli.main, distrlab.cluster.add"


def test_import_without_torch():
    result = subprocess.run(
        [sys.executable, "-c", CODE], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
