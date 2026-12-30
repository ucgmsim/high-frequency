"""The README's examples run."""

import re
from pathlib import Path
from typing import Any


def test_the_readmes_examples_run() -> None:
    readme = Path(__file__).parents[1] / "README.md"
    blocks = re.findall(
        r"^```python\n(.*?)^```", readme.read_text(), re.MULTILINE | re.DOTALL
    )
    names: dict[str, Any] = {}
    exec("\n".join(blocks), names)  # noqa: S102
    assert names["record"].shape == (3, 4000)
