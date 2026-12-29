from collections.abc import Iterator
from pathlib import Path

import pytest

from researcher.storage import Storage


@pytest.fixture
def storage(tmp_path: Path) -> Iterator[Storage]:
    with Storage(tmp_path / "library") as storage:
        yield storage
