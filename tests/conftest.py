from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def no_real_memory_llm():
    with patch("src.agents.memory.extract_preferences", return_value=[]):
        yield