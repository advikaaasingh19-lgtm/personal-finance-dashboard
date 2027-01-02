import pytest

import finance_ai


@pytest.fixture(autouse=True)
def fresh_model_health():
    """Model health is remembered between questions; tests must not share it."""
    finance_ai.reset_model_health()
    yield
    finance_ai.reset_model_health()
