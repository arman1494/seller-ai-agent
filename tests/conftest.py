import pytest

from seller_ai.config import Settings
from seller_ai.graph import SellerService


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, mode="offline", home=tmp_path)


@pytest.fixture
def service(settings):
    return SellerService(settings)
