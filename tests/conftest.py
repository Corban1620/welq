import os
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: live RX 9070 XT / CUDA-RDNA4 integration test")


def pytest_collection_modifyitems(config, items):
    if os.environ.get('WELQ_RUN_GPU_TESTS') == '1':
        return
    skip_gpu = pytest.mark.skip(reason='gpu test: set WELQ_RUN_GPU_TESTS=1 to run')
    for item in items:
        if 'gpu' in item.keywords:
            item.add_marker(skip_gpu)
