"""Маленькие CPU-тензоры: многопоточность только добавляла бы накладные расходы."""

import torch


def pytest_sessionstart(session):
    torch.set_num_threads(1)
