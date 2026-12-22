"""Checks of the learning machinery on toy problems (LEARNING.md 6, check 1). They need the `train`
dependency group and are run by `just check1`, not by `just check`: a missing library is an error here,
never a skip. They read no recorded run and no game file."""

import pytest
import torch  # a missing library fails the collection of every test here

from learn import layout, ppo


@pytest.fixture(autouse=True)
def pinned():
    ppo.pin()
    torch.manual_seed(0)


@pytest.fixture
def schema():
    return layout.schema()


def pytest_sessionstart(session):
    from scripts.bench_model import cpu_name

    terminal = session.config.pluginmanager.get_plugin("terminalreporter")
    if terminal:
        terminal.write_line(f"CPU: {cpu_name()} | torch capability: {torch.backends.cpu.get_cpu_capability()}")
