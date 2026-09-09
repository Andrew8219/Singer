"""Shared pytest guards.

Rationale (do not remove without reading this):

``InputStream._open_stream`` calls ``sounddevice.InputStream(...).start()``,
which spawns a native PortAudio callback thread. If a unit test ever reaches
that path, the stream is started and — because the test has no teardown for
something it never meant to create — never stopped. The orphaned native
thread keeps calling back into Python objects the test has already dropped,
and the interpreter dies later, in an unrelated test, with:

    Windows fatal exception: access violation
    Current thread ... (most recent call first):
      <no Python frame>

That is exactly the crash that truncated the suite after task 7. The guard
below makes the whole class of bug impossible: no test may open a real audio
device unless it explicitly asks for the ``real_audio_device`` fixture.
"""

from __future__ import annotations

import pytest

from singer.audio.input import InputStream


@pytest.fixture(autouse=True)
def _no_real_audio_device(request, monkeypatch):
    if "real_audio_device" in request.fixturenames:
        return

    def _forbidden(self) -> None:
        raise AssertionError(
            "This test tried to open a real audio device via "
            "InputStream._open_stream(). Stub it out (see "
            "test_xrun_status_bumps_counter_and_escalates_blocksize) or "
            "request the 'real_audio_device' fixture."
        )

    monkeypatch.setattr(InputStream, "_open_stream", _forbidden)


@pytest.fixture
def real_audio_device():
    """Opt-in marker: this test is allowed to touch PortAudio.

    A test using this fixture MUST stop the stream in a try/finally.
    """
    return True
