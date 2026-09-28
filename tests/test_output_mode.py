"""Headphones / speakers choice and the output device (2026-09-24).

Background (tasks.md, part 6): with the backing on the speakers the mic
hears mostly the music, and with the "плюс" version it hears the original
singer singing the right notes — the score can be inflated with somebody
else's voice.  These tests pin the classification of tracks, the warnings,
the remembered settings, and that the chosen output device is really used.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from singer.audio.player import AudioPlayer
from singer.ui import output_mode as om


@pytest.mark.parametrize("name,kind", [
    ("Unknown Artist - Martin_-_celyjj_mir_80132915 [Karaoke].mp3", om.MINUS),
    ("Martin_-_celyjj_mir_80132915 (плюс, с вокалом).mp3", om.PLUS),
    ("100 часов-Лоза текст минус.mp3", om.MINUS),   # pack: "текст минус" = minus
    ("100 часов-Лоза текст.mp3", om.PLUS),           # pack: "текст" = with vocal
    ("Кино - Кукушка.mp3", om.UNKNOWN),
    ("Руки Вверх ! - Когда мы были молодыми Минус.mp3", om.MINUS),
    (None, om.UNKNOWN),
])
def test_classify_track(name, kind):
    assert om.classify_track(name) == kind


def test_minus_sibling_of_a_plus_chart(tmp_path):
    minus = tmp_path / "Martin - Целый мир.txt"
    plus = tmp_path / "Martin - Целый мир (плюс).txt"
    minus.write_text("x", encoding="utf-8")
    plus.write_text("x", encoding="utf-8")
    assert om.minus_sibling(plus) == minus
    assert om.minus_sibling(minus) is None
    minus.unlink()
    assert om.minus_sibling(plus) is None
    assert om.minus_sibling(None) is None


def test_headphones_never_warn():
    for kind in (om.PLUS, om.MINUS, om.UNKNOWN):
        assert om.speakers_warning(om.HEADPHONES, kind) is None
        assert om.result_note(om.HEADPHONES, kind) is None


def test_speakers_warnings_are_graded():
    plus = om.speakers_warning(om.SPEAKERS, om.PLUS)
    minus = om.speakers_warning(om.SPEAKERS, om.MINUS)
    unknown = om.speakers_warning(om.SPEAKERS, om.UNKNOWN)
    assert "С ГОЛОСОМ" in plus and "завышенной" in plus
    assert "Минус" in minus and "С ГОЛОСОМ" not in minus
    assert unknown and unknown not in (plus, minus)
    assert "недостоверна" in om.result_note(om.SPEAKERS, om.PLUS)
    assert "приблизительная" in om.result_note(om.SPEAKERS, om.MINUS)


def test_settings_roundtrip_and_tolerance(tmp_path):
    path = tmp_path / "sub" / "settings.json"
    assert om.load_settings(path) == {}
    om.save_settings({"output_mode": om.SPEAKERS, "output_device": "Наушники (USB)"}, path)
    s = om.load_settings(path)
    assert om.output_mode(s) == om.SPEAKERS and s["output_device"] == "Наушники (USB)"
    path.write_text("{broken", encoding="utf-8")
    assert om.load_settings(path) == {}
    assert om.output_mode({"output_mode": "bluetooth?"}) is None


def test_module_is_qt_free():
    src = open(om.__file__, encoding="utf-8").read()
    assert "PySide6" not in src


# ---- the player uses the chosen device ------------------------------------

WASAPI = {"name": "Windows WASAPI", "default_output_device": 9, "devices": [7, 8, 9]}
MME = {"name": "MME", "default_output_device": 1, "devices": [1, 2]}
DEVICES = {
    1: {"name": "Speakers (MME)", "max_output_channels": 2, "default_samplerate": 44100.0},
    2: {"name": "Mic (MME)", "max_output_channels": 0, "default_samplerate": 44100.0},
    7: {"name": "Микрофон (USB)", "max_output_channels": 0, "default_samplerate": 48000.0},
    8: {"name": "Наушники (USB)", "max_output_channels": 2, "default_samplerate": 48000.0},
    9: {"name": "Динамики (Realtek)", "max_output_channels": 2, "default_samplerate": 48000.0},
}


class _CallbackStop(Exception):
    pass


def _fake_sd():
    mod = types.ModuleType("sounddevice")
    mod.CallbackStop = _CallbackStop
    mod.opened = []

    def query_devices(device=None, kind=None):
        return DEVICES[device if device is not None else 9]

    class OutputStream:
        def __init__(self, **kw):
            mod.opened.append(kw["device"])
            self.latency = 0.01

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    mod.query_hostapis = lambda: [MME, WASAPI]
    mod.query_devices = query_devices
    mod.OutputStream = OutputStream
    return mod


def test_list_output_devices_is_the_fast_api_outputs_only():
    assert AudioPlayer.list_output_devices(_fake_sd()) == [
        (8, "Наушники (USB)"), (9, "Динамики (Realtek)")]


def _loaded_player():
    from singer.audio.clock import PlaybackClock
    p = AudioPlayer()
    data = np.zeros((4800, 2), np.float32)
    p._data = p._source_data = data
    p.samplerate = p.source_samplerate = 48000
    p.channels = 2
    p._clock = PlaybackClock(48000)
    p._clock.reset(0.0)
    return p


def test_chosen_device_is_opened(monkeypatch):
    sd = _fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    p = _loaded_player()
    p.preferred_output_name = "Наушники (USB)"
    p.play()
    assert sd.opened == [8]


def test_missing_chosen_device_falls_back_to_default(monkeypatch):
    sd = _fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    p = _loaded_player()
    p.preferred_output_name = "Unplugged headphones"
    p.play()
    assert sd.opened == [9]


def test_no_choice_keeps_the_default(monkeypatch):
    sd = _fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    p = _loaded_player()
    p.play()
    assert sd.opened == [9]
