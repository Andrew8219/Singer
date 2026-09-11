"""Выбор host API для вывода звука.

Задержка вывода на целевой машине была 392 мс при `latency="low"` и
blocksize 512 — то есть сама просьба о низкой задержке ничего не решала.
Причина в том, что PortAudio на Windows по умолчанию идёт через MME, где
сотни миллисекунд — норма. Те же колонки доступны через WASAPI и WDM-KS,
где та же просьба даёт 10–30 мс. Решает host API, а не подсказка latency.

Эти тесты фиксируют порядок предпочтения и, что важнее, поведение при
отказе: молчащая песня хуже медленной, поэтому неудача на предпочтённом
устройстве обязана приводить к откату на устройство по умолчанию.
"""

from __future__ import annotations

import pytest

from singer.audio.player import AudioPlayer


MME = {"name": "MME", "default_output_device": 1}
DSOUND = {"name": "Windows DirectSound", "default_output_device": 5}
WASAPI = {"name": "Windows WASAPI", "default_output_device": 9}
WDMKS = {"name": "Windows WDM-KS", "default_output_device": 12}
ALSA = {"name": "ALSA", "default_output_device": 0}


class _FakeSd:
    def __init__(self, apis):
        self._apis = apis

    def query_hostapis(self):
        return self._apis


@pytest.mark.parametrize(
    ("apis", "expected_device", "expected_api_part"),
    [
        ([MME, DSOUND, WASAPI, WDMKS], 9, "WASAPI"),
        ([MME, WDMKS], 12, "WDM-KS"),
        ([MME, DSOUND], 5, "DirectSound"),
        ([MME], None, "default"),
        ([ALSA], None, "default"),
        ([], None, "default"),
    ],
)
def test_preference_order(apis, expected_device, expected_api_part):
    device, name = AudioPlayer._low_latency_output_device(_FakeSd(apis))
    assert device == expected_device
    assert expected_api_part.lower() in name.lower()


def test_wasapi_wins_over_wdmks_and_directsound():
    """Порядок именно такой, а не «любой из не-MME»."""
    device, name = AudioPlayer._low_latency_output_device(
        _FakeSd([WDMKS, DSOUND, WASAPI])
    )
    assert device == 9
    assert "WASAPI" in name


def test_mme_is_never_chosen_explicitly():
    """MME допустим только как устройство по умолчанию (device=None),
    но никогда не выбирается явно: именно он давал 392 мс."""
    for apis in ([MME], [MME, DSOUND], [MME, WASAPI]):
        device, _ = AudioPlayer._low_latency_output_device(_FakeSd(apis))
        assert device != MME["default_output_device"]


def test_host_api_without_output_device_is_skipped():
    """API без устройства вывода (-1) пропускается, а не выбирается."""
    broken_wasapi = {"name": "Windows WASAPI", "default_output_device": -1}
    device, name = AudioPlayer._low_latency_output_device(
        _FakeSd([MME, broken_wasapi, DSOUND])
    )
    assert device == 5
    assert "DirectSound" in name


def test_query_failure_falls_back_to_default():
    class _Boom:
        def query_hostapis(self):
            raise RuntimeError("portaudio not initialised")

    assert AudioPlayer._low_latency_output_device(_Boom()) == (None, "default")


# ---------------------------------------------------------------------------
# Откат при отказе предпочтённого устройства.
# ---------------------------------------------------------------------------


class _FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False

    def start(self):
        self.started = True


def _player() -> AudioPlayer:
    player = AudioPlayer()
    player.samplerate = 44100
    player.channels = 2
    return player


def test_preferred_device_is_used_when_it_opens():
    opened: list[object] = []

    class _Sd:
        def query_hostapis(self):
            return [MME, WASAPI]

        def OutputStream(self, **kwargs):  # noqa: N802 - mirrors sounddevice
            opened.append(kwargs["device"])
            return _FakeStream(**kwargs)

    stream = _player()._open_output_stream(_Sd(), callback=lambda *a: None)
    assert opened == [9]
    assert stream.started is True


def test_falls_back_to_default_when_preferred_device_refuses():
    """WASAPI в общем режиме отвергает частоту, не совпадающую с миксом
    устройства. Песня обязана заиграть — пусть и с большей задержкой."""
    opened: list[object] = []

    class _Sd:
        def query_hostapis(self):
            return [MME, WASAPI]

        def OutputStream(self, **kwargs):  # noqa: N802
            opened.append(kwargs["device"])
            if kwargs["device"] is not None:
                raise RuntimeError("Invalid sample rate")
            return _FakeStream(**kwargs)

    stream = _player()._open_output_stream(_Sd(), callback=lambda *a: None)
    assert opened == [9, None], "сначала предпочтённое, затем устройство по умолчанию"
    assert stream.started is True


def test_latency_hint_is_still_passed():
    """Подсказка latency не заменяет выбор host API, но и не теряется."""
    captured: dict = {}

    class _Sd:
        def query_hostapis(self):
            return [WASAPI]

        def OutputStream(self, **kwargs):  # noqa: N802
            captured.update(kwargs)
            return _FakeStream(**kwargs)

    player = _player()
    player.output_latency_requested = "low"
    player._open_output_stream(_Sd(), callback=lambda *a: None)
    assert captured["latency"] == "low"
    assert captured["blocksize"] == player.blocksize
