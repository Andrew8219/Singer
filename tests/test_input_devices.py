"""Microphone choice: listing and resolving input devices (no hardware)."""

from singer.audio.input import list_input_devices, resolve_input_device


class _FakeSD:
    class default:
        hostapi = 0

    @staticmethod
    def query_hostapis(i):
        return {"name": "MME", "devices": [0, 1, 2, 3]}

    @staticmethod
    def query_devices(i):
        return [
            {"name": "Microsoft Sound Mapper - Input", "max_input_channels": 2},
            {"name": "Микрофон (Fifine K669 Microph", "max_input_channels": 1},
            {"name": "Динамики (Realtek)", "max_input_channels": 0},
            {"name": "Line In (Focusrite USB)", "max_input_channels": 2},
        ][i]


def test_lists_only_capture_devices_of_the_default_api():
    assert list_input_devices(_FakeSD) == [
        (0, "Microsoft Sound Mapper - Input"),
        (1, "Микрофон (Fifine K669 Microph"),
        (3, "Line In (Focusrite USB)"),
    ]


def test_broken_sounddevice_gives_empty_list():
    class Broken:
        class default:
            hostapi = 0

        @staticmethod
        def query_hostapis(i):
            raise OSError("no PortAudio")

    assert list_input_devices(Broken) == []


def test_resolve_by_name_with_truncation_and_fallback():
    devs = list_input_devices(_FakeSD)
    assert resolve_input_device("Line In (Focusrite USB)", devs) == 3
    assert resolve_input_device("Микрофон (Fifine K669 Microphone)", devs) == 1   # MME cut it
    assert resolve_input_device("Unplugged mic", devs) is None
    assert resolve_input_device(None, devs) is None
