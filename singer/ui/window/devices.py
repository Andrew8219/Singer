"""Output/input devices, headphones or speakers, calibration, difficulty level.

Part of MainWindow (split out of main_window.py, 2026-09-27): a mixin,
no state of its own; every attribute lives on the window.
"""

from __future__ import annotations

import logging

from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QMenu, QMessageBox

from singer.audio.player import AudioPlayer
from singer.scoring import levels
from singer.audio.input import list_input_devices, resolve_input_device
from singer.ui import output_mode as om

from singer.ui.window.support import _load_config_store
from singer.ui.calibration_wizard import CalibrationWizard, has_calibration_for

logger = logging.getLogger("singer.ui.main_window")


class DevicesMixin:

    def _toggle_output_mode(self) -> None:
        self._set_output_mode(om.HEADPHONES if self._output_mode == om.SPEAKERS
                              else om.SPEAKERS)

    def _track_kind(self) -> str:
        track = self.player.path.name if getattr(self.player, "path", None) is not None else None
        return om.classify_track(track or (self._chart_path.name if self._chart_path else None))

    # ---- microphone choice -------------------------------------------------

    def _input_devices(self) -> list[tuple[int, str]]:
        try:
            import sounddevice as sd
            return list_input_devices(sd)
        except Exception:
            return []

    def _selected_input(self) -> tuple[int | None, str | None]:
        """(device index or None = default, remembered name)."""
        name = self._settings.get("input_device") or None
        if not name:
            return None, None
        return resolve_input_device(name, self._input_devices()), name

    def _set_input_device(self, name: str | None) -> None:
        if self._live_session is not None:
            QMessageBox.information(self, "Микрофон",
                                    "Сменить микрофон можно после окончания исполнения.")
            return
        self._settings["input_device"] = name
        self._save_settings()
        self._update_mic_button()
        if getattr(self, "home", None) is not None:
            self._refresh_home_devices()
        self.status.setText(f"Микрофон: {name or 'по умолчанию'}")

    def _fill_input_menu(self, menu: QMenu) -> None:
        menu.clear()
        current = self._settings.get("input_device") or None
        group = QActionGroup(menu)
        group.setExclusive(True)
        for name in [None] + [n for _i, n in self._input_devices()]:
            act = QAction(name or "По умолчанию (системный)", menu, checkable=True)
            act.setChecked(name == current)
            act.triggered.connect(lambda _c=False, n=name: self._set_input_device(n))
            group.addAction(act)
            menu.addAction(act)

    def _update_mic_button(self) -> None:
        btn = getattr(self, "mic_button", None)
        if btn is None:
            return
        name = self._settings.get("input_device") or "по умолчанию"
        state = "вкл." if self._live_session is not None else "готов"
        btn.setText(f"🎤  Микрофон\n{state}")
        btn.setToolTip(f"Микрофон: {name}\nНажми, чтобы выбрать другой")

    # ---- output: headphones / speakers ---------------------------------

    def _save_settings(self) -> None:
        try:
            om.save_settings(self._settings, self._settings_path)
        except Exception as exc:  # a settings write must never break singing
            logger.warning("Could not save settings: %s", exc)

    def _set_output_mode(self, mode: str) -> None:
        self._output_mode = mode
        self._settings["output_mode"] = mode
        self._save_settings()
        for m, act in getattr(self, "_mode_actions", {}).items():
            act.setChecked(m == mode)
        if getattr(self, "home", None) is not None:
            self.home.set_output_mode(mode)
        self._update_mode_widgets()
        self.status.setText(
            "Вывод: наушники" if mode == om.HEADPHONES
            else "Вывод: колонки — для честной оценки лучше минус и тише")

    def _fill_device_menu(self) -> None:
        """Rebuild the device list each time (devices come and go)."""
        menu = self._device_menu
        menu.clear()
        try:
            import sounddevice as sd
            devices = AudioPlayer.list_output_devices(sd)
        except Exception:
            devices = []
        current = self.player.preferred_output_name
        group = QActionGroup(menu)
        group.setExclusive(True)
        for name in [None] + [n for _i, n in devices]:
            act = QAction(name or "По умолчанию", menu, checkable=True)
            act.setChecked(name == current)
            act.triggered.connect(lambda _c=False, n=name: self._set_output_device(n))
            group.addAction(act)
            menu.addAction(act)
        if not devices:
            menu.addAction(QAction("(список устройств недоступен)", menu, enabled=False))

    def _set_output_device(self, name: str | None) -> None:
        self.player.preferred_output_name = name
        self._settings["output_device"] = name
        self._save_settings()
        was_playing = self.player.is_playing
        if self.player.is_loaded:
            pos = self.player.position_ms()
            self._live_hold()
            self.player.pause()
            try:
                import sounddevice as sd
                self.player._match_device_rate(sd)  # new device, maybe new rate
            except Exception as exc:
                logger.warning("Device rate check failed: %s", exc)
            self.player.seek(pos)
            if was_playing:
                self.player.play()
                self._live_release()
        self.status.setText(f"Устройство вывода: {name or 'по умолчанию'}")
        if getattr(self, "home", None) is not None:
            self._refresh_home_devices()

    def _refresh_home_devices(self) -> None:
        try:
            import sounddevice as sd
            names = [n for _i, n in AudioPlayer.list_output_devices(sd)]
        except Exception:
            names = []
        self.home.set_devices(names, self.player.preferred_output_name)
        self.home.set_input_devices([n for _i, n in self._input_devices()],
                                    self._settings.get("input_device") or None)

    def _confirm_output_before_take(self) -> bool:
        """Ask headphones/speakers once; warn on speakers.  False = cancel."""
        if self._output_mode is None:
            box = QMessageBox(self)
            box.setWindowTitle("Как вы слушаете музыку?")
            box.setText(
                "Музыка из колонок попадает в микрофон и мешает оценке.\n"
                "Выбор запомнится, поменять можно в меню «Звук».")
            b_hp = box.addButton("Наушники", QMessageBox.ButtonRole.AcceptRole)
            b_sp = box.addButton("Колонки", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked is b_hp:
                self._set_output_mode(om.HEADPHONES)
            elif clicked is b_sp:
                self._set_output_mode(om.SPEAKERS)
            else:
                return False
        track = self.player.path.name if self.player.path is not None else None
        kind = om.classify_track(track)
        text = om.speakers_warning(self._output_mode, kind)
        if text is None:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Колонки")
        box.setText(text)
        b_go = box.addButton("Петь всё равно", QMessageBox.ButtonRole.AcceptRole)
        b_minus = None
        sibling = om.minus_sibling(self._chart_path) if kind == om.PLUS else None
        if sibling is not None:
            b_minus = box.addButton("Открыть минус", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if b_minus is not None and clicked is b_minus:
            self.load_chart(sibling)
            self.status.setText("Открыт минус. Нажмите «● Петь».")
            return False
        return clicked is b_go

    # ---- calibration wizard --------------------------------------------

    def _current_audio_params(self) -> tuple[int, int, int | str, str]:
        """(sr, blocksize, device_id, device_name) for the default / player
        device.

        We fall back to the config values when sounddevice is not reachable
        or has no open stream (the current window is just the chart viewer
        in task 3).  This keeps the menu action usable even before the
        microphone or player stream exists.
        """
        store = _load_config_store()
        audio_cfg = store.get("audio") or {}
        sr = int(audio_cfg.get("sample_rate", 48000))
        bs = int(audio_cfg.get("blocksize", 256))
        # Prefer the player stream's actual device/sample_rate if one is open
        # (it represents the configured output side).  Otherwise we fall back
        # to the sounddevice default input device queried lazily.
        device_id: int | str = 0
        device_name = "Default"
        try:
            import sounddevice as sd  # lazy -- not needed for UI unit tests

            if self.player is not None and getattr(self.player, "samplerate", 0) > 0:
                sr = int(self.player.samplerate)
            try:
                def_dev = sd.default.device
                if isinstance(def_dev, (tuple, list)) and len(def_dev) >= 1:
                    device_id = def_dev[0] if def_dev[0] != -1 else 0
                chosen, _name = self._selected_input()
                if chosen is not None:
                    device_id = chosen
                query = sd.query_devices(device_id)
                device_name = str(query.get("name", device_id)) if hasattr(query, "get") \
                    else str(getattr(query, "name", str(device_id)))
            except Exception:
                pass
        except Exception:
            pass
        return sr, bs, device_id, device_name

    def _offer_calibration_if_needed(self) -> None:
        """Req 5.5: prompt on first run / when device is uncalibrated."""
        if self._calibration_offered:
            return
        self._calibration_offered = True
        try:
            sr, bs, dev_id, dev_name = self._current_audio_params()
        except Exception:
            return
        if has_calibration_for(dev_id, dev_name, sr, bs):
            return
        reply = QMessageBox.question(
            self,
            "Калибровка задержки",
            "Для текущего устройства нет сохранённой калибровки задержки ввода.\n"
            "Без неё синхронизация картинки и звука может быть неточной.\n\n"
            "Запустить калибровку сейчас?\n"
            "(Понадобится, чтобы микрофон слышал колонки — либо петлевой кабель.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._open_calibration_wizard()

    def _open_calibration_wizard(self) -> None:
        try:
            sr, bs, dev_id, dev_name = self._current_audio_params()
        except Exception as exc:
            QMessageBox.warning(self, "Калибровка недоступна", f"{exc}")
            return
        wizard = CalibrationWizard(
            self,
            sample_rate=sr,
            blocksize=bs,
            device_id=dev_id,
            device_name=dev_name,
        )
        wizard.exec()

    def _set_level(self, level: str) -> None:
        """Change the difficulty level (home combo or gear menu).  A take
        already running keeps its level; the next one uses the new one."""
        level = levels.normalize(level, self._levels_cfg)
        if level == self._level:
            return
        self._level = level
        self._settings["level"] = level
        self._save_settings()
        self.roll.set_colour_bands(*levels.display_bands(self._levels_cfg, level))
        act = self._level_actions.get(level)
        if act is not None and not act.isChecked():
            act.setChecked(True)
        home = getattr(self, "home", None)
        if home is not None and home.level != level:
            home.set_levels(
                [(lv, levels.title(lv, self._levels_cfg)) for lv in levels.LEVELS], level)
            home.refresh()
        self._update_mode_widgets()
        title = levels.title(level, self._levels_cfg)
        self.status.setText(
            f"Уровень: {title} — со следующего исполнения" if self._live_session is not None
            else f"Уровень: {title}")
