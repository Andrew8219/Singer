"""Library home screen, import, loading charts and audio.

Part of MainWindow (split out of main_window.py, 2026-09-27): a mixin,
no state of its own; every attribute lives on the window.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox

from singer.audio.player import AudioLoadError
from singer.chart.ultrastar import UltraStarParser
from singer.library.catalog import entry_for_folder
from singer.ui.import_dialog import ImportDialog


logger = logging.getLogger("singer.ui.main_window")


class LibraryMixin:

    # ---- where the library and the importer are (2026-09-28) ----------------

    def _rebuild_import_paths(self) -> None:
        """Library folder / UltraSinger folder from the settings (singer.paths)."""
        from singer import paths
        from singer.library.importer import ImportPaths
        from singer.ui.window.support import _project_root

        self._import_paths = ImportPaths.for_repo(
            _project_root(), songs_dir=paths.songs_dir(self._settings),
            ultrasinger_root=paths.ultrasinger_dir(self._settings))
        try:
            self._import_paths.songs_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning("library folder cannot be created: %s", self._import_paths.songs_dir)
        if paths.frozen():
            # Packaged app, first start with an empty library: the bundled
            # demo song (singer/library/demo.py) so there is something to sing.
            from singer.library import demo

            before = dict(self._settings)
            demo.install_on_first_start(self._settings, self._import_paths.songs_dir,
                                        self._import_paths.lyrics_dir)
            if self._settings != before:
                self._save_settings()
        home = getattr(self, "home", None)
        if home is not None:
            home.songs_dir = self._import_paths.songs_dir
            home.refresh()
            self._update_paths_info()

    def _update_paths_info(self) -> None:
        p = self._import_paths
        ready = p.ultrasinger_python.exists() and (p.ultrasinger_root / "singer_import_runner.py").is_file()
        self.home.set_paths_info(p.songs_dir, p.ultrasinger_root, ready)

    def _choose_songs_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Папка с песнями", str(self._import_paths.songs_dir))
        if d:
            self._settings["songs_dir"] = d
            self._save_settings()
            self._rebuild_import_paths()

    def _choose_ultrasinger_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Папка UltraSinger", str(self._import_paths.ultrasinger_root))
        if not d:
            return
        self._settings["ultrasinger_dir"] = d
        self._save_settings()
        self._rebuild_import_paths()
        if not self._import_paths.ultrasinger_python.exists():
            QMessageBox.information(
                self, "UltraSinger",
                "В этой папке нет окружения UltraSinger (.venv). Установи его по "
                "docs/song_import_howto.md — до тех пор импорт недоступен.")

    # ---- home / library / import -----------------------------------------

    def show_home(self) -> None:
        if getattr(self, "_practice", None) is not None:
            self._stop_practice(show_results=False)
        if self._live_session is not None:
            QMessageBox.information(self, "Идёт исполнение",
                                    "Сначала остановите пение кнопкой «Стоп + оценка».")
            return
        if self.player.is_playing:
            self.player.pause()
        self.home.refresh()
        self._pages.setCurrentWidget(self.home)
        self.setWindowTitle("Singer")

    def _show_song_screen(self) -> None:
        self._pages.setCurrentIndex(1)

    def _sing_chart(self, chart: Path) -> None:
        self.load_chart(Path(chart))

    def open_import(self) -> None:
        dlg = ImportDialog(self._import_paths, self._settings, self._save_settings, parent=self)
        dlg.song_ready.connect(self._on_song_imported)
        dlg.exec()
        self.home.refresh()

    def _add_demo_song(self) -> None:
        """Справка → «Добавить демо-песню» / the empty library's button."""
        from singer.library import demo

        try:
            added = demo.install_demo(self._import_paths.songs_dir, self._import_paths.lyrics_dir)
        except OSError as exc:
            QMessageBox.warning(self, "Демо-песня", f"Не получилось скопировать демо-песню: {exc}")
            return
        self.home.refresh()
        if not added:
            QMessageBox.information(self, "Демо-песня", "Демо-песня уже есть в библиотеке.")

    def _open_lyrics(self, entry) -> None:
        dlg = ImportDialog(self._import_paths, self._settings, self._save_settings,
                           lyrics_for=entry, parent=self)
        dlg.song_ready.connect(self._on_song_imported)
        dlg.exec()
        self.home.refresh()

    def _on_song_imported(self, folder: Path, sing_now: bool) -> None:
        self.home.refresh()
        if not sing_now:
            return
        entry = entry_for_folder(Path(folder), self._import_paths.lyrics_dir)
        chart = entry.default_chart if entry is not None else None
        if chart is not None:
            self.load_chart(chart)

    # ---- loading -------------------------------------------------------

    def _open_chart(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть чарт", "", "UltraStar (*.txt)")
        if not path:
            return
        self.load_chart(Path(path))

    def load_chart(self, path: Path) -> None:
        try:
            self.chart = UltraStarParser.parse(path)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось разобрать чарт", f"{path.name}\n\n{exc}")
            return
        self._chart_path = path
        # Auto-finish (stage 3): the take ends this long after the last
        # scored note, or at the end of the track, whichever comes first.
        ends = [n.end_ms for ph in self.chart.phrases for n in ph.notes if n.is_scored]
        self._last_note_end_ms = max(ends) if ends else None
        self._show_song_screen()
        self.roll.set_chart(self.chart)
        self.live_button.setEnabled(True)
        self.setWindowTitle(f"Singer — {self.chart.artist} — {self.chart.title}")
        if getattr(self, "song_title", None) is not None:
            import re as _re
            title = _re.sub(r"\s*\(плюс\)\s*$", "", self.chart.title or "")
            self.song_title.setText(f"{self.chart.artist} — {title}" if self.chart.artist else title)
            self._update_mode_widgets()

        # The chart names its own audio file; look for it next to the .txt.
        audio = path.parent / self.chart.audio_file if self.chart.audio_file else None
        if audio and audio.exists():
            self.load_audio(audio)
        else:
            self.status.setText(
                f"Чарт загружен: {len(self.roll.geometry_model.notes)} нот. "
                f"Аудио «{self.chart.audio_file}» не найдено рядом — открой его вручную."
            )

    def _open_audio(self) -> None:
        start_dir = str(self._chart_path.parent) if self._chart_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть аудио", start_dir, "Аудио (*.mp3 *.ogg *.wav *.flac *.m4a)")
        if path:
            self.load_audio(Path(path))

    def load_audio(self, path: Path) -> None:
        try:
            self.player.load(path)
        except AudioLoadError as exc:
            QMessageBox.critical(self, "Не удалось открыть аудио", str(exc))
            return
        self.play_button.setEnabled(True)
        self.stop_button.setEnabled(True)
        self._update_mode_widgets()
        notes = len(self.roll.geometry_model.notes) if self.roll.geometry_model else 0
        # No GAP / BPM here (2026-09-28): charts built by lyrics_chart use
        # BPM 1500 as a 10 ms timing grid, not the song's tempo — the
        # number only confused ("1500 — a bug?").
        self.status.setText(f"{path.name} · {notes} нот")
        self._update_offset_label()

    def _open_chart_tools(self) -> None:
        """Song screen -> ⚙ -> «Проверка и правка чарта» (2026-09-27)."""
        if self._chart_path is None:
            return
        if self._live_session is not None:
            QMessageBox.information(self, "Идёт исполнение",
                                    "Сначала закончи пение — потом можно править чарт.")
            return
        from singer.ui.chart_tools import ChartToolsDialog

        dlg = ChartToolsDialog(self._chart_path, self)
        dlg.listen.connect(self._listen_from)
        dlg.changed.connect(self._reload_chart_keep_position)
        dlg.exec()

    def _listen_from(self, start_ms: float) -> None:
        """Play the song from a second before ``start_ms`` (no take)."""
        if not self.player.is_loaded or self._live_session is not None:
            return
        self.player.seek(max(0.0, float(start_ms) - 1000.0))
        if not self.player.is_playing:
            try:
                self.player.play()
            except AudioLoadError as exc:
                QMessageBox.critical(self, "Ошибка воспроизведения", str(exc))

    def _reload_chart_keep_position(self) -> None:
        """After an edit: the same chart again, the music where it was."""
        if self._chart_path is None:
            return
        pos = self.player.position_ms() if self.player.is_loaded else 0.0
        playing = self.player.is_playing
        self.load_chart(self._chart_path)
        if self.player.is_loaded:
            self.player.seek(pos)
            if playing and not self.player.is_playing:
                try:
                    self.player.play()
                except AudioLoadError:
                    pass
