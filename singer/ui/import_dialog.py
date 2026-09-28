"""Import window: audio (+ lyrics) -> song in the library, with progress.

Form page (file by drag-and-drop or "Выбрать файл…", artist/title guessed
from the file name, optional lyrics, quality, language) -> progress page
(steps, overall bar, elapsed time, cancel, plain error + "Подробнее" log)
-> "Спеть сейчас" / "В библиотеку".

The work runs in :class:`ImportWorker` (a QThread) around
:class:`singer.library.importer.ImportJob`; the job is Qt-free and tested
on its own.  The same window, opened for a library song, only replaces the
lyrics (:class:`~singer.library.importer.LyricsUpdateJob`).
"""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from singer.library import importer as im
from singer.library.catalog import SongEntry
from singer.ui import theme
from singer.ui.home import _button, _label, set_role

STATE_ICON = {
    im.PENDING: ("○", "faint", "ждёт"),
    im.RUNNING: ("●", "ok", "идёт"),
    im.DONE: ("✓", "ok", "готово"),
    im.CACHED: ("✓", "ok", "из кэша"),
    im.SKIPPED: ("–", "faint", "пропущено"),
    im.FAILED: ("✕", "error", "ошибка"),
}

LANGUAGES = (("Русский", "ru"), ("English", "en"), ("Определить автоматически", ""))


class ImportWorker(QThread):
    """Runs one job; everything reaches the window through signals."""

    progressed = Signal(object, float, str)   # {step: (state, fraction)}, overall, message
    log_line = Signal(str)
    succeeded = Signal(object)                # ImportResult
    failed = Signal(str, str, str)            # message, details, step
    cancelled = Signal()

    def __init__(self, job_factory, parent=None):
        super().__init__(parent)
        self._job_factory = job_factory
        self.job = None
        self._cancel_requested = False

    def run(self) -> None:  # pragma: no cover - thread body, exercised in the app
        def on_update(p: im.Progress, msg: str) -> None:
            snap = {s: (p.state[s], p.fraction[s]) for s in p.steps}
            self.progressed.emit(snap, p.overall(), msg)

        self.job = self._job_factory(on_update, self.log_line.emit)
        if self._cancel_requested:     # "Отменить" pressed before the job existed
            self.job.cancel()
        try:
            res = self.job.run()
        except im.ImportCancelled:
            self.cancelled.emit()
        except im.ImportFailure as exc:
            self.failed.emit(exc.message, exc.details, exc.step)
        except Exception as exc:  # last resort: never a silent dead thread
            import traceback
            self.failed.emit(f"Неожиданная ошибка: {exc}", traceback.format_exc(), "")
        else:
            self.succeeded.emit(res)

    def cancel(self) -> None:
        self._cancel_requested = True
        if self.job is not None:
            self.job.cancel()


class DropZone(QFrame):
    file_dropped = Signal(Path)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAcceptDrops(True)
        self.setMinimumHeight(120)
        self.title = _label("Перетащи сюда песню", "h2")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint = _label("mp3, wav, flac, ogg или m4a — версия с голосом исполнителя", "dim")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.browse = _button("Выбрать файл…")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(6)
        lay.addWidget(self.title)
        lay.addWidget(self.hint)
        lay.addWidget(self.browse, 0, Qt.AlignmentFlag.AlignCenter)

    @staticmethod
    def _audio_from(event) -> Path | None:
        md = event.mimeData()
        if not md.hasUrls():
            return None
        for url in md.urls():
            p = Path(url.toLocalFile())
            if p.suffix.lower() in im.AUDIO_SUFFIXES:
                return p
        return None

    def dragEnterEvent(self, event):  # noqa: N802
        if self._audio_from(event) is not None:
            set_role(self, "true", "active")
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):  # noqa: N802
        set_role(self, "false", "active")
        super().dragLeaveEvent(event)

    def dropEvent(self, event):  # noqa: N802
        set_role(self, "false", "active")
        p = self._audio_from(event)
        if p is not None:
            event.acceptProposedAction()
            self.file_dropped.emit(p)

    def show_file(self, path: Path) -> None:
        size_mb = path.stat().st_size / 1e6 if path.exists() else 0.0
        self.title.setText(path.name)
        self.hint.setText(f"{size_mb:.1f} МБ · можно перетащить другой файл")
        self.browse.setText("Выбрать другой…")


class ImportDialog(QDialog):
    """Import a new song, or (``lyrics_for``) replace a library song's lyrics."""

    song_ready = Signal(Path, bool)     # folder, sing now

    def __init__(self, paths: im.ImportPaths, settings: dict, save_settings=None,
                 lyrics_for: SongEntry | None = None, parent=None):
        super().__init__(parent)
        self.paths = paths
        self.settings = settings
        self._save_settings = save_settings or (lambda: None)
        self.lyrics_for = lyrics_for
        self.audio: Path | None = None
        self._auto_names: tuple[str, str] | None = None
        self.worker: ImportWorker | None = None
        self.result: im.ImportResult | None = None
        self._started = 0.0
        self._replace = False
        self._close_after_cancel = False

        self.setWindowTitle("Текст песни" if lyrics_for else "Импорт песни")
        self.setModal(True)
        self.resize(760, 640)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_form())
        self.pages.addWidget(self._build_progress())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.addWidget(self.pages)

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

    # ---- form ------------------------------------------------------------------

    def _build_form(self) -> QWidget:
        page = QWidget()
        page.setObjectName("ImportPage")
        v = QVBoxLayout(page)
        v.setSpacing(14)

        if self.lyrics_for is None:
            v.addWidget(_label("Новая песня", "h1"))
            v.addWidget(_label("Singer отделит голос от музыки, сделает минус и ноты. "
                               "С твоим текстом слова лягут точно.", "dim"))
            self.drop = DropZone()
            self.drop.browse.clicked.connect(self._browse)
            self.drop.file_dropped.connect(self.set_audio)
            v.addWidget(self.drop)

            grid = QGridLayout()
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(6)
            self.artist_edit = QLineEdit()
            self.artist_edit.setPlaceholderText("Например: Егор Натс")
            self.title_edit = QLineEdit()
            self.title_edit.setPlaceholderText("Например: Мой друг")
            grid.addWidget(_label("Исполнитель", "dim"), 0, 0)
            grid.addWidget(_label("Название", "dim"), 0, 1)
            grid.addWidget(self.artist_edit, 1, 0)
            grid.addWidget(self.title_edit, 1, 1)
            v.addLayout(grid)
        else:
            e = self.lyrics_for
            v.addWidget(_label("Текст песни", "h1"))
            v.addWidget(_label(f"{e.display} — чарт пересоберётся по этим словам. "
                               "Голос и минус не пересчитываются, это займёт меньше минуты.",
                               "dim"))
            self.drop = None
            self.artist_edit = self.title_edit = None

        head = QHBoxLayout()
        head.addWidget(_label("Текст песни" + ("" if self.lyrics_for else " (необязательно)"), "dim"))
        head.addStretch(1)
        self.lyrics_count = _label("", "faint")
        head.addWidget(self.lyrics_count)
        load_txt = _button("Из файла .txt…", "ghost")
        load_txt.clicked.connect(self._load_lyrics_file)
        head.addWidget(load_txt)
        v.addLayout(head)
        self.lyrics_edit = QPlainTextEdit()
        self.lyrics_edit.setPlaceholderText(
            "Вставь сюда слова: одна спетая строка — одна строка.\n"
            "[Куплет] и [Припев] можно оставить, они пропускаются.\n"
            "Повторы пиши столько раз, сколько их поют.")
        self.lyrics_edit.textChanged.connect(self._lyrics_changed)
        self.lyrics_edit.setMinimumHeight(120)
        if self.lyrics_for is not None and self.lyrics_for.lyrics is not None:
            try:
                self.lyrics_edit.setPlainText(self.lyrics_for.lyrics.read_text(encoding="utf-8-sig"))
            except OSError:
                pass
        v.addWidget(self.lyrics_edit, 1)

        opts = QHBoxLayout()
        opts.setSpacing(10)
        self.quality_group = QButtonGroup(self)
        self.quality_group.setExclusive(True)
        self.quality_buttons: dict[str, QPushButton] = {}
        if self.lyrics_for is None:
            for key, (_model, label, hint) in im.QUALITIES.items():
                b = QPushButton(f"{label}\n{hint}")
                b.setProperty("kind", "segment")
                b.setCheckable(True)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                self.quality_group.addButton(b)
                self.quality_buttons[key] = b
                opts.addWidget(b, 1)
            want = self.settings.get("import_quality", "fast")
            self.quality_buttons.get(want, self.quality_buttons["fast"]).setChecked(True)
        lang_box = QVBoxLayout()
        lang_box.addWidget(_label("Язык песни", "dim"))
        self.lang_combo = QComboBox()
        for text, code in LANGUAGES:
            self.lang_combo.addItem(text, code)
        idx = self.lang_combo.findData(self.settings.get("import_language", "ru"))
        self.lang_combo.setCurrentIndex(max(0, idx))
        lang_box.addWidget(self.lang_combo)
        opts.addLayout(lang_box)
        v.addLayout(opts)

        self.form_error = _label("", "error")
        self.form_error.setWordWrap(True)
        self.form_error.hide()
        v.addWidget(self.form_error)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = _button("Отмена")
        cancel.clicked.connect(self.reject)
        self.start_button = _button("Пересобрать по тексту" if self.lyrics_for else "Импортировать",
                                    "primary")
        self.start_button.clicked.connect(self._start)
        buttons.addWidget(cancel)
        buttons.addWidget(self.start_button)
        v.addLayout(buttons)
        self._lyrics_changed()
        return page

    def _browse(self) -> None:
        start = str(self.audio.parent) if self.audio else str(Path.home() / "Music")
        path, _ = QFileDialog.getOpenFileName(
            self, "Песня для импорта", start,
            "Аудио (" + " ".join(f"*{s}" for s in im.AUDIO_SUFFIXES) + ")")
        if path:
            self.set_audio(Path(path))

    def set_audio(self, path: Path) -> None:
        self.audio = Path(path)
        if self.drop is not None:
            self.drop.show_file(self.audio)
        artist, title = im.guess_artist_title(self.audio)
        # Fill the names unless the user typed their own.
        cur = (self.artist_edit.text().strip(), self.title_edit.text().strip())
        if cur == ("", "") or cur == self._auto_names:
            self.artist_edit.setText(artist)
            self.title_edit.setText(title)
            self._auto_names = (artist, title)
        self.form_error.hide()

    def _load_lyrics_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Текст песни", "", "Текст (*.txt)")
        if not path:
            return
        raw = Path(path).read_bytes()
        for enc in ("utf-8-sig", "cp1251"):
            try:
                self.lyrics_edit.setPlainText(raw.decode(enc))
                return
            except UnicodeDecodeError:
                continue

    def _lyrics_changed(self) -> None:
        n = im.lyrics_line_count(self.lyrics_edit.toPlainText())
        self.lyrics_count.setText(f"строк: {n}" if n else "")

    def _form_problem(self) -> str | None:
        if self.lyrics_for is not None:
            if not im.lyrics_line_count(self.lyrics_edit.toPlainText()):
                return "Вставь текст песни — хотя бы одну строку со словами."
            return None
        if self.audio is None:
            return "Выбери файл песни или перетащи его в рамку."
        if not self.artist_edit.text().strip() or not self.title_edit.text().strip():
            return "Укажи исполнителя и название."
        return None

    def _quality(self) -> str:
        for key, b in self.quality_buttons.items():
            if b.isChecked():
                return key
        return "fast"

    def _confirm_download(self, quality: str) -> bool:
        if quality != "accurate" or self.settings.get("demucs_ft_ok") or im.demucs_ft_downloaded():
            return True
        ans = QMessageBox.question(
            self, "Скачать модель?",
            "Для режима «Точно» нужна модель Demucs htdemucs_ft (около 300 МБ).\n"
            "Она скачается один раз при первом импорте и дальше работает без интернета.\n\n"
            "Скачать?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            return False
        self.settings["demucs_ft_ok"] = True
        self._save_settings()
        return True

    def _start(self) -> None:
        problem = self._form_problem()
        if problem:
            self.form_error.setText(problem)
            self.form_error.show()
            return
        self.form_error.hide()
        lang = self.lang_combo.currentData() or ""
        self.settings["import_language"] = lang
        if self.lyrics_for is None:
            quality = self._quality()
            if not self._confirm_download(quality):
                return
            self.settings["import_quality"] = quality
        self._save_settings()
        self._run_job()

    def _job_factory(self):
        lyrics = self.lyrics_edit.toPlainText()
        lang = self.lang_combo.currentData() or None
        paths = self.paths
        if self.lyrics_for is not None:
            folder = self.lyrics_for.folder

            def make(on_update, on_log):
                return im.LyricsUpdateJob(folder, lyrics, paths, language=lang or "ru",
                                          on_update=on_update, on_log=on_log)
            return make, self.lyrics_for.display
        req = im.ImportRequest(
            audio=self.audio, artist=self.artist_edit.text().strip(),
            title=self.title_edit.text().strip(),
            lyrics_text=lyrics if im.lyrics_line_count(lyrics) else None,
            quality=self._quality(), language=lang, replace_existing=self._replace)

        def make(on_update, on_log):
            return im.ImportJob(req, paths, on_update=on_update, on_log=on_log)
        return make, f"{req.artist} — {req.title}"

    # ---- progress ----------------------------------------------------------------

    def _build_progress(self) -> QWidget:
        page = QWidget()
        page.setObjectName("ImportPage")
        v = QVBoxLayout(page)
        v.setSpacing(14)
        self.p_title = _label("", "h1")
        self.p_title.setWordWrap(True)
        v.addWidget(self.p_title)

        panel = QFrame()
        panel.setObjectName("Panel")
        self.steps_grid = QGridLayout(panel)
        self.steps_grid.setContentsMargins(18, 14, 18, 14)
        self.steps_grid.setHorizontalSpacing(12)
        self.steps_grid.setVerticalSpacing(10)
        self._step_rows: dict[str, tuple[QLabel, QLabel, QLabel]] = {}
        v.addWidget(panel)

        bar_row = QHBoxLayout()
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.percent = _label("0 %", "h2")
        self.elapsed = _label("", "dim")
        bar_row.addWidget(self.bar, 1)
        bar_row.addWidget(self.percent)
        bar_row.addWidget(self.elapsed)
        v.addLayout(bar_row)
        self.message = _label("", "dim")
        self.message.setWordWrap(True)
        v.addWidget(self.message)

        self.banner = QFrame()
        self.banner.setObjectName("ErrorBanner")
        bl = QVBoxLayout(self.banner)
        bl.setContentsMargins(14, 10, 14, 10)
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        self.banner_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bl.addWidget(self.banner_text)
        self.banner.hide()
        v.addWidget(self.banner)

        self.details_button = _button("Подробнее ▾", "ghost")
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self._toggle_details)
        v.addWidget(self.details_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(3000)
        self.log_view.setStyleSheet(f"font-family: Consolas, monospace; font-size: 9pt; "
                                    f"color: {theme.TEXT_DIM};")
        self.log_view.hide()
        v.addWidget(self.log_view, 1)
        v.addStretch(0)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = _button("Отменить", "danger")
        self.cancel_button.clicked.connect(self._cancel)
        self.close_button = _button("Закрыть")
        self.close_button.clicked.connect(self.reject)
        self.retry_button = _button("Повторить")
        self.retry_button.clicked.connect(self._retry)
        self.library_button = _button("В библиотеку")
        self.library_button.clicked.connect(lambda: self._finish(sing=False))
        self.sing_button = _button("▶  Спеть сейчас", "primary")
        self.sing_button.clicked.connect(lambda: self._finish(sing=True))
        for b in (self.cancel_button, self.close_button, self.retry_button,
                  self.library_button, self.sing_button):
            buttons.addWidget(b)
        v.addLayout(buttons)
        return page

    def _set_buttons(self, *visible: QPushButton) -> None:
        for b in (self.cancel_button, self.close_button, self.retry_button,
                  self.library_button, self.sing_button):
            b.setVisible(b in visible)

    def _toggle_details(self, on: bool) -> None:
        self.log_view.setVisible(on)
        self.details_button.setText("Скрыть журнал ▴" if on else "Подробнее ▾")

    def _fill_steps(self, steps: list[str]) -> None:
        while self.steps_grid.count():
            w = self.steps_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self._step_rows.clear()
        for row, s in enumerate(steps):
            icon = _label("○", "faint")
            icon.setFixedWidth(18)
            name = QLabel(im.STEP_TITLES[s])
            state = _label("ждёт", "faint")
            state.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.steps_grid.addWidget(icon, row, 0)
            self.steps_grid.addWidget(name, row, 1)
            self.steps_grid.addWidget(state, row, 2)
            self._step_rows[s] = (icon, name, state)
        self.steps_grid.setColumnStretch(1, 1)

    def _run_job(self) -> None:
        factory, title = self._job_factory()
        steps = (["check", "lyrics", "save"] if self.lyrics_for is not None else
                 ["check", "separate", "transcribe", "pitch", "chart"]
                 + (["lyrics"] if im.lyrics_line_count(self.lyrics_edit.toPlainText()) else [])
                 + ["save"])
        self.p_title.setText(("Текст: " if self.lyrics_for else "Импорт: ") + title)
        self._fill_steps(steps)
        self.bar.setValue(0)
        self.percent.setText("0 %")
        self.message.setText("Запуск…")
        self.banner.hide()
        self.log_view.clear()
        self._set_buttons(self.cancel_button)
        self.cancel_button.setEnabled(True)
        self.pages.setCurrentIndex(1)
        self._started = time.monotonic()
        self._elapsed_timer.start()
        self.worker = ImportWorker(factory, self)
        self.worker.progressed.connect(self._on_progress)
        self.worker.log_line.connect(self.log_view.appendPlainText)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_failure)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.start()

    def _on_progress(self, snap: dict, overall: float, msg: str) -> None:
        for s, (state, frac) in snap.items():
            row = self._step_rows.get(s)
            if row is None:
                continue
            icon, _name, label = row
            sym, role, text = STATE_ICON.get(state, STATE_ICON[im.PENDING])
            if state == im.RUNNING and 0.0 < frac < 1.0:
                text = f"{frac * 100:.0f} %"
            icon.setText(sym)
            set_role(icon, role)
            label.setText(text)
            set_role(label, "ok" if state in (im.DONE, im.CACHED, im.RUNNING)
                     else "error" if state == im.FAILED else "faint")
        self.bar.setValue(int(round(overall * 1000)))
        self.percent.setText(f"{overall * 100:.0f} %")
        if msg:
            self.message.setText(msg)

    def _tick_elapsed(self) -> None:
        s = int(time.monotonic() - self._started)
        self.elapsed.setText(f"{s // 60}:{s % 60:02d}")

    def _show_banner(self, text: str, error: bool) -> None:
        self.banner.setObjectName("ErrorBanner" if error else "Banner")
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        self.banner_text.setText(text)
        self.banner.show()

    def _on_success(self, res: im.ImportResult) -> None:
        self._elapsed_timer.stop()
        if self._close_after_cancel:   # finished before the cancel landed
            QDialog.reject(self)
            return
        self.result = res
        self.bar.setValue(1000)
        self.percent.setText("100 %")
        lines = ["Готово — песня в библиотеке." if self.lyrics_for is None
                 else "Готово — чарт пересобран по тексту."]
        rep = res.lyrics_report or {}
        new = rep.get("new") or {}
        if new.get("sung_covered") is not None:
            lines.append(f"Спетые места закрыты нотами на {new['sung_covered'] * 100:.0f} %.")
        if rep.get("voice_only_lines"):
            lines.append("Строки, расставленные по голосу (время примерное): "
                         + ", ".join(map(str, rep["voice_only_lines"])) + ".")
        if rep.get("not_sung_lines"):
            lines.append("Строки, которых нет в записи (убраны): "
                         + ", ".join(map(str, rep["not_sung_lines"])) + ".")
        if res.reused_cache and self.lyrics_for is None:
            lines.append("Голос и ноты взяты из кэша — этот файл уже импортировался.")
        self.message.setText(" ".join(lines[:1]))
        if res.warnings or len(lines) > 1:
            self._show_banner("\n".join(lines[1:] + res.warnings), error=bool(res.warnings))
        self._set_buttons(self.library_button, self.sing_button)
        self.sing_button.setFocus()

    def _on_failure(self, message: str, details: str, step: str) -> None:
        self._elapsed_timer.stop()
        if self._close_after_cancel:
            QDialog.reject(self)
            return
        if step == "check" and "уже есть в библиотеке" in message and self.lyrics_for is None:
            ans = QMessageBox.question(
                self, "Песня уже есть",
                message + "\n\nЗаменить её? Старая версия переедет в Songs/.trash — "
                          "её можно вернуть вручную.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if ans == QMessageBox.StandardButton.Yes:
                self._replace = True
                self._run_job()
                return
            self.pages.setCurrentIndex(0)
            return
        self.message.setText("Импорт не получился." if self.lyrics_for is None
                             else "Текст не удалось выровнять.")
        self._show_banner(message, error=True)
        if details:
            self.log_view.appendPlainText("\n----- подробности -----\n" + details)
        self._set_buttons(self.close_button, self.retry_button)

    def _on_cancelled(self) -> None:
        self._elapsed_timer.stop()
        if self._close_after_cancel:
            QDialog.reject(self)       # the worker is finishing; don't ask again
            return
        self.message.setText("Отменено. Библиотека не изменилась; уже готовые шаги "
                             "сохранены в кэше и при повторе не пересчитываются.")
        self._set_buttons(self.close_button, self.retry_button)

    def _cancel(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.cancel_button.setEnabled(False)
            self.message.setText("Останавливаю…")
            self.worker.cancel()

    def _retry(self) -> None:
        self.pages.setCurrentIndex(0)

    def _finish(self, sing: bool) -> None:
        if self.result is not None:
            self.song_ready.emit(self.result.folder, sing)
        self.accept()

    def reject(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            ans = QMessageBox.question(
                self, "Прервать импорт?",
                "Импорт ещё идёт. Остановить его? Библиотека не изменится.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if ans == QMessageBox.StandardButton.Yes:
                self._close_after_cancel = True
                self._cancel()
            return
        super().reject()

    def closeEvent(self, event):  # noqa: N802
        if self.worker is not None and self.worker.isRunning():
            event.ignore()
            self.reject()
            return
        super().closeEvent(event)
