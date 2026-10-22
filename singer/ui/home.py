"""Home screen: the library (user's mockup, 2026-09-28).

Sidebar (Песни / Исполнители / Плейлисты / Избранное / Настройки, songs
counter, theme switch) and the content: header pills (headphones or
speakers, output device, microphone, level, import), search, tabs (Все /
Избранное / Недавние / Плейлисты), sorting, and one row per song — cover,
title, artist, variants, best score, length, "▶ Минус ▾" and "⋮".

A view over singer.library.catalog (songs, scores, lengths) and
singer.library.prefs (favourites, playlists).  It emits signals; the main
window loads charts, changes devices and opens the import window.
"""

from __future__ import annotations

import hashlib
import queue
import threading
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QDesktopServices, QLinearGradient, QPainter, QPainterPath,
    QPixmap, QRadialGradient,
)
from PySide6.QtWidgets import (
    QAbstractButton, QButtonGroup, QComboBox, QFrame, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMenu, QMessageBox, QPushButton, QScrollArea, QStackedWidget, QToolButton,
    QVBoxLayout, QWidget,
)

from singer.library import catalog
from singer.library.catalog import SongEntry, filter_entries, scan_library
from singer.library.prefs import LibraryPrefs, song_key
from singer.ui import icons, theme
from singer.ui import output_mode as om

SIDEBAR_W = 230
COVER_PX = 46
DURATIONS_PATH = Path.home() / ".singer" / "durations.json"

TAB_ALL, TAB_FAV, TAB_RECENT, TAB_PLAYLISTS = "all", "fav", "recent", "playlists"
PAGE_SONGS, PAGE_ARTISTS, PAGE_PLAYLISTS, PAGE_SETTINGS = 0, 1, 2, 3


def set_role(widget, role: str, prop: str = "role") -> None:
    """Set a stylesheet property and re-apply the style (dynamic property)."""
    widget.setProperty(prop, role)
    st = widget.style()
    st.unpolish(widget)
    st.polish(widget)


def _label(text: str, role: str | None = None) -> QLabel:
    lab = QLabel(text)
    if role:
        lab.setProperty("role", role)
    return lab


def _button(text: str, kind: str | None = None) -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def cover_colour(text: str) -> tuple[str, str]:
    """Two stable gradient colours for a placeholder cover."""
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:6], 16)
    hue = h % 360
    a = QColor.fromHsv(hue, 150, 190).name()
    b = QColor.fromHsv((hue + 40) % 360, 200, 110).name()
    return a, b


def cover_pixmap(entry: SongEntry, size: int = COVER_PX) -> QPixmap:
    """The song's cover, rounded; a gradient with initials when it has none."""
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(scale)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, size, size), 8, 8)
    p.setClipPath(clip)
    src = QPixmap(str(entry.cover)) if entry.cover else QPixmap()
    if not src.isNull():
        src = src.scaled(size * scale, size * scale, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                         Qt.TransformationMode.SmoothTransformation)
        src.setDevicePixelRatio(scale)
        p.drawPixmap(0, 0, src)
    else:
        a, b = cover_colour(entry.artist + entry.title)
        g = QLinearGradient(0, 0, size, size)
        g.setColorAt(0, QColor(a))
        g.setColorAt(1, QColor(b))
        p.fillRect(QRectF(0, 0, size, size), g)
        p.setPen(QColor("#ffffff"))
        f = p.font()
        f.setBold(True)
        f.setPointSizeF(size / 3.6)
        p.setFont(f)
        p.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter,
                   theme.initials(entry.artist or entry.title))
    p.end()
    return pm


class Switch(QAbstractButton):
    """A small on/off switch (theme)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(40, 22)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        on = self.isChecked()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT if on else theme.BORDER_STRONG))
        p.drawRoundedRect(QRectF(0, 0, 40, 22), 11, 11)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(21 if on else 3, 3, 16, 16))
        p.end()


class WaveDeco(QWidget):
    """The decorative waveform next to the search field."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(180, 34)

    def paintEvent(self, _e):  # noqa: N802
        import math

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        n = 60
        for i in range(n):
            x = 2 + i * (self.width() - 4) / (n - 1)
            env = math.exp(-((i - n * 0.62) / (n * 0.22)) ** 2)
            h = 3 + 26 * env * (0.55 + 0.45 * abs(math.sin(i * 1.7)))
            c = QColor(theme.ACCENT)
            c.setAlphaF(0.25 + 0.6 * env)
            p.setPen(c)
            p.drawLine(int(x), int(17 - h / 2), int(x), int(17 + h / 2))
        p.end()


class SongRow(QFrame):
    sing = Signal(Path)
    selected = Signal(object)          # the row

    def __init__(self, entry: SongEntry, key: str, favourite: bool, parent=None):
        super().__init__(parent)
        self.entry = entry
        self.key = key
        self.setObjectName("SongRow")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(64)

        self.cover = QLabel()
        self.cover.setFixedSize(COVER_PX, COVER_PX)

        self.title = title = _label(entry.title, "row-title")
        if favourite:
            title.setText(f"{entry.title}  ♥")
        artist = _label(entry.artist or "Исполнитель не указан", "row-sub")
        names = QVBoxLayout()
        names.setSpacing(1)
        names.addWidget(title)
        names.addWidget(artist)
        names_box = QWidget()
        names_box.setLayout(names)
        names_box.setFixedWidth(250)

        pills = QHBoxLayout()
        pills.setSpacing(6)
        for text, on in (("Минус", entry.minus is not None or bool(entry.other)),
                         ("Плюс", entry.plus is not None),
                         ("Текст", entry.has_lyrics)):
            pills.addWidget(_label(text, "variant-on" if on else "variant"))

        self.score = _label(theme.score_text(entry.best_score) if entry.best_score is not None else "",
                            "row-score")
        self.score.setToolTip("Лучший результат на выбранном уровне"
                              + (f" · попыток: {entry.takes}" if entry.takes else ""))
        wave = QLabel()
        wave.setPixmap(icons.pixmap("wave", theme.ACCENT, 20))
        self.duration = _label("—", "duration")
        self.duration.setFixedWidth(44)
        self.duration.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.sing_btn = QToolButton()
        self.sing_btn.setObjectName("SingButton")
        self.sing_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sing_btn.setIcon(icons.icon("play", "#03121f", 14))
        self.sing_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.sing_btn.setFixedHeight(36)
        self.sing_btn.setMinimumWidth(104)
        variants = [("Минус", entry.minus), ("Плюс", entry.plus)] + [
            (p.stem, p) for p in entry.other]
        variants = [(n, p) for n, p in variants if p is not None]
        first = entry.default_chart
        self.sing_btn.setText(" Минус" if first is not None and first == entry.minus else " Петь")
        self.sing_btn.clicked.connect(lambda: first is not None and self.sing.emit(first))
        if len(variants) > 1:
            m = QMenu(self.sing_btn)
            for name, path in variants:
                a = m.addAction(f"Петь: {name}")
                a.triggered.connect(lambda _c=False, p=path: self.sing.emit(p))
            self.sing_btn.setMenu(m)
            self.sing_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.sing_btn.setEnabled(first is not None)

        self.more = QToolButton()
        self.more.setObjectName("MoreButton")
        self.more.setIcon(icons.icon("dots", theme.TEXT_DIM, 18))
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)

        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(14)
        row.addWidget(self.cover)
        row.addWidget(names_box)
        row.addLayout(pills)
        row.addStretch(1)
        row.addWidget(self.score)
        row.addWidget(wave)
        row.addWidget(self.duration)
        row.addSpacing(12)
        row.addWidget(self.sing_btn)
        row.addWidget(self.more)

    def set_favourite(self, on: bool) -> None:
        self.title.setText(f"{self.entry.title}  ♥" if on else self.entry.title)

    def set_selected(self, on: bool) -> None:
        set_role(self, "true" if on else "false", "selected")

    def mousePressEvent(self, event):  # noqa: N802
        self.selected.emit(self)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        chart = self.entry.default_chart
        if chart is not None:
            self.sing.emit(chart)
        super().mouseDoubleClickEvent(event)


class HomeScreen(QWidget):
    song_chosen = Signal(Path)
    import_requested = Signal()
    lyrics_requested = Signal(object)          # SongEntry
    output_mode_changed = Signal(str)
    output_device_changed = Signal(object)     # str | None
    input_device_changed = Signal(object)      # str | None (microphone)
    level_changed = Signal(str)                # difficulty level id
    devices_requested = Signal()               # combo about to open: refresh list
    theme_changed = Signal(bool)               # True = dark
    first_run_requested = Signal()
    demo_requested = Signal()                  # empty library: add the bundled demo song
    calibration_requested = Signal()
    songs_dir_requested = Signal()             # settings: choose the library folder
    ultrasinger_dir_requested = Signal()       # settings: where UltraSinger is installed

    def __init__(self, songs_dir: Path, db_path: Path | None = None, parent=None,
                 prefs: LibraryPrefs | None = None, durations_path: Path = DURATIONS_PATH):
        super().__init__(parent)
        self.setObjectName("HomeScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.songs_dir = Path(songs_dir)
        self.db_path = db_path
        self.prefs = prefs or LibraryPrefs()
        self.level: str | None = None
        self._entries: list[SongEntry] = []
        self._rows: list[SongRow] = []            # shown, in order
        self._row_cache: dict[str, SongRow] = {}   # built once per refresh
        self._audio: dict[str, Path | None] = {}
        self._extra: list[QWidget] = []            # empty-state / message widgets
        self._selected: SongRow | None = None
        self._tab = TAB_ALL
        self._artist: str | None = None
        self._playlist: str | None = None
        self._sort = "title"
        self._mode: str | None = None
        self._devices: list[str] = []
        self._device: str | None = None
        self._inputs: list[str] = []
        self._input: str | None = None
        self._levels: list[tuple[str, str]] = []
        self._durations = catalog.DurationCache(durations_path)
        self._dur_queue: queue.Queue = queue.Queue()
        self._dur_timer = QTimer(self)
        self._dur_timer.setInterval(120)
        self._dur_timer.timeout.connect(self._apply_durations)
        self._cover_todo: list[SongRow] = []
        self._cover_timer = QTimer(self)
        self._cover_timer.setInterval(15)
        self._cover_timer.timeout.connect(self._load_some_covers)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        content = QVBoxLayout()
        content.setContentsMargins(26, 18, 26, 18)
        content.setSpacing(14)
        content.addLayout(self._build_header())
        content.addLayout(self._build_search())
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_songs_page())
        self.pages.addWidget(self._build_list_page("artists"))
        self.pages.addWidget(self._build_list_page("playlists"))
        self.pages.addWidget(self._build_settings_page())
        content.addWidget(self.pages, 1)
        root.addLayout(content, 1)
        self._show_page(PAGE_SONGS)

    # ================================================================== layout

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        side.setFixedWidth(SIDEBAR_W)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(16, 22, 16, 18)
        lay.setSpacing(6)

        logo_icon = QLabel()
        logo_icon.setPixmap(icons.pixmap("wave", theme.ACCENT, 30))
        name = _label("Singer", "logo")
        sub = _label("Караоке с разбором каждой ноты", "logo-sub")
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(name)
        names.addWidget(sub)
        logo = QHBoxLayout()
        logo.setSpacing(8)
        logo.addWidget(logo_icon)
        logo.addLayout(names, 1)
        lay.addLayout(logo)
        lay.addSpacing(26)

        self.nav_group = QButtonGroup(self)
        self.nav: dict[str, QPushButton] = {}
        for key, text, ic in (("songs", "Песни", "note"), ("artists", "Исполнители", "person"),
                              ("playlists", "Плейлисты", "list"), ("fav", "Избранное", "heart"),
                              ("settings", "Настройки", "gear")):
            b = QPushButton(f"   {text}")
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setIcon(icons.icon(ic, theme.TEXT, 20))
            b.setIconSize(QSize(20, 20))
            b.setProperty("icon_name", ic)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=key: self._nav(k))
            self.nav_group.addButton(b)
            self.nav[key] = b
            lay.addWidget(b)
        lay.addStretch(1)

        card = QFrame()
        card.setObjectName("StatCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(2)
        ci = QLabel()
        ci.setPixmap(icons.pixmap("wave", theme.ACCENT, 28))
        cl.addWidget(ci)
        cl.addWidget(_label("Всего песен", None))
        self.total_label = _label("0", "stat")
        cl.addWidget(self.total_label)
        lay.addWidget(card)
        lay.addSpacing(10)

        tcard = QFrame()
        tcard.setObjectName("StatCard")
        tcard.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        tl = QHBoxLayout(tcard)
        tl.setContentsMargins(14, 10, 14, 10)
        sun = QLabel()
        sun.setPixmap(icons.pixmap("sun", theme.TEXT_DIM, 16))
        tl.addWidget(sun)
        tl.addWidget(_label("Тёмная тема", None), 1)
        self.theme_switch = Switch()
        self.theme_switch.setChecked(theme.is_dark())
        self.theme_switch.toggled.connect(self.theme_changed.emit)
        tl.addWidget(self.theme_switch)
        lay.addWidget(tcard)
        return side

    def _pill(self, icon_name: str, tip: str) -> QToolButton:
        b = QToolButton()
        b.setObjectName("HeaderPill")
        b.setIcon(icons.icon(icon_name, theme.TEXT, 16))
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setToolTip(tip)
        b.setMenu(QMenu(b))
        return b

    def _build_header(self) -> QHBoxLayout:
        title = _label("Singer", "page-title")
        self.subtitle = _label("Караоке с разбора каждой ноты", "subtitle")
        box = QVBoxLayout()
        box.setSpacing(0)
        box.addWidget(title)
        box.addWidget(self.subtitle)

        self.mode_pill = self._pill("headphones", "Как ты слушаешь музыку. Колонки попадают "
                                                  "в микрофон — честнее всего наушники.")
        self.device_pill = self._pill("speaker", "Устройство вывода звука")
        self.device_pill.menu().aboutToShow.connect(self.devices_requested.emit)
        self.mic_pill = self._pill("mic", "Микрофон, в который ты поёшь")
        self.mic_pill.menu().aboutToShow.connect(self.devices_requested.emit)
        self.level_pill = self._pill("heart-fill", "Уровень: насколько строго считаются ошибки. "
                                                   "Рекорды у каждого уровня свои.")
        self.level_pill.setIcon(icons.icon("heart-fill", theme.DANGER, 16))

        self.import_button = QPushButton(" Импорт песни")
        self.import_button.setProperty("kind", "primary")
        self.import_button.setIcon(icons.icon("plus", "#03121f", 16))
        self.import_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_button.clicked.connect(self.import_requested.emit)

        h = QHBoxLayout()
        h.setSpacing(12)
        h.addLayout(box)
        h.addStretch(1)
        for w in (self.mode_pill, self.device_pill, self.mic_pill, self.level_pill, self.import_button):
            h.addWidget(w)
        self._fill_mode_menu()
        return h

    def _build_search(self) -> QHBoxLayout:
        self.search = QLineEdit()
        self.search.setObjectName("Search")
        self.search.setPlaceholderText("Поиск по исполнителю или названию…")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icons.icon("search", theme.TEXT_DIM, 16),
                              QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(self._search_changed)
        h = QHBoxLayout()
        h.setSpacing(14)
        h.addWidget(self.search, 1)
        h.addWidget(WaveDeco())
        return h

    def _build_songs_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.tab_group = QButtonGroup(self)
        self.tabs: dict[str, QPushButton] = {}
        for key, text, ic in ((TAB_ALL, "Все песни", "note"), (TAB_FAV, "Избранное", "heart"),
                              (TAB_RECENT, "Недавние", "clock"), (TAB_PLAYLISTS, "Плейлисты", "list")):
            b = QPushButton(f" {text}")
            b.setObjectName("TabButton")
            b.setCheckable(True)
            b.setIcon(icons.icon(ic, theme.TEXT, 16))
            b.setProperty("icon_name", ic)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=key: self._set_tab(k))
            self.tab_group.addButton(b)
            self.tabs[key] = b
            tabs.addWidget(b)
        self.chip = QPushButton()
        self.chip.setProperty("kind", "ghost")
        self.chip.setToolTip("Снять фильтр")
        self.chip.clicked.connect(self._clear_filter)
        self.chip.hide()
        tabs.addWidget(self.chip)
        tabs.addStretch(1)
        self.count_label = _label("", "dim")
        tabs.addWidget(self.count_label)
        self.sort_combo = QComboBox()
        for key, text in catalog.SORTS.items():
            self.sort_combo.addItem(f"Сортировка: {text}", key)
        self.sort_combo.currentIndexChanged.connect(self._sort_changed)
        tabs.addWidget(self.sort_combo)
        lay.addLayout(tabs)

        self._list_host = QWidget()
        self._list = QVBoxLayout(self._list_host)
        self._list.setContentsMargins(0, 0, 6, 0)
        self._list.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._list_host)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        lay.addWidget(scroll, 1)
        self.tabs[TAB_ALL].setChecked(True)
        return page

    def _build_list_page(self, kind: str) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(_label("Исполнители" if kind == "artists" else "Плейлисты", "h1"))
        head.addStretch(1)
        if kind == "playlists":
            b = _button(" Новый плейлист", "primary")
            b.setIcon(icons.icon("plus", "#03121f", 14))
            b.clicked.connect(self._new_playlist)
            head.addWidget(b)
        lay.addLayout(head)
        host = QWidget()
        box = QVBoxLayout(host)
        box.setContentsMargins(0, 0, 6, 0)
        box.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(host)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        lay.addWidget(scroll, 1)
        if kind == "artists":
            self._artists_box = box
        else:
            self._playlists_box = box
        return page

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        lay.addWidget(_label("Настройки", "h1"))

        def card(title: str, text: str, widget: QWidget | None) -> None:
            f = QFrame()
            f.setObjectName("Card")
            f.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            h = QHBoxLayout(f)
            h.setContentsMargins(16, 12, 16, 12)
            v = QVBoxLayout()
            v.setSpacing(2)
            v.addWidget(_label(title, "h2"))
            t = _label(text, "dim")
            t.setWordWrap(True)
            v.addWidget(t)
            h.addLayout(v, 1)
            if widget is not None:
                h.addWidget(widget)
            lay.addWidget(f)

        card("Уровень оценки", "Любитель прощает промахи до полутора полутонов, Хорошо пою — "
             "до полутона, Профессионал — строгая оценка. Рекорды у каждого уровня свои.",
             self._menu_button_for(self.level_pill))
        card("Наушники или колонки", "С колонками Singer вычитает музыку из микрофона, "
             "но в наушниках оценка честнее.", self._menu_button_for(self.mode_pill))
        card("Устройство вывода", "Куда играет музыка.", self._menu_button_for(self.device_pill))
        card("Микрофон", "Куда ты поёшь.", self._menu_button_for(self.mic_pill))
        b = _button("Открыть…")
        b.clicked.connect(self.first_run_requested.emit)
        card("Первая настройка", "Уровень, наушники или колонки, проверка микрофона — по шагам.", b)
        c = _button("Калибровать…")
        c.clicked.connect(self.calibration_requested.emit)
        card("Калибровка задержки", "Чтобы картинка и звук совпадали с голосом.", c)
        d = _button("Выбрать…")
        d.clicked.connect(self.songs_dir_requested.emit)
        self.songs_dir_text = _label("", "dim")
        self.songs_dir_text.setWordWrap(True)
        card("Папка с песнями", "Где лежит библиотека: папка на песню (минус, чарт, текст).", d)
        lay.itemAt(lay.count() - 1).widget().layout().itemAt(0).layout().addWidget(self.songs_dir_text)
        u = _button("Указать папку…")
        u.clicked.connect(self.ultrasinger_dir_requested.emit)
        self.ultrasinger_text = _label("", "dim")
        self.ultrasinger_text.setWordWrap(True)
        card("Импорт песен (UltraSinger)", "Импорт из mp3 работает через UltraSinger — "
             "отдельную установку со своим Python (docs/song_import_howto.md).", u)
        lay.itemAt(lay.count() - 1).widget().layout().itemAt(0).layout().addWidget(self.ultrasinger_text)
        lay.addStretch(1)
        return page

    def set_paths_info(self, songs_dir, ultrasinger_dir, ultrasinger_ready: bool) -> None:
        """Settings page: the library folder and the import (UltraSinger) state."""
        self.songs_dir_text.setText(str(songs_dir))
        self.ultrasinger_text.setText(
            f"Найден: {ultrasinger_dir}" if ultrasinger_ready
            else f"Не найден ({ultrasinger_dir}) — песни можно петь, импорт недоступен.")

    def _menu_button_for(self, pill: QToolButton) -> QToolButton:
        """A settings-page twin of a header pill: same menu, same text."""
        twin = QToolButton()
        twin.setObjectName("HeaderPill")
        twin.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        twin.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        twin.setMenu(pill.menu())
        twin.setIcon(pill.icon())
        twin.setCursor(Qt.CursorShape.PointingHandCursor)
        self._twins = getattr(self, "_twins", []) + [(pill, twin)]
        return twin

    def _sync_twins(self) -> None:
        for pill, twin in getattr(self, "_twins", []):
            twin.setText(pill.text())

    # ================================================================ painting

    def paintEvent(self, event):  # noqa: N802
        """A soft aqua glow behind the header (the mockup's backdrop)."""
        super().paintEvent(event)
        p = QPainter(self)
        g = QRadialGradient(self.width() * 0.55, -40, self.width() * 0.45)
        c = QColor(theme.ACCENT)
        c.setAlphaF(0.16 if theme.is_dark() else 0.10)
        g.setColorAt(0, c)
        c2 = QColor(theme.ACCENT)
        c2.setAlphaF(0.0)
        g.setColorAt(1, c2)
        p.fillRect(SIDEBAR_W, 0, self.width() - SIDEBAR_W, 220, g)
        p.end()

    # ================================================================ navigation

    def _show_page(self, page: int) -> None:
        self.pages.setCurrentIndex(page)
        key = {PAGE_SONGS: "fav" if self._tab == TAB_FAV else "songs", PAGE_ARTISTS: "artists",
               PAGE_PLAYLISTS: "playlists", PAGE_SETTINGS: "settings"}[page]
        self.nav[key].setChecked(True)

    def _nav(self, key: str) -> None:
        if key == "songs":
            self._set_tab(TAB_ALL)
        elif key == "fav":
            self._set_tab(TAB_FAV)
        elif key == "artists":
            self._render_artists()
            self._show_page(PAGE_ARTISTS)
        elif key == "playlists":
            self._set_tab(TAB_PLAYLISTS)
        else:
            self._sync_twins()
            self._show_page(PAGE_SETTINGS)

    def _set_tab(self, tab: str) -> None:
        if tab == TAB_PLAYLISTS:
            self.tabs[TAB_PLAYLISTS].setChecked(True)
            self._render_playlists()
            self.pages.setCurrentIndex(PAGE_PLAYLISTS)
            self.nav["playlists"].setChecked(True)
            return
        self._tab = tab
        self.tabs[tab].setChecked(True)
        if tab != TAB_ALL:
            self._artist = self._playlist = None
        self._render()
        self._show_page(PAGE_SONGS)

    def _clear_filter(self) -> None:
        self._artist = self._playlist = None
        self._render()

    def show_artist(self, artist: str) -> None:
        self._tab, self._artist, self._playlist = TAB_ALL, artist, None
        self.tabs[TAB_ALL].setChecked(True)
        self._render()
        self._show_page(PAGE_SONGS)

    def show_playlist(self, name: str) -> None:
        self._tab, self._artist, self._playlist = TAB_ALL, None, name
        self.tabs[TAB_ALL].setChecked(True)
        self._render()
        self._show_page(PAGE_SONGS)

    def _search_changed(self, _t: str) -> None:
        if self.pages.currentIndex() != PAGE_SONGS:
            self._show_page(PAGE_SONGS)
        self._render()

    def _sort_changed(self, _i: int) -> None:
        self._sort = self.sort_combo.currentData() or "title"
        self._render()

    # ================================================================ data

    def refresh(self) -> None:
        self._entries = scan_library(self.songs_dir, db_path=self.db_path, level=self.level)
        for row in self._row_cache.values():
            row.deleteLater()
        self._row_cache = {}
        self._rows = []
        self._cover_todo = []
        self._audio = {self.key_of(e): catalog.audio_of(e) for e in self._entries}
        self.total_label.setText(str(len(self._entries)))
        self._render()
        self._start_durations()

    def entries(self) -> list[SongEntry]:
        return list(self._entries)

    def key_of(self, entry: SongEntry) -> str:
        return song_key(entry.folder, self.songs_dir)

    def visible_entries(self) -> list[SongEntry]:
        """The list as shown: tab, artist / playlist filter, search, sort."""
        es = self._entries
        if self._tab == TAB_FAV:
            es = [e for e in es if self.prefs.is_favorite(self.key_of(e))]
        elif self._tab == TAB_RECENT:
            es = [e for e in es if e.last_played]
        if self._artist is not None:
            want = self._artist.casefold().replace("ё", "е")
            es = [e for e in es if (e.artist or "").casefold().replace("ё", "е") == want]
        if self._playlist is not None:
            keys = self.prefs.playlists.get(self._playlist, [])
            order = {k: i for i, k in enumerate(keys)}
            es = sorted((e for e in es if self.key_of(e) in order), key=lambda e: order[self.key_of(e)])
        es = filter_entries(es, self.search.text())
        if self._playlist is None:
            es = catalog.sort_entries(es, "recent" if self._tab == TAB_RECENT else self._sort)
        return es

    def _clear(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _row(self, e: SongEntry) -> SongRow:
        """The row of a song — built once per refresh, re-shown on filters."""
        key = self.key_of(e)
        row = self._row_cache.get(key)
        if row is None:
            row = SongRow(e, key, self.prefs.is_favorite(key))
            row.sing.connect(self.song_chosen.emit)
            row.selected.connect(self._select)
            menu = QMenu(row)
            menu.aboutToShow.connect(lambda r=row, m=menu: self._fill_row_menu(m, r))
            row.more.setMenu(menu)
            a = self._audio.get(key)
            row.duration.setText(catalog.mmss(self._durations.get(a) if a else None))
            self._row_cache[key] = row
            self._cover_todo.append(row)
        return row

    def _render(self) -> None:
        # take everything out of the list without deleting the cached rows
        while self._list.count():
            item = self._list.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
        for w in self._extra:
            w.deleteLater()
        self._extra = []
        if self._selected is not None:
            try:
                self._selected.set_selected(False)
            except RuntimeError:
                pass
        self._selected = None
        shown = self.visible_entries()
        n_all = len(self._entries)
        self.count_label.setText(theme.songs_count(len(shown)) if len(shown) != n_all
                                 else theme.songs_count(n_all))
        chip = (f"Исполнитель: {self._artist or 'не указан'}  ✕" if self._artist is not None
                else f"Плейлист: {self._playlist}  ✕" if self._playlist is not None else "")
        self.chip.setText(chip)
        self.chip.setVisible(bool(chip))
        if not self._entries:
            self._extra.append(self._empty_state())
        elif not shown:
            text = {TAB_FAV: "В избранном пока пусто — добавь песню через «⋮».",
                    TAB_RECENT: "Здесь появятся песни, которые ты пел."}.get(
                self._tab, "Ничего не нашлось — попробуй другое слово.")
            self._extra.append(_label(text, "dim"))
        for w in self._extra:
            self._list.addWidget(w)
        self._rows = [self._row(e) for e in shown]
        for row in self._rows:
            self._list.addWidget(row)
            row.show()
        self._list.addStretch(1)
        if self._cover_todo:
            self._cover_timer.start()

    def _load_some_covers(self) -> None:
        for _ in range(12):
            if not self._cover_todo:
                self._cover_timer.stop()
                return
            row = self._cover_todo.pop(0)
            try:
                row.cover.setPixmap(cover_pixmap(row.entry))
            except RuntimeError:   # the row was deleted by a newer render
                continue

    def _select(self, row: SongRow) -> None:
        if self._selected is not None and self._selected is not row:
            try:
                self._selected.set_selected(False)
            except RuntimeError:
                pass
        self._selected = row
        row.set_selected(True)

    def _fill_row_menu(self, m: QMenu, row: SongRow) -> None:
        m.clear()
        fav = self.prefs.is_favorite(row.key)
        a = m.addAction(icons.icon("heart-fill" if fav else "heart", theme.DANGER, 16),
                        "Убрать из избранного" if fav else "В избранное")
        a.triggered.connect(lambda: self._toggle_fav(row))
        pl = m.addMenu(icons.icon("list", theme.TEXT, 16), "Добавить в плейлист")
        for name in sorted(self.prefs.playlists):
            act = pl.addAction(name)
            act.triggered.connect(lambda _c=False, n=name: self._add_to_playlist(n, row))
        if self.prefs.playlists:
            pl.addSeparator()
        new = pl.addAction("Новый плейлист…")
        new.triggered.connect(lambda: self._add_to_playlist(None, row))
        if self._playlist is not None:
            rm = m.addAction(f"Убрать из «{self._playlist}»")
            rm.triggered.connect(lambda: self._remove_from_playlist(row))
        m.addSeparator()
        t = m.addAction("Текст песни…")
        t.triggered.connect(lambda: self.lyrics_requested.emit(row.entry))
        o = m.addAction("Открыть папку песни")
        o.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(row.entry.folder))))

    def _toggle_fav(self, row: SongRow) -> None:
        fav = self.prefs.toggle_favorite(row.key)
        row.set_favourite(fav)
        if self._tab == TAB_FAV:
            self._render()

    def _add_to_playlist(self, name: str | None, row: SongRow) -> None:
        if name is None:
            name = self._ask_playlist_name()
            if name is None:
                return
        self.prefs.add_to_playlist(name, row.key)

    def _remove_from_playlist(self, row: SongRow) -> None:
        if self._playlist is not None:
            self.prefs.remove_from_playlist(self._playlist, row.key)
            self._render()

    def _ask_playlist_name(self) -> str | None:
        text, ok = QInputDialog.getText(self, "Новый плейлист", "Название:")
        if not ok or not text.strip():
            return None
        return self.prefs.create_playlist(text)

    def _new_playlist(self) -> None:
        if self._ask_playlist_name() is not None:
            self._render_playlists()

    # ---- artists / playlists pages ---------------------------------------------

    def _list_row(self, title: str, sub: str, icon_name: str, on_click, menu: QMenu | None = None,
                  cover_entry: SongEntry | None = None) -> QFrame:
        f = QFrame()
        f.setObjectName("SongRow")
        f.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        f.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        f.setFixedHeight(60)
        f.setCursor(Qt.CursorShape.PointingHandCursor)
        h = QHBoxLayout(f)
        h.setContentsMargins(12, 8, 12, 8)
        h.setSpacing(14)
        ic = QLabel()
        if cover_entry is not None:
            ic.setPixmap(cover_pixmap(cover_entry, 42))
        else:
            ic.setPixmap(icons.pixmap(icon_name, theme.ACCENT, 26))
        ic.setFixedSize(42, 42)
        ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h.addWidget(ic)
        v = QVBoxLayout()
        v.setSpacing(1)
        v.addWidget(_label(title, "row-title"))
        v.addWidget(_label(sub, "row-sub"))
        h.addLayout(v, 1)
        if menu is not None:
            more = QToolButton()
            more.setObjectName("MoreButton")
            more.setIcon(icons.icon("dots", theme.TEXT_DIM, 18))
            more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            more.setMenu(menu)
            h.addWidget(more)
        f.mouseReleaseEvent = lambda _e: on_click()
        return f

    def _render_artists(self) -> None:
        box = self._artists_box
        self._clear(box)
        for name, n in catalog.artists(self._entries):
            box.addWidget(self._list_row(name or "Исполнитель не указан", theme.songs_count(n),
                                         "person", lambda a=name: self.show_artist(a),
                                         cover_entry=SongEntry(folder=Path("."), artist=name or "?",
                                                               title="")))
        box.addStretch(1)

    def _render_playlists(self) -> None:
        box = self._playlists_box
        self._clear(box)
        if not self.prefs.playlists:
            box.addWidget(_label("Плейлистов пока нет. Создай плейлист и добавляй песни "
                                 "через «⋮» в списке песен.", "dim"))
        keys = {self.key_of(e) for e in self._entries}
        for name in sorted(self.prefs.playlists):
            n = sum(1 for k in self.prefs.playlists[name] if k in keys)
            m = QMenu(self)
            d = m.addAction("Удалить плейлист")
            d.triggered.connect(lambda _c=False, nm=name: self._delete_playlist(nm))
            box.addWidget(self._list_row(name, theme.songs_count(n), "list",
                                         lambda nm=name: self.show_playlist(nm), m))
        box.addStretch(1)

    def _delete_playlist(self, name: str) -> None:
        if QMessageBox.question(self, "Плейлист", f"Удалить плейлист «{name}»? Песни останутся "
                                "в библиотеке.") == QMessageBox.StandardButton.Yes:
            self.prefs.delete_playlist(name)
            self._render_playlists()

    def _empty_state(self) -> QWidget:
        box = QFrame()
        box.setObjectName("Panel")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(32, 32, 32, 32)
        lay.setSpacing(10)
        t = _label("В библиотеке пока нет песен", "h1")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        d = _label("Добавь mp3 с голосом исполнителя — Singer сам сделает минус, "
                   "ноты и текст.", "dim")
        d.setAlignment(Qt.AlignmentFlag.AlignCenter)
        d.setWordWrap(True)
        b = _button("＋  Импортировать первую песню", "primary")
        b.clicked.connect(self.import_requested.emit)
        demo = _button("♪  Добавить демо-песню")
        demo.setToolTip("Короткая песня, написанная для Singer, — чтобы попробовать сразу")
        demo.clicked.connect(self.demo_requested.emit)
        lay.addWidget(t)
        lay.addWidget(d)
        lay.addWidget(b, 0, Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(demo, 0, Qt.AlignmentFlag.AlignCenter)
        return box

    # ---- song lengths (background) ---------------------------------------------------

    def _start_durations(self) -> None:
        todo = [(k, a) for k, a in self._audio.items()
                if a is not None and self._durations.get(a) is None]
        if not todo:
            return

        def work():
            for key, a in todo:
                secs = self._durations.measure(a)
                self._dur_queue.put((key, secs))
            self._durations.save()
            self._dur_queue.put(None)

        threading.Thread(target=work, daemon=True).start()
        self._dur_timer.start()

    def _apply_durations(self) -> None:
        while True:
            try:
                item = self._dur_queue.get_nowait()
            except queue.Empty:
                return
            if item is None:
                self._dur_timer.stop()
                return
            key, secs = item
            row = self._row_cache.get(key)
            if row is not None:
                try:
                    row.duration.setText(catalog.mmss(secs))
                except RuntimeError:
                    pass

    # ================================================================ header pills

    def _fill_mode_menu(self) -> None:
        m = self.mode_pill.menu()
        m.clear()
        group = QActionGroup(m)
        for mode, text in ((om.HEADPHONES, "Наушники"), (om.SPEAKERS, "Колонки")):
            a = QAction(text, m, checkable=True)
            a.setChecked(mode == self._mode)
            a.triggered.connect(lambda _c=False, md=mode: self.output_mode_changed.emit(md))
            group.addAction(a)
            m.addAction(a)

    def set_output_mode(self, mode: str | None) -> None:
        self._mode = mode
        self.mode_pill.setText({om.HEADPHONES: " Наушники", om.SPEAKERS: " Колонки"}.get(
            mode or "", " Наушники или колонки?"))
        self.mode_pill.setIcon(icons.icon("headphones" if mode != om.SPEAKERS else "speaker",
                                          theme.TEXT, 16))
        self._fill_mode_menu()
        self._sync_twins()

    @staticmethod
    def _short(name: str | None, default: str) -> str:
        if not name:
            return default
        return name if len(name) <= 22 else name[:21] + "…"

    def set_devices(self, names: list[str], current: str | None) -> None:
        self._devices, self._device = list(names), current
        self.device_pill.setText(" " + self._short(current, "Вывод по умолч."))
        m = self.device_pill.menu()
        m.clear()
        group = QActionGroup(m)
        for name, label in [(None, "Устройство по умолчанию")] + [(n, n) for n in names]:
            a = QAction(label, m, checkable=True)
            a.setChecked(name == current)
            a.triggered.connect(lambda _c=False, n=name: self.output_device_changed.emit(n))
            group.addAction(a)
            m.addAction(a)
        self._sync_twins()

    def set_input_devices(self, names: list[str], current: str | None) -> None:
        self._inputs, self._input = list(names), current
        self.mic_pill.setText(" " + self._short(current, "Микрофон по умолч."))
        m = self.mic_pill.menu()
        m.clear()
        group = QActionGroup(m)
        items = [(None, "Микрофон по умолчанию")] + [(n, n) for n in names]
        if current and current not in names:
            items.append((current, f"{current} (не подключён)"))
        for name, label in items:
            a = QAction(label, m, checkable=True)
            a.setChecked(name == current)
            a.triggered.connect(lambda _c=False, n=name: self.input_device_changed.emit(n))
            group.addAction(a)
            m.addAction(a)
        self._sync_twins()

    def set_levels(self, items: list[tuple[str, str]], current: str) -> None:
        """(id, title) pairs; ``current`` selected; records follow it."""
        self._levels = list(items)
        self.level = current
        title = dict(items).get(current, current)
        self.level_pill.setText(f" {title}")
        m = self.level_pill.menu()
        m.clear()
        group = QActionGroup(m)
        for lid, t in items:
            a = QAction(t, m, checkable=True)
            a.setChecked(lid == current)
            a.triggered.connect(lambda _c=False, x=lid: self._level_changed(x))
            group.addAction(a)
            m.addAction(a)
        self._sync_twins()

    def _level_changed(self, lid: str) -> None:
        if lid != self.level:
            self.level = lid
            self.set_levels(self._levels, lid)
            self.level_changed.emit(lid)
            self.refresh()

    def retint(self) -> None:
        """Icons in the colours of the current theme (after the switch)."""
        for b in list(self.nav.values()):
            b.setIcon(icons.icon(b.property("icon_name"), theme.TEXT, 20))
        for b in list(self.tabs.values()):
            b.setIcon(icons.icon(b.property("icon_name"), theme.TEXT, 16))
        for pill in (self.device_pill, self.mic_pill):
            pill.setIcon(icons.icon("speaker" if pill is self.device_pill else "mic", theme.TEXT, 16))
        self.set_output_mode(self._mode)
        for pill, twin in getattr(self, "_twins", []):
            twin.setIcon(pill.icon())

    def set_theme_switch(self, dark: bool) -> None:
        self.theme_switch.blockSignals(True)
        self.theme_switch.setChecked(dark)
        self.theme_switch.blockSignals(False)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        QTimer.singleShot(0, self.devices_requested.emit)
