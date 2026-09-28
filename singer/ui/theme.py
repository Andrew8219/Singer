"""Singer look (user's mockup, 2026-09-25): deep navy, neon accents, cards.

One place for colours and the application stylesheet, so the home screen,
the import window and (stage 2) the song screen stay one system.  Colours
are plain hex strings; widgets that paint themselves (piano roll) turn
them into QColor where they need one.
"""

from __future__ import annotations

# Accents are the same in both themes (user's mockups, 2026-09-25/28).
GREEN = "#1fe0bf"         # primary action, progress, "sung" (aqua-green of the mockup)
GREEN_DARK = "#12b39a"
BLUE = "#22b8ff"          # notes, focus
GOLD = "#ffc23d"          # golden notes, best score
ORANGE = "#ff7a3d"        # missed / warnings
RED = "#ff5470"           # errors, favourites

FONT_FAMILY = '"Segoe UI", "Inter", "Arial"'

#: The song screen (piano roll, results) is always dark — the roll paints
#: its own dark colours; the library and dialogs follow the theme switch.
DARK = {
    "BG": "#061426", "SIDEBAR": "#07172b", "BG_ELEVATED": "#0a1a30", "CARD": "#0c1d34",
    "CARD_HOVER": "#10253f", "BORDER": "#15294a", "BORDER_STRONG": "#223a60",
    "TEXT": "#e8eef8", "TEXT_DIM": "#8c9ab3", "TEXT_FAINT": "#5d6b85",
}
LIGHT = {
    "BG": "#f2f5fa", "SIDEBAR": "#e9eef6", "BG_ELEVATED": "#ffffff", "CARD": "#ffffff",
    "CARD_HOVER": "#f4f8fd", "BORDER": "#dbe3ef", "BORDER_STRONG": "#c3cfe0",
    "TEXT": "#0e1a2e", "TEXT_DIM": "#52617a", "TEXT_FAINT": "#8a97ab",
}
_DARK_MODE = True


# The current palette as module constants (dark until set_dark(False)).
BG = DARK["BG"]
SIDEBAR = DARK["SIDEBAR"]
BG_ELEVATED = DARK["BG_ELEVATED"]
CARD = DARK["CARD"]
CARD_HOVER = DARK["CARD_HOVER"]
BORDER = DARK["BORDER"]
BORDER_STRONG = DARK["BORDER_STRONG"]
TEXT = DARK["TEXT"]
TEXT_DIM = DARK["TEXT_DIM"]
TEXT_FAINT = DARK["TEXT_FAINT"]


def _apply(palette: dict) -> None:
    globals().update(palette)


def set_dark(dark: bool) -> None:
    """Switch the palette (the module constants follow); re-apply
    :func:`stylesheet` to the application afterwards."""
    global _DARK_MODE
    _DARK_MODE = bool(dark)
    _apply(DARK if dark else LIGHT)


def is_dark() -> bool:
    return _DARK_MODE


def rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def stylesheet() -> str:
    """Application-wide Qt stylesheet (QApplication.setStyleSheet), for the
    current palette (:func:`set_dark`)."""
    D = DARK
    A = GREEN
    return f"""
QMainWindow, QDialog, QWidget#HomeScreen, QWidget#ImportPage {{
    background: {BG};
}}
QWidget {{
    color: {TEXT};
    font-family: {FONT_FAMILY};
    font-size: 10.5pt;
}}
QMenuBar {{ background: {BG}; color: {TEXT_DIM}; }}
QMenuBar::item:selected {{ background: {CARD_HOVER}; color: {TEXT}; }}
QMenu {{ background: {CARD}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: {CARD_HOVER}; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER_STRONG}; }}

QLabel[role="brand"] {{ font-size: 20pt; font-weight: 700; color: {TEXT}; }}
QLabel[role="subtitle"] {{ color: {TEXT_DIM}; font-size: 10pt; }}
QLabel[role="h1"] {{ font-size: 16pt; font-weight: 600; }}
QLabel[role="h2"] {{ font-size: 12.5pt; font-weight: 600; }}
QLabel[role="dim"] {{ color: {TEXT_DIM}; }}
QLabel[role="faint"] {{ color: {TEXT_FAINT}; font-size: 9.5pt; }}
QLabel[role="error"] {{ color: {RED}; }}
QLabel[role="warning"] {{ color: {GOLD}; }}
QLabel[role="ok"] {{ color: {GREEN}; }}
QLabel[role="pill"] {{
    background: {BG_ELEVATED}; border: 1px solid {BORDER}; border-radius: 9px;
    padding: 1px 8px; color: {TEXT_DIM}; font-size: 9pt;
}}
QLabel[role="pill-on"] {{
    background: rgba(43, 227, 154, 0.12); border: 1px solid rgba(43, 227, 154, 0.45);
    border-radius: 9px; padding: 1px 8px; color: {GREEN}; font-size: 9pt;
}}
QLabel[role="score"] {{ color: {GOLD}; font-size: 13pt; font-weight: 700; }}
QLabel[role="score-none"] {{ color: {TEXT_FAINT}; font-size: 11pt; }}
QLabel[role="cover"] {{
    background: {BG_ELEVATED}; border: 1px solid {BORDER}; border-radius: 12px;
    color: {BLUE}; font-size: 15pt; font-weight: 700;
}}

QFrame#Card {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px;
}}
QFrame#Card:hover {{ background: {CARD_HOVER}; border-color: {BORDER_STRONG}; }}
QFrame#Panel {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px;
}}
QFrame#DropZone {{
    background: {BG_ELEVATED}; border: 2px dashed {BORDER_STRONG}; border-radius: 16px;
}}
QFrame#DropZone[active="true"] {{ border-color: {GREEN}; background: rgba(43, 227, 154, 0.06); }}
QFrame#Banner {{
    background: rgba(255, 194, 61, 0.08); border: 1px solid rgba(255, 194, 61, 0.35);
    border-radius: 12px;
}}
QFrame#ErrorBanner {{
    background: rgba(255, 84, 112, 0.08); border: 1px solid rgba(255, 84, 112, 0.4);
    border-radius: 12px;
}}

QPushButton {{
    background: {CARD}; border: 1px solid {BORDER_STRONG}; border-radius: 10px;
    padding: 7px 16px; color: {TEXT};
}}
QPushButton:hover {{ border-color: {BLUE}; }}
QPushButton:pressed {{ background: {BG_ELEVATED}; }}
QPushButton:disabled {{ color: {TEXT_FAINT}; border-color: {BORDER}; }}
QPushButton[kind="primary"] {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {GREEN}, stop:1 #25d0c4);
    color: #04121f; border: none; font-weight: 700;
}}
QPushButton[kind="primary"]:hover {{ background: {GREEN}; }}
QPushButton[kind="primary"]:disabled {{ background: {BORDER}; color: {TEXT_FAINT}; }}
QPushButton[kind="ghost"] {{ background: transparent; border: none; color: {TEXT_DIM}; }}
QPushButton[kind="ghost"]:hover {{ color: {TEXT}; }}
QPushButton[kind="danger"] {{ border-color: rgba(255, 84, 112, 0.6); color: {RED}; }}
QPushButton[kind="segment"] {{ border-radius: 10px; padding: 10px 14px; text-align: left; }}
QPushButton[kind="segment"]:checked {{
    border: 1px solid {GREEN}; background: rgba(43, 227, 154, 0.08);
}}

QLineEdit, QPlainTextEdit, QComboBox {{
    background: {BG_ELEVATED}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 6px 10px; selection-background-color: {BLUE};
}}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{ border-color: {BLUE}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {CARD}; border: 1px solid {BORDER}; selection-background-color: {CARD_HOVER};
}}

QProgressBar {{
    background: #13233d; border: none; border-radius: 4px; max-height: 8px; min-height: 8px;
    text-align: center; color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {GREEN_DARK}, stop:1 {GREEN});
}}

QWidget#SongScreen {{ background: {D["BG"]}; color: {D["TEXT"]}; }}
QWidget#SongScreen QLabel {{ color: {D["TEXT"]}; }}
QWidget#SongScreen QLabel[role="dim"] {{ color: {D["TEXT_DIM"]}; }}
QWidget#SongScreen QLabel[role="faint"] {{ color: {D["TEXT_FAINT"]}; }}
QWidget#SongScreen QFrame#Panel, QWidget#SongScreen QFrame#Card {{
    background: {D["CARD"]}; border: 1px solid {D["BORDER"]};
}}

/* ---- home screen (2026-09-28 mockup) ---- */
QWidget#HomeScreen {{ background: {BG}; }}
QFrame#Sidebar {{ background: {SIDEBAR}; border: none; border-right: 1px solid {BORDER}; }}
QLabel[role="logo"] {{ font-size: 17pt; font-weight: 700; color: {TEXT}; }}
QLabel[role="logo-sub"] {{ font-size: 7.5pt; color: {TEXT_DIM}; }}
QLabel[role="page-title"] {{ font-size: 22pt; font-weight: 700; color: {TEXT}; }}
QPushButton#NavButton {{
    background: transparent; border: none; border-radius: 10px; text-align: left;
    padding: 10px 14px; color: {TEXT}; font-size: 11pt;
}}
QPushButton#NavButton:hover {{ background: {CARD_HOVER}; }}
QPushButton#NavButton:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {rgba(A, 0.22)}, stop:1 {rgba(A, 0.06)});
    font-weight: 600;
}}
QPushButton#TabButton {{
    background: transparent; border: 1px solid transparent; border-radius: 10px;
    padding: 8px 16px; color: {TEXT_DIM}; font-size: 10.5pt;
}}
QPushButton#TabButton:hover {{ color: {TEXT}; }}
QPushButton#TabButton:checked {{
    background: {rgba(A, 0.16)}; border: 1px solid {rgba(A, 0.35)}; color: {TEXT}; font-weight: 600;
}}
QToolButton#HeaderPill {{
    background: {CARD}; border: 1px solid {BORDER_STRONG}; border-radius: 12px;
    padding: 8px 14px; color: {TEXT}; font-size: 9.5pt;
}}
QToolButton#HeaderPill:hover {{ border-color: {A}; }}
QToolButton#HeaderPill::menu-indicator {{ image: none; width: 0; }}
QLineEdit#Search {{
    background: {BG_ELEVATED}; border: 1px solid {BORDER}; border-radius: 12px;
    padding: 9px 12px; font-size: 10.5pt;
}}
QFrame#SongRow {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#SongRow:hover {{ background: {CARD_HOVER}; border-color: {BORDER_STRONG}; }}
QFrame#SongRow[selected="true"] {{ background: {CARD_HOVER}; border: 1px solid {A}; }}
QLabel[role="row-title"] {{ font-size: 11pt; font-weight: 600; color: {TEXT}; }}
QLabel[role="row-sub"] {{ font-size: 9.5pt; color: {TEXT_DIM}; }}
QLabel[role="variant-on"] {{
    background: {rgba(A, 0.10)}; border: 1px solid {rgba(A, 0.55)}; border-radius: 9px;
    padding: 1px 9px; color: {A}; font-size: 8.5pt;
}}
QLabel[role="variant"] {{
    background: transparent; border: 1px solid {BORDER_STRONG}; border-radius: 9px;
    padding: 1px 9px; color: {TEXT_FAINT}; font-size: 8.5pt;
}}
QLabel[role="duration"] {{ color: {TEXT}; font-size: 10pt; }}
QLabel[role="row-score"] {{ color: {GOLD}; font-size: 10pt; font-weight: 700; }}
QToolButton#SingButton {{
    background: {A}; color: #03121f; border: none; border-radius: 8px;
    padding: 7px 12px; font-weight: 700; font-size: 10pt;
}}
QToolButton#SingButton:hover {{ background: {GREEN_DARK}; }}
QToolButton#SingButton::menu-button {{ border: none; width: 22px; }}
QToolButton#MoreButton {{ background: transparent; border: none; color: {TEXT_DIM}; font-size: 14pt; padding: 2px 6px; }}
QToolButton#MoreButton:hover {{ color: {TEXT}; }}
QToolButton#MoreButton::menu-indicator {{ image: none; width: 0; }}
QFrame#StatCard {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; }}
QLabel[role="stat"] {{ font-size: 16pt; font-weight: 700; color: {TEXT}; }}
QLabel[role="chip"] {{
    background: {rgba(BLUE, 0.12)}; border: 1px solid {rgba(BLUE, 0.45)}; border-radius: 10px;
    padding: 3px 10px; color: {TEXT};
}}
QLabel[role="metric"] {{ font-size: 18pt; font-weight: 700; color: {TEXT}; }}
QLabel[role="score-pill"] {{
    background: rgba(43, 227, 154, 0.10); border: 1px solid rgba(43, 227, 154, 0.55);
    border-radius: 18px; padding: 6px 16px; color: {TEXT}; font-size: 13pt; font-weight: 700;
}}
QLabel[role="warn-pill"] {{
    background: rgba(255, 194, 61, 0.08); border: 1px solid rgba(255, 194, 61, 0.45);
    border-radius: 14px; padding: 5px 14px; color: {GOLD};
}}
QPushButton#RoundButton, QToolButton#RoundButton {{
    background: {CARD}; border: 1px solid {BORDER_STRONG}; border-radius: 22px;
    padding: 0; font-size: 14pt; color: {TEXT};
}}
QToolButton#RoundButton::menu-indicator {{ image: none; width: 0; }}
QPushButton#RoundButton:hover, QToolButton#RoundButton:hover {{ border-color: {BLUE}; }}
QPushButton#PillButton {{
    background: {CARD}; border: 1px solid {BORDER_STRONG}; border-radius: 18px;
    padding: 7px 16px;
}}
QPushButton#BigRound {{
    background: qradialgradient(cx:0.5, cy:0.4, radius:0.7, fx:0.5, fy:0.3,
                                stop:0 #1f3456, stop:1 #10203a);
    border: 1px solid {BORDER_STRONG}; border-radius: 34px;
    font-size: 20pt; font-weight: 700; color: {TEXT};
}}
QPushButton#BigRound:hover {{ border-color: {GREEN}; }}
QPushButton#BigRound:disabled {{ color: {TEXT_FAINT}; }}
QToolButton#MicButton {{
    background: transparent; border: none; color: {GREEN}; text-align: left;
    font-size: 10pt; padding: 4px 6px;
}}
QToolButton#MicButton::menu-indicator {{ image: none; width: 0; }}
QFrame#VSep {{ background: {BORDER}; border: none; }}
QProgressBar#BlueBar::chunk {{
    border-radius: 4px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1b8fd6, stop:1 {BLUE});
}}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER_STRONG}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
"""


def initials(text: str) -> str:
    """Two letters for a cover placeholder ("Егор Натс" -> "ЕН")."""
    words = [w for w in text.replace("-", " ").split() if w[:1].isalnum()]
    if not words:
        return "♪"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def songs_count(n: int) -> str:
    """"1 песня", "3 песни", "25 песен", "11 песен"."""
    if n % 10 == 1 and n % 100 != 11:
        w = "песня"
    elif 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        w = "песни"
    else:
        w = "песен"
    return f"{n} {w}"


def score_text(best: float | None) -> str:
    return "—" if best is None else f"★ {best:.0f}"
