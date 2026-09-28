"""singer.ui.theme — texts shown on the home screen."""

from singer.ui import theme


def test_songs_count_russian_plural():
    assert [theme.songs_count(n) for n in (0, 1, 2, 4, 5, 11, 12, 14, 21, 22, 25, 101, 111)] == [
        "0 песен", "1 песня", "2 песни", "4 песни", "5 песен", "11 песен", "12 песен",
        "14 песен", "21 песня", "22 песни", "25 песен", "101 песня", "111 песен"]


def test_initials_and_score():
    assert theme.initials("Егор Натс") == "ЕН"
    assert theme.initials("Martin") == "MA"
    assert theme.initials(" - ") == "♪"
    assert theme.score_text(None) == "—" and theme.score_text(87.6) == "★ 88"


def test_stylesheet_is_balanced():
    css = theme.stylesheet()
    assert css.count("{") == css.count("}") and theme.ACCENT in css


def test_light_palette_switch_and_song_screen_stays_dark():
    try:
        theme.set_dark(False)
        assert not theme.is_dark() and theme.BG == theme.LIGHT["BG"]
        css = theme.stylesheet()
        assert theme.LIGHT["BG"] in css
        assert f'QWidget#SongScreen {{ background: {theme.DARK["BG"]}' in css
    finally:
        theme.set_dark(True)
    assert theme.BG == theme.DARK["BG"] and theme.rgba("#ff0000", 0.5) == "rgba(255, 0, 0, 0.50)"
