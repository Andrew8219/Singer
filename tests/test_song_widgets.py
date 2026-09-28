"""Pure helpers of the song screen widgets."""

from singer.ui.song_widgets import cents_text, fraction_at, ring_span_deg


def test_fraction_at_clamps_and_respects_margin():
    assert fraction_at(6, 212, 6) == 0.0
    assert fraction_at(106, 212, 6) == 0.5
    assert fraction_at(500, 212, 6) == 1.0
    assert fraction_at(-5, 212, 6) == 0.0


def test_ring_span():
    assert ring_span_deg(None) == 0.0
    assert ring_span_deg(50) == 180.0
    assert ring_span_deg(130) == 360.0 and ring_span_deg(-3) == 0.0


def test_cents_text_plurals_and_arrows():
    assert cents_text(None) == ""
    assert cents_text(3) == "в ноту"
    assert cents_text(32) == "+32 цента ▲"
    assert cents_text(-21) == "−21 цент ▼"
    assert cents_text(-15) == "−15 центов ▼"
    assert cents_text(111) == "+111 центов ▲"


def test_progress_points():
    from singer.ui.song_widgets import progress_points

    assert progress_points([], 100, 100) == []
    assert progress_points([50.0], 120, 120, margin=10) == [(60.0, 60.0)]
    pts = progress_points([0.0, 100.0, 150.0, -5.0], 130, 120, margin=10)
    assert [p[0] for p in pts] == [10.0, 46.666666666666664, 83.33333333333333, 120.0]
    assert [p[1] for p in pts] == [110.0, 10.0, 10.0, 110.0]     # clamped to 0..100
