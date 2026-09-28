"""Does the app's score agree with the singer's own opinion? (2026-09-28)

The results page asks "А как тебе самому?" (1-5 stars) and stores the
answer with the take (takes.self_rating).  This module compares the two
once enough takes are rated: rank agreement (Spearman), the app's mean
score per star, and the takes where the two disagree most.  It changes
nothing by itself — the numbers are what a later threshold / weight
adjustment (config levels.*) is decided on, with the user.

Tool: tools/rating_report.py.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Stars -> the app score band a take with that rating "should" land in.
STAR_BANDS: dict[int, tuple[float, float]] = {
    1: (0.0, 40.0), 2: (40.0, 60.0), 3: (60.0, 75.0), 4: (75.0, 90.0), 5: (90.0, 100.01),
}
#: Fewer rated takes than this: too few to judge.
MIN_TAKES = 8


def band_of(score: float) -> int:
    """The star band (1..5) the app score falls in."""
    for stars, (lo, hi) in STAR_BANDS.items():
        if lo <= score < hi:
            return stars
    return 5 if score >= 100.0 else 1


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0          # ties share their mean rank
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Rank correlation, ties handled; None when undefined."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sxy / (sxx * syy) ** 0.5


@dataclass
class Report:
    n: int
    rho: float | None
    mean_by_stars: dict[int, tuple[float, int]]        # stars -> (mean app score, count)
    disagreements: list[dict]                          # biggest band gaps first
    verdict: str


def build_report(takes: list[dict], max_disagreements: int = 5) -> Report:
    """``takes``: rows with total_score, self_rating (PerformanceDB.rated_takes)."""
    rows = [t for t in takes if t.get("total_score") is not None and t.get("self_rating")]
    scores = [float(t["total_score"]) for t in rows]
    stars = [int(t["self_rating"]) for t in rows]
    rho = spearman(scores, stars)
    by: dict[int, list[float]] = {}
    for s, st in zip(scores, stars):
        by.setdefault(st, []).append(s)
    mean_by = {st: (sum(v) / len(v), len(v)) for st, v in sorted(by.items())}
    gaps = []
    for t, s, st in zip(rows, scores, stars):
        gap = band_of(s) - st
        if abs(gap) >= 2:
            gaps.append({**t, "app_band": band_of(s), "gap": gap})
    gaps.sort(key=lambda g: (-abs(g["gap"]), g.get("id", 0)))
    return Report(len(rows), rho, mean_by, gaps[:max_disagreements], _verdict(len(rows), rho, gaps))


def _verdict(n: int, rho: float | None, gaps: list[dict]) -> str:
    if n < MIN_TAKES:
        return (f"Оценено попыток: {n}. Нужно хотя бы {MIN_TAKES}, чтобы делать выводы — "
                "ставь звёзды после песен.")
    if rho is None:
        return "Все оценки одинаковые — сравнивать не с чем."
    harsh = sum(1 for g in gaps if g["gap"] < 0)
    kind = sum(1 for g in gaps if g["gap"] > 0)
    side = "строже тебя" if harsh > kind else "мягче тебя"
    if rho >= 0.7 and not gaps:
        return f"Оценка приложения хорошо совпадает с твоей (ρ = {rho:.2f})."
    if rho >= 0.7:
        return (f"Порядок попыток совпадает (ρ = {rho:.2f}), но в отдельных местах приложение "
                f"{side} на две ступени и больше — стоит поправить пороги уровня.")
    if rho >= 0.4:
        extra = f" Где расходится сильно, приложение {side}." if gaps else ""
        return f"Совпадение среднее (ρ = {rho:.2f}): оценку стоит подстроить.{extra}"
    return (f"Оценка приложения почти не совпадает с твоей (ρ = {rho:.2f}) — сначала "
            "проверить, что приложение правильно слышит голос.")
