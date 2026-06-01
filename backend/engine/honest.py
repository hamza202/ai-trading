"""Honest decision-support metrics — display-only, causal, NEVER fed to the model.

The system has no proven net edge (see the NO-EDGE reports), so the UI must not present a
confidence number as a promise. These pure transforms let a user judge a setup honestly:

  * ``breakeven_win_rate``  — the win rate the reward:risk ALONE requires to break even.
    Pure geometry, always truthful regardless of edge: p·rr − (1−p) = 0 → p = 1/(1+rr).
  * ``expected_r``          — the model-IMPLIED expected R per unit risk, pairing the
    (calibrated-but-unproven) confidence with that geometry. Only meaningful shown NEXT TO
    the breakeven hurdle and the no-proven-edge disclaimer — never the confidence alone.
  * ``session_of``          — the active trading session (causal, from the bar's own
    session flags) so the user sees the liquidity context.

All three depend only on the decision bar's own values — no future data.
"""

from __future__ import annotations


def breakeven_win_rate(rr: float | None) -> float | None:
    """Minimum win rate to break even at reward:risk ``rr`` (gross; costs make it higher)."""
    if rr is None or rr <= 0:
        return None
    return 1.0 / (1.0 + rr)


def expected_r(confidence_pct: float | None, rr: float | None) -> float | None:
    """Model-implied E[R] per unit risk = p·rr − (1−p), with p = confidence/100.

    Returns None when there is no usable probability (no model / confidence 0) or no R:R —
    the UI then shows "—" rather than a misleading −1R."""
    if rr is None or rr <= 0 or not confidence_pct:
        return None
    p = max(0.0, min(1.0, confidence_pct / 100.0))
    return p * rr - (1.0 - p)


# Most specific window first: a bar inside the London/NY overlap is reported as 'overlap'.
_SESSION_COLS = (("overlap", "session_overlap"), ("london", "session_london"),
                 ("newyork", "session_newyork"), ("asia", "session_asia"))


def session_of(row) -> str:
    """Active session key from the bar's causal session flags; 'none' if outside all."""
    for name, col in _SESSION_COLS:
        try:
            if float(row.get(col, 0)) > 0:
                return name
        except (TypeError, ValueError):
            continue
    return "none"
