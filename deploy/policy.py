"""Mission 2: implement the decision policy. Keep the HTTP code in app.py."""


def decide(p_yes: float, approve_below: float, remove_at: float) -> str:
    """Below approve_below: approve. At/above remove_at: remove. Else: review.

    These are classroom policy thresholds, not validated safety guarantees.
    """
    if p_yes < approve_below:
        return "approve"
    if p_yes >= remove_at:
        return "remove"
    return "review"
