"""
allotment_probability.py

This is NOT a machine-learning component. Retail-category IPO allotment
in India follows SEBI's proportional/lottery mechanism for oversubscribed
issues: when a category is oversubscribed N times, each applicant's odds
of getting at least one lot are approximately 1/N (exactly true when lot
sizes and applicant pools are uniform, which is the standard retail-lot
assumption). Below 1x subscription, everyone who applied gets allotted,
so probability is 1.0.

This is a real, well-documented formula -- not a model output -- and
should be treated as more reliable than anything the ML model predicts.
"""


def retail_allotment_probability(retail_subscription_multiple: float) -> float:
    """
    Approximate probability of receiving at least one lot in the retail
    category, given how many times that category was subscribed.

    Args:
        retail_subscription_multiple: e.g. 4.0 means the retail category
            was subscribed 4x (4 applicants per available lot, roughly).

    Returns:
        A probability in [0.0, 1.0]. Values <= 1x subscription return 1.0
        (every applicant is allotted at least one lot). Values above 1x
        return 1 / multiple as the lottery-odds approximation.

    Raises:
        ValueError: if retail_subscription_multiple is negative.

    Examples:
        >>> retail_allotment_probability(0.8)
        1.0
        >>> retail_allotment_probability(1.0)
        1.0
        >>> retail_allotment_probability(4.0)
        0.25
        >>> retail_allotment_probability(10.0)
        0.1
    """
    if retail_subscription_multiple < 0:
        raise ValueError("retail_subscription_multiple cannot be negative")

    if retail_subscription_multiple <= 1.0:
        return 1.0

    return min(1.0, 1.0 / retail_subscription_multiple)
