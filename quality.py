"""Spot answer patterns that suggest the statements were not read."""

THRESHOLD = 8


def _contradicts(run, reversed_items, dimension):
    """True when one dimension has both a normal and a reverse-keyed statement in the run."""
    keys = {(dimension(item), item in reversed_items) for item in run}
    return any((dim, not is_reversed) in keys for dim, is_reversed in keys)


def contradictory_run(answers, reversed_items, dimension):
    """Longest run of one identical raw answer that covers statements with opposite meanings.

    `answers` holds (item, raw value) pairs in the order they were shown. A long run of
    statements that all point the same way is a real response pattern and counts as 0.
    """
    longest, run, previous = 0, [], None
    for item, value in answers:
        run = [*run, item] if value == previous else [item]
        previous = value
        if len(run) > longest and _contradicts(run, reversed_items, dimension):
            longest = len(run)
    return longest


def is_careless(answers, reversed_items, dimension):
    return contradictory_run(answers, reversed_items, dimension) >= THRESHOLD
