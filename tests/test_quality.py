import ecr_rs
import quality
from model import ANXIETY, AVOID, ITEMS, REVERSED


def ecr_dimension(item):
    return "anxiety" if item in ANXIETY else "avoidance"


def run(answers):
    return quality.contradictory_run(answers, REVERSED, ecr_dimension)


def test_identical_answers_to_opposite_statements_are_flagged():
    answers = [(item, 5) for item in ITEMS]
    assert run(answers) == 36
    assert quality.is_careless(answers, REVERSED, ecr_dimension)


def test_threshold_is_eight_in_a_row():
    seven = [(item, 4) for item in ITEMS[:7]] + [(ITEMS[7], 2)]
    eight = [(item, 4) for item in ITEMS[:8]]
    assert not quality.is_careless(seven, REVERSED, ecr_dimension)
    assert quality.is_careless(eight, REVERSED, ecr_dimension)


def test_consistent_strong_answers_are_not_flagged():
    # Agreeing with many anxiety statements that all point the same way is a real pattern.
    answers = [(item, 5) for item in ANXIETY if item not in REVERSED]
    assert len(answers) >= 8
    assert run(answers) == 0
    # A reversed avoidance item does not contradict anxiety items.
    assert run(answers + [("Q3", 5)]) == 0


def test_no_answers():
    assert run([]) == 0


def test_works_for_ecr_rs():
    answers = [(item, 1) for item in ecr_rs.ITEMS]
    assert quality.is_careless(answers, ecr_rs.REVERSED, ecr_rs.dimension)
