import itertools

from phantom_winners.countdown import is_correct, last_boxed, load_split, make_problem

PROBLEM = {"numbers": [6, 3, 2], "target": 4}


def test_problems_are_reproducible():
    assert make_problem(7) == make_problem(7)
    assert make_problem(7) != make_problem(8)


def test_every_problem_has_a_solution():
    for number in range(100):
        problem = make_problem(number)
        assert any(
            is_correct(f"\\boxed{{({a}{first}{b}){second}{c}}}", problem)
            for a, b, c in itertools.permutations(problem["numbers"])
            for first in "+-*/"
            for second in "+-*/"
        )


def test_correct_answers():
    assert is_correct("so \\boxed{6/3*2}", PROBLEM)
    assert is_correct("so \\boxed{\\frac{6}{3} \\times 2 = 4}", PROBLEM)


def test_wrong_answers():
    assert not is_correct("the answer is 6/3*2", PROBLEM)  # not boxed
    assert not is_correct("\\boxed{4}", PROBLEM)  # numbers not used
    assert not is_correct("\\boxed{6/3*2=5}", PROBLEM)  # wrong right-hand side
    assert not is_correct("\\boxed{2**3-6}", PROBLEM)  # power is not allowed
    assert not is_correct("\\boxed{6/(3-3)*2}", PROBLEM)  # division by zero


def test_last_box_is_used():
    assert last_boxed("\\boxed{1} then \\boxed{\\frac{6}{3}}") == "\\frac{6}{3}"
    assert last_boxed("\\boxed{1+2") is None


def test_training_and_evaluation_do_not_overlap():
    training, evaluation = load_split(train_size=64, eval_size=40)

    def keys(problems):
        return {(tuple(sorted(p["numbers"])), p["target"]) for p in problems}

    assert len(keys(training)) == 64
    assert not keys(training) & keys(evaluation)
