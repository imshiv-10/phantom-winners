"""The Countdown task: combine three numbers with + - * / to reach a target.

Every problem is generated from a seed, so there is no dataset to download, and
every answer is checked exactly.
"""

import ast
import random
import re
from fractions import Fraction

INSTRUCTION = (
    "Try a few combinations briefly, then put the final expression within \\boxed{}."
)

# Problems are numbered. These blocks were used in earlier experiments (first number,
# how many), so the factorial experiment skips every problem that appears in them.
EARLIER_BLOCKS = [(0, 3000), (1_000_000, 300), (2_000_000, 400), (3_000_000, 400)]
EVALUATION_START = 4_000_000
TRAINING_START = 5_000_000


def make_problem(number):
    """Build problem `number`. The same number always gives the same problem."""
    rng = random.Random(f"cd-3-{number}")
    while True:
        numbers = [rng.randint(1, 20) for _ in range(3)]
        value = _random_result(numbers, rng)
        if value is not None and 1 <= value <= 200 and value not in numbers:
            rng.shuffle(numbers)
            return {"numbers": numbers, "target": value}


def _random_result(numbers, rng):
    """Apply random operations from left to right. None if a division is not exact."""
    value = numbers[0]
    for number in numbers[1:]:
        operation = rng.choice("+-*/")
        if operation == "+":
            value += number
        elif operation == "-":
            value -= number
        elif operation == "*":
            value *= number
        elif value % number == 0:
            value //= number
        else:
            return None
    return value


def take_problems(start, count, seen):
    """Return `count` problems from `start` on, skipping any that were seen before."""
    problems = []
    number = start
    while len(problems) < count:
        problem = make_problem(number)
        number += 1
        key = (tuple(sorted(problem["numbers"])), problem["target"])
        if key not in seen:
            seen.add(key)
            problems.append(problem)
    return problems


def load_split(train_size, eval_size):
    """Training and evaluation problems, with no overlap between them."""
    seen = set()
    for start, count in EARLIER_BLOCKS:
        take_problems(start, count, seen)
    evaluation = take_problems(EVALUATION_START, eval_size, seen)
    training = take_problems(TRAINING_START, train_size, seen)
    return training, evaluation


def chat_messages(problem):
    question = (
        f"Using the numbers {problem['numbers']}, create an expression that equals "
        f"{problem['target']}. You can use +, -, *, / and parentheses, and each number "
        "exactly once."
    )
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": question},
    ]


def is_correct(answer, problem):
    """True if the last \\boxed{} uses every number once and hits the target."""
    expression = last_boxed(answer)
    if expression is None or len(expression) > 200:
        return False
    expression = _plain_arithmetic(expression)

    # Accept "2*3=6" as long as the right-hand side is the target.
    if expression.count("=") == 1:
        expression, right_side = expression.split("=")
        if right_side != str(problem["target"]):
            return False
    if not re.fullmatch(r"[\d+\-*/()]+", expression):
        return False

    used = []
    try:
        value = _evaluate(ast.parse(expression, mode="eval").body, used)
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return False
    return value == problem["target"] and sorted(used) == sorted(problem["numbers"])


def last_boxed(text):
    """Contents of the last \\boxed{...}, or None if it is missing or never closed."""
    marker = "\\boxed{"
    position = text.rfind(marker)
    if position < 0:
        return None
    start = position + len(marker)
    depth = 1
    for end in range(start, len(text)):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                return text[start:end]
    return None


def _plain_arithmetic(expression):
    """Turn the LaTeX that models like to write into plain arithmetic."""
    replacements = [
        ("\\times", "*"),
        ("\\cdot", "*"),
        ("×", "*"),
        ("÷", "/"),
        ("\\div", "/"),
        ("\\left", ""),
        ("\\right", ""),
    ]
    for latex, plain in replacements:
        expression = expression.replace(latex, plain)
    expression = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", expression)
    return expression.replace(" ", "")


def _evaluate(node, used):
    """Evaluate the expression with exact fractions and note which numbers it uses."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        used.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, used)
        right = _evaluate(node.right, used)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError("only + - * / and whole numbers are allowed")
