"""Countdown: combine all given numbers once with + - * / to reach a target. Procedural (no train/test leakage), exact verifier."""
import ast, random, re
from fractions import Fraction
SYS = "Please reason step by step, and put your final answer within \\boxed{}."
def make(level, seed):
    rng = random.Random(f"cd-{level}-{seed}")
    while True:
        nums = [rng.randint(1, 20 if level <= 3 else 50) for _ in range(level)]
        e = str(nums[0]); v = Fraction(nums[0])
        for x in nums[1:]:
            op = rng.choice("+-*" if level == 2 else "+-*/")
            if op == "/" and v % x: break
            v = {"+": v + x, "-": v - x, "*": v * x, "/": v / x}[op]; e = f"({e}{op}{x})"
        else:
            if v.denominator == 1 and 1 <= v <= 200 and v not in nums:
                show = nums[:]; rng.shuffle(show); t = int(v)
                return {"nums": show, "target": t, "witness": e, "q": f"Using each of the numbers {show} exactly once, with +, -, *, / and parentheses, write an expression that equals {t}. Put only the expression inside \\boxed{{}}, for example \\boxed{{(1+2)*3}}."}
def value(s, used):
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) is int: used.append(n.value); return Fraction(n.value)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Div): return a / b
        raise ValueError
    return ev(ast.parse(s, mode="eval"))
def boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    d, j = 1, i + 7
    while j < len(t) and d: d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[i + 7:j - 1] if d == 0 else None
def check(text, p):
    s = boxed(text)
    if s is None or len(s) > 200: return 0
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace("÷", "/").replace("\\div", "/").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s).replace(" ", "")
    if s.count("=") == 1:
        s, rhs = s.split("=")
        if rhs != str(p["target"]): return 0
    if not re.fullmatch(r"[\d+\-*/()]+", s): return 0
    used = []
    try: return int(value(s, used) == p["target"] and sorted(used) == sorted(p["nums"]))
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError): return 0
if __name__ == "__main__":
    for L in (2, 3, 4):
        P = [make(L, i) for i in range(2000)]
        assert all(check("\\boxed{%s}" % p["witness"], p) for p in P)
        assert not any(check("\\boxed{%d}" % p["target"], p) for p in P)
        assert not any(check("\\boxed{%s+0}" % p["witness"], p) for p in P)
        print(L, "ok; distinct", len({(tuple(sorted(p["nums"])), p["target"]) for p in P}), P[0]["q"][:110], P[0]["witness"])
    p = {"nums": [6, 3, 2], "target": 4}
    assert check(r"so \boxed{\frac{6}{3} \times 2 = 4}", p) and not check(r"\boxed{6/3*2=5}", p) and not check(r"\boxed{2**3-6}", p) and not check(r"\boxed{4}", p)
    print("all checks passed")
