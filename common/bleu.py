"""Raw BLEU between model answer and reference, reproducing MathSteering
(github.com/hse-scila/MathSteering: common/extraction.py, steering/mose/rewards.py, text_utils.py).

Re-implemented here (not imported) so the formula is fixed for this project.
Project-specific difference (decided 2026-11-06): the reference prefix `y{\\left(x \\right)} =` is cut,
as MathSteering cuts `y =` from the model answer.
"""
import re
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

_SMOOTH = SmoothingFunction().method1


# ---------- answer extraction (MathSteering common/extraction.py, plain mode) ----------
def _normalize_caret_parens(s):
    if not s or "^(" not in s:
        return s
    out, i = [], 0
    while i < len(s):
        if i + 1 < len(s) and s[i] == "^" and s[i + 1] == "(":
            out.append("^{"); i += 2; depth = 1
            while i < len(s) and depth:
                c = s[i]
                if c == "(":
                    depth += 1; out.append(c)
                elif c == ")":
                    depth -= 1; out.append("}" if depth == 0 else c)
                else:
                    out.append(c)
                i += 1
        else:
            out.append(s[i]); i += 1
    return "".join(out)


def _last_boxed(text):
    key = r"\boxed{"
    pos = [m.start() for m in re.finditer(re.escape(key), text)]
    if not pos:
        return ""
    start = pos[-1] + len(key)
    depth, i = 1, start
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    content = text[start:i - 1].strip() if depth == 0 else ""
    return re.sub(r"^y\s*=\s*", "", content).strip()


def _last_y_equals(text):
    m = re.search(r"(?s).*y\s*=\s*(.+?)(?:\n|$)", text)
    if not m:
        return ""
    s = m.group(1).strip()
    if s.endswith("}}"):
        s = s[:-1]
    return s


def _last_line(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = re.sub(r"^(?:Answer:?|So|Therefore|Thus|Hence|Final answer:?)\s*", "", lines[-1], flags=re.I).strip()
    if last and not last.startswith(("The ", "We ", "So ", "Thus ")):
        return last
    return ""


def extract_answer(response):
    if not response or not response.strip():
        return (response or "").strip()
    text = response.strip()
    for f in (_last_boxed, _last_y_equals):
        a = f(text)
        if a:
            return _normalize_caret_parens(a)
    raw = _last_line(text) or text
    return _normalize_caret_parens(raw) if raw else raw


# ---------- normalisation + tokenisation + BLEU ----------
def normalize_latex(s):
    s = (s or "").strip()
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(" ", "")
    s = re.sub(r"\\cdot", "*", s)
    s = re.sub(r"\\times", "*", s)
    return s


def tokenize_for_bleu(expr):
    return re.findall(r"[A-Za-z]+|\d+|\\[a-zA-Z]+|[=+\-*/^_(){}]", expr)


_REF_PREFIX = re.compile(r"^\s*y\s*\{\\left\(x\s*\\right\)\}\s*=\s*|^\s*y\s*=\s*")


def strip_ref(ref):
    return _REF_PREFIX.sub("", str(ref)).strip()


def preprocess_math_text(s):
    """MathSteering text_utils.preprocess_math_text: sh/ch -> \\sinh/\\cosh, '*x' -> 'x'."""
    if not s:
        return ""
    s = re.sub(r"\bsh\s*\(", r"\\sinh(", s)
    s = re.sub(r"\bch\s*\(", r"\\cosh(", s)
    return s.replace("* x", "x").replace(" * x", "x").replace("*x", "x")


def bleu(pred, ref):
    """pred: extracted model answer; ref: reference solution (prefix is stripped here)."""
    ref = strip_ref(preprocess_math_text(ref))
    if not pred or not ref:
        return 0.0
    return float(sentence_bleu([tokenize_for_bleu(normalize_latex(ref))],
                               tokenize_for_bleu(normalize_latex(pred)),
                               smoothing_function=_SMOOTH))
