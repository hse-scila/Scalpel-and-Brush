# Shared LaTeX and SymPy helpers.
"""Parser for the LaTeX subset used in NCM_diff_eq/*.xlsx -> sympy.

Handles: \\frac, \\sqrt, ^{}, \\left( \\right), \\cdot, implicit multiplication,
function names in several notations (sh/ch, tg/ctg, arctg/arcctg, \\operatorname{asin|acos|atan|acot|ctan}),
unevaluated derivatives \\frac{d}{dx} F and \\left. \\frac{d}{d xi_1} F(xi_1) \\right|_{\\substack{xi_1=...}}
(left by the dataset generator because cot was an undefined function 'ctan').
"""
import re
import sympy as sp

x = sp.Symbol('x')
XI = sp.Symbol('xi1')

FUNCS = {
    'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan, 'tg': sp.tan, 'cot': sp.cot, 'ctg': sp.cot, 'ctan': sp.cot,
    'sinh': sp.sinh, 'cosh': sp.cosh, 'sh': sp.sinh, 'ch': sp.cosh,
    'arcsin': sp.asin, 'asin': sp.asin, 'arccos': sp.acos, 'acos': sp.acos,
    'arctan': sp.atan, 'arctg': sp.atan, 'atan': sp.atan, 'arcctg': sp.acot, 'acot': sp.acot,
    'ln': sp.log, 'log': sp.log, 'exp': sp.exp,
}

TOK = re.compile(r"""
    (?P<op>\\operatorname\{[a-z]+\})
  | (?P<cmd>\\[A-Za-z]+)
  | (?P<num>\d+(?:\.\d+)?)
  | (?P<word>sh(?=\s*\()|ch(?=\s*\())
  | (?P<letter>[A-Za-z])
  | (?P<sym>[{}()\[\]^_+\-*/=|,.])
  | (?P<ws>\s+)
""", re.X)


def tokenize(s):
    out, pos = [], 0
    while pos < len(s):
        m = TOK.match(s, pos)
        if not m:
            raise ValueError(f'bad char at {pos}: {s[pos:pos+20]!r}')
        pos = m.end()
        k = m.lastgroup
        v = m.group()
        if k == 'ws':
            continue
        if k == 'op':
            out.append(('func', v[len('\\operatorname{'):-1]))
        elif k == 'cmd':
            name = v[1:]
            if name in FUNCS:
                out.append(('func', name))
            else:
                out.append(('cmd', name))
        elif k == 'word':
            out.append(('func', v))
        else:
            out.append((k, v))
    return out


class P:
    def __init__(self, s):
        self.t = tokenize(s)
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def eat(self, kind=None, val=None):
        tk = self.peek()
        if (kind and tk[0] != kind) or (val is not None and tk[1] != val):
            raise ValueError(f'expected {kind} {val}, got {tk} at {self.i}')
        self.i += 1
        return tk

    def at(self, kind, val=None):
        tk = self.peek()
        return tk[0] == kind and (val is None or tk[1] == val)

    # expr := ['+'|'-'] term (('+'|'-') term)*
    def expr(self):
        sign = 1
        if self.at('sym', '-'):
            self.eat(); sign = -1
        elif self.at('sym', '+'):
            self.eat()
        v = sign * self.term()
        while self.at('sym', '+') or self.at('sym', '-'):
            op = self.eat()[1]
            t = self.term()
            v = v + t if op == '+' else v - t
        return v

    def starts_factor(self):
        k, v = self.peek()
        if k in ('num', 'letter', 'func'):
            return True
        if k == 'sym' and v in ('(', '{'):
            return True
        if k == 'cmd' and v in ('frac', 'sqrt', 'left', 'xi'):
            return True
        return False

    def term(self):
        v = self.factor()
        while True:
            if self.at('cmd', 'cdot') or self.at('sym', '*'):
                self.eat(); v = v * self.factor()
            elif self.at('sym', '/'):
                self.eat(); v = v / self.factor()
            elif self.starts_factor():
                v = v * self.factor()
            else:
                return v

    def group(self):
        self.eat('sym', '{')
        v = self.expr()
        self.eat('sym', '}')
        return v

    def factor(self):
        base = self.atom()
        if self.at('sym', '^'):
            self.eat()
            if self.at('sym', '{'):
                ex = self.group()
            else:
                ex = self.atom_simple()
            base = base ** ex
        return base

    def atom_simple(self):
        k, v = self.eat()
        if k == 'num':
            return sp.Rational(v)
        if k == 'letter':
            return self.letter(v)
        raise ValueError(f'bad simple atom {k} {v}')

    def letter(self, v):
        if v == 'x':
            return x
        if v == 'e':
            return sp.E
        if v == 'C':
            if self.at('sym', '_'):
                self.eat()
                if self.at('sym', '{'):
                    self.eat(); n = self.eat('num')[1]; self.eat('sym', '}')
                else:
                    n = self.eat('num')[1]
                return sp.Symbol('C' + n)
            return sp.Symbol('C')
        if v == 'd':
            raise ValueError('stray d')
        raise ValueError(f'unknown letter {v}')

    def func_arg(self):
        # {\left( e \right)} | \left( e \right) | ( e ) | { e } | simple factor
        if self.at('sym', '{'):
            self.eat()
            v = self.paren_or_expr()
            self.eat('sym', '}')
            return v
        if self.at('cmd', 'left') or self.at('sym', '('):
            return self.paren()
        return self.factor()

    def paren_or_expr(self):
        if self.at('cmd', 'left') and self.peek(1) == ('sym', '('):
            v = self.paren()
            # allow trailing pieces inside braces, e.g. {\left(x\right) + 1}
            while not self.at('sym', '}'):
                if self.at('sym', '+') or self.at('sym', '-'):
                    op = self.eat()[1]; t = self.term(); v = v + t if op == '+' else v - t
                else:
                    v = v * self.factor()
            return v
        return self.expr()

    def paren(self):
        if self.at('cmd', 'left'):
            self.eat(); self.eat('sym', '(')
            v = self.expr()
            self.eat('cmd', 'right'); self.eat('sym', ')')
            return v
        self.eat('sym', '(')
        v = self.expr()
        self.eat('sym', ')')
        return v

    def atom(self):
        k, v = self.peek()
        if k == 'num':
            self.eat(); return sp.Rational(v)
        if k == 'letter':
            self.eat(); return self.letter(v)
        if k == 'cmd' and v == 'xi':
            self.eat(); self.eat('sym', '_')
            if self.at('sym', '{'):
                self.eat(); self.eat('num'); self.eat('sym', '}')
            else:
                self.eat('num')
            return XI
        if k == 'sym' and v == '(':
            return self.paren()
        if k == 'sym' and v == '{':
            return self.group()
        if k == 'cmd' and v == 'left':
            if self.peek(1) == ('sym', '.'):
                return self.subs_derivative()
            return self.paren()
        if k == 'cmd' and v == 'sqrt':
            self.eat(); return sp.sqrt(self.group())
        if k == 'cmd' and v == 'frac':
            self.eat()
            # derivative operator \frac{d}{d x}
            if self.peek() == ('sym', '{') and self.peek(1) == ('letter', 'd') and self.peek(2) == ('sym', '}'):
                self.i += 3
                self.eat('sym', '{'); self.eat('letter', 'd')
                var = x
                if self.at('cmd', 'xi'):
                    self.eat(); self.eat('sym', '_'); self.eat('sym', '{'); self.eat('num'); self.eat('sym', '}'); var = XI
                else:
                    self.eat('letter', 'x')
                self.eat('sym', '}')
                f = self.factor()
                return sp.diff(f, var)
            a = self.group(); b = self.group()
            return a / b
        if k == 'func':
            self.eat()
            fn = FUNCS[v]
            power = None
            if self.at('sym', '^'):
                self.eat(); power = self.group() if self.at('sym', '{') else self.atom_simple()
            arg = self.func_arg()
            r = fn(arg)
            return r ** power if power is not None else r
        raise ValueError(f'unexpected token {k} {v} at {self.i}')

    def subs_derivative(self):
        # \left. BODY \right|_{\substack{ \xi_{1}=EXPR }}
        self.eat('cmd', 'left'); self.eat('sym', '.')
        body = self.expr()
        self.eat('cmd', 'right'); self.eat('sym', '|'); self.eat('sym', '_'); self.eat('sym', '{')
        self.eat('cmd', 'substack'); self.eat('sym', '{')
        self.eat('cmd', 'xi'); self.eat('sym', '_'); self.eat('sym', '{'); self.eat('num'); self.eat('sym', '}')
        self.eat('sym', '=')
        val = self.expr()
        self.eat('sym', '}'); self.eat('sym', '}')
        return body.subs(XI, val)


def parse(s):
    p = P(s)
    v = p.expr()
    if p.i != len(p.t):
        raise ValueError(f'trailing tokens at {p.i}: {p.t[p.i:p.i+6]}')
    return v


ORD2 = re.compile(r'^\s*(?P<a>[-+]?\s*\d*)\s*y\^\{\\prime\\prime\}\s*(?P<b>[-+]\s*\d*)\s*y\^\{\\prime\}\s*(?P<c>[-+]\s*\d*)\s*y\s*$')


def _coef(s):
    s = s.replace(' ', '')
    if s in ('', '+'):
        return 1
    if s == '-':
        return -1
    return int(s)


def parse_equation(s):
    """Return dict(order, a, b, c, rhs) meaning a*y'' + b*y' + c*y = rhs (order 2) or y' = rhs (order 1)."""
    lhs, rhs = s.split('=', 1)
    rhs_e = parse(rhs)
    l = lhs.strip()
    if l == 'y^{\\prime}':
        return dict(order=1, a=0, b=1, c=0, rhs=rhs_e)
    m = ORD2.match(l)
    if not m:
        raise ValueError(f'unknown lhs {l!r}')
    return dict(order=2, a=_coef(m['a']), b=_coef(m['b']), c=_coef(m['c']), rhs=rhs_e)


def parse_solution(s):
    s = s.strip()
    s = re.sub(r'^y\{\\left\(x \\right\)\}\s*=', '', s)
    s = re.sub(r'^y\s*=', '', s)
    return parse(s)

