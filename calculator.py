"""An exact step-by-step calculator for the model's `calculator` tool.

The expression is parsed with `ast` (never evaluated as Python) and worked out with exact fractions, one operation at
a time in the order of operations, so the model can explain each step to the user."""
from __future__ import annotations

import ast
from fractions import Fraction
import math
import re

MAX_DIGITS = 2000           # no result longer than this
MAX_STEPS = 60
SYMBOL = {ast.Add: '+', ast.Sub: '−', ast.Mult: '×', ast.Div: '÷', ast.FloorDiv: '÷ (whole part)', ast.Mod: 'mod',
          ast.Pow: '^'}
PRECEDENCE = {ast.Add: 1, ast.Sub: 1, ast.Mult: 2, ast.Div: 2, ast.FloorDiv: 2, ast.Mod: 2, ast.Pow: 4}
VERB = {ast.Add: 'Add', ast.Sub: 'Subtract', ast.Mult: 'Multiply', ast.Div: 'Divide', ast.FloorDiv: 'Divide',
        ast.Mod: 'Take the remainder of', ast.Pow: 'Raise'}
FUNCTIONS = {'sqrt': 'square root', 'abs': 'absolute value'}


class CalcError(ValueError):
    pass


# Longest phrase first. "600 to the power of 5" and a calculator call written in those words both become 600 ** 5.
_POWER = re.compile(
    r'(?i)\s*(?:raised\s+to(?:\s+the\s+power(?:\s+of)?)?|to\s+the\s+power(?:\s+of)?|'
    r'do\s+pot[eę]gi|[àa]\s+la\s+puissance)\s+')


def normalize(text: str) -> str:
    """Accept the ways people write maths: × ÷ ^ − , as decimal point, 'x' between numbers, '15% of 80'."""
    s = _POWER.sub(' ** ', text.strip().rstrip('=?.! '))
    s = s.replace('×', '*').replace('·', '*').replace('÷', '/').replace('−', '-').replace('–', '-').replace('^', '**')
    s = s.replace('√', 'sqrt')
    s = re.sub(r'(?i)\s+mod\s+', ' % ', s)
    s = re.sub(r'(?<=\d),(?=\d{1,2}\b)|(?<=\d),(?=\d{4,})', '.', s)           # 2,5 → 2.5 (not 1,000)
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)                                  # 1,000 → 1000
    s = re.sub(r'(?<=[\d)])\s*[xX]\s*(?=[\d(])', '*', s)
    s = re.sub(r'(\d+(?:\.\d+)?)\s*%\s*(?:of|z|de)\s+', r'(\1/100)*', s)       # 15% of 80
    s = re.sub(r'(\d+(?:\.\d+)?)\s*%(?!\s*\d)', r'(\1/100)', s)               # 15% alone
    s = re.sub(r'(?<=\d)\s*\(', '*(', s)                                       # 2(3+4) → 2*(3+4)
    return s


class Num:
    """A worked-out value: exact when possible, otherwise a float marked as approximate."""

    def __init__(self, value, exact=True):
        self.value, self.exact = value, exact

    def text(self) -> str:
        """Whole numbers as they are, short decimals as decimals (2.5), other fractions as a/b, floats rounded."""
        v = self.value
        if not self.exact:
            return _float_text(v)
        if v.denominator == 1:
            return str(v.numerator)
        short = _short_decimal(v)
        return short or f'{v.numerator}/{v.denominator}'

    def decimal(self) -> str:
        """For a fraction shown as a/b: its decimal value, marked ≈ when rounded."""
        if self.exact and self.value.denominator != 1 and not _short_decimal(self.value):
            return '≈ ' + _float_text(float(self.value))
        return ''

    @property
    def fraction(self) -> bool:
        return self.exact and self.value.denominator != 1 and not _short_decimal(self.value)


def _short_decimal(f: Fraction) -> str:
    """'2.5' for 5/2, '0.15' for 3/20; '' when the decimal does not end within 8 places."""
    if not _terminates(f):
        return ''
    for places in range(1, 9):
        scaled = f * 10 ** places
        if scaled.denominator == 1:
            sign = '-' if scaled < 0 else ''
            digits = str(abs(scaled.numerator)).rjust(places + 1, '0')
            return f'{sign}{digits[:-places]}.{digits[-places:]}'
    return ''


def _terminates(f: Fraction) -> bool:
    d = f.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def _float_text(v: float) -> str:
    if math.isinf(v) or math.isnan(v):
        raise CalcError('The result is too large to show.')
    text = f'{v:.10g}'
    if 'e' in text:
        mantissa, power = text.split('e')
        text = f'{mantissa} × 10^{int(power)}'
    return text


class Worker:
    def __init__(self):
        self.steps: list[str] = []          # English lines for the tool result
        self.facts: list[dict] = []         # the same steps as data, for a reply in the user's language

    def parse(self, text):
        try:
            tree = ast.parse(normalize(text), mode='eval').body
        except SyntaxError:
            raise CalcError('That is not an arithmetic expression the calculator can read. '
                            'Use numbers, + − × ÷ ^, brackets, %, sqrt() and abs().') from None
        self._check(tree)
        return tree

    def _check(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return
        if isinstance(node, ast.BinOp) and type(node.op) in SYMBOL:
            self._check(node.left), self._check(node.right)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            self._check(node.operand)
            return
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
                and len(node.args) == 1 and not node.keywords):
            self._check(node.args[0])
            return
        raise CalcError('Only numbers, + − × ÷ ^, brackets, %, sqrt() and abs() are supported.')

    # rendering the expression as it stands, with only the brackets it needs
    def render(self, node, parent=0, right=False) -> str:
        if isinstance(node, Num):
            text = node.text()
            if node.fraction or (text.startswith('-') and parent):
                return f'({text})' if parent else text
            return text
        if isinstance(node, ast.Constant):
            v = node.value
            text = str(v) if isinstance(v, int) else f'{v:g}' if abs(v) < 1e15 else repr(v)
            return text
        if isinstance(node, ast.UnaryOp):
            inner = self.render(node.operand, 3)
            text = ('-' if isinstance(node.op, ast.USub) else '+') + inner
            return f'({text})' if parent >= 3 else text
        if isinstance(node, ast.Call):
            return f'{node.func.id}({self.render(node.args[0])})'
        p = PRECEDENCE[type(node.op)]
        if isinstance(node.op, ast.Pow):
            text = f'{self.render(node.left, p + 1)} ^ {self.render(node.right, p)}'
        else:
            text = f'{self.render(node.left, p)} {SYMBOL[type(node.op)]} {self.render(node.right, p + 1)}'
        return f'({text})' if p < parent or (p == parent and right) else text

    def _reduce_one(self, parent, key) -> bool:
        """Find the first operation (left to right) whose inputs are already numbers, work it out, replace it."""
        node = parent[key] if isinstance(parent, list) else getattr(parent, key)
        if isinstance(node, Num):
            return False
        if isinstance(node, ast.Constant):
            value = node.value
            self._set(parent, key, Num(Fraction(value) if isinstance(value, int) else Fraction(str(value))))
            return True
        children = (['operand'] if isinstance(node, ast.UnaryOp) else ['left', 'right'] if isinstance(node, ast.BinOp)
                    else [('args', 0)])
        for child in children:
            target, name = (node.args, 0) if isinstance(child, tuple) else (node, child)
            current = target[name] if isinstance(target, list) else getattr(target, name)
            if not isinstance(current, Num):
                return self._reduce_one(target, name)
        self._set(parent, key, self._apply(node))
        return True

    @staticmethod
    def _set(parent, key, value):
        if isinstance(parent, list):
            parent[key] = value
        else:
            setattr(parent, key, value)

    def _apply(self, node) -> Num:
        if isinstance(node, ast.UnaryOp):
            a = node.operand
            return a if isinstance(node.op, ast.UAdd) else Num(-a.value, a.exact)
        if isinstance(node, ast.Call):
            a = node.args[0]
            if node.func.id == 'abs':
                result = Num(abs(a.value), a.exact)
                self.steps.append(f'The absolute value of {a.text()} is {result.text()}')
                self.facts.append({'op': 'abs', 'a': a.text(), 'result': result.text(), 'exact': True})
                return result
            if a.value < 0:
                raise CalcError(f'sqrt({a.text()}): a negative number has no real square root.')
            result = self._sqrt(a)
            self.steps.append(f'The square root of {a.text()} is {"" if result.exact else "about "}{result.text()}')
            self.facts.append({'op': 'sqrt', 'a': a.text(), 'result': result.text(), 'exact': result.exact})
            return result
        a, b = node.left, node.right
        op = type(node.op)
        result = self._binary(op, a, b)
        verb = VERB[op]
        if op is ast.Pow:
            phrase = f'{verb} {a.text()} to the power {b.text()}'
        elif op is ast.Mod:
            phrase = f'{verb} {a.text()} ÷ {b.text()}'
        else:
            phrase = f'{verb}: {a.text()} {SYMBOL[op]} {b.text()}'
        self.steps.append(f'{phrase} {"=" if result.exact else "≈"} {result.text()}')
        self.facts.append({'op': op.__name__, 'a': a.text(), 'b': b.text(), 'result': result.text(), 'exact': result.exact})
        return result

    def _sqrt(self, a: Num) -> Num:
        if a.exact:
            n, d = a.value.numerator, a.value.denominator
            rn, rd = math.isqrt(n), math.isqrt(d)
            if rn * rn == n and rd * rd == d:
                return Num(Fraction(rn, rd))
        return Num(math.sqrt(float(a.value)), exact=False)

    def _binary(self, op, a: Num, b: Num) -> Num:
        exact = a.exact and b.exact
        x, y = a.value, b.value
        if op in (ast.Div, ast.FloorDiv, ast.Mod) and y == 0:
            raise CalcError(f'{a.text()} ÷ 0: division by zero is not defined.')
        if op is ast.Pow:
            if exact and isinstance(y, Fraction) and y.denominator == 1:
                if abs(y.numerator) > 10_000 or (x != 0 and abs(y.numerator) * math.log10(max(abs(x.numerator), abs(x.denominator), 2)) > MAX_DIGITS):
                    raise CalcError('That power is too large to work out.')
                if x == 0 and y < 0:
                    raise CalcError('0 to a negative power is division by zero.')
                return Num(x ** int(y))
            if x < 0:
                raise CalcError('A negative number to a fractional power has no real value.')
            try:
                return Num(float(x) ** float(y), exact=False)
            except OverflowError:
                raise CalcError('That power is too large to work out.') from None
        if not exact:
            x, y = float(x), float(y)
        value = {ast.Add: lambda: x + y, ast.Sub: lambda: x - y, ast.Mult: lambda: x * y, ast.Div: lambda: x / y,
                 ast.FloorDiv: lambda: x // y, ast.Mod: lambda: x % y}[op]()
        if exact and max(len(str(value.numerator)), len(str(value.denominator))) > MAX_DIGITS:
            raise CalcError('The result is too large to show.')
        return Num(value if exact else float(value), exact)


def work(expression: str) -> dict:
    """Work the expression out. {'error': text} or {'start', 'steps' (English), 'facts', 'rests', 'result'}."""
    if not isinstance(expression, str) or not expression.strip():
        return {'error': 'give an arithmetic expression, for example "2 + 2 * 2".'}
    if len(expression) > 300:
        return {'error': 'the expression is longer than 300 characters.'}
    worker = Worker()
    try:
        tree = worker.parse(expression)
        start = worker.render(tree)
        holder = [tree]
        rests = []
        while not isinstance(holder[0], Num):
            before = len(worker.steps)
            if before >= MAX_STEPS:
                raise CalcError(f'That needs more than {MAX_STEPS} steps; split it into smaller parts.')
            worker._reduce_one(holder, 0)
            if len(worker.steps) > before:      # a real operation, not just reading a number
                rests.append('' if isinstance(holder[0], Num) else worker.render(holder[0]))
    except CalcError as error:
        return {'error': str(error)}
    except (OverflowError, ZeroDivisionError, RecursionError, MemoryError):
        return {'error': 'that calculation is too large to work out.'}
    return {'start': start, 'steps': worker.steps, 'facts': worker.facts, 'rests': rests, 'result': holder[0]}


def calculate(expression: str) -> str:
    """The tool's answer: the expression, each step with the expression after it, and the result."""
    done = work(expression)
    if 'error' in done:
        return f"Error: {done['error'][0].upper()}{done['error'][1:]}"
    start, result = done['start'], done['result']
    lines = [f'Step {i}: {step}' + (f'  →  {rest}' if rest else '')
             for i, (step, rest) in enumerate(zip(done['steps'], done['rests']), 1)]
    out = [f'Expression: {start}']
    if len(lines) > 1:
        out.append('Order of operations: brackets first, then powers, then × and ÷ from left to right, '
                   'then + and − from left to right.')
    out += lines
    answer = result.text()
    decimal = result.decimal()
    out.append(f'Result: {"" if result.exact else "≈ "}{answer}' + (f' {decimal}' if decimal else ''))
    return '\n'.join(out)


# Messages that are a calculation: the harness runs the calculator for them before MP-02 answers.
_WORDS = (r'(?:what\s+is|what\'s|whats|how\s+much\s+is|calculate|compute|evaluate|solve|work\s+out|'
          r'ile\s+(?:to\s+)?(?:jest|wynosi)|oblicz|policz|combien\s+(?:fait|font)|calcule[rz]?)')
_EXPR = r'[-+(√\d][\d\s.,+\-*/×÷x^()%√·−–]*'


def find_expression(text: str) -> str | None:
    """The arithmetic in a short message such as "2+2*2", "What is 17 * 23?" or "oblicz 15% z 80"; else None."""
    if not isinstance(text, str) or len(text) > 200 or '\n' in text.strip():
        return None
    s = text.strip()
    match = re.fullmatch(rf'\s*(?:{_WORDS}\s*:?\s*)?(?P<e>.+?)\s*[=?.!]*\s*', s, re.I)
    if not match:
        return None
    expr = _POWER.sub(' ** ', match.group('e'))
    expr = re.sub(r'(?i)\b(?:sqrt|square\s+root\s+of)\b\s*', 'sqrt ', expr).replace('sqrt (', 'sqrt(')
    expr = re.sub(r'(?i)sqrt\s+(\d+(?:\.\d+)?)', r'sqrt(\1)', expr)
    if not re.fullmatch(r'(?:sqrt|abs|of|z|de|mod|[\d\s.,+\-*/×÷xX^()%√·−–])+', expr, re.I):
        return None
    if len(re.findall(r'\d+(?:[.,]\d+)?', expr)) < 2 and 'sqrt' not in expr and '√' not in expr:
        return None
    if not re.search(r'[+\-*/×÷^%√−–]|sqrt|\bmod\b|\d\s*[xX]\s*\d', expr):
        return None
    probe = calculate(expr)
    return expr.strip() if not probe.startswith('Error') else None


# ---- the reply shown to the user ---------------------------------------------------------------------------------
TEXT = {
    'en': {'intro': 'Here is how to work out {e}:', 'rule': 'Brackets come first, then powers, then × and ÷, then + and −, '
           'each from left to right.', 'left': 'which leaves {r}', 'answer': 'So {e} = {v}.', 'approx': 'So {e} ≈ {v}.',
           'Add': 'Add', 'Sub': 'Subtract', 'Mult': 'Multiply', 'Div': 'Divide', 'FloorDiv': 'Divide (whole part)',
           'Mod': 'Remainder', 'Pow': 'Power', 'sqrt': 'Square root', 'abs': 'Absolute value', 'error': 'I could not work that out: {x}'},
    'pl': {'intro': 'Tak to policzysz: {e}', 'rule': 'Najpierw nawiasy, potem potęgi, potem × i ÷, na końcu + i −, '
           'zawsze od lewej do prawej.', 'left': 'zostaje {r}', 'answer': 'Czyli {e} = {v}.', 'approx': 'Czyli {e} ≈ {v}.',
           'Add': 'Dodaj', 'Sub': 'Odejmij', 'Mult': 'Pomnóż', 'Div': 'Podziel', 'FloorDiv': 'Podziel (część całkowita)',
           'Mod': 'Reszta z dzielenia', 'Pow': 'Potęga', 'sqrt': 'Pierwiastek', 'abs': 'Wartość bezwzględna',
           'error': 'Nie udało się tego policzyć: {x}'},
    'fr': {'intro': 'Voici comment calculer {e} :', 'rule': "D'abord les parenthèses, puis les puissances, puis × et ÷, "
           'puis + et −, chaque fois de gauche à droite.', 'left': 'il reste {r}', 'answer': 'Donc {e} = {v}.',
           'approx': 'Donc {e} ≈ {v}.', 'Add': 'Additionne', 'Sub': 'Soustrais', 'Mult': 'Multiplie', 'Div': 'Divise',
           'FloorDiv': 'Divise (partie entière)', 'Mod': 'Reste', 'Pow': 'Puissance', 'sqrt': 'Racine carrée',
           'abs': 'Valeur absolue', 'error': "Je n'ai pas pu le calculer : {x}"},
}
SIGN = {'Add': '+', 'Sub': '−', 'Mult': '×', 'Div': '÷', 'FloorDiv': '÷', 'Mod': 'mod', 'Pow': '^'}


def language(text: str) -> str:
    low = text.casefold()
    if re.search(r'[ąęłńśźżó]|\b(?:ile|oblicz|policz|jest|wynosi|z)\b', low):
        return 'pl'
    if re.search(r'\b(?:combien|calcule[rz]?|fait|font|de|quel)\b|[éèàç]', low):
        return 'fr'
    return 'en'


def explain(expression: str, lang: str = 'en') -> str:
    """A step-by-step answer for the user, written from the calculator's own steps."""
    t = TEXT.get(lang, TEXT['en'])
    done = work(expression)
    if 'error' in done:
        return t['error'].format(x=done['error'])
    start, result = done['start'], done['result']
    lines = [t['intro'].format(e=start), '']
    if len(done['facts']) > 1:
        lines += [t['rule'], '']
    for i, (fact, rest) in enumerate(zip(done['facts'], done['rests']), 1):
        equals = '=' if fact['exact'] else '≈'
        if fact['op'] in ('sqrt', 'abs'):
            body = f"{t[fact['op']]}: {fact['op']}({fact['a']}) {equals} {fact['result']}"
        else:
            body = f"{t[fact['op']]}: {fact['a']} {SIGN[fact['op']]} {fact['b']} {equals} {fact['result']}"
        lines.append(f'{i}. {body}' + (f" — {t['left'].format(r=rest)}" if rest else ''))
    value = result.text() + (f' {result.decimal()}' if result.decimal() else '')
    lines += ['', f"**{(t['answer'] if result.exact else t['approx']).format(e=start, v=value)}**"]
    text = '\n'.join(lines)
    return re.sub(r'(?<=\d)\.(?=\d)', ',', text) if lang in ('pl', 'fr') else text      # 0,15 in Polish and French
