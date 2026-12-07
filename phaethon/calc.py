"""Kepler's calculator: it runs the little programs Kepler writes, exactly.

Kepler never works out digits itself. It reads the question (and the names of a table's columns) and writes
a short program; this file runs that program, with exact decimal arithmetic for money and numpy over the
table's columns, however many rows there are. So Kepler can't slip on a digit, and its working is the
program, which anyone can read and check.

    12 * (1 - 20/100) * (1 + 6.625/100)              arithmetic, exact (+ - * / ^, brackets)
    round(84.50 * 1.18 / 3, 2)                       round(x, places), ceil, floor, abs, min, max
    sum(amount)                                      a column of the table, added up
    mean(amount | region=west, month=2026-03)        only the rows where... (= != > < >= <=, commas mean "and")
    count(amount | amount>500)                       also max, min, median
    sum(amount) by region top 3                      once for each region, the biggest 3
    sum(amount | type=cost) per month                once for each month (from a date column)

A table is a CSV file (or columns in memory). A column called date (YYYY-MM-DD) also gives month (YYYY-MM)
and year (YYYY) to filter and group by.
"""
import csv
import math
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, getcontext

import numpy as np

getcontext().prec = 34
AGGS = ('sum', 'mean', 'count', 'max', 'min', 'median')
FUNCS = ('round', 'ceil', 'floor', 'abs', 'min', 'max')
TOKEN = re.compile(r'\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|[-+*/^(),|]))')


class CalcError(ValueError):
    """The program can't be run: what's wrong with it, in words."""


# ── tables ──────────────────────────────────────────────────────────────────────────────────────────

class Table:
    """Columns by name: numbers as float64, everything else as lower-case text."""

    def __init__(self, columns):
        self.cols = {}
        n = None
        for name, values in columns.items():
            arr = np.asarray(values)
            if arr.dtype.kind not in 'fiu':
                try:
                    arr = np.array([float(v) for v in arr], dtype=np.float64)
                except (TypeError, ValueError):
                    arr = np.array([str(v).strip().lower() for v in arr], dtype=object)
            else:
                arr = arr.astype(np.float64)
            self.cols[name.strip().lower()] = arr
            n = len(arr) if n is None else n
            if len(arr) != n:
                raise CalcError('column %s has %d rows, the others %d' % (name, len(arr), n))
        self.n = n or 0
        if 'date' in self.cols and self.cols['date'].dtype == object:
            d = self.cols['date']
            self.cols.setdefault('month', np.array([x[:7] for x in d], dtype=object))
            self.cols.setdefault('year', np.array([x[:4] for x in d], dtype=object))

    @classmethod
    def from_csv(cls, path):
        """A CSV with a header row. pandas reads it if it's there (fast for millions of rows); otherwise csv."""
        try:
            import pandas as pd
            df = pd.read_csv(path)
            return cls({c: df[c].to_numpy() for c in df.columns})
        except ImportError:
            with open(path, newline='', encoding='utf-8-sig') as f:
                rows = list(csv.reader(f))
            head, body = rows[0], rows[1:]
            return cls({h: [r[i] for r in body] for i, h in enumerate(head)})

    def schema(self, name='table'):
        """What Kepler reads about a table: its name and its columns (never the rows)."""
        return '%s: %s' % (name, ', '.join(c for c in self.cols if c not in ('month', 'year') or 'date' not in self.cols))


# ── reading a program ───────────────────────────────────────────────────────────────────────────────

def _tokens(text):
    out, at = [], 0
    text = text.strip()
    while at < len(text):
        m = TOKEN.match(text, at)
        if not m or m.end() == at:
            raise CalcError('I can\'t read "%s"' % text[at:at + 12])
        num, name, op = m.groups()
        out.append(('num', num) if num else ('name', name.lower()) if name else ('op', '^' if op == '**' else op))
        at = m.end()
    return out


class _Parser:
    def __init__(self, text):
        self.text = text
        self.filters = []
        # the part with the rows' conditions is read as it's written (values can be dates, words, numbers)
        self.toks = _tokens(re.sub(r'\|([^)]*)\)', lambda m: '| __f%d)' % self._keep(m.group(1)), text))
        self.i = 0

    def _keep(self, raw):
        self.filters.append(raw)
        return len(self.filters) - 1

    def peek(self, k=0):
        return self.toks[self.i + k] if self.i + k < len(self.toks) else (None, None)

    def take(self, want=None):
        t = self.peek()
        if t[0] is None or (want and t[1] != want):
            raise CalcError('expected %s in "%s"' % (want or 'more', self.text))
        self.i += 1
        return t

    def program(self):
        e = self.expr()
        mods = {}
        while self.peek()[0] == 'name' and self.peek()[1] in ('by', 'top', 'per'):
            word = self.take()[1]
            if word == 'top':
                kind, n = self.take()
                if kind != 'num' or '.' in n:
                    raise CalcError('top needs a whole number in "%s"' % self.text)
                mods['top'] = int(n)
            else:
                mods[word] = self.take()[1]
        if self.peek()[0] is not None:
            raise CalcError('"%s" has something left over at the end' % self.text)
        return e, mods

    def expr(self):
        node = self.term()
        while self.peek()[1] in ('+', '-'):
            node = (self.take()[1], node, self.term())
        return node

    def term(self):
        node = self.power()
        while self.peek()[1] in ('*', '/'):
            node = (self.take()[1], node, self.power())
        return node

    def power(self):
        node = self.unary()
        if self.peek()[1] == '^':
            self.take()
            node = ('^', node, self.power())
        return node

    def unary(self):
        if self.peek()[1] == '-':
            self.take()
            return ('neg', self.unary())
        return self.atom()

    def atom(self):
        kind, val = self.take()
        if kind == 'num':
            return ('num', Decimal(val))
        if val == '(':
            e = self.expr()
            self.take(')')
            return e
        if kind == 'name' and self.peek()[1] == '(':
            self.take('(')
            if val in AGGS and (self.peek()[0] == 'name' and self.peek(1)[1] in (')', '|') or self.peek()[1] in ('|', ')')):
                col = self.take()[1] if self.peek()[0] == 'name' else None
                where = None
                if self.peek()[1] == '|':
                    self.take('|')
                    ref = self.take()[1] or ''
                    if not (ref.startswith('__f') and ref[3:].isdigit() and int(ref[3:]) < len(self.filters)):
                        raise CalcError('I can\'t read the conditions in "%s"' % self.text)
                    where = self.filters[int(ref[3:])]
                self.take(')')
                return ('agg', val, col, where)
            if val not in FUNCS:
                raise CalcError('there\'s no %s() (there are %s)' % (val, ', '.join(AGGS + FUNCS)))
            args = [self.expr()]
            while self.peek()[1] == ',':
                self.take(',')
                args.append(self.expr())
            self.take(')')
            return ('fn', val, args)
        raise CalcError('"%s" doesn\'t make sense where it is in "%s"' % (val, self.text))


# ── running it ──────────────────────────────────────────────────────────────────────────────────────

COND = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(!=|>=|<=|=|>|<)\s*(.+?)\s*$')


def _rows(table, where, extra):
    if table is None:
        raise CalcError('that needs a table (a CSV), and there isn\'t one')
    keep = np.ones(table.n, dtype=bool)
    conds = [c for c in (where or '').split(',') if c.strip()] + extra
    for c in conds:
        m = COND.match(c)
        if not m:
            raise CalcError('I can\'t read the condition "%s"' % c.strip())
        col, op, val = m.group(1).lower(), m.group(2), m.group(3).strip().lower()
        if col not in table.cols:
            raise CalcError('there\'s no column %s (there are %s)' % (col, ', '.join(table.cols)))
        a = table.cols[col]
        if a.dtype == object:
            if op not in ('=', '!='):
                raise CalcError('%s is words, so only = and != work on it' % col)
            hit = a == val
        else:
            try:
                v = float(val)
            except ValueError:
                raise CalcError('%s is numbers, and %s isn\'t one' % (col, val)) from None
            hit = {'=': a == v, '!=': a != v, '>': a > v, '<': a < v, '>=': a >= v, '<=': a <= v}[op]
        keep &= hit if op != '!=' or a.dtype != object else (a != val)
    return keep


def _agg(fn, table, col, rows):
    if fn == 'count':
        return Decimal(int(rows.sum()))
    if col not in table.cols:
        raise CalcError('there\'s no column %s (there are %s)' % (col, ', '.join(table.cols)))
    a = table.cols[col]
    if a.dtype == object:
        raise CalcError('%s is words, so it can\'t be added up' % col)
    v = a[rows]
    if fn == 'sum':
        x = float(math.fsum(v))
    elif not len(v):
        raise CalcError('no rows matched, so there\'s no %s' % fn)
    else:
        x = float({'mean': np.mean, 'max': np.max, 'min': np.min, 'median': np.median}[fn](v))
    return Decimal(repr(round(x, 9)))


def _eval(node, table, extra):
    k = node[0]
    if k == 'num':
        return node[1]
    if k == 'neg':
        return -_eval(node[1], table, extra)
    if k == 'agg':
        return _agg(node[1], table, node[2], _rows(table, node[3], extra))
    if k == 'fn':
        args = [_eval(a, table, extra) for a in node[2]]
        name = node[1]
        if name == 'round':
            places = int(args[1]) if len(args) > 1 else 0
            return args[0].quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        if name == 'ceil':
            return Decimal(math.ceil(args[0]))
        if name == 'floor':
            return Decimal(math.floor(args[0]))
        if name == 'abs':
            return abs(args[0])
        return min(args) if name == 'min' else max(args)
    a, b = _eval(node[1], table, extra), _eval(node[2], table, extra)
    try:
        if k == '+':
            return a + b
        if k == '-':
            return a - b
        if k == '*':
            return a * b
        if k == '/':
            if b == 0:
                raise CalcError('that divides by zero')
            return a / b
        if b == b.to_integral_value() and abs(b) <= 1000:
            return a ** int(b)
        return Decimal(repr(float(a) ** float(b)))
    except InvalidOperation:
        raise CalcError('that number is too big or not a number') from None


def run(program, table=None):
    """Run a program. A number (Decimal), or with "by"/"per", a list of (group, number). Anything wrong with
    the program is a CalcError, in words, whatever it is."""
    try:
        return _run(program, table)
    except CalcError:
        raise
    except (ArithmeticError, ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError) as e:
        raise CalcError('I can\'t run "%s" (%s)' % (program[:60], type(e).__name__)) from None


def _run(program, table):
    p = _Parser(program)
    node, mods = p.program()
    group = mods.get('by') or mods.get('per')
    if not group:
        return _eval(node, table, [])
    if table is None or group not in table.cols:
        raise CalcError('there\'s no column %s to group by' % group)
    out = []
    for g in sorted(set(table.cols[group].tolist())):
        try:
            out.append((g if isinstance(g, str) else _fmt(Decimal(repr(g))), _eval(node, table, ['%s=%s' % (group, g)])))
        except CalcError:
            continue
    if 'top' in mods:
        out = sorted(out, key=lambda kv: kv[1], reverse=True)[:mods['top']]
    return out


def check(program):
    """None if the program can be read, or what's wrong with it (Kepler's first check of its own answer)."""
    try:
        _Parser(program).program()
        return None
    except CalcError as e:
        return str(e)
    except (ArithmeticError, ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError) as e:
        return 'I can\'t read it (%s)' % type(e).__name__


def _fmt(d):
    d = d.normalize() if d == d.to_integral_value() else d
    s = format(d, 'f')
    if '.' in s:
        s = s.rstrip('0').rstrip('.') if len(s.split('.')[1]) > 2 else s
    return s


def show(result):
    """The answer in words a person reads."""
    if isinstance(result, list):
        return '\n'.join('%s: %s' % (g, _fmt(v)) for g, v in result)
    return _fmt(result)
