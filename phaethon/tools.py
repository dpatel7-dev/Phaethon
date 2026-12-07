"""Phaethon's tools: Hyperion's other models, which it calls instead of guessing.

    look              a CSV table's columns, how many rows, and the first few (so it knows what to ask calc)
    calc              Kepler's exact calculator: arithmetic, and sums, means, counts... over a CSV table
    plan_deliveries   Orion: routes for vans from a CSV of stops (if Orion is next to this folder)
    home_decision     Hermes: what a home's heating should do right now (if Hermes, trained, is next to it)

Files are only ever read from the folder Phaethon was started in (or below it), and only .csv files.
"""
import contextlib
import io
import os
import sys

from . import calc

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _beside(*names):
    for n in names:
        p = os.path.join(os.path.dirname(HERE), n)
        if os.path.isdir(p):
            return p
    return None


def _csv(path, root):
    root = os.path.realpath(root)
    full = os.path.realpath(os.path.join(root, path))
    if not full.startswith(root + os.sep) or not full.lower().endswith('.csv'):
        raise ValueError('I can only read .csv files in %s' % root)
    if not os.path.exists(full):
        raise ValueError('there\'s no %s here' % path)
    return full


CALC = {'type': 'function', 'function': {
    'name': 'calc',
    'description': "Kepler's exact calculator. Use it for every number you would otherwise work out yourself. "
                   'Arithmetic: round(84.50 * (1 + 18/100) / 3, 2). Over a table (give its CSV file): '
                   'sum(amount), mean(amount | region=west, month=2026-03), count(amount | amount>500), '
                   'max, min, median; add "by column", "top 3" or "per month".',
    'parameters': {'type': 'object', 'properties': {
        'program': {'type': 'string', 'description': 'the calculation'},
        'table': {'type': 'string', 'description': 'a CSV file, for calculations over a table (optional)'}},
        'required': ['program']}}}

LOOK = {'type': 'function', 'function': {
    'name': 'look',
    'description': "A CSV table's columns, how many rows it has, and its first 3 rows. Look before using calc on a table.",
    'parameters': {'type': 'object', 'properties': {'table': {'type': 'string', 'description': 'the CSV file'}},
                   'required': ['table']}}}

DELIVERIES = {'type': 'function', 'function': {
    'name': 'plan_deliveries',
    'description': "Orion's delivery planner: routes for several vans from a CSV of stops (name, lat, lon, boxes, "
                   'from, to, minutes; the first row is where the vans start). Every route it gives is checked: '
                   'on time, never over a van\'s load.',
    'parameters': {'type': 'object', 'properties': {
        'stops': {'type': 'string', 'description': 'the CSV file of stops'},
        'vans': {'type': 'integer'}, 'van_holds': {'type': 'integer', 'description': 'boxes a van holds'},
        'start': {'type': 'string', 'description': 'when the vans leave, e.g. 9:00'},
        'end': {'type': 'string', 'description': 'when they must be back, e.g. 17:00'}},
        'required': ['stops']}}}

HOME = {'type': 'function', 'function': {
    'name': 'home_decision',
    'description': "Hermes's heating and cooling pilot: what the heat pump should do right now, with its safety rules.",
    'parameters': {'type': 'object', 'properties': {
        'inside': {'type': 'number', 'description': 'degrees C'}, 'outside': {'type': 'number'},
        'someone_home': {'type': 'boolean'}, 'minutes_until_home': {'type': 'number'},
        'price': {'type': 'number', 'description': '$ per kWh now'}, 'price_soon': {'type': 'number'},
        'hour': {'type': 'number', 'description': '0-24'}},
        'required': ['inside', 'outside', 'someone_home', 'price', 'hour']}}}


def look(path):
    import csv
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    if not rows:
        return 'it is empty'
    head, body = rows[0], rows[1:]
    out = ['columns: ' + ', '.join(head), 'rows: %d' % len(body)]
    if 'date' in [h.strip().lower() for h in head]:
        out.append('(a date column also gives month and year)')
    out += ['  ' + ', '.join(r) for r in body[:3]]
    return '\n'.join(out)


class Tools:
    def __init__(self, root='.'):
        self.root = root
        self.orion = _beside('Orion', 'orion')
        self.hermes = _beside('Hermes', 'hermes')
        self.home_model = os.path.join(self.hermes, 'runs', 'hermes', 'home.npz') if self.hermes else None
        self._home = None

    def specs(self):
        out = [LOOK, CALC]
        if self.orion:
            out.append(DELIVERIES)
        if self.home_model and os.path.exists(self.home_model):
            out.append(HOME)
        return out

    def run(self, name, args):
        """The tool's answer, as text (an error is an answer too: Phaethon reads it and can try again)."""
        try:
            if name == 'look':
                return look(_csv(args['table'], self.root))
            if name == 'calc':
                table = calc.Table.from_csv(_csv(args['table'], self.root)) if args.get('table') else None
                return calc.show(calc.run(str(args['program']), table))
            if name == 'plan_deliveries' and self.orion:
                return self._deliveries(args)
            if name == 'home_decision' and self.home_model:
                return self._home_decision(args)
            return 'error: there is no tool called %s' % name
        except (calc.CalcError, ValueError, KeyError, TypeError) as e:
            return 'error: %s' % e

    def _deliveries(self, args):
        if self.orion not in sys.path:
            sys.path.insert(0, self.orion)
        import plan                                           # Orion's plan.py
        argv = ['deliveries', _csv(args['stops'], self.root), '--vans', str(int(args.get('vans', 2))),
                '--start', str(args.get('start', '9:00')), '--end', str(args.get('end', '17:00')),
                '--model', os.path.join(self.orion, 'runs', 'orion', 'best.npz')]
        if args.get('van_holds'):
            argv += ['--van-holds', str(int(args['van_holds']))]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                plan.main(argv)
            except SystemExit as e:
                print(e)
        return out.getvalue().strip()

    def _home_decision(self, args):
        if self.hermes not in sys.path:
            sys.path.insert(0, self.hermes)
        from hermes.live import Home                          # Hermes's live.py
        self._home = self._home or Home(self.home_model)
        d = self._home.decide(inside=float(args['inside']), outside=float(args['outside']),
                              someone_home=bool(args['someone_home']), minutes_until_home=float(args.get('minutes_until_home', 0)),
                              price=float(args['price']), price_soon=float(args.get('price_soon', args['price'])), hour=float(args['hour']))
        return '%s (%s)' % (d['action'], d['why'])
