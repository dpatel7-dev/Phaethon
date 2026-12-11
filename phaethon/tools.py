"""Phaethon's tools: Hyperion's other models, which it calls instead of guessing.

    look              a CSV table's columns, how many rows, and the first few (so it knows what to ask calc)
    calc              Kepler's exact calculator: arithmetic, and sums, means, counts... over a CSV table
    plan_deliveries   Orion: routes for vans from a CSV of stops (if Orion is next to this folder)
    home_decision     Hermes: what a home's heating should do right now (if Hermes, trained, is next to it)
    home_plan         Hermes: a home's heating over a whole night (or any hours), and what it costs
  new with Nyx (the same for one person or a company):
    plan_jobs         Orion: a crew's day of jobs (who does what, when), and re-planning the rest when it changes
    charge_plan       Hermes: when to charge an electric car (or a fleet of them) overnight, ready by morning
    building_plan     Hermes: an office building's heating and cooling for the day, zone by zone
    portfolio         Kepler: several markets in one account (if Kepler, with a trader, is next to this folder)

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


HOME_PLAN = {'type': 'function', 'function': {
    'name': 'home_plan',
    'description': "Hermes's heating and cooling pilot over a whole night (or any stretch of hours), deciding every 5 minutes: what "
                   'the heat pump does each hour, how warm the house stays while someone is home, and what it costs, next to an '
                   'ordinary thermostat. Leave out what you don\'t know (it assumes an average house) and say what you assumed.',
    'parameters': {'type': 'object', 'properties': {
        'inside': {'type': 'number', 'description': 'degrees C inside now'},
        'outside': {'type': 'number', 'description': 'degrees C outside now'},
        'outside_low': {'type': 'number', 'description': 'the night\'s lowest outside temperature (4 below now if not known)'},
        'start': {'type': 'string', 'description': 'when to start, like 21:00'},
        'until': {'type': 'string', 'description': 'when to stop, like 7:00'},
        'someone_home': {'type': 'boolean'},
        'minutes_until_home': {'type': 'number', 'description': 'if nobody is home yet: minutes until someone is'},
        'leave': {'type': 'string', 'description': 'when everyone leaves in the morning, like 8:00 (leave out if they stay)'},
        'price': {'type': 'number', 'description': '$ per kWh'},
        'night_price': {'type': 'number', 'description': 'a cheaper $ per kWh from 11 pm to 7 am, if there is one'},
        'house': {'type': 'string', 'enum': ['leaky', 'average', 'snug'], 'description': 'how well it keeps its heat'}},
        'required': ['inside', 'outside']}}}

JOBS = {'type': 'function', 'function': {
    'name': 'plan_jobs',
    'description': "Orion's planner for a crew's day: who does which job, and when, from a CSV of jobs (job, minutes, "
                   'skill, from, to, priority 1-5, after, lat, lon) and a CSV of people (name, skills separated by ;, start, '
                   'end, lat, lon). Every plan it gives is checked. When the day changes, give at (the time), add (a CSV of jobs that came in) and '
                   'late (jobs running over) to re-plan the rest of it.',
    'parameters': {'type': 'object', 'properties': {
        'jobs': {'type': 'string', 'description': 'the CSV file of jobs'},
        'people': {'type': 'string', 'description': 'the CSV file of people'},
        'at': {'type': 'string', 'description': 'when the day changed, e.g. 11:30 (only to re-plan)'},
        'add': {'type': 'string', 'description': 'a CSV file of jobs that came in (with at)'},
        'late': {'type': 'array', 'items': {'type': 'string'}, 'description': 'jobs running over, as "JOB NAME=MINUTES" (with at)'}},
        'required': ['jobs', 'people']}}}

CHARGE = {'type': 'function', 'function': {
    'name': 'charge_plan',
    'description': "Hermes's charging pilot: when to charge an electric car overnight so it's ready when it leaves, for "
                   'as little as it can. cars > 1 plans a whole fleet like it and gives the totals.',
    'parameters': {'type': 'object', 'properties': {
        'battery_now': {'type': 'number', 'description': '% charged when it plugs in'},
        'battery_needed': {'type': 'number', 'description': '% wanted by the time it leaves'},
        'battery_kwh': {'type': 'number', 'description': 'how big the battery is, kWh'},
        'plug_in': {'type': 'string', 'description': 'when it plugs in, e.g. 18:30'},
        'leave': {'type': 'string', 'description': 'when it leaves, e.g. 7:00'},
        'evening_price': {'type': 'number', 'description': '$ per kWh, 4-9 pm'},
        'night_price': {'type': 'number', 'description': '$ per kWh, midnight-6 am'},
        'cars': {'type': 'integer', 'description': 'how many cars like it (a fleet); default 1'}},
        'required': ['battery_now', 'battery_needed', 'plug_in', 'leave']}}}

BUILDING = {'type': 'function', 'function': {
    'name': 'building_plan',
    'description': "Hermes's building pilot: an office building's heating and cooling for a weekday, zone by zone, "
                   'keeping people comfortable while cutting the bill and the day\'s highest draw (the demand charge).',
    'parameters': {'type': 'object', 'properties': {
        'outside': {'type': 'number', 'description': 'the day\'s average outside temperature, °C'},
        'swing': {'type': 'number', 'description': 'how much warmer the afternoon is than the average, °C'},
        'size_kw': {'type': 'number', 'description': 'the heating and cooling plant\'s size, kW'},
        'how_full': {'type': 'number', 'description': '0-1: how full the building gets'},
        'peak_price': {'type': 'number', 'description': '$ per kWh, 1-7 pm'},
        'demand_charge': {'type': 'number', 'description': '$ per kW of the day\'s highest draw'}},
        'required': ['outside']}}}

PORTFOLIO = {'type': 'function', 'function': {
    'name': 'portfolio',
    'description': "Kepler's trader over several markets in one account: each market's share (calmer ones get more) and "
                   'whether to be in or out of each, from CSVs of daily prices (date, close). Not financial advice.',
    'parameters': {'type': 'object', 'properties': {
        'prices': {'type': 'array', 'items': {'type': 'string'}, 'description': 'two or more CSV files, one a market'}},
        'required': ['prices']}}}

NYX = [JOBS, CHARGE, BUILDING, PORTFOLIO]


def hours(t):
    """'18:30' or '18.5' -> 18.5"""
    t = str(t).strip().lower().replace('am', '').replace('pm', '')
    if ':' in t:
        h, m = t.split(':', 1)
        return int(h) % 24 + int(m) / 60.0
    return float(t) % 24


def clock(h):
    m = int(round(float(h) * 60)) % (24 * 60)
    return '%d:%02d' % (m // 60, m % 60)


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
    def __init__(self, root='.', models=None):
        """root: the only folder the tools read files from. models: trained files to use instead of the ones in each
        model's runs/ folder (an API serving a line passes that line's): home, routes, crew, ev, building, trader."""
        self.root = root
        self.models = dict(models or {})
        self.orion = _beside('Orion', 'orion')
        self.hermes = _beside('Hermes', 'hermes')
        self.home_model = self.models.get('home') or (os.path.join(self.hermes, 'runs', 'hermes', 'home.npz') if self.hermes else None)
        self.kepler = _beside('Kepler', 'kepler')
        self._home = None

    def specs(self):
        out = [LOOK, CALC]
        if self.orion:
            out.append(DELIVERIES)
        if self.home_model and os.path.exists(self.home_model):
            out += [HOME, HOME_PLAN]
        if self.orion:
            out.append(JOBS)
        if self.hermes and self._hermes_has('ev'):
            out += [CHARGE, BUILDING]
        if self.kepler and os.path.exists(self._trader_path()):
            out.append(PORTFOLIO)
        return out

    def _hermes_has(self, skill):
        if self.hermes not in sys.path:
            sys.path.insert(0, self.hermes)
        try:
            from hermes.skills import SKILLS
        except ImportError:
            return False
        return skill in SKILLS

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
            if name == 'home_plan' and self.hermes:
                return self._home_plan(args)
            if name == 'plan_jobs' and self.orion:
                return self._jobs(args)
            if name == 'charge_plan' and self.hermes:
                return self._charge(args)
            if name == 'building_plan' and self.hermes:
                return self._building(args)
            if name == 'portfolio' and self.kepler:
                return self._portfolio(args)
            return 'error: there is no tool called %s' % name
        except (calc.CalcError, ValueError, KeyError, TypeError) as e:
            return 'error: %s' % e

    def _deliveries(self, args):
        if self.orion not in sys.path:
            sys.path.insert(0, self.orion)
        import plan                                           # Orion's plan.py
        argv = ['deliveries', _csv(args['stops'], self.root), '--vans', str(int(args.get('vans', 2))),
                '--start', str(args.get('start', '9:00')), '--end', str(args.get('end', '17:00')),
                '--model', self.models.get('routes') or os.path.join(self.orion, 'runs', 'orion', 'best.npz')]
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

    def _home_plan(self, args):
        if self.hermes not in sys.path:
            sys.path.insert(0, self.hermes)
        from hermes.live import HOUSES, Home, night
        home = None
        if self.home_model and os.path.exists(self.home_model):
            self._home = self._home or Home(self.home_model)
            home = self._home
        kw = {'inside': float(args['inside']), 'outside': float(args['outside']), 'start': hours(args.get('start') or '21:00'),
              'until': hours(args.get('until') or '7:00'), 'someone_home': bool(args.get('someone_home', True)),
              'minutes_until_home': float(args.get('minutes_until_home') or 0), 'price': float(args.get('price') or 0.15),
              'house': str(args.get('house') or 'average').lower()}
        if args.get('outside_low') is not None:
            kw['outside_low'] = float(args['outside_low'])
        if args.get('leave') not in (None, ''):
            kw['leave'] = hours(args['leave'])
        if args.get('night_price') is not None:
            kw['night_price'] = float(args['night_price'])
        if not -15 <= kw['inside'] <= 45 or not -45 <= kw['outside'] <= 50:
            raise ValueError('inside and outside are degrees C (inside -15 to 45, outside -45 to 50)')
        if kw['house'] not in HOUSES:
            raise ValueError('house: leaky, average or snug')
        if not 0 <= kw['price'] <= 5 or not 0 <= kw.get('night_price', 0) <= 5:
            raise ValueError('prices are $ per kWh (0 to 5)')
        n = night(home, **kw)
        plain = night(None, **kw) if home is not None else None
        low = n['outside_low']
        lines = ['Planned by %s for %s house, %s-%s (outside %.0f°C now, %.0f°C at the coldest; power $%.2f/kWh%s).' % (
            n['by'] if home is not None else 'the ordinary thermostat (no trained Hermes here)', 'a ' + n['house'] if n['house'] != 'average' else 'an average',
            clock(kw['start']), clock(n['until']), kw['outside'], low, kw['price'],
            ', $%.2f from 23:00 to 7:00' % kw['night_price'] if 'night_price' in kw else '')]
        for h in n['hours']:
            did = ', '.join('%s %d min' % (a, m) for a, m in sorted(h['minutes'].items(), key=lambda x: -x[1]))
            mins = sum(h['minutes'].values())
            home_min = h.get('home_minutes', mins if h['home'] else 0)
            who = ('(someone home)' if home_min >= mins else '(nobody home)' if not home_min else
                   '(someone home from %s)' % clock(h['from'] + (mins - home_min) / 60) if not h['home'] else
                   '(everyone out from %s)' % clock(h['from'] + home_min / 60))
            lines.append('  %-5s  %4.1f°C  %-34s %s' % (clock(h['from']), h['inside'], did, who))
        if n['coldest_home'] is not None:
            if n['arrive']:
                lines.append('Someone\'s home from %s%s.' % (clock(kw['start'] + n['arrive'] / 60),
                                                         ': already 20°C or warmer' if n['warm_at_arrival'] else ': not 20°C yet when they arrive'))
            lines.append('While someone\'s home: coldest %.1f°C; below 20°C for %d minutes in all.' % (n['coldest_home'], n['cold_minutes']))
        lines.append('At %s it\'s %.1f°C inside.' % (clock(n['until']), n['end_inside']))
        lines.append('Electricity: %.1f kWh, $%.2f.' % (n['kwh'], n['cost']))
        if plain:
            lines.append('An ordinary thermostat: %.1f kWh, $%.2f, below 20°C for %d minutes while someone\'s home.' % (
                plain['kwh'], plain['cost'], plain['cold_minutes']))
        return '\n'.join(lines)

    def _jobs(self, args):
        if self.orion not in sys.path:
            sys.path.insert(0, self.orion)
        import plan                                           # Orion's plan.py
        argv = ['jobs', _csv(args['jobs'], self.root), _csv(args['people'], self.root),
                '--model', self.models.get('crew') or os.path.join(self.orion, 'runs', 'orion', 'crew.npz')]
        if args.get('at'):
            argv += ['--at', clock(hours(args['at']))]
            if args.get('add'):
                argv += ['--add', _csv(args['add'], self.root)]
            for item in args.get('late') or []:
                argv += ['--late', str(item)]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                plan.main(argv)
            except SystemExit as e:
                print(e)
        return out.getvalue().strip().replace(os.path.realpath(self.root) + os.sep, '')

    def _pilot(self, skill):
        """Hermes's trained pilot for a skill (runs/hermes/SKILL.npz), or None: then its ordinary rule decides."""
        if self.hermes not in sys.path:
            sys.path.insert(0, self.hermes)
        path = self.models.get(skill) or os.path.join(self.hermes, 'runs', 'hermes', skill + '.npz')
        if not os.path.exists(path):
            return None, None
        from hermes.policy import Pilot
        import hyperion_engine
        return Pilot.load(path)[0], hyperion_engine.Engine('numpy')

    def _fly(self, skill, like, n=1):
        """One day (or night) of a skill with these settings: (the world afterwards, the actions taken, who decided)."""
        if self.hermes not in sys.path:
            sys.path.insert(0, self.hermes)
        from hermes import skills
        pilot, eng = self._pilot(skill)
        decide = (lambda obs, env: pilot.scores(eng, obs).argmax(1)) if pilot else skills.SKILLS[skill].rule
        skills.set_like(like)
        try:
            env = skills.make(skill, n, seed=0)
            acts = []
            while not env.done.all():
                safe = env.safe(decide(env.observe(), env).copy())
                acts.append(safe.copy())
                env.step(safe)
        finally:
            skills.set_like({})
        return env, acts, 'Hermes' if pilot else 'the ordinary rule (no trained Hermes here)'

    def _charge(self, args):
        cars = max(1, min(5000, int(args.get('cars') or 1)))
        like = {'soc': float(args['battery_now']) / 100, 'need': float(args['battery_needed']) / 100,
                'arrive': hours(args['plug_in']), 'leave': hours(args['leave'])}
        for k, key in (('cap', 'battery_kwh'), ('peak', 'evening_price'), ('night', 'night_price')):
            if args.get(key) is not None:
                like[k] = float(args[key])
        if not 0 <= like['soc'] <= 1 or not 0 < like['need'] <= 1:
            raise ValueError('battery_now and battery_needed are percentages (0-100)')
        env, acts, by = self._fly('ev', like, cars)
        if cars > 1:
            return ('%d cars, planned by %s: $%.2f to charge them all, %d ready on time; %.1f kWh short in all.'
                    % (cars, by, env.cost.sum(), int((env.short < 0.5).sum()), env.short.sum()))
        names = env.ACTIONS
        spans, last = [], None
        for t, a in enumerate(acts):
            a = int(a[0])
            if a != last:
                spans.append([a, t, t + 1])
                last = a
            else:
                spans[-1][2] = t + 1
        start = 12.0
        lines = ['Planned by %s. Charging (times of day):' % by]
        for a, t0, t1 in spans:
            if a:
                lines.append('  %s-%s  %s' % (clock(start + t0 * env.DT), clock(start + t1 * env.DT), names[a]))
        if len(lines) == 1:
            lines.append('  no charging needed')
        lines.append('Ready at %s with %.0f%% (wanted %.0f%%); it costs $%.2f.' % (clock(like['leave']), 100 * env.soc[0], 100 * like['need'], env.cost[0]))
        if env.short[0] > 0.5:
            lines.append('There isn\'t time to reach %.0f%%: it will be %.1f kWh short.' % (100 * like['need'], env.short[0]))
        return '\n'.join(lines)

    def _building(self, args):
        like = {'mean_out': float(args['outside'])}
        for k, key in (('swing', 'swing'), ('size', 'size_kw'), ('people', 'how_full'), ('peak', 'peak_price'), ('demand', 'demand_charge')):
            if args.get(key) is not None:
                like[k] = float(args[key])
        env, acts, by = self._fly('building', like)
        if self.hermes not in sys.path:
            sys.path.insert(0, self.hermes)
        from hermes import skills
        skills.set_like(like)
        try:
            plain = skills.run('building', skills.SKILLS['building'].rule, n=1, seed=0)
        finally:
            skills.set_like({})
        names = env.ACTIONS
        hourly = {}
        for t, a in enumerate(acts):
            hourly.setdefault(int(t * env.DT), []).append(names[int(a[0])])
        lines = ['Planned by %s. Hour by hour (what the plant mostly does):' % by]
        for h in range(5, 21):
            if h in hourly:
                lines.append('  %2d:00  %s' % (h, max(set(hourly[h]), key=hourly[h].count)))
        lines.append('The day: $%.2f (an ordinary thermostat: $%.2f), highest draw %.0f kW (%.0f), %.1f degree-hours outside '
                     'comfort while people are in (%.1f).' % (env.cost[0], plain.cost[0], env.peak_kw[0], plain.peak_kw[0], env.off[0], plain.off[0]))
        return '\n'.join(lines)

    def _trader_path(self):
        return self.models.get('trader') or os.path.join(self.kepler, 'runs', 'kepler', 'trader-base.npz')

    def _portfolio(self, args):
        paths = [_csv(p, self.root) for p in args.get('prices') or []]
        if len(paths) < 2:
            raise ValueError('portfolio needs two or more CSV files of prices')
        if not os.path.exists(self._trader_path()):
            return 'error: Kepler has no trader yet (python3 trade.py base, in Kepler\'s folder)'
        if self.kepler not in sys.path:
            sys.path.insert(0, self.kepler)
        import hyperion_engine
        from kepler import market
        from kepler.portfolio import run
        from kepler.trader import Trader
        ms = [market.read(p, name=os.path.splitext(os.path.basename(p))[0]) for p in paths]
        r = run(Trader.load(self._trader_path())[0], hyperion_engine.Engine('numpy'), ms)
        acct, even = r['account'].summary(), r['even_hold'].summary()
        words = {1.0: 'all in', 0.5: 'half in', 0.0: 'out (in cash)', -0.5: 'betting half on a fall', -1.0: 'betting all on a fall'}
        out = ['%d markets, one account, %d days (%s to %s):' % (len(ms), acct['days'], r['days'][0], r['days'][-1]),
               '  Kepler: %+.1f%% a year, worst drop %.0f%%' % (100 * acct['yearly'], 100 * acct['worst_drop']),
               '  the same money split evenly, bought and held: %+.1f%% a year, worst drop %.0f%%' % (100 * even['yearly'], 100 * even['worst_drop']),
               'Now (after the last close):']
        for e in r['each']:
            out.append('  %s: %.0f%% of the account, %s' % (e['name'], 100 * e['share_now'], words.get(round(e['holds_now'] * 2) / 2, 'in')))
        out.append('(Not financial advice.)')
        return '\n'.join(out)
