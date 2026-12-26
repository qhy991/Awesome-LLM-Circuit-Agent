"""Recalculate acceptance, rank changes and selection loss from the published counts."""
import csv
import itertools
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from statistics import median
from pathlib import Path


def recover_count(percentage, n):
    value = Decimal(percentage)
    tolerance = Decimal(5).scaleb(value.as_tuple().exponent - 1)
    count, = (i for i in range(n + 1) if abs(100*i - n*value) <= n*tolerance)
    return count


def order(scores, repeats):
    best_early, best_final = map(max, zip(*scores.values()))
    early = [s for s, (x, y) in scores.items() if x == best_early]
    final = [s for s, (x, y) in scores.items() if y == best_final]
    losses = [best_final - scores[s][1] for s in early]
    pairs = []
    for (u, x), (v, y) in itertools.combinations(scores.items(), 2):
        first, last = x[0] - y[0], x[1] - y[1]
        direction = 'flip' if first * last < 0 else 'same' if first * last > 0 else 'tie'
        certified = direction == 'flip' and repeats is not None and min(abs(first), abs(last)) > repeats
        pairs.append(dict(left=u, right=v, initial_gap=first, final_gap=last,
                          direction=direction, certified=int(certified)))
    return early, final, min(losses), max(losses), pairs


def compare(scores, n, repeats=None, unit=" points"):
    early, final, lo, hi, pairs = order(scores, repeats)
    if n is not None:
        unit = f"/{n}"
    loss = f"{lo}{unit}" if lo == hi else f"{lo}{unit} to {hi}{unit}"
    print(f"  initial leaders ({scores[early[0]][0]}{unit}): {', '.join(early)}")
    print(f"  final leaders ({scores[final[0]][1]}{unit}): {', '.join(final)}")
    print(f"  selection loss: {loss}")
    ties = sum(p['direction'] == 'tie' for p in pairs)
    flips = [p for p in pairs if p['direction'] == 'flip']
    robust = sum(p['certified'] for p in flips)
    print(f"  reversals {len(flips)}/{len(pairs)-ties}  ties omitted {ties}")
    certification = f"{robust} of {len(flips)} observed" if repeats is not None else "n/a"
    print(f"  reversals certified after any one task deletion: {certification}")
    for p in flips:
        note = "  [survives dropping any one task]" if p['certified'] else ""
        print(f"    {p['left']} vs {p['right']}  gaps {p['initial_gap']:+}, {p['final_gap']:+}{note}")
    return len(flips), ties, robust


def atlas_bounds(scores, n, r):
    """IC-Atlas digital. Allow new ties when both leaders are recomputed."""
    threshold = max(x for x, y in scores.values()) - r
    possible = [s for s, (x, y) in scores.items() if x >= threshold]
    final_floor = max(y for x, y in scores.values()) - r
    choice_ceiling = max(scores[s][1] for s in possible)
    lower = max(0, final_floor - choice_ceiling)
    print(f"  after deleting any one task, initial leaders must come from: {', '.join(possible)}")
    print(f"  best final count >= {final_floor}, initial choice <= {choice_ceiling} final passes")
    print(f"  selection loss after re-ranking: at least {lower}/{n-r} under any tie break")

    a = scores["Claude Opus 5.5"][1]
    b = scores["GPT-6 Astra"][1]
    low, high = max(0, a + b - n), min(a, b)
    print(f"  Opus and Astra final passes ({a}, {b}) in {n} hypothetical paired slots")
    print(f"    both {low}..{high}, Opus only {a-high}..{a-low}, Astra only {b-high}..{b-low}")
    print("    These are bounds. No same-seed pairing is documented.")
    tasks = n // r
    fewest_shared = max(0, (a+r-1)//r + (b+r-1)//r - tasks)
    print(f"  tasks with at least one pass each by both systems: {fewest_shared}..{min(tasks,a,b)} of {tasks}")


def load_csv(name):
    with (Path(__file__).parent / 'data' / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def decode(value, n, fmt):
    if fmt == 'count':
        return int(value)
    if fmt == 'fraction':
        return recover_count(Decimal(value).scaleb(2), n)
    if fmt == 'percent':
        return recover_count(value, n)
    if fmt == 'truncated':
        v = Decimal(value)
        step = Decimal(1).scaleb(v.as_tuple().exponent)
        count, = (i for i in range(n + 1) if n*v <= 100*i < n*(v+step))
        return count
    raise ValueError(fmt)


def metrics(n, a, b):
    return dict(attempts=n, initial=a, final=b, lost=a-b, initial_pct=round(100*a/n, 4),
                final_pct=round(100*b/n, 4), drop_pp=round(100*(a-b)/n, 4),
                retention_pct=round(100*b/a, 4) if a else '')


def sensitivity(dest):
    panels = {p['panel']: p for p in load_csv('panels.csv')}
    screened = {r['fulltext_id'] for r in load_csv('fulltext.csv') if r['decision'] == 'A'}
    index = [k for k, p in panels.items() if p['scope'] == 'index']
    if {panels[k]['fulltext_id'] for k in index} != screened:
        raise ValueError("Index does not cover the screening candidates")
    cells = defaultdict(list)
    for r in load_csv('observations.csv'):
        n = int(r['tasks']) * int(r['repeats'])
        a, b = [decode(r[c], n, r['format']) for c in ('initial', 'final')]
        if not 0 <= b <= a <= n or n <= 0:
            raise ValueError(r)
        cells[r['panel']].append(dict(**r, n=n, a=a, b=b))
    if cells.keys() != panels.keys():
        raise ValueError("Observation and panel IDs differ")

    results, systems, pairs, summaries = [], [], [], []

    def evaluate(k, rows, view='index'):
        grouped = defaultdict(dict)
        for r in rows:
            by_block = grouped[r['system']]
            if r['block'] in by_block:
                raise ValueError(f"Repeated block in {k}: {r}")
            by_block[r['block']] = r
        # A system must cover exactly the same blocks with the same sampling plan.
        plan, = {tuple(sorted((b, r['tasks'], r['repeats']) for b, r in block.items()))
                 for block in grouped.values()}
        repeats, = {int(rep) for _, _, rep in plan}
        n = sum(int(t)*int(rep) for _, t, rep in plan)
        info = dict(panel=k, fulltext_id=panels[k]['fulltext_id'], view=view,
                    stratum=panels[k]['stratum'], study=panels[k]['study'])
        scores = {}
        for name, block in grouped.items():
            a, b = [sum(r[c] for r in block.values()) for c in ('a', 'b')]
            scores[name] = (a, b)
            systems.append(dict(**info, system=name, **metrics(n, a, b)))
        if len(scores) < 2:
            raise ValueError(f"Missing comparator in {k}")
        early, final, lo, hi, comparisons = order(scores, repeats)
        pairs.extend(dict(**info, **p) for p in comparisons)
        a, b = map(sum, zip(*scores.values()))
        directions = Counter(p['direction'] for p in comparisons)
        results.append(dict(**info, systems=len(scores), tasks=n//repeats, repeats=repeats,
                            n_per_system=n, **metrics(n*len(scores), a, b),
                            flips=directions['flip'], untied=len(comparisons)-directions['tie'],
                            ties=directions['tie'], certified=sum(p['certified'] for p in comparisons),
                            early_winners=len(early), final_winners=len(final),
                            loss_min=lo, loss_max=hi, initial_leaders=' | '.join(early),
                            final_leaders=' | '.join(final)))
    for k in index:
        evaluate(k, cells[k])
    main = results.copy()
    print("Index comparisons: unique early winner", sum(r["early_winners"] == 1 for r in main),
          "tie with possible loss", sum(r["early_winners"] > 1 and r["loss_max"] > 0 for r in main),
          "tie without loss", sum(r["early_winners"] > 1 and r["loss_max"] == 0 for r in main))
    print("All initially tied:", [r["study"] for r in main if r["early_winners"] == r["systems"]])
    for k, p in panels.items():
        if p['scope'] == 'alternative':
            evaluate(k, cells[k], 'additional table')
    for k, chosen, label in [
        ('067a', lambda r: r['model'] == 'GPT-5.2', 'GPT-5.2'),
        ('067a', lambda r: r['model'] == 'DeepSeek-3.2', 'DeepSeek-3.2'),
        ('067a', lambda r: not r['system'].startswith('Single'), 'multi-agent only'),
        ('106a', lambda r: r['model'] == 'GPT-5-mini', 'GPT-5-mini'),
        ('106a', lambda r: '+ KG' in r['system'], 'KG only'),
        ('150a', lambda r: r['block'] not in {'1', '2', '7'}, 'omit 1,2,7'),
        ('200a', lambda r: r['system'] != 'VerilogCoder', 'omit VerilogCoder')]:
        evaluate(k, [r for r in cells[k] if chosen(r)], label)
    for name in ('Easy', 'Medium', 'Hard'):
        evaluate('067a', [r for r in cells['067a'] if r['block'] == name], name)
    for spec in ('A', 'B'):
        evaluate('075a', [r for r in cells['075a'] if r['block'].endswith(spec)], 'spec '+spec)
    for k in ('009a', '058a', '075a'):
        by_task = defaultdict(list)
        for r in cells[k]:
            task = r['block'][:-2] if k == '075a' else r['block']
            by_task[task].append(r)
        for omitted in sorted(by_task):
            evaluate(k, [r for t in by_task if t != omitted for r in by_task[t]], 'omit '+omitted)
    evaluate('027k', [r for r in cells['027i'] if r['system']=='Toolkit'] + cells['027k'],
             'contract on vs off')
    # The three MAGE IP groups cover the same 60 tasks as the published aggregate.
    mage = cells['200b']
    totals = tuple(sum(r[c] for r in mage) for c in ('n','a','b'))
    if totals != (60, decode('61.6',60,'truncated'), decode('21.6',60,'truncated')):
        raise ValueError('LocalV truncation check')
    aggregate = dict(mage[0], n=60, tasks='60', block='all', a=totals[1], b=totals[2])
    evaluate('200b', cells['200a'] + [aggregate], 'include truncated MAGE')
    evaluate('200c', [r for r in cells['200a'] if r['system']=='LocalV Claude'] + cells['200c'],
             'index on vs off')

    def summarize(label, group):
        # We rank systems by SDC's rounded five-run means. For groups that include
        # SDC, we skip retention summaries and single-task deletion certificates.
        exact = not any(r.get('reported_as') == 'mean5' for r in group)
        values = [100*r['final']/r['initial'] for r in group if exact and r['initial']]
        unique = [r for r in group if r['early_winners'] == 1]
        summaries.append(dict(scenario=label, papers=len({r['fulltext_id'] for r in group}),
            panels=len(group), with_loss=sum(r['lost']>0 for r in group),
            with_flip=sum(r['flips']>0 for r in group),
            with_certified_flip=sum(r['certified']>0 for r in group) if exact else '',
            no_common_leader=sum(r['loss_min']>0 for r in group),
            tie_break_matters=sum(r['loss_max']>0 and r['loss_min']==0 for r in group),
            no_untied_pairs=sum(r['untied']==0 for r in group),
            min_R=round(min(values),4) if values else '',
            median_R=round(median(values),4) if values else '',
            max_R=round(max(values),4) if values else '',
            no_selection_loss=sum(r['loss_max']==0 for r in group),
            unique_initial=len(unique),
            unique_maintained=sum(r['loss_max']==0 for r in unique),
            unique_retained_alone=sum(r['loss_max']==0 and r['final_winners']==1 for r in unique)))

    summarize('index', main)
    for s in sorted({r['stratum'] for r in main}):
        summarize(s, [r for r in main if r['stratum']==s])
    for name, excluded in [('omit flagged', {'143a','150a'}),
                           ('designs only', {'106a','150a'}),
                           ('omit flagged and verification', {'106a','143a','150a'}),
                           ('omit repeated tasks', {'075a','096a','143a'}),
                           ('one benchmark per paper: retain RTLLM', {'098b'}),
                           ('one benchmark per paper: retain Human', {'098a'})]:
        summarize(name, [r for r in main if r['panel'] not in excluded])
    summarize('direct counts or statuses', [r for r in main if all(
        c['format']=='count' for c in cells[r['panel']])])
    summarize('fixed GPT-5.2 in Veri-Sure', [r for r in main if r['panel']!='067a'] +
              [r for r in results if r['view']=='GPT-5.2'])
    contract, = [r for r in results if r['panel']=='027k']
    replaced = [contract if r['panel']=='027a' else r for r in main]
    summarize('replace VeriMA by contract', replaced)
    for paper in sorted(screened):
        summarize('omit '+paper, [r for r in main if r['fulltext_id'] != paper])

    def reference(name):
        repeats = repetitions.get(name)
        group = studies[name]
        scores = {s: (x, y) for s, _, x, y, _ in group}
        early, final, lo, hi, ranks = order(scores, repeats)
        a, b = map(sum, zip(*scores.values()))
        return dict(panel=name, fulltext_id=group[0][4]['version'], reported_as=group[0][4]['reported_as'],
                    initial=a, final=b,
                    systems=len(scores), early_winners=len(early), final_winners=len(final),
                    lost=a-b, flips=sum(p['direction']=='flip' for p in ranks),
                    untied=sum(p['direction']!='tie' for p in ranks),
                    certified=sum(p['certified'] for p in ranks) if repeats is not None else None,
                    loss_min=lo, loss_max=hi)

    original = [reference(name) for name in repetitions if name != 'AnalogLayoutWorld']
    original.append(reference('SDC repair'))
    summarize('original six', original)
    combined = original + main
    summarize('combined', combined)
    summarize('combined without SDC', [r for r in combined if r['panel']!='SDC repair'])
    summarize('combined omit all initially tied',
              [r for r in combined if r['early_winners'] != r['systems']])
    summarize('combined replace VeriMA by contract', original + replaced)
    with_novara = [reference('AnalogLayoutWorld') if r['panel']=='AnalogLayoutWorld general' else r
                   for r in original]
    summarize('combined include Novara', with_novara + main)
    dest.mkdir(parents=True, exist_ok=True)
    for file, rows in [('systems',systems),('comparisons',results),('pairs',pairs),('sensitivity',summaries)]:
        with (dest/(file+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(screened)} studies, {len(main)} index comparisons. Results in {dest}")


studies = defaultdict(list)
with (Path(__file__).parent / "data/checks.csv").open(encoding="utf-8-sig") as source:
    for row in csv.DictReader(source):
        n = int(row["n"])
        counts = []
        for column in ("initial", "final"):
            if row["reported_as"] == "percent":
                count = recover_count(row[column], n)
            else:
                count = int(row[column])
            counts.append(count)
        initial, final = counts
        stages = [int(row[c]) for c in ("intermediate_1", "intermediate_2") if row[c]]
        prior = int(row["physical_before_initial"] or n)
        path = [n, prior, initial, *stages, final, 0]
        if any(a < b for a, b in zip(path, path[1:])):
            raise ValueError(row)
        studies[row["study"]].append((row["group"], n, initial, final, row))

general = [r for r in studies["AnalogLayoutWorld"] if not r[0].startswith("Novara")]
studies["AnalogLayoutWorld general"] = general

# Maximum number of passes a single task can contribute to one configuration.
repetitions = {
    "SiliconBench": 1,
    "IC-Atlas digital": 2,
    "IC-Atlas analog": 2,
    "AnalogLayoutWorld": 3,
    "AnalogLayoutWorld general": 3,
    "AMS-LayoutBench by model": 3,
}

if sys.argv[1:2] == ['--sensitivity']:
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python3 reanalyze.py --sensitivity OUTPUT_DIR')
    sensitivity(Path(sys.argv[2]))
    sys.exit(0)


for name, rows in studies.items():
    print(name)
    if rows[0][4]["reported_as"] == "mean5":
        print("  displayed means over five runs only")
    else:
        n, initial, final = (sum(r[col] for r in rows) for col in (1, 2, 3))
        print(f"  N={n}  retained {final}/{initial} ({final/initial:.2%})  "
              f"not retained {initial-final}/{initial} ({1-final/initial:.2%})")
    if name == "SiliconBench":
        synth, timing = (sum(int(r[4][col]) for r in rows)
                         for col in ("intermediate_1", "intermediate_2"))
        print(f"  cumulative {initial}, {synth}, {timing}, {final}")
        print(f"  downstream losses among failures {initial-final}/{n-final} "
              f"({(initial-final)/(n-final):.2%})")
    if name.startswith("AMS-LayoutBench"):
        physical, local = (sum(int(r[4][col]) for r in rows)
                           for col in ("physical_before_initial", "intermediate_1"))
        print(f"  cumulative {physical}, {initial}, {local}, {final}")
    if name.startswith("AIChipBench"):
        public = sum(int(r[4]["intermediate_1"]) for r in rows)
        print(f"  Table 36: visible {initial}, full public {public}, accepted {final}")
    if name == "AMS-LayoutBench by circuit":
        for label, group in [
            ("all lost", [r for r in rows if r[2] > 0 and r[3] == 0]),
            ("partial loss", [r for r in rows if 0 < r[3] < r[2]]),
            ("none lost", [r for r in rows if r[2] == r[3] > 0]),
        ]:
            print(f"  {label}: {len(group)} circuits, "
                  f"{sum(r[2] for r in group)} -> {sum(r[3] for r in group)}")
        continue
    denominator, = {r[1] for r in rows}
    scores = {r[0]: (r[2], r[3]) for r in rows}
    if len(scores) != len(rows):
        raise ValueError(f"Duplicate system in {name}")
    if rows[0][4]["reported_as"] == "mean5":
        compare(scores, None, unit=f" files out of {denominator} on average")
    else:
        compare(scores, denominator, repetitions.get(name))
    if name in ("SiliconBench", "AMS-LayoutBench by model"):
        for field in ("physical_before_initial", "intermediate_1", "intermediate_2"):
            if not rows[0][4][field]:
                continue
            alternative = {s: (int(row[field]), y) for s, _, _, y, row in rows}
            passed = sum(a for a, b in alternative.values())
            print(f"  From {field} to final: {final}/{passed} retained ({final/passed:.2%})")
            compare(alternative, denominator, repetitions[name])
    if name == "IC-Atlas digital":
        atlas_bounds(scores, denominator, repetitions[name])

stages = ("eligible", "integrity", "public", "held_out", "synthesis", "local")
cohorts = defaultdict(dict)
with (Path(__file__).parent / "data/gates.csv").open() as source:
    for row in csv.DictReader(source):
        agents = cohorts[row["cohort"]]
        counts = {k: int(row[k]) for k in ("n", *stages)}
        path = [*counts.values(), 0]
        if row["agent"] in agents or any(a < b for a, b in zip(path, path[1:])):
            raise ValueError(row)
        agents[row["agent"]] = counts

for cohort, agents in cohorts.items():
    denominator, = {v["n"] for v in agents.values()}
    print(f"AIChipBench Table 30: {cohort} N={denominator*len(agents)}")
    # Merge columns only when every individual agent has identical counts.
    columns = defaultdict(list)
    for stage in stages[:-1]:
        columns[tuple(v[stage] for v in agents.values())].append(stage)
    accepted = sum(v["local"] for v in agents.values())
    for counts, labels in columns.items():
        initial = sum(counts)
        print(f"  {' = '.join(labels)} vs final (+local): {accepted}/{initial} retained ({accepted/initial:.2%})")
        compare({s: (v[labels[0]], v["local"]) for s, v in agents.items()}, denominator)

# Table 29 gives marginal counts. Each early column is a separate selection rule.
target_counts = defaultdict(dict)
for row in load_csv("targets.csv"):
    key = (row["target"], row["start"])
    cells = target_counts[row["agent"]]
    values = {k: int(row[k]) for k in ("n", "eligible", "public", "final")}
    if key in cells or not all(0 <= values["final"] <= values[criterion] <= values["n"]
                               for criterion in ("eligible", "public")):
        raise ValueError(row)
    cells[key] = values

agents = cohorts["Cross-arch."]
if target_counts.keys() != agents.keys():
    raise ValueError("Tables 29 and 30 must compare the same agents")
tasks = {(target, start, v["n"]) for cells in target_counts.values()
         for (target, start), v in cells.items()}
for agent, cells in target_counts.items():
    if {(t, s, v["n"]) for (t, s), v in cells.items()} != tasks:
        raise ValueError(f"Unmatched target or start for {agent}")
    for k in ("n", "eligible", "public", "final"):
        if sum(v[k] for v in cells.values()) != agents[agent]["local" if k == "final" else k]:
            raise ValueError(f"Tables 29 and 30 disagree for {agent}, {k}")

architectures = sorted({t for t, _, _ in tasks})
starts = sorted({s for _, s, _ in tasks})


def transfer(target, source_starts, target_starts, rules, equal_arch=False):
    # One cell is one (architecture, start) task. All have the same attempt count.
    source = [(t, s) for t, s, _ in tasks if t != target and s in source_starts]
    held = [(t, s) for t, s, _ in tasks if t == target and s in target_starts]
    per_task, = {n for _, _, n in tasks}
    n = per_task * len(held)
    for rule in rules:
        scores = {}
        for agent, cells in target_counts.items():
            if rule == "target public":
                initial = sum(cells[key]["public"] for key in held)
            elif equal_arch:
                # Compare exact mean counts per task, giving each source
                # architecture equal weight regardless of its number of starts.
                groups = defaultdict(list)
                for key in source:
                    groups[key[0]].append(cells[key][rule])
                initial = sum(Fraction(sum(g), len(g)) for g in groups.values()) / len(groups)
            else:
                initial = sum(cells[key][rule] for key in source)
            scores[agent] = initial, sum(cells[key]["final"] for key in held)
        early, final, lo, hi, _ = order(scores, None)
        basis = ("on same target" if rule == "target public" else
                 "per task on other targets" if equal_arch else "on other targets")
        selected = ", ".join(f"{s} ({scores[s][0]} {basis}, {scores[s][1]} final on target)" for s in early)
        print(f"  {target}, {rule}: {selected}. Best: {', '.join(final)} "
              f"{scores[final[0]][1]}/{n}. Loss {lo}..{hi} of {n}")


print("AIChipBench Tables 26-30: leave one target architecture out")
for target in architectures:
    transfer(target, starts, starts, ("eligible", "public"))
print("  All starts, source final and target public controls")
for target in architectures:
    transfer(target, starts, starts, ("final", "target public"))
print("  All starts, equal weight per source architecture")
for target in architectures:
    transfer(target, starts, starts, ("eligible", "public", "final"), equal_arch=True)
print("  Adaptation only on sources and target")
for target in architectures:
    transfer(target, ["adapt"], ["adapt"], ("eligible", "public", "final", "target public"))
for src, dst in [(starts, ["adapt"]), (["adapt"], starts)]:
    print(f"  Gemma task mix: source {'+'.join(src)}, target {'+'.join(dst)}")
    transfer("Gemma E4B", src, dst, ("eligible", "public", "final", "target public"))

screen = [r for r in load_csv("fulltext.csv") if r["decision"] in ("A", "B", "C")]
counts = Counter((r["agent_feedback"], r["decision"]) for r in screen)
print(f"Full-text decisions (N={len(screen)}): A B C")
for flag in sorted({r["agent_feedback"] for r in screen}):
    print(f"  Feedback {flag}:", *(counts[flag, d] for d in ("A", "B", "C")))
reasons = Counter(r["reason_code"] for r in screen if r["decision"]=="C" and r["agent_feedback"]=="Y")
print(f"  Feedback Y, decision C (N={sum(reasons.values())}):", dict(reasons.most_common()))

print("AIChipBench Table 34: matched full-state and output-only feedback")
paired = Counter()
for row in load_csv("paired.csv"):
    n, out, full, gain, loss = (int(row[k]) for k in
                               ("n", "output_only", "full_state", "full_only", "output_only_pass"))
    both = full - gain
    neither = n - both - gain - loss
    if both != out - loss or min(both, gain, loss, neither) < 0:
        raise ValueError(row)
    paired.update(both=both, full_only=gain, output_only=loss, neither=neither)
print(" ", dict(paired))

print("AIChipBench Table 50: four agents, three tasks including the Table 36 subset")
with (Path(__file__).parent / "data/feedback.csv").open() as source:
    for row in csv.DictReader(source):
        n, visible, public, accepted = (int(row[k]) for k in ("n", "visible", "public", "accepted"))
        if not 0 <= accepted <= public <= visible <= n:
            raise ValueError(row)
        if row["feedback"] in ("full-state", "output-only"):
            side = "full_only" if row["feedback"] == "full-state" else "output_only"
            if sum(paired.values()) != n or paired["both"] + paired[side] != accepted:
                raise ValueError("Tables 34 and 50 disagree")
        hours = Decimal(row["agent_hours"])
        print(f"  {row['feedback']} N={n}  visible {visible}, full public {public}, accepted {accepted}")
        print(f"    retained {accepted}/{visible} ({accepted/visible:.2%})  "
              f"not retained {visible-accepted}/{visible} ({1-accepted/visible:.2%})  "
              f"lost at public recheck {visible-public}, after recheck {public-accepted}")
        print(f"    Table {row['hours_table']}: {hours} agent-hours, {hours / accepted:.2f} per accepted design")

print("AIChipBench Table 64: nominal and routed PPA improvements (non-nested)")
routing = defaultdict(Counter)
by_target = defaultdict(Counter)
targets = defaultdict(set)
with (Path(__file__).parent / "data/routing.csv").open() as source:
    for row in csv.DictReader(source):
        s, t = row["agent"], row["target"]
        counts = {k: int(row[k]) for k in ("n", "correct", "complete", "nominal", "routed",
                                          "retained", "lost", "new")}
        if (t in targets[s] or min(counts.values()) < 0
                or counts["retained"] + counts["lost"] != counts["nominal"]
                or counts["retained"] + counts["new"] != counts["routed"]
                or counts["nominal"] + counts["new"] > counts["correct"]
                or not counts["routed"] <= counts["complete"] <= counts["correct"] <= counts["n"]):
            raise ValueError(row)
        targets[s].add(t)
        # Only incomplete designs in this same cell could account for its lost labels.
        incomplete = counts["correct"] - counts["complete"]
        counts["complete_loss_min"] = max(0, counts["lost"] - incomplete)
        routing[s].update(counts)
        by_target[t].update(counts)
shared_targets, = {frozenset(ts) for ts in targets.values()}
denominator, = {v["n"] for v in routing.values()}
total = sum(routing.values(), Counter())
for agent, v in [*routing.items(), ("All", total)]:
    print(f"  {agent} N={v['n']}  correct {v['correct']}, all routes complete {v['complete']}, "
          f"nominal {v['nominal']}, routed {v['routed']}, retained/lost/new "
          f"{v['retained']}/{v['lost']}/{v['new']}, changed {v['lost']+v['new']}")
print("  By target, summing loss bounds over individual agent-target cells")
for target, v in [*by_target.items(), ("All", total)]:
    print(f"    {target}: correct {v['correct']}, complete {v['complete']}, nominal {v['nominal']}, "
          f"lost {v['lost']}, new {v['new']}, routed {v['routed']}, "
          f"at least {v['complete_loss_min']} losses among completed designs")
compare({s: (v["nominal"], v["routed"]) for s, v in routing.items()}, denominator)

print("AIChipBench Table 65: reported composite scores, original vs rescored (non-nested)")
overall = {}
with (Path(__file__).parent / "data/overall.csv").open() as source:
    for row in csv.DictReader(source):
        s = row["agent"]
        ppa = Decimal(100 * routing[s]["routed"]) / denominator
        if s in overall or round(ppa, 2) != Decimal(row["routed_ppa_pct"]):
            raise ValueError(row)
        overall[s] = Decimal(row["original"]), Decimal(row["updated"])
        print(f"  {s}: {row['original']} to {row['updated']} points")
if overall.keys() != routing.keys():
    raise ValueError("Agent sets differ between Tables 64 and 65")
compare(overall, None)

# Checkpoint passes can be lost, so these endpoints do not enter the nested study totals.
panels = defaultdict(dict)
samples = defaultdict(set)
with (Path(__file__).parent / 'data/horizons.csv').open() as source:
    for row in csv.DictReader(source):
        n = int(row['tasks'])*int(row['repeats'])
        samples[row['panel']].add((n, int(row['repeats'])))
        panels[row['panel']][row['series']] = tuple(
            recover_count(row['pct_'+suffix], n) for suffix in ('2h','6h'))
for key in 'abc':
    (n, repeats), = samples[key]
    print(f"Analog Design Bench Figure 4{key}: two hours vs six hours")
    flips, ties, certified = compare(panels[key], n, repeats)
    print('Figure 4'+key, 'flips', flips, 'ties',ties,'certified under one deletion',certified)
for harness,(x,y) in panels['c'].items():
    print(harness,x,y,'new passes',max(0,y-x),min(50-x,y),'lost',max(0,x-y),min(x,50-y))
for key, series in panels.items():
    print(key,dict(series))

if "--figure" in sys.argv:
    import json
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(__file__).parent / "figures"
    palette = json.loads((folder / "paper-palette.yaml").read_text())["semantic"]

    def export(fig, name):
        for ext in ("svg", "pdf", "png"):
            fig.savefig(folder / f"{name}.{ext}", dpi=300)
        plt.close(fig)

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "text.color": palette["ink"], "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(178/25.4, 112/25.4))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 504), ylim=(318, 0))
    ax.axis("off")
    rank_panels = [
        ("IC-Atlas digital", 14, "(a)  IC-Atlas, digital", "Functional", "All checks"),
        ("AMS-LayoutBench by model", 185, "(b)  AMS-LayoutBench", "No mismatch", "Mismatch + gradients"),
    ]
    for name, top, title, left, right in rank_panels:
        rows = studies[name]
        n = rows[0][1]
        ax.text(15, top, title, fontsize=10, weight="bold", va="center")
        ax.text(489, top, f"{n} attempts per system", ha="right", va="center")
        for x, heading, align in [(15, left, "left"), (174, "Passes", "right"),
                                  (330, "Passes", "left"), (489, right, "right")]:
            ax.text(x, top+20, heading, color=palette["muted"], weight="bold", ha=align)
        ax.plot([15, 489], [top+25]*2, lw=.8, color=palette["stroke"])
        points = defaultdict(list)
        for col in [2, 3]:
            # Break visual ties by the other endpoint so ties never create spurious crossings.
            ordered = sorted(rows, key=lambda row: (-row[col], -row[5-col]))
            for index, row in enumerate(ordered):
                value = row[col]
                rank = 1 + sum(r[col] > value for r in ordered)
                tied = sum(r[col] == value for r in ordered) > 1
                label = f"{rank}=" if tied else str(rank)
                y = top + 38 + index*19
                points[row[0]].append((y, rank))
                for x, word, align in ([(15, label, "left"), (36, row[0], "left"), (174, value, "right")]
                                       if col == 2 else
                                       [(330, value, "left"), (467, row[0], "right"), (489, label, "right")]):
                    ax.text(x, y, str(word), ha=align, va="center",
                            weight="bold" if word == value else "normal")
        for (y0, rank0), (y1, rank1) in points.values():
            color = palette["accent"] if rank1 < rank0 else palette["warning"] if rank1 > rank0 else palette["neutral"]
            ax.plot([185, 319], [y0, y1], lw=1.4, marker="o", ms=3.5, color=color)
    ax.text(15, 309, "Ranked by pass count within each panel. Equal ranks share the same number (=).",
            fontsize=8, color=palette["muted"])
    export(fig, "ranking")

    # One attempt occupies at most one segment. The numbers at right are cumulative.
    from matplotlib.patches import Rectangle
    from matplotlib.colors import to_rgb

    fig = plt.figure(figsize=(178/25.4, 111/25.4))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 504), ylim=(315, 0))
    ax.axis("off")
    warn = palette["warning"]
    tint = tuple(.8 + .2*x for x in to_rgb(warn))
    styles = [(palette["accent"], None, "Full pass"), (warn, "xx", "Lost at gradient"),
              (tint, "///", "Lost at local mismatch"), (palette["stroke"], None, "Lost before mismatch")]
    mpl.rcParams["hatch.linewidth"] = .52

    def segment(x, y, width, style):
        color, hatch, _ = style
        edge = warn if hatch == "///" else palette["canvas"]
        ax.add_patch(Rectangle((x, y-4), width, 8, facecolor=color,
                               edgecolor=edge, hatch=hatch, linewidth=.35))

    for x, style in zip([8, 103, 218, 366], styles):
        segment(x, 11, 14, style)
        ax.text(x+18, 11, style[2], va="center")
    ax.text(8, 34, "Netlist", weight="bold")
    colx = [367, 407, 447, 485]
    for x, label in zip(colx, ["Phys.", "Nom.", "Local", "Full"]):
        ax.text(x, 34, label, weight="bold", ha="right")
    left, step = 145, 15.3
    for tick in (0, 3, 6, 9, 12):
        x = left + tick*step
        ax.plot([x, x], [39, 292], color=palette["stroke"], lw=.55, zorder=0)
        ax.text(x, 34, str(tick), color=palette["muted"], ha="center")
    for y in (39, 292):
        ax.plot([8, 493], [y, y], color=palette["neutral"], lw=.65)
    rows = sorted(studies["AMS-LayoutBench by circuit"], key=lambda r: (r[3]-r[2], -r[2], r[0]))
    totals = [0]*4
    for i, (name, _, nominal, final, record) in enumerate(rows):
        physical, local = (int(record[col]) for col in ("physical_before_initial", "intermediate_1"))
        counts = [physical, nominal, local, final]
        totals = [a+b for a, b in zip(totals, counts)]
        y = 46.8 + 14*i
        ax.text(8, y, name, va="center")
        for x, val in zip(colx, counts):
            ax.text(x, y, str(val), ha="right", va="center",
                    weight="bold" if x == colx[-1] else "normal")
        for low, high, style in zip([0, final, local, nominal], reversed(counts), styles):
            if high > low:
                segment(left+low*step, y, (high-low)*step, style)
    ax.text(8, 306, "Total across 216 attempts", va="center", weight="bold")
    for x, val in zip(colx, totals):
        ax.text(x, 306, str(val), va="center", ha="right", weight="bold")
    export(fig, "mismatch")

    fig = plt.figure(figsize=(160/25.4,66/25.4))
    ax = fig.add_axes((0,0,1,1), xlim=(0,454), ylim=(187,0))
    ax.axis('off')
    data = panels['c']
    left = sorted(data,key=lambda h:(-data[h][0],-data[h][1]))
    right = sorted(data,key=lambda h:(-data[h][1],-data[h][0]))
    ax.text(3,12,'(a)  Passing tasks out of 50',weight='bold',fontsize=9.8)
    ax.text(271,12,'(b)  Possible new passes',weight='bold',fontsize=9.8)
    for x,h in [(3,'Two hours'),(151,'Six hours')]:
        ax.text(x,31,h,color=palette['muted'],weight='bold',fontsize=8.6)
    ax.plot([3,449],[37]*2,color=palette['stroke'],lw=.8)
    for t in [0,5,10,15,20,25]:
        x = 276+4.95*t
        ax.text(x,31,str(t),ha='center',color=palette['muted'])
        ax.plot([x,x],[38,151],color=palette['stroke'],lw=.55,zorder=0)
    for i,h in enumerate(right):
        a,b=data[h]
        yl,yr=50+left.index(h)*22,50+i*22
        color = palette['accent'] if h=='Kimi Code' else palette['warning'] if h=='Codex' else palette['neutral']
        for x,y,t,align in [(3,yl,h,'left'),(72,yl,a,'right'),(157,yr,b,'right'),(167,yr,h,'left')]:
            ax.text(x,y,str(t),ha=align,va='center',fontsize=8.5,weight='bold' if isinstance(t,int) else 'normal')
        ax.plot([81,136],[yl,yr],marker='o',ms=3,color=color,lw=1.45)
        lo,hi=max(0,b-a),min(50-a,b)
        ax.plot([276+lo*4.95,276+hi*4.95],[yr,yr],marker='|',ms=8,mew=1.3,lw=2.4,color=color)
        ax.text(448,yr,f'{lo}–{hi}',va='center',ha='right',fontsize=8.5,weight='bold')
    ax.plot([3,449],[152]*2,color=palette['stroke'],lw=.8)
    ax.text(3,166,'Equal counts denote ties. Each interval bounds how many tasks failed at two hours',color=palette['muted'],fontsize=8.3)
    ax.text(3,178,'and passed at six hours. The bounds use totals alone, without task-level matches.',color=palette['muted'],fontsize=8.3)
    export(fig,'horizons')
