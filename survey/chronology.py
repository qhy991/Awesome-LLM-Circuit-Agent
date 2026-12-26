"""Regroup the versioned records from the dated subset of the repository."""
from pathlib import Path
import csv
import sys
from collections import Counter, defaultdict
from datetime import date
from statistics import median

root = Path(__file__).resolve().parent
with (root / 'data/chronology.csv').open(encoding='utf8') as f:
    records = list(csv.DictReader(f))
ids = [r['arxiv_id'].split('v')[0] for r in records]
assert len(ids) == len(set(ids))
periods = ['2023', '2024', '2025 H1', '2025 H2', '2026 H1', '2026 H2']
tracks = ['RTL methods', 'Coordination', 'Verification', 'Optimization',
          'Analog', 'Benchmarks', 'Resources']
sections = {'Analog Circuit Design': 'Analog', 'Datasets & Benchmarks': 'Benchmarks',
            'Resources & Learning': 'Resources', 'Code Generation & Synthesis': 'RTL methods',
            'Reasoning & Graph-Based': 'RTL methods', 'Reinforcement Learning Approaches': 'RTL methods',
            'Multi-Agent Systems & Workflows': 'Coordination', 'Verification & Testing': 'Verification',
            'Optimization (PPA-aware)': 'Optimization'}
counts = defaultdict(Counter)
for r in records:
    path = r['section'].split(' | ')[0].split(' / ')
    track = sections[path[1] if path[0].startswith('Digital') else path[0]]
    d = date.fromisoformat(r['first_submitted'])
    r['focus'] = track in ('Verification','Benchmarks')
    year = str(d.year)
    period = year if d.year < 2025 else year + (' H1' if d.month <= 6 else ' H2')
    assert period in periods
    for name in set([year, period] + ([year+' Jan-Sep'] if d.month <= 9 else [])):
        counts[name][track] += 1
for p in sorted(counts):
    n = sum(counts[p].values())
    print(p, n, *(counts[p][k] for k in tracks), 'V+B',counts[p]['Verification']+counts[p]['Benchmarks'])
print('tracks:', tracks)
print('Version year:',Counter(r['version_date'][:4] for r in records))
print('Crossed calendar year:',sum(r['first_submitted'][:4]!=r['version_date'][:4] for r in records))
print('ID month differs:',sum(r['arxiv_id'][:4]!=r['first_submitted'][2:7].replace('-','') for r in records))

with (root/'data/first_seen.csv').open() as f:
    seen = {r['id']: date.fromisoformat(r['first_mention_utc']) for r in csv.DictReader(f)}
dated = [(date.fromisoformat(r['first_submitted']), seen[k], r['focus'])
         for k,r in zip(ids,records) if k in seen]
print('First mentions:',len(dated),'pre-existing:',sum(d < date(2025,11,9) for d,_,_ in dated))
print('First posted 2025, added later:',sum(d.year==2025 and a.year>2025 for d,a,_ in dated))
for label,start,stop in [('H1','2026-01-01','2026-06-30'),('H2 through Nov 16','2026-07-01','2026-11-16'),
                         ('Last interval','2026-11-17','2026-12-16')]:
    sample = [((a-d).days,v) for d,a,v in dated if date.fromisoformat(start)<=d<=date.fromisoformat(stop)]
    print(label, sum(v for _,v in sample), '/', len(sample))
    if label != 'Last interval':
        timely = [v for gap,v in sample if gap<=30]
        print(' median lag',median(g for g,_ in sample),'days, within 30 days:',sum(timely),'/',len(timely))

for start, stop in [('2025-01-01','2025-11-09'), ('2025-11-09','2026-01-01')]:
    group = [r for r in records if start <= r['first_submitted'] < stop]
    print('2025 split', start, 'to', stop, '(exclusive), V+B', sum(r['focus'] for r in group), '/', len(group))

with (root/'data/discovery.csv').open(encoding='utf-8-sig') as f:
    ledger = list(csv.DictReader(f))
print('Discovery records:', len(ledger), 'cited:', sum(bool(r['bib_key']) for r in ledger))
print('Abstract metadata matched:', sum(int(r['abstract_matched']) for r in ledger))
print('Screening decisions:', dict(Counter(r['screen_decision'] for r in ledger)))
for decision in ('outside focus', 'full-text follow-up'):
    print(decision, dict(Counter(r['screen_topic'] for r in ledger if r['screen_decision'] == decision)))
with (root/'data/fulltext.csv').open(encoding='utf-8-sig') as f:
    followup = list(csv.DictReader(f))
cohort = [r for r in ledger if r['screen_decision'] == 'full-text follow-up']
if (len({r['fulltext_id'] for r in followup}) != len(followup) or
        [(r['fulltext_id'],r['title'],r['source_url']) for r in followup] !=
        [(r['fulltext_id'],r['引用题名'],r['引用链接']) for r in cohort]):
    raise ValueError('Full-text records do not match the discovery ledger')
print('Full-text follow-up:',len(followup),dict(Counter(r['decision'] for r in followup)))
for route in dict.fromkeys(r['来源'] for r in ledger):
    group = [r for r in ledger if r['来源'] == route]
    print(route, len(group), 'cited', sum(bool(r['bib_key']) for r in group),
          'December title hits', sum(int(r['dec_title_match']) for r in group))
dated_urls = {'https://arxiv.org/abs/' + r['arxiv_id'] for r in records}
print('Cited in dated sample:', sum(r['引用链接'] in dated_urls and bool(r['bib_key']) for r in ledger))

if '--figure' in sys.argv:
    import json
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    folder = root / 'figures'
    c = json.loads((folder/'paper-palette.yaml').read_text())['semantic']
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.3,
                         'text.color': c['ink'], 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(160/25.4, 84/25.4))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 454), ylim=(238, 0))
    ax.axis('off')
    def label(x,y,s,**kwargs):
        ax.text(x,y,s,va='center',**kwargs)
    label(3,10,'Repository records by first arXiv submission',weight='bold',fontsize=10)
    label(451,10,'231 dated records',ha='right',color=c['muted'])
    label(3,35,'Cohort',weight='bold')
    label(72,35,'All',weight='bold',ha='right')
    xs = [98,136,175,214,253,292,331]
    headers = ['RTL','Flow','Verify','Opt.','Analog','Bench','Other']
    for x, txt in zip(xs,headers):
        label(x,35,txt,color=c['accent'] if txt in ['Verify','Bench'] else c['muted'],ha='center',weight='bold')
    label(406,35,'Verify + Bench',ha='center',weight='bold',color=c['accent'])
    for y in [22,46,100,154,208]:
        ax.plot([3,451],[y]*2,color=c['stroke'],lw=.8)
    for i,p in enumerate(periods):
        y=59+27*i
        n=sum(counts[p].values())
        label(3,y,p+('*' if i==5 else ''))
        label(72,y,str(n),ha='right',weight='bold')
        for x,k in zip(xs,tracks):
            v=counts[p][k]
            label(x,y-3,str(v),ha='center',color=c['ink'] if v else c['neutral'])
            ax.plot([x-14,x+14],[y+6]*2,color=c['stroke'],lw=.6,zorder=0)
            if v:
                ax.add_patch(Rectangle((x-14,y+4.5),28*v/n,3,fc=c['accent'] if k in ('Verification','Benchmarks') else c['neutral']))
        b=counts[p]['Verification']+counts[p]['Benchmarks']
        ax.add_patch(Rectangle((365,y-3),48,6,fc='#EEF2F7'))
        ax.add_patch(Rectangle((365,y-3),48*b/n,6,fc=c['accent']))
        label(451,y,f'{b/n:.1%}',ha='right',weight='bold')
    label(3,222,'Bars show shares of each row on a 0–100% scale.   * Last observed submission on 10 Dec 2026.',color=c['muted'],fontsize=8)
    for ext in ('svg','pdf','png'):
        fig.savefig(folder/f'chronology.{ext}',dpi=300)

    with (root/'data/milestones.csv').open() as f:
        examples = list(csv.DictReader(f))
    fig = plt.figure(figsize=(160/25.4, 81/25.4))
    ax = fig.add_axes((0,0,1,1), xlim=(0,454), ylim=(230,0))
    ax.axis('off')
    cohorts = ['2023','2024','2025','2026 H1','2026 H2']
    label(3,10,'First post',weight='bold',color=c['muted'])
    tracks = ['Digital design','Verification','Analog design']
    for column,track in enumerate(tracks):
        x = 55+column*128
        label(x,10,track,weight='bold',fontsize=9.2)
        ax.plot([x+2,x+2],[22,225],color=c['stroke'],lw=.9,zorder=0)
        cells = defaultdict(list)
        for row in examples:
            if row['track'] != track:
                continue
            d = date.fromisoformat(row['first_submitted'])
            period = str(d.year) if d.year<2026 else '2026 H'+('1' if d.month<=6 else '2')
            cells[period].append((d,row['name']))
        for j,period in enumerate(cohorts):
            y=21+41*j
            if not column:
                label(3,y+20.5,period,weight='bold',fontsize=8.6)
                ax.plot([3,451],[y,y],color=c['stroke'],lw=.65)
            if not cells[period]:
                label(x+12,y+20.5,'—',color=c['neutral'])
            for k,(d,name) in enumerate(sorted(cells[period])):
                h=y+13+15*k
                ax.plot([x+2],[h],'o',ms=4,color=c['accent'])
                label(x+10,h,d.strftime('%b'),color=c['muted'],fontsize=8)
                label(x+32,h,name,fontsize=8.0)
    ax.plot([3,451],[226,226],color=c['stroke'],lw=.65)
    for ext in ('svg','pdf','png'):
        fig.savefig(folder/f'milestones.{ext}',dpi=300)
