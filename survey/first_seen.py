"""Recover first README mentions from the first-parent history of the frozen revision."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys

snapshot = '6dc44f6a5fd01983b1ed0159bdac85e99dd2446e'
repo = Path(sys.argv[1])
data = Path(__file__).resolve().parent / 'data'
commits = subprocess.check_output(
    ['git', 'log', '--first-parent', '--reverse', '--format=%H,%cI', snapshot, '--', 'README.md'],
    cwd=repo, text=True).splitlines()
found = {}
for line in commits:
    commit, timestamp = line.split(',')
    day = datetime.fromisoformat(timestamp).astimezone(timezone.utc).date()
    readme = subprocess.check_output(['git', 'show', commit + ':README.md'], cwd=repo, text=True)
    for key in re.findall(r'arxiv\.org/(?:abs|pdf|html)/(\d+\.\d+)', readme):
        found.setdefault(key, (day, commit))
with (data/'chronology.csv').open() as f:
    ids = [r['arxiv_id'].split('v')[0] for r in csv.DictReader(f)]
# The two corrected titles cannot be dated by the original linked IDs.
rows = [(k,*found[k]) for k in ids if k not in {'2308.05345','2309.07544'}]
with (data/'first_seen.csv').open('w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['id','first_mention_utc','commit'])
    w.writerows(rows)
print(len(commits), 'README revisions,', len(rows), 'identifiers')
