"""Export a flat TeX submission from the compiled project. Run after BibTeX."""
import json
import re
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'main.tex').read_text()
body = re.sub(r'\\input\{([a-z]+)\}', lambda m: (root / (m[1]+'.tex')).read_text().strip(), source)
body = body.replace(r'\bibliographystyle{unsrt}'+'\n'+r'\bibliography{references}',
                    (root / 'main.bbl').read_text().strip())
figures = re.findall(r'\\includegraphics\[.*?\]\{figures/([^}]+\.pdf)\}',body)
body = body.replace('{figures/', '{')
assert r'\input{' not in body and r'\begin{thebibliography}' in body
assert len(figures)==len(set(figures))==body.count(r'\includegraphics')
cited = {key for hit in re.findall(r'\\cite(?:\[[^]]+\])?\{(.*?)\}',body) for key in hit.split(',')}
assert cited == set(re.findall(r'\\bibitem\{([^}]+)\}',body))
spec = {'process':{'compiler':'pdflatex'}, 'sources':[{'filename':'main.tex','usage':'toplevel'}]}
with zipfile.ZipFile(root.parent / 'circuit-agents-arxiv.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('00README.json', json.dumps(spec, indent=2)+'\n')
    z.writestr('main.tex', body)
    for name in figures:
        z.write(root / 'figures' / name, name)
    for name in ['reanalyze.py', 'chronology.py', 'framework.py', 'overview.py', 'first_seen.py', 'figures/paper-palette.yaml']:
        z.write(root / name, 'anc/' + name)
    for dataset in sorted((root / 'data').iterdir()):
        if dataset.suffix not in {'.csv', '.md'}:
            continue
        z.write(dataset, 'anc/data/' + dataset.name)
    guide = (root / 'README.md').read_text().split('## Reproduce the analysis', 1)[1].split('## Submission status', 1)[0]
    z.writestr('anc/README.md', '# Reproduce the analysis' + guide)
macros = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^{}]+)\}',source))
abstract = (root/'abstract.tex').read_text().strip().replace(r'\%', '%')
assert len(abstract)<1920
figure_count = body.count(r'\begin{figure}')
metadata = '\n\n'.join(['Title\n'+macros['PaperTitle']+' '+macros['PaperSubtitle'],
                       'Author\n'+macros['PaperAuthor'], 'Affiliation\n'+macros['Affiliation'],
                       'Abstract\n'+abstract,
                       f"Comments\nSurvey, {figure_count} figures, {body.count(chr(92)+'begin{table}')} tables. Literature search through 26 December 2026."])
assert metadata.isascii()
(root.parent/'circuit-agents-arxiv-metadata.txt').write_text(metadata+'\n')
print('Exported',len(cited),'references,',figure_count,'figures,',len(abstract),'abstract characters')
