"""Run with Python 3 and a full TeX Live installation, from this directory."""
from pathlib import Path
import re, subprocess
root=Path(__file__).resolve().parent
docs=['esm', 'main']
for d in docs:(root/f'{d}-labels.aux').write_text('')
with (root/'BUILD.log').open('w') as log:
    def run(args):subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    def latex(d):
        run(['pdflatex','-interaction=nonstopmode','-halt-on-error',d])
        lines=(root/f'{d}.aux').read_text().splitlines()
        (root/f'{d}-labels.aux').write_text('\n'.join(x for x in lines if x.startswith('\\newlabel'))+'\n')
    for d in docs:latex(d)
    for d in docs:run(['bibtex',d])
    for _ in range(3):
        for d in docs:latex(d)
for d in docs:
    text=(root/f'{d}.log').read_text()
    assert not re.search(r'^!',text,re.M)
    assert not any(x in text for x in ['undefined','Overfull','multiply defined','duplicate ignored']),d
print('Clean article and appendix builds passed.')
