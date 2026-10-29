#!/usr/bin/env bash
set -euo pipefail
paper_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$paper_dir"
python3 -B evidence/render_updates.py
pdflatex -interaction=nonstopmode -halt-on-error neurips_2026.tex > build-pass1.log
bibtex neurips_2026 > build-bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error neurips_2026.tex > build-pass2.log
pdflatex -interaction=nonstopmode -halt-on-error neurips_2026.tex > build-pass3.log
python3 - <<'PY'
from pathlib import Path
import re
aux=Path('neurips_2026.aux').read_text()
body_end=int(re.search(r'\\newlabel\{body:end\}\{\{[^}]*\}\{(\d+)\}', aux).group(1))
refs_end=int(re.search(r'\\newlabel\{main:end\}\{\{[^}]*\}\{(\d+)\}', aux).group(1))
appendix=int(re.search(r'\\newlabel\{app:recipe\}\{\{A\}\{(\d+)\}', aux).group(1))
assert body_end == 7, f'Main text must end on page 7 (ends on {body_end})'
assert appendix == refs_end + 1, 'Appendix must begin on the page after the references'
Path('main_pages.txt').write_text(f'{refs_end}\n')
log=Path('neurips_2026.log').read_text()
assert not re.search(r'Overfull|undefined|LaTeX Warning:', log), 'Inspect LaTeX layout/reference warnings'
PY
python3 - <<'PDF'
import pymupdf
with pymupdf.open('neurips_2026.pdf') as doc:
    main_pages = int(open('main_pages.txt').read())
    doc.select(range(main_pages))
    doc.save('paper.pdf', garbage=4, deflate=True)
PDF
cp neurips_2026.pdf paper-with-appendix.pdf
python3 -B evidence/verify_updates.py
python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
files=[Path('neurips_2026.tex'),Path('neurips_2026.sty'),Path('references.bib'),Path('build.sh'),Path('README.md'),Path('editorial_evidence.json')]
files += [Path(p) for p in ('introduction.tex','methodology.tex','results.tex','limitations.tex','conclusion.tex','appendix.tex')]
files += sorted(Path('tables').rglob('*.tex'))
files += sorted(Path('figures').glob('*.pdf'))
files += sorted(p for p in Path('evidence').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
with ZipFile('paper-source.zip','w',ZIP_DEFLATED) as z:
    for p in files:
        z.write(p,Path('workshop-draft')/p)
    verifier=Path('../scripts/paper/verify_human_revision.py')
    if verifier.exists():
        z.write(verifier,Path('scripts/paper/verify_human_revision.py'))
print('Built paper.pdf (main text and references), paper-with-appendix.pdf, and paper-source.zip')
PY
rm -f main_pages.txt
