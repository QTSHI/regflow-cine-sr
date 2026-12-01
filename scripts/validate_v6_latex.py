#!/usr/bin/env python3
"""Check braces, labels, citations and image paths in a self-contained TeX tree."""
import argparse
import json
import re
from pathlib import Path


def strip_comments(text):
    return '\n'.join(re.split(r'(?<!\\)%', line, maxsplit=1)[0] for line in text.splitlines())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(); root = Path(a.root).resolve()
    failures = []; documents = list(root.rglob('*.tex')); bibs = list(root.rglob('*.bib'))
    if not documents: failures.append('no TeX sources')
    labels = {}; refs = []; citations = []; figures = []
    for path in documents:
        text = strip_comments(path.read_text(errors='replace'))
        stack = []
        for m in re.finditer(r'(?<!\\)[{}]', text):
            if m.group() == '{': stack.append(m.start())
            elif stack: stack.pop()
            else: failures.append(f'{path.name}: unmatched closing brace at {m.start()}')
        if stack: failures.append(f'{path.name}: {len(stack)} unmatched opening braces')
        for label in re.findall(r'\\label\{([^}]+)\}', text):
            if label in labels: failures.append(f'duplicate label {label}')
            labels[label] = str(path)
        refs.extend((str(path), x) for x in re.findall(r'\\(?:ref|eqref|pageref|autoref)\{([^}]+)\}', text))
        for group in re.findall(r'\\cite\w*(?:\[[^]]*\])*\{([^}]+)\}', text):
            citations.extend((str(path), key.strip()) for key in group.split(','))
        for image in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text):
            figures.append((path, image))
    bibtext = '\n'.join(strip_comments(path.read_text(errors='replace')) for path in bibs)
    keys = set(re.findall(r'@\w+\s*\{\s*([^,\s]+)\s*,', bibtext))
    for path, ref in refs:
        if ref not in labels: failures.append(f'{path}: unresolved reference {ref}')
    for path, key in citations:
        if key not in keys: failures.append(f'{path}: unresolved citation {key}')
    for path, image in figures:
        target = path.parent / image
        candidates = [target] if target.suffix else [target.with_suffix(ext) for ext in ('.pdf','.png','.jpg','.jpeg','.eps')]
        if not any(candidate.is_file() for candidate in candidates):
            failures.append(f'{path}: missing figure {image}')
    result = {'failures': len(failures), 'messages': failures, 'n_tex': len(documents),
              'n_labels': len(labels), 'n_citations': len(citations), 'n_figures': len(figures),
              'scope': 'static checks only; no macro expansion, compilation or provenance verification'}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    if failures: raise SystemExit(1)


if __name__ == '__main__': main()
