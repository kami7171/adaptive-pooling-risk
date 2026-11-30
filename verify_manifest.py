"""Check the integrity of the files listed in this distribution."""
from hashlib import file_digest
from pathlib import Path, PurePosixPath


def main():
    root = Path(__file__).resolve().parent
    seen, mismatches = set(), []
    for line in (root / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        rel = PurePosixPath(name)
        path = root / rel
        if rel.is_absolute() or '..' in rel.parts or '\\' in name or not path.resolve().is_relative_to(root):
            raise ValueError(f'Invalid manifest path: {name}')
        if name in seen:
            raise ValueError(f'Duplicate manifest entry: {name}')
        seen.add(name)
        if not path.is_file():
            mismatches.append(name)
            continue
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != expected:
                mismatches.append(name)
    if mismatches:
        raise SystemExit('Missing or modified distribution files: ' + ', '.join(mismatches))
    if not seen:
        raise ValueError('Empty manifest')
    print(f'PASS: {len(seen)} distribution files match SHA256SUMS.txt')


if __name__ == '__main__':
    main()
