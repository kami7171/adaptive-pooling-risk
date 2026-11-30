"""Regenerate the frozen Gaussian checks for Appendices W, X and Y."""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = {
    'W': ('extension', 'check_slack.py', ()),
    'X': ('extensions/type_mean/checks', 'check_offsets.py', ('prior_reference.py',)),
    'Y': ('extensions/common_shock/checks', 'run_checks.py', ()),
}


def compare_csv(actual, expected):
    def rows(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    obs, ref = rows(actual), rows(expected)
    worst = 0.
    for x, y in zip(obs, ref, strict=True):
        if x.keys() != y.keys():
            raise ValueError(f'Different columns in {actual.name}')
        for name, value in x.items():
            try:
                a, b = float(value), float(y[name])
            except ValueError:
                if value == y[name]:
                    continue
                raise ValueError((actual.name, name, value, y[name])) from None
            error = abs(a - b)
            if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError((actual.name, name, a, b))
            worst = max(worst, error)
    return {'rows': len(obs), 'max_abs': worst}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    verified = {}
    for letter, (saved, runner, extra) in CASES.items():
        expected = ROOT / 'saved/boundaries' / saved
        dest = (args.out / letter).resolve()
        dest.mkdir()
        for name in (runner, *extra):
            shutil.copyfile(ROOT / 'code/local' / name, dest / name)
        shutil.copyfile(expected / 'protocol.json', dest / 'protocol.json')
        if letter == 'Y':
            shutil.copyfile(ROOT / 'saved/dynamic/population_certificate.json', dest / 'existing_population_certificate.json')
        subprocess.run([sys.executable, str(dest / runner)], cwd=dest, check=True)
        verify = compare_csv(dest / 'results.csv', expected / 'results.csv')
        if letter == 'Y':
            verify['fixed_correlation'] = compare_csv(dest / 'fixed_correlation.csv', expected / 'fixed_correlation.csv')
        verified[letter] = verify
    (args.out / 'verification.json').write_text(json.dumps(verified, indent=2), encoding='utf-8')
    print(json.dumps(verified))


if __name__ == '__main__':
    main()
