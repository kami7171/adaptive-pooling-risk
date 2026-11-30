"""Aggregate completed Appendix AA panels and retain the audit denominators."""
import csv
import json
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

import numpy as np
from scipy.stats import t


def write(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(values):
    return mean(values), stdev(values) / sqrt(len(values)) if len(values) > 1 else None


def tables(out, arrays, checks):
    group_members = {'7372': {'ADBE', 'CRM', 'MSFT', 'ORCL'}, '7370': {'GOOGL', 'META'}}
    group_indices = {
        key: [i for i, stock in enumerate(arrays['receivers']) if stock in stocks]
        for key, stocks in group_members.items()
    }
    by_law = defaultdict(list)
    named_errors = defaultdict(list)
    panel_rows = []
    for check in checks:
        rep, law = check['rep'], check['law']
        folder = out / 'panels' / law / f'r{rep:04d}'
        record = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
        row = {'law': law, 'rep': rep, 'status': check['status'], 'admitted': check['admitted']}
        for rule, losses in record['risks'].items():
            row.update({f'{rule}_{loss}': value for loss, value in losses.items()})
        row.update(record['decomposition'])
        row.update(record['events'])
        panel_rows.append(row)
        by_law[law].append(row)
        with np.load(folder / 'outputs.npz') as fit:
            for key, indices in group_indices.items():
                truth = mean(arrays[law + '_eta'][indices, 3])
                j, p, a = (mean(fit[rule][indices, 3]) for rule in ('joint', 'P', 'U'))
                named_errors[law, key].append(tuple((v - truth)**2 for v in (j, p, min(.58, max(.01, a)))))
    write(out / 'panel_risks.csv', panel_rows)
    main, groups = [], []
    for law, rows in by_law.items():
        R = len(rows)
        for loss in ('ind', 'grp'):
            j, p, q = ([row[f'{rule}_{loss}'] for row in rows] for rule in ('joint', 'P', 'q'))
            delta, se = summarize([x - y for x, y in zip(j, p, strict=True)])
            half_width = t.ppf(1-.05/(2*4), R-1) * se if se is not None else None
            main.append(dict(
                configuration=law, loss=loss, R=R, outputs=R,
                admitted=sum(row['admitted'] for row in rows), joint_MSE=mean(j), P_MSE=mean(p),
                q_MSE=mean(q), paired_delta=delta, MCSE_delta=se,
                simultaneous_low=delta-half_width if half_width is not None else None,
                simultaneous_high=delta+half_width if half_width is not None else None,
                relative_delta_percent=100*delta/mean(p), joint_RMSE=sqrt(mean(j)), P_RMSE=sqrt(mean(p)),
            ))
    for (law, sic), observations in named_errors.items():
        j, p, a = (list(values) for values in zip(*observations, strict=True))
        row = dict(law=law, SIC=sic, replications=len(j), J_MSE=mean(j), P_MSE=mean(p), A_MSE=mean(a))
        for name, left, right in [('J_minus_P', j, p), ('A_minus_P', a, p), ('J_minus_A', j, a)]:
            row[name], row[name+'_MCSE'] = summarize([x-y for x,y in zip(left,right,strict=True)])
            row[name+'_percent'] = 100*row[name]/mean(right)
        groups.append(row)
    write(out / 'AA1_coefficient_risks.csv', main)
    write(out / 'AA2_calibrated.csv', groups)
