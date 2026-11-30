"""Rebuild the reference fit that defines the two fixed Appendix AA laws."""
import numpy as np


def fit_endpoints(y, source, stocks, out):
    from calibration_fit import reset_guard, save
    import core_realdata as core
    import guard_support as guard
    from certify_complete import certify

    T, n0 = 412, 91
    carriers, covariances, diagnostics = [], [], []
    for stock, series in zip(stocks, y, strict=True):
        reset_guard(guard, {'T': T, 'symbol': stock, 'stage': 'reference-fit'})
        u, covariance, pilot, _, _ = core.fit_carrier(series.copy(), source.copy(), T, audit_global=False)
        certificate = certify(series[:n0+1], source[:n0], pilot, T, max_evals=262143)
        carriers.append(u)
        covariances.append(covariance)
        diagnostics.append({'symbol': stock, 'certificate': certificate})
    u, covariance = np.array(carriers), np.array(covariances)
    mu, tau = core.strength(u[:, 3], covariance[:, 3, 3] / T, 'mom')
    q = []
    for stock, carrier, matrix in zip(stocks, u, covariance, strict=True):
        reset_guard(guard, {'T': T, 'symbol': stock, 'stage': 'reference-final'})
        _, target, _ = core.final_row(carrier, matrix, mu, tau, T, 'joint')
        q.append(target)
    save(out / 'reference_audit.json', diagnostics)
    return np.array(q), u
