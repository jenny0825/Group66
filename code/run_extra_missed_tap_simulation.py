"""Extra sensitivity scenario: physical attendance followed by card tapping.

Example: python code/run_extra_missed_tap_simulation.py --missed-tap-prob 0.05
0.05 is an illustrative assumption, NOT a measured or fitted probability.
The existing recorded-check-in model is preserved: p_physical*(1-q)=p_checkin.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--missed-tap-prob', type=float, required=True,
                        help='Assumed probability of missing a tap GIVEN physical attendance.')
    parser.add_argument('--runs', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    q = args.missed_tap_prob
    if not 0 <= q < 1 or args.runs < 2:
        parser.error('Require 0 <= missed-tap-prob < 1 and runs >= 2.')

    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / 'data' / 'final_model_94_sessions.csv')
    n_raw = data['total'].to_numpy(dtype=float)
    p_checkin = data['predicted_checkin_probability'].to_numpy(dtype=float)
    if (not np.isfinite(n_raw).all() or not np.isfinite(p_checkin).all()
            or np.any(n_raw <= 0) or np.any(n_raw != np.floor(n_raw))
            or np.any((p_checkin < 0) | (p_checkin > 1))):
        raise ValueError('Invalid session totals or recorded-check-in probabilities.')
    n = n_raw.astype(int)
    max_q = 1 - p_checkin.max()
    if q > max_q:
        parser.error(f'This scenario requires q <= {max_q:.8f}; otherwise physical attendance probability exceeds 1. No clipping applied.')

    # q is an assumed sensitivity parameter, not identifiable from tap data alone.
    p_physical = p_checkin / (1 - q)
    rng = np.random.default_rng(args.seed)
    # Stage 1: students who physically attend each class.
    physical = rng.binomial(n=n[None, :], p=p_physical[None, :],
                            size=(args.runs, len(data)))
    # Stage 2 (extra binomial): attending students who successfully tap.
    recorded = rng.binomial(n=physical, p=1 - q)
    missed = physical - recorded
    assert np.all((recorded <= physical) & (physical <= n[None, :]))

    out = root / 'data' / 'results'
    figures = root / 'figures'
    # Keep alternative scenarios separate from the submitted q=0.05, 2000-run results.
    if (q, args.runs, args.seed) != (0.05, 2000, 2026):
        scenario = f'missed_tap_q_{q:.6f}_runs_{args.runs}_seed_{args.seed}'
        out = out / scenario
        figures = figures / scenario
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    data['assumed_missed_tap_probability'] = q
    data['inferred_physical_attendance_probability'] = p_physical
    for label, counts in [('physical', physical), ('recorded', recorded), ('missed', missed)]:
        rates = counts / n[None, :]
        data[f'{label}_mean_count'] = counts.mean(axis=0)
        data[f'{label}_mean_rate'] = rates.mean(axis=0)
        data[f'{label}_simulation_95_lower'] = np.percentile(rates, 2.5, axis=0)
        data[f'{label}_simulation_95_upper'] = np.percentile(rates, 97.5, axis=0)
    data.to_csv(out / 'session_extra_summary.csv', index=False)

    summaries = []
    term = {}
    for label, counts in [('physical', physical), ('recorded', recorded), ('missed', missed)]:
        rates = counts.sum(axis=1) / n.sum()
        term[label] = rates
        mean = rates.mean()
        se = rates.std(ddof=1) / np.sqrt(args.runs)
        low, high = np.percentile(rates, [2.5, 97.5])
        expected = np.average({'physical': p_physical, 'recorded': p_checkin,
                               'missed': p_physical * q}[label], weights=n)
        summaries.append(dict(process=label, assumed_q=q, runs=args.runs,
                              expected_rate=expected, simulated_mean_rate=mean,
                              simulation_95_lower=low, simulation_95_upper=high,
                              mc_mean_ci_95_lower=mean-1.96*se,
                              mc_mean_ci_95_upper=mean+1.96*se))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'overall_extra_statistics.csv', index=False)
    pd.DataFrame(term).to_csv(out / 'simulated_term_rates.csv', index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    for label in ('physical', 'recorded'):
        ax.hist(term[label]*100, bins=35, alpha=.55, label=label.capitalize())
    ax.set(xlabel='Full-term rate (%)', ylabel='Monte Carlo runs',
           title=f'Extra missed-tap scenario: assumed q={q:.1%}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'extra_physical_vs_recorded.png', dpi=200)
    plt.close(fig)
    print(summary.to_string(index=False))
    print('Scenario only: physical attendance is inferred under assumed q, not observed.')
    print('95% intervals condition on fitted probabilities and assumed q.')
    print('CSV results:', out)
    print('Figures:', figures)


if __name__ == '__main__':
    main()
