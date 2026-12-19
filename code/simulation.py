"""COMP0212 Term 2: Binomial Monte Carlo simulation of recorded check-ins.

Run: python code/simulation.py
Requires: numpy, pandas, matplotlib

IMPORTANT: p_i is the modelled probability of a RECORDED CHECK-IN, not
separately observed physical attendance. Do not apply an extra missed-tap
probability to this main simulation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = DATA / 'results'
FIGURES = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
N_RUNS = 2000
SEED = 2026

# STEP 1: Read genuine predictions from the fitted joint ODE + Course + Wind model.
data = pd.read_csv(DATA / 'final_model_94_sessions.csv')
assert len(data) == 94, 'Expected 94 Term 2 sessions.'
assert data['teaching_week'].between(1, 10).all()
assert set(data['split']) == {'train', 'test'}
assert (data['total'] > 0).all()
assert data['predicted_checkin_probability'].between(0, 1).all()

N = data['total'].to_numpy(dtype=int)
p = data['predicted_checkin_probability'].to_numpy(dtype=float)
observed = data['actual_rate'].to_numpy(dtype=float)
weeks = data['teaching_week'].to_numpy(dtype=int)

# STEP 2: Draw one binomial outcome for EACH session in EACH Monte Carlo run.
# Shape: 2000 simulated terms x 94 sessions.
rng = np.random.default_rng(SEED)
checkins = rng.binomial(n=N[None, :], p=p[None, :], size=(N_RUNS, len(data)))
sim_rates = checkins / N[None, :]

# STEP 3: Statistics of simulated session check-in rates.
data['simulated_mean_rate'] = sim_rates.mean(axis=0)
data['simulated_sd_rate'] = sim_rates.std(axis=0, ddof=1)
data['simulated_95pct_lower'] = np.percentile(sim_rates, 2.5, axis=0)
data['simulated_95pct_upper'] = np.percentile(sim_rates, 97.5, axis=0)
data.to_csv(OUT / 'session_simulation_summary.csv', index=False)

# A single simulated term's overall check-in rate: total successful taps /
# total registrations across 94 sessions. One result for each Monte Carlo run.
term_rates = checkins.sum(axis=1) / N.sum()
observed_term_rate = np.average(observed, weights=N)
expected_term_rate = np.average(p, weights=N)

# The two different intervals answer different questions:
# - 95% simulation interval: range covering 95% of random Term 2 outcomes.
# - 95% CI for the Monte Carlo MEAN: uncertainty in estimated mean from 2000 runs.
sim_interval = np.percentile(term_rates, [2.5, 97.5])
mean_estimate = term_rates.mean()
mc_se = term_rates.std(ddof=1) / np.sqrt(N_RUNS)
mc_mean_ci = [mean_estimate - 1.96 * mc_se, mean_estimate + 1.96 * mc_se]

summary = pd.DataFrame([
    ('n_sessions', len(data)),
    ('n_registered_per_session', int(N[0]) if np.all(N == N[0]) else 'varies'),
    ('n_monte_carlo_runs', N_RUNS),
    ('actual_recorded_term_rate', observed_term_rate),
    ('expected_term_rate_from_ode_model', expected_term_rate),
    ('mean_simulated_term_rate', mean_estimate),
    ('sd_simulated_term_rate', term_rates.std(ddof=1)),
    ('simulation_interval_95_lower', sim_interval[0]),
    ('simulation_interval_95_upper', sim_interval[1]),
    ('monte_carlo_mean_ci_95_lower', mc_mean_ci[0]),
    ('monte_carlo_mean_ci_95_upper', mc_mean_ci[1]),
], columns=['metric', 'value'])
summary.to_csv(OUT / 'overall_simulation_statistics.csv', index=False)

# FIGURE 1: observed sessions, deterministic model and the Monte Carlo mean.
fig, ax = plt.subplots(figsize=(13, 5.5))
x = np.arange(1, len(data)+1)
ax.scatter(x, observed, s=22, alpha=.65, label='Observed check-in rate')
ax.plot(x, p, lw=2, label='Final ODE + Course + Wind prediction')
ax.plot(x, data['simulated_mean_rate'], lw=1.4, ls='--', alpha=.85, label='Monte Carlo mean')
ax.axvline(76.5, ls=':', lw=2, color='gray', label='Train / test split')
ax.set(xlabel='Session number (chronological)', ylabel='Recorded check-in rate',
       title='Term 2: Observed vs ODE Prediction vs Monte Carlo Mean (94 sessions)', ylim=(0,1))
ax.grid(alpha=.18); ax.legend(fontsize=9, loc='best')
fig.tight_layout(); fig.savefig(FIGURES/'01_Observed_Model_and_MC_Mean_94.png',dpi=200);plt.close(fig)

# FIGURE 2: distribution over entire-term recorded check-in rate.
fig, ax = plt.subplots(figsize=(10,5.4))
ax.hist(term_rates*100,bins=35,edgecolor='white',alpha=.84)
ax.axvline(expected_term_rate*100,linewidth=2,label=f'ODE expected: {expected_term_rate*100:.2f}%')
ax.axvline(observed_term_rate*100,linewidth=2,ls='--',label=f'Observed: {observed_term_rate*100:.2f}%')
ax.axvspan(sim_interval[0]*100,sim_interval[1]*100,alpha=.12,label='95% simulation interval')
ax.set(xlabel='Simulated total Term 2 check-in rate (%)',ylabel='Number of Monte Carlo runs',
       title=f'Monte Carlo Distribution — {N_RUNS:,} Simulated Terms')
ax.legend();ax.grid(alpha=.12)
fig.tight_layout();fig.savefig(FIGURES/'02_Monte_Carlo_Term_Attendance_Histogram.png',dpi=200);plt.close(fig)

# FIGURE 3: per-week observed vs predicted plus 95% simulation intervals.
week_x=np.arange(1,11)
week_actual=[];week_predict=[];week_sim=[];week_low=[];week_high=[]
for week in week_x:
 ix=weeks==week
 observed_rate=np.sum(observed[ix]*N[ix])/N[ix].sum()
 predicted_rate=np.sum(p[ix]*N[ix])/N[ix].sum()
 run_week_rates=checkins[:,ix].sum(axis=1)/N[ix].sum()
 week_actual.append(observed_rate)
 week_predict.append(predicted_rate)
 week_sim.append(run_week_rates.mean())
 low,high=np.percentile(run_week_rates,[2.5,97.5])
 week_low.append(low);week_high.append(high)
fig,ax=plt.subplots(figsize=(11,5.5))
ax.plot(week_x,week_actual,'o-',lw=2,label='Observed weekly check-in rate')
ax.plot(week_x,week_predict,'s-',lw=2,label='Final ODE model weekly prediction')
ax.fill_between(week_x,week_low,week_high,alpha=.18,label='95% simulation interval')
ax.axvline(8.5,ls=':',color='gray',label='Train / test boundary')
ax.set(xlabel='Teaching week',ylabel='Recorded check-in rate',
       title='Term 2 Weekly Check-in Rates: Observed, Predicted & Simulated',ylim=(0,1),xticks=week_x)
ax.grid(alpha=.18);ax.legend(fontsize=9)
fig.tight_layout();fig.savefig(FIGURES/'03_Weekly_Observed_Predicted_Simulation.png',dpi=200);plt.close(fig)

print('Simulation completed:', N_RUNS, 'runs x', len(data), 'sessions')
print('Actual recorded Term 2 rate:', round(observed_term_rate,4))
print('ODE expected Term 2 rate:', round(expected_term_rate,4))
print('Simulated mean Term 2 rate:', round(mean_estimate,4))
print('95% simulation interval:',np.round(sim_interval,4))
print('95% CI for Monte Carlo mean:',np.round(mc_mean_ci,4))
print('Saved outputs to:',OUT)
