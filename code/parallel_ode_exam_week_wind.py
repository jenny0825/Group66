"""COMP0212: Baseline ODE and seven INDEPENDENT parallel factor models.

Run: python code/parallel_ode_exam_week_wind.py
Input: combined_courses_exam_week_94.csv (94 final rows), RAI_attendance_clean_96.csv,
       UCL_East_class_weather.csv (96 rows each; match only final 94).
Output: data/results/ (CSVs), data/model_parameters.json, figures/ (plots).
Requires: numpy, scipy, matplotlib.
"""
from __future__ import annotations
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.special import expit, logit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = DATA / 'results'
FIGURES = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
CUTOFF = 8
TEST_DATE = datetime(2026,3,16)
COURSES = ['COMP0206', 'COMP0207', 'COMP0208', 'COMP0209']
CUTOFF_HOUR = 12
FACTOR_KEYS = ['Course', 'Sunny', 'Rain', 'Temperature', 'Afternoon', 'Exam_Week', 'Elevated_Wind']


def read_csv(file):
    with (DATA / file).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def write_csv(file, rows, names):
    with (OUT / file).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def key_from_att(r):
    return (r['Date String'], r['Course'], int(r['Start Time'].split(':')[0]) >= CUTOFF_HOUR)


def key_from_weather(r, by_module):
    return (r['Date String'], by_module[r['Module']], int(r['Start Time'].split(':')[0]) >= CUTOFF_HOUR)


def index_unique(rows, key_fn, label):
    indexed = {}
    for row in rows:
        k = key_fn(row)
        if k in indexed:
            raise ValueError(f'Duplicate {label} join key {k!r}. Check date/course/time mapping.')
        indexed[k] = row
    return indexed


def load_and_match():
    factors = read_csv('combined_courses_exam_week_94.csv')
    attendance = read_csv('RAI_attendance_clean_96.csv')
    weather = read_csv('UCL_East_class_weather.csv')
    if len(factors) != 94:
        raise ValueError(f'Expected final 94 factor rows, saw {len(factors)}; review data before running.')
    if len(attendance) != 96 or len(weather) != 96:
        raise ValueError('Expected 96 original attendance and hourly-weather rows for controlled 94-row matching.')
    by_module = {r['Module']: r['Course'] for r in attendance}
    ai = index_unique(attendance, key_from_att, 'attendance')
    wi = index_unique(weather, lambda r: key_from_weather(r, by_module), 'weather')
    merged = []
    for f in factors:
        course_ones = [c for c in COURSES if f[c] == '1']
        if len(course_ones) != 1:
            raise ValueError(f'Expected exactly one course=1 on {f["course_date"]}, got {course_ones}')
        course = course_ones[0]
        morning, afternoon = int(f['morning']), int(f['afternoon'])
        if morning + afternoon != 1:
            raise ValueError('Morning/Afternoon must be exactly one of 0/1')
        key = (f['course_date'], course, bool(afternoon))
        if key not in ai or key not in wi:
            raise ValueError(f'Cannot uniquely match course/date/time: {key}. No fuzzy matching performed.')
        a, w = ai[key], wi[key]
        attended = int(a['Attended'])
        total = int(a['Total'])
        if not (0 <= attended <= total and total > 0):
            raise ValueError(f'Invalid attendance count for {key}')
        rain_bool = w['rain_at_start_hour'].strip().lower()
        if rain_bool not in ('true', 'false'):
            raise ValueError(f'Missing/unknown rain_at_start_hour for {key}: {rain_bool}')
        rain_num = float(w['rain'])
        if bool(rain_num > 0) != (rain_bool == 'true'):
            raise ValueError(f'Weather rain flag mismatch for {key}')
        for flag in ('sunny', 'afternoon'):
            if f[flag] not in ('0', '1'):
                raise ValueError(f'Invalid 0/1 value for {flag}: {f[flag]}')
        start = datetime.strptime(f['course_date'] + ' ' + a['Start Time'], '%Y-%m-%d %H:%M')
        merged.append(dict(
            course_date=f['course_date'], start_time=a['Start Time'], session_time=start,
            course=course, module=a['Module'], class_id=a['Class Id'],
            teaching_week=int(a['Teaching Week Number']), attended=attended, total=total,
            actual_rate=attended / total, sunny=int(f['sunny']), rain=int(rain_bool == 'true'),
            rain_mm=rain_num, temperature=float(f['feels_like_temperature_c']),
            wind_kmh=float(w['wind_kmh']), wind_high=int(float(w['wind_kmh']) > 20.0),
            afternoon=afternoon, exam_week=int(f['exam_week'])
        ))
    if len({r['class_id'] for r in merged}) != 94:
        raise ValueError('Matched duplicate attendance Class Id; check final factor CSV')
    if any(r['exam_week'] != int(r['teaching_week'] in (2,3,5,7,9,10)) for r in merged):
        raise ValueError('Exam Week flags disagree with the recorded exam dates')
    merged.sort(key=lambda r: (r['session_time'], r['course'], r['class_id']))
    return merged


def ode(t, a0, aeq, k):
    return aeq + (a0 - aeq) * np.exp(-k * t)


def baseline_fit(train):
    weeks = sorted({r['teaching_week'] for r in train})
    pooled = []
    for week in weeks:
        bucket = [r for r in train if r['teaching_week'] == week]
        pooled.append(sum(x['attended'] for x in bucket) / sum(x['total'] for x in bucket))
    fit, _ = curve_fit(ode, np.array(weeks, float)-1, np.array(pooled),
                       p0=[0.8, 0.3, 0.2], bounds=([0,0,0], [1,1,2]), maxfev=20000)
    return tuple(float(x) for x in fit)


def matrix_for(rows, kind, temp_center):
    if kind == 'Course':
        return np.array([[float(r['course'] == c) for c in COURSES] for r in rows], float), COURSES
    feature = {'Sunny': 'sunny', 'Rain': 'rain', 'Temperature': 'temperature',
               'Afternoon': 'afternoon', 'Exam_Week': 'exam_week',
               'Elevated_Wind': 'wind_high'}[kind]
    x = np.array([r[feature] for r in rows], float)
    if kind == 'Temperature':
        x -= temp_center
    return x[:,None], [feature]


def fit_factor(train, kind, params, temp_center):
    x, names = matrix_for(train, kind, temp_center)
    y = np.array([r['attended'] for r in train], float)
    n = np.array([r['total'] for r in train], float)
    base_p = np.clip(ode(np.array([r['teaching_week']-1 for r in train],float), *params), 1e-7, 1-1e-7)
    zbase = logit(base_p)
    def loss(beta):
        p = np.clip(expit(zbase + x @ beta), 1e-12, 1-1e-12)
        return -float(np.sum(y * np.log(p) + (n-y) * np.log(1-p)))
    res = minimize(loss, np.zeros(len(names)), method='BFGS', options={'maxiter':2000, 'gtol':1e-5})
    # BFGS can report precision-loss despite converging for quasi-binomial likelihood;
    # retry with a robust constrained optimizer if needed.
    if not res.success:
        res = minimize(loss, np.zeros(len(names)), method='L-BFGS-B', options={'maxiter':2000, 'ftol':1e-12})
    if not res.success:
        raise RuntimeError(f'Optimization failed for {kind}: {res.message}')
    return {name:float(b) for name,b in zip(names,res.x)}


def predictions(rows, kind, fitted, params, temp_center):
    pbase = np.clip(ode(np.array([r['teaching_week']-1 for r in rows],float), *params), 1e-7, 1-1e-7)
    if kind == 'Baseline': return pbase
    x, names = matrix_for(rows, kind, temp_center)
    beta = np.array([fitted[n] for n in names])
    return expit(logit(pbase) + x @ beta)


def scores(rows, model_pred, week_filter):
    ix = np.array([week_filter(r['teaching_week']) for r in rows], dtype=bool)
    true = np.array([r['actual_rate'] for r in rows], float)[ix]
    pred = np.asarray(model_pred)[ix]
    if len(true) == 0: raise ValueError('No test rows available')
    err = true - pred
    return dict(MAE=float(np.mean(np.abs(err))), RMSE=float(np.sqrt(np.mean(err**2))), n_sessions=int(ix.sum()))


def plot_model(rows, kind, pred, filename, baseline=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    for ax, course in zip(axes.flat, COURSES):
        ix = [i for i,r in enumerate(rows) if r['course'] == course]
        dates = [rows[i]['session_time'] for i in ix]
        obs = [rows[i]['actual_rate'] for i in ix]
        ax.scatter(dates, obs, s=29, c='#202a35', label='Observed session', zorder=4)
        if baseline is not None:
            ax.plot(dates, [baseline[i] for i in ix], '--', color='#888888', alpha=.8, label='Baseline ODE')
        ax.plot(dates, [pred[i] for i in ix], '-o', color='#1976ad', markersize=3.5, linewidth=1.3,
                label='Model prediction (session-by-session)')
        if kind == 'Elevated_Wind':
            high_idx = [i for i in ix if rows[i]['wind_high'] == 1]
            if high_idx:
                ax.scatter([rows[i]['session_time'] for i in high_idx],
                           [pred[i] for i in high_idx], s=65, facecolors='none',
                           edgecolors='#c64b35', marker='s', linewidths=1.5,
                           label='Wind > 20 km/h', zorder=6)
        ax.axvline(TEST_DATE, color='#c77746', ls=':', label=f'Week {CUTOFF+1} (test)')
        ax.set_title(f'{course} — {rows[ix[0]]["module"]}', fontsize=9.5)
        ax.set_ylim(0,1.04)
        ax.grid(alpha=.2)
        ax.set_ylabel('Recorded attendance proportion')
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.tick_params(axis='x',rotation=25)
        ax.legend(fontsize=6.7,loc='best')
    fig.suptitle('Baseline ODE' if kind == 'Baseline' else f'Parallel: Baseline ODE + {kind} ONLY', fontsize=14)
    fig.text(.5,.01,'Lines connect predictions at scheduled sessions; they are not a continuous ODE trajectory.',
             ha='center',fontsize=9,color='#555555')
    fig.tight_layout(rect=[0,.025,1,.95])
    fig.savefig(FIGURES/filename,dpi=190,bbox_inches='tight')
    plt.close(fig)




def main():
    global OUT, CUTOFF, TEST_DATE
    rows = load_and_match()
    if len(rows)!=94:raise ValueError('Expected 94 sessions')
    # Fixed split: train on Weeks 1-8, test on Weeks 9-10.
    root_out=OUT
    root_out.mkdir(exist_ok=True)
    print('\n=== DATA SUMMARY ===')
    print(f'Total sessions: {len(rows)}')
    print(f'Wind > 20 km/h: {sum(r["wind_high"] for r in rows)} / {len(rows)} sessions')
    print(f'Rain at session start: {sum(r["rain"] for r in rows)} / {len(rows)} sessions')
    print(f'Exam-week sessions: {sum(r["exam_week"] for r in rows)} / {len(rows)} sessions')
    for cutoff in (8,):
        CUTOFF=cutoff
        TEST_DATE=datetime(2026,3,16) if cutoff==8 else datetime(2026,3,2)
        OUT=root_out
        OUT.mkdir(exist_ok=True)
        train=[r for r in rows if r['teaching_week']<=cutoff]
        test=[r for r in rows if r['teaching_week']>cutoff]
        if (len(train),len(test))!=((76,18) if cutoff==8 else (66,28)):
            raise ValueError('Unexpected chronological split sizes')
        center=float(np.mean([r['temperature'] for r in train]))
        ode_params=baseline_fit(train)
        print('\n=== TRAIN/TEST SPLIT ===')
        print(f'Train Weeks 1-{cutoff}: {len(train)} sessions; Test Weeks {cutoff+1}-10: {len(test)} sessions')
        print(f'Training wind > 20 km/h: {sum(r["wind_high"] for r in train)}; test: {sum(r["wind_high"] for r in test)}')
        print('\n=== BASELINE ODE PARAMETERS ===')
        print(f'A0 = {ode_params[0]:.6f}; A_eq = {ode_params[1]:.6f}; k = {ode_params[2]:.6f}')
        print(f'Temperature training mean (centering): {center:.4f} C')
        print('\n=== INDEPENDENT FACTORS AND TEST PERFORMANCE ===')
        all_pred={}
        comparisons=[]
        factor_coeff=[]
        output_json={'cutoff_week':cutoff,'training_n':len(train),'test_n':len(test),
            'baseline_ode':dict(zip(['A0','A_eq','k'],ode_params)),
            'rain_definition':'rain >0 mm/h at start hour',
            'wind_definition':'wind_kmh >20 at class start hour; called elevated wind, NOT gale',
            'exam_week_definition':'Week 2,3,5,7,9,10 in-person exams; coursework deadlines excluded',
            'temp_center_train':center,
            'note':'Every factor is fitted independently against the same baseline ODE; no combined factor models.',
            'models':{}}
        for no,kind in enumerate(['Baseline']+FACTOR_KEYS,1):
            beta={} if kind=='Baseline' else fit_factor(train,kind,ode_params,center)
            pred=predictions(rows,kind,beta,ode_params,center)
            all_pred[kind]=pred
            score=scores(rows,pred,lambda w:w>cutoff)
            comparisons.append({'model':kind,**score})
            output_json['models'][kind]={'coefficients':beta,**score}
            for feature,val in beta.items():
                factor_coeff.append({'model':kind,'feature':feature,'coefficient_log_odds':val})
            plot_model(rows,kind,pred,f'{no:02d}_{kind}_4_courses.png',
                       all_pred.get('Baseline') if kind!='Baseline' else None)
            print(f'{kind:20} MAE={score["MAE"]:.5f}, RMSE={score["RMSE"]:.5f} (n={score["n_sessions"]})')
            if beta:
                for feature, coefficient in beta.items():
                    print(f'    beta[{feature}] = {coefficient:+.6f} (log-odds)')
        records=[]
        for i,r in enumerate(rows):
            rec={k:r[k] for k in ('course_date','start_time','course','module','class_id','teaching_week',
                                    'attended','total','actual_rate','sunny','rain','rain_mm','wind_kmh',
                                    'wind_high','temperature','afternoon','exam_week')}
            rec['split']='train' if r['teaching_week']<=cutoff else 'test'
            for kind,pred in all_pred.items():rec['prediction_'+kind]=float(pred[i])
            records.append(rec)
        write_csv('session_predictions.csv',records,list(records[0]))
        write_csv('model_comparison.csv',comparisons,['model','MAE','RMSE','n_sessions'])
        write_csv('factor_coefficients.csv',factor_coeff,['model','feature','coefficient_log_odds'])
        with (DATA/'model_parameters.json').open('w',encoding='utf-8') as f:
            json.dump(output_json,f,indent=2,ensure_ascii=False)
        fig,ax=plt.subplots(figsize=(10,6))
        ypos=np.arange(len(comparisons))
        ax.barh(ypos-.18,[r['MAE'] for r in comparisons],height=.35,label='MAE')
        ax.barh(ypos+.18,[r['RMSE'] for r in comparisons],height=.35,label='RMSE')
        ax.set_yticks(ypos,[r['model'] for r in comparisons]);ax.invert_yaxis()
        ax.set_xlabel('Test error (lower is better)')
        ax.set_title(f'Independent Parallel Models | Train Weeks 1-{cutoff}, Test {cutoff+1}-10')
        ax.grid(axis='x',alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(FIGURES/'09_All_Models_Comparison.png',dpi=190);plt.close(fig)
    print('CSV results:', root_out)
    print('Model parameters:', DATA / 'model_parameters.json')
    print('Figures:', FIGURES)

if __name__=='__main__':main()
