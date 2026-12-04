"""Phase 0b, Q5: are per-cell confidences calibrated? Reads the call tables of scripts 02 and 03.

Plan: plan/oldplan/02.matching_only_plan.md. Soma-print nominal confidence = 1 - LR (a lower bound on P(correct) if the port's
LR = p_null / p_mixture; my read, see the plan). The gate LR < 0.05 therefore claims <= 5% wrong calls.
Mutual NN has no score: its error rate is read against ex vivo spacing / deformation.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG_DIR, RES_DIR, write_json  # noqa: E402
from regsim.metrics import reliability  # noqa: E402

LR_GATE = 0.05                    # the port's lr_threshold
MIN_CONFIDENT_CALLS = 30          # conditions with fewer pooled confident calls are not judged
N_BINS = 10
SWEEP_DIRS = {'02': RES_DIR / '02.matching_only_sweep', '03': RES_DIR / '03.readout_quality'}
OUT_DIR = RES_DIR / '04.calibration'
GATE_CSV = OUT_DIR / 'gate_error_per_condition.csv'
RELIABILITY_CSV = OUT_DIR / 'reliability.csv'
NN_CSV = OUT_DIR / 'mutual_nn_error_vs_spacing.csv'
SUMMARY_JSON = OUT_DIR / 'summary.json'
FIG_PNG = FIG_DIR / '04.calibration' / 'calibration.png'


def load_calls():
    out = []
    for name, d in SWEEP_DIRS.items():
        calls = pd.read_csv(d / 'calls.csv.gz')
        cond = pd.read_csv(d / 'pooled.csv').drop_duplicates('condition_id')
        keep = [c for c in ('condition_id', 'deform_type', 'deform_amp_um', 'residual', 'gcamp_density_per_mm3',
                            'sweep', 'sensitivity', 'fp_rate') if c in cond]
        out.append(calls.merge(cond[keep], on='condition_id').assign(source=name))
    return pd.concat(out, ignore_index=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    calls = load_calls()
    sp = calls[(calls.method == 'somaprint_all') & calls.lr.notna()].copy()
    sp['conf'] = np.clip(1 - sp.lr, 0, 1)

    # gate: wrong fraction among LR < 0.05 calls, per condition (pooled over seeds)
    gated = sp[sp.lr < LR_GATE]
    gate = gated.groupby(['source', 'condition_id']).agg(n_confident=('correct', 'size'),
                                                         wrong_frac=('correct', lambda c: 1 - c.mean()))
    cond_cols = ['source', 'condition_id', 'deform_type', 'deform_amp_um', 'residual', 'gcamp_density_per_mm3',
                 'sweep', 'sensitivity', 'fp_rate']
    gate = gate.join(sp.drop_duplicates(['source', 'condition_id']).set_index(['source', 'condition_id'])
                     [[c for c in cond_cols[2:] if c in sp]]).reset_index()
    gate.to_csv(GATE_CSV, index=False)
    judged = gate[gate.n_confident >= MIN_CONFIDENT_CALLS]

    # reliability of 1 - LR, pooled and by deformation amplitude (sweep 02, smooth)
    rel_rows = []
    groups = {'all': sp}
    s02 = sp[(sp.source == '02') & (sp.deform_type == 'smooth')]
    for amp, g in s02.groupby('deform_amp_um'):
        groups[f'02 smooth {amp:g} um'] = g
    rel = {}
    for name, g in groups.items():
        r = reliability(g.conf.values, g.correct.values, N_BINS)
        rel[name] = r
        for k in range(N_BINS):
            rel_rows.append(dict(group=name, bin_lo=r['edges'][k], bin_hi=r['edges'][k + 1], count=r['count'][k],
                                 mean_confidence=r['mean_confidence'][k], accuracy=r['accuracy'][k], ece=r['ece']))
    pd.DataFrame(rel_rows).to_csv(RELIABILITY_CSV, index=False)

    # mutual NN: error vs spacing / deformation (sweep 02 results, pooled per condition)
    res = pd.read_csv(SWEEP_DIRS['02'] / 'pooled.csv')
    nn = res[(res.method == 'mutual_nn') & (res.n_called > 0) & (res.deform_rms_um > 0)].copy()
    nn['spacing_over_deform'] = nn.spacing_um / nn.deform_rms_um
    nn['error'] = 1 - nn.precision
    nn.to_csv(NN_CSV, index=False)
    rule = {}
    for lo in (5, 10):
        s = nn[(nn.spacing_over_deform >= lo) & (nn.residual == 'none')]
        rule[f'ratio>={lo}'] = dict(n_conditions=len(s), max_error=float(s.error.max()),
                                    median_error=float(s.error.median()))

    summary = dict(
        n_somaprint_calls=len(sp), n_gated_calls=len(gated),
        pooled_wrong_frac_gated=float(1 - gated.correct.mean()),
        n_conditions_judged=len(judged),
        n_conditions_gate_violated=int((judged.wrong_frac > LR_GATE).sum()),
        ece={k: v['ece'] for k, v in rel.items()},
        mutual_nn_rule_of_thumb_residual_none=rule,
    )
    write_json(summary, SUMMARY_JSON)
    print(summary)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ax = axes[0]
    for name, r in rel.items():
        ok = r['count'] > 0
        ax.plot(r['mean_confidence'][ok], r['accuracy'][ok], 'o-', label=f"{name} (ECE {r['ece']:.3f})")
    ax.plot([0, 1], [0, 1], 'k:')
    ax.set_xlabel('nominal confidence 1 - LR')
    ax.set_ylabel('fraction correct')
    ax.set_title('Soma-print reliability (all best picks)')
    ax.legend(fontsize=7)
    ax = axes[1]
    for src, g in judged.groupby('source'):
        x = g.deform_amp_um if src == '02' else np.full(len(g), 5.0)
        ax.scatter(x + (0.3 if src == '03' else 0), g.wrong_frac, s=12, label=f'sweep {src}', alpha=0.7)
    ax.axhline(LR_GATE, c='k', ls=':')
    ax.set_xlabel('deformation amplitude (um)')
    ax.set_ylabel(f'wrong fraction among LR < {LR_GATE} calls')
    ax.set_title(f'Gate check per condition (>= {MIN_CONFIDENT_CALLS} confident calls)')
    ax.legend(fontsize=8)
    ax = axes[2]
    for res_level, g in nn.groupby('residual'):
        ax.scatter(g.spacing_over_deform, g.error, s=12, label=f'residual {res_level}', alpha=0.7)
    for lo in (5, 10):
        ax.axvline(lo, c='0.5', ls=':')
    ax.set_xscale('log')
    ax.set_xlabel('ex vivo candidate spacing / deformation RMS')
    ax.set_ylabel('mutual NN error (1 - precision)')
    ax.set_title('Mutual NN error vs spacing / deformation')
    ax.legend(fontsize=8)
    fig.tight_layout()
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=110)
    print(f"wrote {GATE_CSV}, {RELIABILITY_CSV}, {NN_CSV}, {SUMMARY_JSON}, {FIG_PNG}")


if __name__ == '__main__':
    main()
