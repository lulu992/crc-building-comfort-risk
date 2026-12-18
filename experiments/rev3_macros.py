"""Write tables/macros_r3.tex and tables/tab_rev3.tex from rev3_analyze outputs (main + _ep75). No number typed by hand.
Usage: python rev3_macros.py final.json final_ep75.json out_dir"""
import json, sys, os
VERIFY_INPUT = ["results_rev3/final_1212.json", "results_rev3/final_ep75.json"]
main, ep75, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(main)); e = json.load(open(ep75))
LAB = {'M': 'M', 'T1': 'T', 'T2': 'Gtwo', 'T3': 'Gthree', 'T4': 'Gfour', 'T5': 'Gfive'}
FAM = {'scaled': 'Scaled', 'grid': 'Grid', 'eqgrid': 'EqGrid', 'eqcost': 'EqCost', 'eqlagr': 'EqLagr'}
A = '0.2'
lines = ['%% written by rev3_macros.py from %s and %s; do not edit by hand' % (os.path.basename(main), os.path.basename(ep75))]
def f3(x): return '%.3f' % x
def s3(x): return ('%+.3f' % x).replace('-0.000', '+0.000')
def mac(n, v): lines.append('\\newcommand{\\rthree%s}{%s}' % (n, v))
alphas = [a for a in d['labels']['T1']['paired_vs_scaled']['grid'].keys()]
for lab, L in d['labels'].items():
    ln = LAB[lab]
    nseeds = {k: len(v) for k, v in L['seeds'].items()}
    if len(set(nseeds.values())) != 1 or list(nseeds.values())[0] != 10:
        raise SystemExit('seed count not 10 for %s: %s' % (lab, nseeds))
    for fam, F in L['families'].items():
        fn = FAM[fam]; p = F['crc'][A]['point']
        mac(ln + fn + 'Risk', f3(p['risk_all'])); mac(ln + fn + 'Cost', f3(p['cost_all']))
        mac(ln + fn + 'Worst', f3(p['worst_cert'])); mac(ln + fn + 'Cert', '%d' % round(100 * p['cert_rate']))
        mac(ln + fn + 'Hit', '%d' % round(100 * p['hit']))
    for fam, P in L['paired_vs_scaled'].items():
        fn = FAM[fam]
        for q, Q in (('Cost', P[A]['cost']), ('Risk', P[A]['risk'])):
            mac(ln + fn + 'Pair' + q, s3(Q['mean'])); mac(ln + fn + 'Pair' + q + 'Lo', s3(Q['ci95'][0]))
            mac(ln + fn + 'Pair' + q + 'Hi', s3(Q['ci95'][1]))
        AN = {'0.1': 'Ten', '0.15': 'Fifteen', '0.2': 'Twenty', '0.25': 'TwentyFive', '0.3': 'Thirty'}
        for a in P:
            Q = P[a]['cost']
            mac(ln + fn + 'Pair' + AN[a], s3(Q['mean'])); mac(ln + fn + 'Pair' + AN[a] + 'Lo', s3(Q['ci95'][0]))
            mac(ln + fn + 'Pair' + AN[a] + 'Hi', s3(Q['ci95'][1]))
        neg = sum(1 for a in P if P[a]['cost']['ci95'][1] < 0)
        mac(ln + fn + 'NegAlphas', '%d' % neg); mac(ln + fn + 'NAlphas', '%d' % len(P))
rep = sum(1 for lab in ('T2', 'T3', 'T4', 'T5') if d['labels'][lab]['paired_vs_scaled']['grid'][A]['cost']['ci95'][1] < 0)
repc = sum(1 for lab in ('T2', 'T3', 'T4', 'T5') if d['labels'][lab]['paired_vs_scaled']['eqcost'][A]['cost']['ci95'][1] < 0)
mac('GroupsRepGrid', '%d' % rep); mac('GroupsRepEqCost', '%d' % repc)
for lab in ('M', 'T1'):
    L = e['labels'][lab]; ln = LAB[lab]
    ns = len(L['seeds']['eqcost'])
    p = L['families']['eqcost']['crc'][A]['point']; P = L['paired_vs_scaled']['eqcost'][A]['cost']
    mac(ln + 'EpSeventyFiveSeeds', '%d' % ns)
    mac(ln + 'EpSeventyFiveRisk', f3(p['risk_all'])); mac(ln + 'EpSeventyFiveCost', f3(p['cost_all']))
    mac(ln + 'EpSeventyFivePairCost', s3(P['mean'])); mac(ln + 'EpSeventyFivePairCostLo', s3(P['ci95'][0]))
    mac(ln + 'EpSeventyFivePairCostHi', s3(P['ci95'][1]))
open(os.path.join(out, 'macros_r3.tex'), 'w').write('\n'.join(lines) + '\n')

# supplementary tables
def row(lab, fam, name):
    ln, fn = LAB[lab], FAM[fam]
    pair = ('--' if fam == 'scaled' else
            '$\\rthree%s%sPairCost$ [$\\rthree%s%sPairCostLo$, $\\rthree%s%sPairCostHi$]' % (ln, fn, ln, fn, ln, fn))
    return ' & %s & \\rthree%s%sCert\\%% & \\rthree%s%sHit\\%% & \\rthree%s%sRisk & \\rthree%s%sWorst & \\rthree%s%sCost & %s\\\\' % (
        name, ln, fn, ln, fn, ln, fn, ln, fn, ln, fn, pair)
NAME = {'scaled': 'Scaled anchor (no learning)', 'grid': 'Blend, grid SAC (Letter)', 'eqgrid': 'Blend, grid SAC, equal conditions',
        'eqcost': 'Blend, cost SAC, equal conditions', 'eqlagr': 'Lagrangian SAC family, equal conditions'}
hdr = ('\\begin{tabular}{llcccccl}\n\\toprule\n & Family & Cert. & Hit & $\\hat R_{\\mathrm{dep}}$ & Worst & Cost & '
       'Cost $-$ scaled anchor [95\\% CI]\\\\\n\\midrule\n')
t1 = hdr
for lab, tag in (('M', 'M'), ('T1', 'T')):
    for fam in ('scaled', 'grid', 'eqgrid', 'eqcost', 'eqlagr'):
        t1 += (tag if fam == 'scaled' else '') + row(lab, fam, NAME[fam]) + '\n'
    t1 += ' & MPC family, day-ahead forecasts (Section~\\ref{sec:rev2-mpc}) & \\rvMpcVFcNb%sDistTwentyCert\\%% & \\rvMpcVFcNb%sDistTwentyHit\\%% & \\rvMpcVFcNb%sDistTwentyRisk & \\rvMpcVFcNb%sDistTwentyWorst & \\rvMpcVFcNb%sDistTwentyCost & --\\\\\n' % (lab[0], lab[0], lab[0], lab[0], lab[0])
    t1 += '\\midrule\n' if lab == 'M' else ''
t1 += '\\bottomrule\n\\end{tabular}\n'
t2 = hdr
for lab, tag in (('T2', 'G2'), ('T3', 'G3'), ('T4', 'G4'), ('T5', 'G5')):
    for fam in ('scaled', 'grid', 'eqcost'):
        t2 += (tag if fam == 'scaled' else '') + row(lab, fam, NAME[fam]) + '\n'
    t2 += '\\midrule\n' if lab != 'T5' else ''
t2 += '\\bottomrule\n\\end{tabular}\n'
open(os.path.join(out, 'tab_rev3_equal.tex'), 'w').write(t1)
open(os.path.join(out, 'tab_rev3_groups.tex'), 'w').write(t2)
print('ok', len(lines) - 1, 'macros; groups replicated grid', rep, 'eqcost', repc)
