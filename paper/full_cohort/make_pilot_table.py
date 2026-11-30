"""Builds tab_pilot_vs_full.tex from the two generated main tables (pilot: draft_v2, full cohort: this folder). No hand-typed numbers."""
import re
def rows(p):
    d={}
    for l in open(p):
        if '&' not in l or l.startswith('Model'): continue
        c=[x.strip(' \\\n') for x in l.split('&')]
        v=[re.search(r'(\d\.\d+)',x.replace('\\mathbf{','')).group(1) for x in c[1:3]]
        d[c[0]]=v
    return d
a=rows('../draft_v2/tab_main.tex'); b=rows('tab_main.tex')
out=[r'\begin{tabular}{lcccc}',r'\toprule',r'Model & \multicolumn{2}{c}{Pilot (5 patients)} & \multicolumn{2}{c}{Full (23 subjects)}\\',r' & AUROC & AUPRC & AUROC & AUPRC\\',r'\midrule']
for m in a:
    k=m if m in b else next(x for x in b if x.split(' (')[0]==m.split(' (')[0])
    out.append(f"{m} & {a[m][0]} & {a[m][1]} & {b[k][0]} & {b[k][1]}\\\\")
out+= [r'\bottomrule',r'\end{tabular}']
open('tab_pilot_vs_full.tex','w').write('\n'.join(out)+'\n')
