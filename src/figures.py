"""Recreate scientific charts from the final evidence tables using the deck colors."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from results import ROOT, LABELS, read

BLUE='#005A9C'
RED='#D7251C'
LIGHT='#6F9FC1'
GRAY='#758898'


def build_figures(tables):
    """Draw seven result charts from the rebuilt aggregate tables.

    tables is the dictionary returned by rebuild_tables. Export PNG/PDF files
    under outputs/figures, close each figure, and return PNG paths by chart name.
    Four charts correspond to the report scientific figures.
    """
    out=ROOT/'outputs/figures'
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    paths={}
    def save(fig,name):
        """Export one finished figure in both formats and close its plotting state.
        """
        for ext in ['png','pdf']:
            fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        paths[name]=out/f'{name}.png'
        plt.close(fig)
    # Figure 1: separate input gains from robustness under additional laboratory loss.
    p=tables['primary_metrics'].set_index('variant')
    mean=tables['masking_summary']
    variants=['context','availability','monitoring','full_vitals','router_protected']
    colors=[GRAY,LIGHT,'#3681B3',BLUE,RED]
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    bars=ax[0].bar(range(5),p.loc[variants,'average_precision'],color=colors)
    ax[0].bar_label(bars,fmt='%.4f',padding=3)
    ax[0].set(xticks=range(5),xticklabels=['Context','Presence','Monitoring','Full vitals','Router'],ylabel='Average precision',ylim=(0,.51),title='What each added input contributes')
    for v,c in zip(variants,colors):
        a=mean[mean.variant==v].sort_values('mask_rate')
        ax[1].plot(100*a.mask_rate,a.average_precision,'o-',color=c,label=LABELS[v])
    ax[1].set(xlabel='Observed lab groups additionally removed (%)',ylabel='Average precision',title='Stress test: vital inputs stay visible')
    ax[1].legend(frameon=False,fontsize=8)
    save(fig,'ablation_and_stress')
    # Figure 2: show why an overall improvement can hide losses among uncovered patients.
    sub=tables['subgroup_metrics'].set_index(['variant','subgroup'])
    policies=['context','full_vitals','router_global','router_protected']
    groups=['any_eligible_vital','no_eligible_vital']
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for i,(v,c) in enumerate(zip(policies,[GRAY,BLUE,LIGHT,RED])):
        for a,key in zip(ax,['recall','flagged_fraction']):
            b=a.bar(np.arange(2)+(i-1.5)*.2,[100*sub.loc[(v,g),key] for g in groups],.2,color=c,label=LABELS[v])
            a.bar_label(b,fmt='%.1f',fontsize=8,padding=2)
    for a in ax:
        a.set_xticks([0,1],['Eligible ICU vitals','No eligible ICU vitals'])
        a.legend(frameon=False,fontsize=7)
    ax[0].set(ylabel='Recall (%)',ylim=(0,115))
    ax[1].set(ylabel='Patients flagged (%)',ylim=(0,45))
    fig.suptitle('How fixed routing policies allocate alerts (outer-fold means)')
    save(fig,'routing_tradeoff')
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    # Figure 3: compare mean predicted risk with observed mortality in pooled risk deciles.
    cal=tables['calibration_deciles']
    for a,g,title in zip(ax,['all','no_eligible_vital'],['All patients','No eligible ICU vitals']):
        maximum=.01
        for v,c in [('context',GRAY),('full_vitals',BLUE),('router_protected',RED)]:
            z=cal[(cal.variant==v)&(cal.subgroup==g)].sort_values('decile')
            a.plot(z.mean_predicted,z.observed_fraction,'o-',color=c,label=LABELS[v])
            maximum=max(maximum,z[['mean_predicted','observed_fraction']].to_numpy().max())
        a.plot([0,maximum*1.1],[0,maximum*1.1],':',color=GRAY)
        a.set(title=title,xlabel='Mean predicted risk',ylabel='Observed death fraction')
        a.legend(frameon=False,fontsize=8)
    fig.suptitle('Pooled held-out risk deciles; no recalibration fitted')
    save(fig,'calibration_overview')
    # Figure 4: distinguish changing eligibility sets from the same hour-72 patients.
    full=tables['landmarks_full'].set_index('landmark_hour')
    matched=tables['landmarks_matched'].set_index('landmark_hour')
    traj=read('landmark_risk_trajectories.csv').query("strategy=='selected_procedure'")
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    pos=np.arange(3)
    ax[0].bar(pos-.18,full.loc[[24,48,72],'average_precision'],.36,color=BLUE,label='Full landmark risk set')
    ax[0].bar(pos+.18,matched.loc[[24,48,72],'average_precision'],.36,color=LIGHT,label='Same hour-72 patients')
    ax[0].set(xticks=pos,xticklabels=['24 h','48 h','72 h'],ylabel='Average precision',ylim=(0,.48),title='Risk sets change at later landmarks')
    ax[0].legend(frameon=False,fontsize=8)
    for g,c in [('died',RED),('survived',BLUE)]:
        z=traj[traj.outcome_group==g].sort_values('landmark_hour')
        ax[1].plot(z.landmark_hour,z.median_risk_percent,'o-',color=c,label=g)
        ax[1].fill_between(z.landmark_hour,z.q25_risk_percent,z.q75_risk_percent,alpha=.1,color=c)
    ax[1].set(xticks=[24,48,72],xlabel='Hours after admission',ylabel='Predicted risk (%)',title='Same patients: median and IQR')
    ax[1].legend(frameon=False)
    save(fig,'landmark_comparison')
    fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
    # The global router shares probabilities with the protected router, so omit the duplicate AP bar.
    z=p.drop(index='router_global')
    bars=ax.barh([LABELS[v] for v in z.index],z.average_precision,color=[RED if v=='router_protected' else BLUE for v in z.index])
    ax.bar_label(bars,fmt='%.4f',padding=3)
    ax.set(xlabel='Average precision',xlim=(0,.51),title='Development from limited labs to protected routing')
    ax.invert_yaxis()
    save(fig,'input_development')
    burden=tables['alert_burden'].query("variant=='router_protected' and subgroup=='all'").iloc[0]
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    # Convert pooled counts to workload per 1,000 patients; this is not a mean of fold ratios.
    counts=[burden.true_positives,burden.false_positives,burden.false_negatives]
    bars=ax.bar(['Correct death alerts','Non-death alerts','Missed deaths'],np.array(counts)*1000/burden.patients,color=[BLUE,LIGHT,RED])
    ax.bar_label(bars,fmt='%.1f',padding=3)
    ax.set(ylabel='Patients per 1,000',ylim=(0,100),title='Alert workload under protected routing')
    save(fig,'alert_workload')
    cases=tables['heldout_examples']
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    ax.bar(cases['case'],cases.risk_percent,color=[RED,BLUE,BLUE,RED],label='Routed risk')
    ax.scatter(cases['case'],cases.threshold_percent,marker='_',s=650,color='black',label='Fold/branch alert threshold')
    ax.set(xticks=cases['case'],xticklabels=[f'Case {r.case}\n{r.verdict}' for r in cases.itertuples()],ylabel='Risk (%)',title='Four illustrative cases; selection does not estimate performance')
    ax.legend(frameon=False)
    save(fig,'heldout_examples')
    # Preserve the exact published report assets separately from the seven redrawn charts.
    import shutil
    report_dir = out / 'report_original'
    report_dir.mkdir(exist_ok=True)
    for source in (ROOT / 'evidence/report_figures').iterdir():
        shutil.copy2(source, report_dir / source.name)
    return paths
