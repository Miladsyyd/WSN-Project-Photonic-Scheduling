"""Generate the five report figures from Stage 8 CSV outputs (no simulation changes)."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BASE='#475569'; PROP='#007F78'; AUX='#C47A1B'; GRAY='#9CA3AF'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'grid.alpha':.24,'grid.linewidth':.55,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','figure.dpi':150})

def style(ax, xlabel=None, ylabel=None):
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.grid(axis='y'); ax.set_ylim(bottom=0)

def save(fig, out, name):
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight',pad_inches=.08)
    fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def lines(ax,x,yb,yp,legend=True):
    ax.plot(x,yb,'o-',color=BASE,lw=1.8,ms=4,label='Sequential baseline')
    ax.plot(x,yp,'s-',color=PROP,lw=1.8,ms=4,label='CCALS')
    if legend: ax.legend(frameon=False,loc='upper left')

def ctx(ax,x):
    ax.set_xscale('log',base=2); ax.set_xticks(x,labels=[str(v) if v<1024 else f'{v//1024}K' for v in x]); ax.minorticks_off()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results',type=Path,default=Path('results')); p.add_argument('--output',type=Path,default=Path('figures')); args=p.parse_args(); r=args.results; out=args.output; out.mkdir(parents=True,exist_ok=True)
    paired=pd.read_csv(r/'paired_comparison.csv'); sweep=pd.read_csv(r/'sweep_summary.csv'); ab=pd.read_csv(r/'prefetch_ablation.csv'); verification=pd.read_csv(r/'verification.csv');
    assert len(paired)==25 and paired.case.nunique()==20 and len(verification)==45 and verification.status.eq('PASS').all()
    for part in ('attention','layer'):
        np.testing.assert_allclose(paired[f'{part}_reduction_pct'],100*(1-paired[f'ccals_{part}_us']/paired[f'baseline_{part}_us']),rtol=1e-10)
        np.testing.assert_allclose(paired[f'{part}_speedup'],paired[f'baseline_{part}_us']/paired[f'ccals_{part}_us'],rtol=1e-10)
    assert (paired.ccals_attention_us>=paired.lower_bound_us).all()
    c=paired[paired.experiment.eq('E1_context')].sort_values('context'); L=c.context.to_numpy(); nominal=c.iloc[-1]
    # Fig. 1: separate axes prevent large common latency obscuring attention results.
    fig,axs=plt.subplots(1,2,figsize=(7.35,3.0),layout='constrained')
    for ax,part,title in zip(axs,['attention','layer'],['(a) Attention makespan','(b) Estimated full-layer latency']):
        lines(ax,L,c[f'baseline_{part}_us']/1000,c[f'ccals_{part}_us']/1000)
        if part=='attention': ax.plot(L,c.lower_bound_us/1000,'^--',color=AUX,lw=1.1,ms=3,label='Resource lower bound');ax.legend(frameon=False,loc='upper left')
        ctx(ax,L);style(ax,'Context length (tokens)','Latency (ms)');ax.set_title(title,loc='left')
    save(fig,out,'fig01_context_latency')
    # Fig. 2: each panel uses its own physical bandwidth units.
    fig,axs=plt.subplots(1,2,figsize=(7.35,3.0),layout='constrained')
    for ax,family,field,title,xlabel in [(axs[0],'E2_memory','memory_gbs','(a) External memory','Memory bandwidth (GB/s)'),(axs[1],'E3_encoding','encoding_gbs','(b) Runtime encoding','Encoding rate per DCI (GB/s)')]:
        d=paired[paired.experiment.eq(family)].sort_values(field); x=d[field].to_numpy();lines(ax,x,d.baseline_attention_us/1000,d.ccals_attention_us/1000);ax.set_xscale('log',base=2);ax.set_xticks(x,labels=[f'{v:g}' for v in x]);ax.minorticks_off();style(ax,xlabel,'Attention latency (ms)');ax.set_title(title,loc='left');ax.legend(frameon=False,loc='upper right')
    save(fig,out,'fig02_bandwidth_sensitivity')
    # Fig. 3: exact resource times from traces; per-instance mean for replicated pools.
    detail=pd.read_csv(r/'traces'/nominal['case']/'resource_detail.csv'); detail['pool']=detail.resource.str.replace(r'\d+$','',regex=True).map({'MEM':'Memory','ENC':'Encoder','PTC':'PTC','NCE':'NCE'}); assert detail.pool.notna().all()
    pools=['Memory','Encoder','PTC','NCE']; group=detail.groupby(['scheduler','pool'])[['idle_us','busy_us','utilization_pct']].mean(); x=np.arange(4); w=.35
    fig,axs=plt.subplots(1,2,figsize=(7.35,3.05),layout='constrained')
    for ax,metric,scale,title,ylabel in [(axs[0],'idle_us',1000,'(a) Idle time per resource','Idle time (ms)'),(axs[1],'utilization_pct',1,'(b) Resource utilization','Utilization (%)')]:
        for k,policy,color,label in [(-.5,'baseline',BASE,'Sequential baseline'),(.5,'ccals',PROP,'CCALS')]:
            vals=group.loc[policy].loc[pools,metric].to_numpy()/scale
            ax.bar(x+k*w,vals,w,color=color,label=label,edgecolor='white',linewidth=.4)
        ax.set_xticks(x,pools);style(ax,None,ylabel);ax.set_title(title,loc='left');ax.legend(frameon=False,loc='upper right')
        if metric=='utilization_pct': ax.set_ylim(0,115);ax.set_yticks([0,25,50,75,100])
        else: ax.set_ylim(0,3.15)
    save(fig,out,'fig03_resource_behavior')
    group.reset_index().to_csv(out/'resource_figure_data.csv',index=False)
    # Fig. 4: show all contexts rather than only the nominal example.
    fig,ax=plt.subplots(figsize=(5.4,3.3),layout='constrained')
    for policy,label,color,fmt in [('baseline','Sequential baseline',BASE,'o-'),('ccals_no_prefetch','CCALS without prefetch',AUX,'^--'),('ccals','CCALS',PROP,'s-')]:
        d=ab[ab.scheduler.eq(policy)].sort_values('context');ax.plot(d.context,d.attention_us/1000,fmt,color=color,lw=1.8,ms=4,label=label)
    ctx(ax,L);style(ax,'Context length (tokens)','Attention latency (ms)');ax.legend(frameon=False,loc='upper left');save(fig,out,'fig04_prefetch_ablation')
    # Fig. 5: identical data for both methods, use one curve per quantity (not overlapping duplicates).
    m=sweep[sweep.experiment.eq('E1_context')]; b=m[m.scheduler.eq('baseline')].sort_values('context'); a=m[m.scheduler.eq('ccals')].sort_values('context'); fields=['kv_read_bytes','runtime_encoding_bytes','weight_code_bytes','weight_programming_events','attention_mvps','dac_samples','adc_samples','digital_updates','kv_write_bytes']; np.testing.assert_array_equal(b[fields],a[fields]); np.testing.assert_array_equal(a.dac_samples,a.adc_samples)
    fig,axs=plt.subplots(1,2,figsize=(7.35,3.0),layout='constrained')
    ax=axs[0];ax.plot(L,a.kv_read_bytes/2**20,'o-',color=BASE,lw=1.8,ms=4,label='External KV reads');ax.plot(L,a.weight_code_bytes/2**20,'s--',color=PROP,lw=1.8,ms=4,label='Internal packed codes');ctx(ax,L);style(ax,'Context length (tokens)','Payload (MiB)');ax.legend(frameon=False,loc='upper left');ax.set_title('(a) Data movement',loc='left')
    ax=axs[1];ax.plot(L,a.dac_samples/1000,'o-',color=BASE,lw=1.8,ms=4,label='DAC or ADC (each direction)');ctx(ax,L);style(ax,'Context length (tokens)','Logical samples (thousands)');ax.legend(frameon=False,loc='upper left');ax.set_title('(b) Activation/output conversions',loc='left')
    fig.suptitle('Identical workload in both scheduling methods',fontsize=10);save(fig,out,'fig05_communication_counts')
    a[['context']+fields].to_csv(out/'communication_figure_data.csv',index=False)
    print('Five figures generated in PDF and PNG; arithmetic and workload checks passed.')

if __name__=='__main__':main()
