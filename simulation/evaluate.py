"""Stage 8: reproducible sensitivity analysis with independent trace auditing."""
from collections import Counter, defaultdict
from dataclasses import replace, asdict
from pathlib import Path
import argparse, hashlib, json, platform, sys
from config import Config, PS_PER_US
from workload import build_graph, key, RESOURCES, OPS
from scheduler import proposed
from validation import validate, numerical_attention_check
from experiments import run_pair, metrics, write_csv


def independent_audit(cfg, trace):
    """Check resource demand from closed-form workload, not scheduler or DAG."""
    n=cfg.pairs; d=cfg.duration; end=max(e.finish for e in trace.values())
    busy=Counter(); events=defaultdict(list)
    for e in trace.values():
        busy[e.task.resource]+=e.finish-e.start
        events[e.task.resource].extend([(e.start,1),(e.finish,-1)])
    expected={'MEM':n*d('F')}
    for i in range(2):
        expected[f'ENC{i}']=n//2*(d('EK')+d('EV'))
        expected[f'NCE{i}']=n//2*(d('S')+d('U'))+d('N')
    for i in range(4): expected[f'PTC{i}']=n//4*sum(d(op) for op in ('PK','Q','PVW','V'))
    assert dict(busy)==expected, (busy,expected)
    for r in RESOURCES:
        running=0
        for _,delta in sorted(events[r]):
            running+=delta; assert 0<=running<=1
        assert running==0
    # Independently confirm FIFO fetches and fixed group/head ownership.
    for w in range(4):
        for j in range(cfg.waves):
            for op in OPS:
                e=trace[key(w,j,op)]
                assert (e.task.worker,e.task.dci,e.task.group,e.task.tile)==(w,w//2,2*w+j//cfg.tiles,j%cfg.tiles)
            if j: assert trace[key(w,j-1,'F')].finish<=trace[key(w,j,'F')].start
    assert end>=cfg.lower_bound_ps()
    return busy


def no_prefetch(cfg):
    """Same hardware slots, same DAG, plus wait for previous tile UPDATE before FETCH."""
    tasks=build_graph(cfg)
    for w in range(4):
        for j in range(1,cfg.waves):
            tid=key(w,j,'F'); t=tasks[tid]; p=key(w,j-1,'U')
            if p not in t.predecessors: tasks[tid]=replace(t,predecessors=t.predecessors+(p,))
    trace=proposed(cfg,tasks)
    validate(cfg,tasks,trace,'ccals_no_prefetch')
    validate(cfg,build_graph(cfg),trace_for_original(cfg,trace),'ccals')
    independent_audit(cfg,trace)
    m=metrics(cfg,trace,'ccals_no_prefetch')
    assert m['prefetched_pairs']==0 and m['peak_slots_worker']==1
    return m


def trace_for_original(cfg,trace):
    # Strip only added predecessor metadata to independently check original constraints.
    from scheduler import Interval
    tasks=build_graph(cfg)
    return {tid:Interval(tasks[tid],e.start,e.finish) for tid,e in trace.items()}


def bottleneck(cfg):
    d=cfg.duration; n=cfg.pairs
    demands={'memory':n*d('F'),'encoding':n//2*(d('EK')+d('EV')),
             'PTC':n//4*sum(d(op) for op in ('PK','Q','PVW','V')),
             'digital':n//2*(d('S')+d('U'))}
    return '+'.join(k for k,v in demands.items() if v==max(demands.values()))


def scenarios():
    base=Config()
    specs=[('E1_context','context',[512,1024,2048,4096,8192]),
           ('E2_memory','memory_gbs',[16,32,64,128]),
           ('E3_encoding','encoding_gbs',[4,16,64]),
           ('E4_program','program_us',[.1,.5,2]),
           ('E5_mvp','mvp_ns',[10,40,100]),
           ('E6_digital','digital_gups',[.25,1,4])]
    for family,param,values in specs:
        for value in values: yield family,str(value),replace(base,**{param:value})
    for label,changes in [
        ('memory_limited',dict(memory_gbs=16,encoding_gbs=64)),
        ('encoding_limited',dict(memory_gbs=128,encoding_gbs=4)),
        ('ptc_limited',dict(memory_gbs=128,encoding_gbs=64,program_us=2,mvp_ns=100)),
        ('digital_limited',dict(memory_gbs=128,encoding_gbs=64,digital_gups=.25))]:
        yield 'E8_joint_stress',label,replace(base,**changes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results'))
    out=parser.parse_args().output; out.mkdir(parents=True,exist_ok=True)
    rows=[]; pairs=[]; resources=[]; audit=[]; cache={}
    for family,label,cfg in scenarios():
        if cfg not in cache:
            # Preserve full task-level traces for every distinct main configuration.
            case=f'case_{len(cache)+1:02d}'
            rs,ts=run_pair(cfg,out/'traces'/case)
            for m in rs:
                policy=m['scheduler']; tr=ts[policy]
                busy=independent_audit(cfg,tr)
                assert m['task_count']==9*cfg.pairs+2
                assert m['peak_slots_worker']<=cfg.slots and m['peak_slots_total']<=4*cfg.slots
                for k in ('memory','encoder','ptc','digital','buffer'):
                    assert 0<=m[k+'_util_pct']<=100+1e-10
                audit.append(dict(case=case,scheduler=policy,task_count=len(tr),status='PASS'))
            assert all(rs[0][k]==rs[1][k] for k in cfg.counts())
            # Re-run nominal trace exactly, including task order and timestamps.
            if cfg==Config():
                rs2,ts2=run_pair(cfg); assert rs2==rs and ts2==ts
            cache[cfg]=(case,rs)
        case,rs=cache[cfg]; a,b=rs
        for m in rs: rows.append(dict(experiment=family,setting=label,case=case,**m))
        pairs.append(dict(experiment=family,setting=label,case=case,**asdict(cfg),
            baseline_attention_us=a['attention_us'],ccals_attention_us=b['attention_us'],
            baseline_layer_us=a['layer_us'],ccals_layer_us=b['layer_us'],
            attention_reduction_pct=b['attention_reduction_pct'],layer_reduction_pct=b['layer_reduction_pct'],
            attention_speedup=b['attention_speedup'],layer_speedup=b['layer_speedup'],
            lower_bound_us=b['lower_bound_us'],gap_to_bound_pct=100*(b['attention_us']/b['lower_bound_us']-1),
            demand_bottleneck=bottleneck(cfg),prefetched_pairs=b['prefetched_pairs'],
            baseline_peak_slots=a['peak_slots_total'],ccals_peak_slots=b['peak_slots_total']))
    ablation=[]
    for L in (512,1024,2048,4096,8192):
        cfg=Config(context=L); case,rs=cache[cfg]; a,b=rs; c=no_prefetch(cfg)
        for m in (a,c,b):
            ablation.append(dict(experiment='E7_prefetch',setting=str(L),case=case,**{k:v for k,v in m.items() if not k.endswith('_speedup') and not k.endswith('_reduction_pct')}))
        audit.append(dict(case=case,scheduler='ccals_no_prefetch',task_count=c['task_count'],status='PASS'))
    write_csv(out/'sweep_summary.csv',rows)
    write_csv(out/'paired_comparison.csv',pairs)
    write_csv(out/'prefetch_ablation.csv',ablation)
    write_csv(out/'verification.csv',audit)
    errs=[numerical_attention_check(seed=i) for i in range(10)]
    write_csv(out/'online_softmax_checks.csv',[dict(seed=i,max_abs_error=e) for i,e in enumerate(errs)])
    import numpy as np
    manifest=dict(python=platform.python_version(),numpy=np.__version__,unique_main_configurations=len(cache),
        main_schedule_runs=2*len(cache),ablation_schedule_runs=5,validated_main_and_ablation_schedules=len(audit),
        sweep_rows=len(pairs),nominal_replay='exact match',max_online_softmax_error=max(errs),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
    for r in pairs:
        print(f"{r['experiment']:16} {r['setting']:17} base={r['baseline_attention_us']:9.3f} CCALS={r['ccals_attention_us']:9.3f} us  attn={r['attention_reduction_pct']:6.2f}% layer={r['layer_reduction_pct']:6.2f}% bottleneck={r['demand_bottleneck']}")
    print('All schedule checks passed.')

if __name__=='__main__': main()
