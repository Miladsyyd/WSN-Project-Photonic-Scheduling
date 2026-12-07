"""CLI for a validated paired simulation; writes CSV traces and summaries."""
import argparse, csv, json
from pathlib import Path
from dataclasses import asdict
from config import Config, PS_PER_US
from workload import build_graph, RESOURCES, key, NAMES
from scheduler import baseline, proposed
from validation import validate


def metrics(cfg,trace,policy):
    end=max(e.finish for e in trace.values())
    busy={r:sum(e.finish-e.start for e in trace.values() if e.task.resource==r) for r in RESOURCES}
    util=lambda rs:100*sum(busy[r] for r in rs)/(end*len(rs))
    total_occ=0; peak_total=0; peak_worker=0; events=[]; prefetches=0
    for w in range(4):
        local=[]
        for j in range(cfg.waves):
            a=trace[key(w,j,'F')].start; b=trace[key(w,j,'U')].finish
            total_occ+=b-a; local.extend([(a,1),(b,-1)]); events.extend([(a,1),(b,-1)])
            if j and a<trace[key(w,j-1,'U')].finish: prefetches+=1
        n=0
        for _,delta in sorted(local): n+=delta; peak_worker=max(peak_worker,n)
    n=0
    for _,delta in sorted(events): n+=delta; peak_total=max(peak_total,n)
    us=end/PS_PER_US
    return dict(**asdict(cfg),scheduler=policy,task_count=len(trace),attention_us=us,
                common_us=cfg.common_us(),layer_us=us+cfg.common_us(),
                lower_bound_us=cfg.lower_bound_ps()/PS_PER_US,
                memory_util_pct=util(['MEM']),encoder_util_pct=util(['ENC0','ENC1']),
                ptc_util_pct=util([f'PTC{i}' for i in range(4)]),digital_util_pct=util(['NCE0','NCE1']),
                buffer_util_pct=100*total_occ/(end*4*cfg.slots),peak_slots_worker=peak_worker,
                peak_slots_total=peak_total,peak_kv_buffer_bytes=peak_total*65536,prefetched_pairs=prefetches,
                **cfg.counts())


def write_csv(path,rows):
    rows=list(rows)
    if not rows: raise ValueError('No rows')
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def run_pair(cfg,output=None):
    tasks=build_graph(cfg); summaries=[]; traces={}
    for policy,fn in [('baseline',baseline),('ccals',proposed)]:
        trace=fn(cfg,tasks); validate(cfg,tasks,trace,policy)
        m=metrics(cfg,trace,policy); summaries.append(m); traces[policy]=trace
        if output is not None:
            output=Path(output); output.mkdir(parents=True,exist_ok=True)
            write_csv(output/f'trace_{policy}.csv',(
                dict(task_id=e.task.id,worker=e.task.worker,dci=e.task.dci,group=e.task.group,
                     tile=e.task.tile,local=e.task.local,operation=NAMES[e.task.op],resource=e.task.resource,
                     start_ps=e.start,finish_ps=e.finish,start_us=e.start/PS_PER_US,finish_us=e.finish/PS_PER_US,
                     dependencies=';'.join(e.task.predecessors))
                for e in sorted(trace.values(),key=lambda e:(e.start,e.task.id))))
    a,b=summaries
    for m in summaries:
        for part in ('attention','layer'):
            m[f'{part}_speedup']=a[f'{part}_us']/m[f'{part}_us']
            m[f'{part}_reduction_pct']=100*(1-m[f'{part}_us']/a[f'{part}_us'])
    if output is not None:
        write_csv(output/'summary.csv',summaries)
        write_csv(output/'resource_detail.csv',(
            dict(scheduler=policy,resource=r,busy_us=busy/PS_PER_US,
                 idle_us=(end-busy)/PS_PER_US,utilization_pct=100*busy/end)
            for policy,trace in traces.items()
            for end in [max(e.finish for e in trace.values())]
            for r in RESOURCES
            for busy in [sum(e.finish-e.start for e in trace.values() if e.task.resource==r)]))
        (output/'config.json').write_text(json.dumps(asdict(cfg),indent=2)+'\n',encoding='utf-8')
    return summaries,traces


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=int,default=8192); p.add_argument('--memory-gbs',type=float,default=32)
    p.add_argument('--encoding-gbs',type=float,default=16); p.add_argument('--program-us',type=float,default=.5)
    p.add_argument('--mvp-ns',type=float,default=40); p.add_argument('--digital-gups',type=float,default=1)
    p.add_argument('--slots',type=int,default=2); p.add_argument('--output',type=Path,default=Path('results/nominal'))
    a=p.parse_args(); cfg=Config(a.context,a.memory_gbs,a.encoding_gbs,a.program_us,a.mvp_ns,a.digital_gups,a.slots)
    rows,_=run_pair(cfg,a.output)
    for m in rows:
        print(f"{m['scheduler']:8} attention={m['attention_us']:.6f} us; layer={m['layer_us']:.6f} us; tasks={m['task_count']}; validation PASS")
    print(f"CCALS latency reduction: attention {rows[1]['attention_reduction_pct']:.3f}%; layer {rows[1]['layer_reduction_pct']:.3f}%")

if __name__=='__main__': main()
