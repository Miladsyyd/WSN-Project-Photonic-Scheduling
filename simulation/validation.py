"""Independent schedule checks. Explicit exceptions stay enabled with python -O."""
from collections import defaultdict, Counter
from workload import OPS, RESOURCES, key, norm_key

def require(condition,message):
    if not condition: raise ValueError(message)

def validate(cfg,tasks,trace,policy):
    require(set(tasks)==set(trace),'Missing or extra task IDs')
    require(len(trace)==9*cfg.pairs+2,'Unexpected task count')
    counts=Counter(e.task.op for e in trace.values())
    require(counts==Counter({**{op:cfg.pairs for op in OPS},'N':2}),'Operation mix mismatch')
    expected=cfg.counts()
    require(counts['F']*65536==expected['kv_read_bytes'],'KV traffic mismatch')
    require((counts['EK']+counts['EV'])*32768==expected['runtime_encoding_bytes'],'Encoding traffic mismatch')
    require(counts['PK']+counts['PVW']==expected['weight_programming_events'],'Program count mismatch')
    require((counts['PK']+counts['PVW'])*14336==expected['weight_code_bytes'],'Code payload mismatch')
    require(4*(counts['Q']+counts['V'])==expected['attention_mvps'],'MVP count mismatch')
    require(4*128*(counts['Q']+counts['V'])==expected['dac_samples']==expected['adc_samples'],'Conversion count mismatch')
    require(516*counts['S']+512*counts['U']+2048*counts['N']==expected['digital_updates'],'Digital work mismatch')
    by_resource=defaultdict(list)
    for tid,t in tasks.items():
        e=trace[tid]
        require(e.task==t and e.start>=0 and e.finish-e.start==t.duration,f'Invalid interval: {tid}')
        require(all(trace[p].finish<=e.start for p in t.predecessors),f'Precedence: {tid}')
        by_resource[t.resource].append(e)
    for r,es in by_resource.items():
        es.sort(key=lambda e:e.start)
        require(all(a.finish<=b.start for a,b in zip(es,es[1:])),f'Resource conflict: {r}')
    for w in range(4):
        # Reserve raw KV slot from start of FETCH through end of UPDATE.
        events=[]
        for j in range(cfg.waves):
            f,u=trace[key(w,j,'F')],trace[key(w,j,'U')]
            events.extend([(f.start,1,j%cfg.slots),(u.finish,-1,j%cfg.slots)])
        slots=set()
        for _,delta,slot in sorted(events): # releases before allocations at equal timestamps
            if delta==-1:
                require(slot in slots,f'Unreserved slot release W{w}')
                slots.remove(slot)
            else:
                require(slot not in slots,f'KV slot overwrite W{w}')
                slots.add(slot)
                require(len(slots)<=cfg.slots,f'KV capacity W{w}')
        require(not slots,'KV slot leak')
        # Verify active matrix residency independently of the DAG.
        active=None
        for e in by_resource[f'PTC{w}']:
            j,op=e.task.local,e.task.op
            if op=='PK':
                require(active is None,'K overwrites active weights')
                active=(j,'K')
            elif op=='Q':
                require(active==(j,'K'),'QK without correct K')
                active=None
            elif op=='PVW':
                require(active is None,'V overwrites active weights')
                active=(j,'V')
            elif op=='V':
                require(active==(j,'V'),'PV without correct V')
                active=None
        require(active is None,'Unconsumed programmed matrix')
        # Validate single per-worker weight-code scratch buffer from encode start to program finish.
        scratch=[]
        for j in range(cfg.waves):
            for enc,prog in [('EK','PK'),('EV','PVW')]:
                scratch.append((trace[key(w,j,enc)].start,trace[key(w,j,prog)].finish))
        scratch.sort()
        require(all(a[1]<=b[0] for a,b in zip(scratch,scratch[1:])),f'Weight-code overwrite W{w}')
        for j in range(1,cfg.waves):
            if j%cfg.tiles:
                require(trace[key(w,j-1,'U')].finish<=trace[key(w,j,'S')].start,'Online Softmax order')
    end=max(e.finish for e in trace.values())
    final=max(e.finish for e in trace.values() if e.task.op=='U')
    require(all(trace[norm_key(d)].start>=final for d in range(2)),'Final normalization barrier')
    require(end>=cfg.lower_bound_ps(),'Below analytical lower bound')
    if policy=='baseline':
        last=0
        for j in range(cfg.waves):
            for op in OPS:
                intervals=[trace[key(w,j,op)] for w in range(4)]
                require(min(e.start for e in intervals)>=last,'Baseline stage barrier violated')
                last=max(e.finish for e in intervals)
        require(end==cfg.baseline_ps(),'Baseline analytical mismatch')
    return True


def numerical_attention_check(seed=7):
    """Ideal-arithmetic, tiled online attention vs stable dense reference (not optical accuracy)."""
    import numpy as np
    rng=np.random.default_rng(seed)
    q=rng.normal(size=(4,128)); k=rng.normal(size=(384,128)); v=rng.normal(size=(384,128))
    scores=q@k.T/np.sqrt(128)
    scores-=scores.max(axis=1,keepdims=True)
    p=np.exp(scores); ref=(p/p.sum(axis=1,keepdims=True))@v
    m=np.full(4,-np.inf); ell=np.zeros(4); z=np.zeros((4,128))
    for i in range(0,len(k),128):
        s=q@k[i:i+128].T/np.sqrt(128)
        new_m=np.maximum(m,s.max(axis=1)); alpha=np.exp(m-new_m)
        p=np.exp(s-new_m[:,None]); ell=alpha*ell+p.sum(axis=1)
        z=alpha[:,None]*z+p@v[i:i+128]; m=new_m
    got=z/ell[:,None]
    error=float(np.max(np.abs(ref-got)))
    require(np.allclose(ref,got,rtol=1e-12,atol=1e-12),'Online Softmax mismatch')
    return error
