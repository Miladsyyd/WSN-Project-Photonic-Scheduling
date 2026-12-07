"""Two deterministic scheduling policies, both operating on the same task DAG."""
from collections import defaultdict
from dataclasses import dataclass
import heapq
from workload import OPS, RESOURCES, key, norm_key, Task

@dataclass(frozen=True)
class Interval:
    task: Task
    start: int
    finish: int


def baseline(cfg,tasks):
    """Global stage barriers; parallel execution only within each stage."""
    trace={}
    now=0
    for j in range(cfg.waves):
        for op in OPS:
            available=defaultdict(lambda:now)
            for w in range(4):
                task=tasks[key(w,j,op)]
                start=available[task.resource]
                finish=start+task.duration
                trace[task.id]=Interval(task,start,finish)
                available[task.resource]=finish
            now=max(available.values())
    for d in range(2):
        t=tasks[norm_key(d)]
        trace[t.id]=Interval(t,now,now+t.duration)
    return trace

# Lower number = higher priority. Tie-breaking is local tile then worker then ID.
PRIORITY={'EV':0,'EK':1,'V':0,'PVW':1,'Q':2,'PK':3,'U':0,'S':1,'N':2,'F':0}

def proposed(cfg,tasks):
    """CCALS: non-preemptive event-driven list scheduling with DAG-encoded reservations."""
    succ=defaultdict(list)
    remaining={tid:len(t.predecessors) for tid,t in tasks.items()}
    queues={r:[] for r in RESOURCES}
    active=set()
    events=[]
    trace={}
    completed=set()
    def ready(tid):
        t=tasks[tid]
        heapq.heappush(queues[t.resource],(PRIORITY[t.op],t.local,t.worker,tid))
    for tid,t in tasks.items():
        for p in t.predecessors:
            succ[p].append(tid)
        if not remaining[tid]: ready(tid)
    now=0
    while len(completed)<len(tasks):
        # Release all resources and update all dependencies at this timestamp first.
        while events and events[0][0]==now:
            _,tid=heapq.heappop(events)
            t=tasks[tid]
            active.remove(t.resource)
            completed.add(tid)
            for s in succ[tid]:
                remaining[s]-=1
                if remaining[s]==0: ready(s)
        # Each task requires one exclusive service resource. Residency/buffers are DAG edges.
        for r in RESOURCES:
            if r not in active and queues[r]:
                *_,tid=heapq.heappop(queues[r])
                t=tasks[tid]
                if tid in trace: raise RuntimeError('Duplicate dispatch')
                end=now+t.duration
                trace[tid]=Interval(t,now,end)
                active.add(r)
                heapq.heappush(events,(end,tid))
        if len(completed)==len(tasks): break
        if not events: raise RuntimeError('Deadlock or cyclic graph')
        now=events[0][0]
    return trace
