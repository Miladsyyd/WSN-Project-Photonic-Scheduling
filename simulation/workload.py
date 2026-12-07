"""Task graph for the fixed group-major tile order and single active PTC matrix."""
from dataclasses import dataclass
from config import Config

OPS = ('F','EK','PK','Q','S','EV','PVW','V','U')
NAMES = dict(zip(OPS+('N',), ('FETCH','ENCODE_K','PROGRAM_K','QK','SOFTMAX',
                            'ENCODE_V','PROGRAM_V','PV','UPDATE','NORMALIZE')))
RESOURCES = ('MEM', 'ENC0','ENC1','PTC0','PTC1','PTC2','PTC3','NCE0','NCE1')

@dataclass(frozen=True)
class Task:
    id: str
    worker: int
    dci: int
    group: int
    tile: int
    local: int
    op: str
    resource: str
    duration: int  # ps
    predecessors: tuple[str, ...]

def key(w,j,op): return f'W{w}_J{j:04d}_{op}'
def norm_key(d): return f'DCI{d}_NORM'

def resource(w,op):
    if op == 'F': return 'MEM'
    if op in ('EK','EV'): return f'ENC{w//2}'
    if op in ('S','U'): return f'NCE{w//2}'
    return f'PTC{w}'

def build_graph(cfg: Config):
    tasks = {}
    for w in range(4):
        for j in range(cfg.waves):
            group, tile = 2*w+j//cfg.tiles, j%cfg.tiles
            pred = {'F':[], 'EK':['F'], 'PK':['EK'], 'Q':['PK'], 'S':['Q'],
                    'EV':['PK'], 'PVW':['EV','Q'], 'V':['PVW','S'], 'U':['V']}
            for op in OPS:
                deps = [key(w,j,p) for p in pred[op]]
                if j:
                    if op=='F': deps.append(key(w,j-1,'F'))
                    if op=='EK': deps.append(key(w,j-1,'PVW'))
                    if op=='PK': deps.append(key(w,j-1,'V'))
                    if op=='S' and tile: deps.append(key(w,j-1,'U'))
                if op=='F' and j>=cfg.slots:
                    deps.append(key(w,j-cfg.slots,'U'))
                t=Task(key(w,j,op),w,w//2,group,tile,j,op,resource(w,op),cfg.duration(op),tuple(deps))
                tasks[t.id]=t
    # Both DCI normalizations use the same global barrier, not per-DCI early normalization.
    final_deps=tuple(key(w,j,'U') for w in range(4) for j in range(cfg.waves))
    for d in range(2):
        t=Task(norm_key(d),-1,d,-1,-1,cfg.waves,'N',f'NCE{d}',cfg.duration('N'),final_deps)
        tasks[t.id]=t
    return tasks
