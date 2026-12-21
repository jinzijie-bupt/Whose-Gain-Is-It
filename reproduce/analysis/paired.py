"""Paired R@0.5 contrasts. All samples include every query of each drawn video."""
import csv
import functools
import random
import statistics
import analysis as a

STA, TL, QVH = 'Charades-STA', 'Charades-TL', 'QVH-TL'
PAIRS = dict(tz='qwen25', tr1='qwen25', vc='qwen25', tl='qwen3', mimo='mimosft')
METHODS = 'taro7 museg vcr15 evo vauto tvgr1 tl7 taro8 vssr oneth tl2'.split()
BASE = dict(zip(METHODS, ['qwen25']*7 + ['qwen3']*4))
NAMES = {c['model_id']:c['model'] for c in a.cells}
B = 2000
OUT = a.ROOT/'data/added'

def save(name, rows, lines):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/(name+'.csv')).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (OUT/(name+'.md')).write_text('\n'.join(lines)+'\n', encoding='utf8')

def released(m, bench, convention, who):
    cells = a.select(benchmark=bench, usage=convention, model_id=who)
    if convention == 'released protocol':
        cells = [c for c in cells if c['run'].startswith('own-'+m)]
    if convention == 'six-template mean' and bench == STA:
        cells += released(m, bench, 'reference', who)
    if len(cells) != (6 if convention == 'six-template mean' else 1):
        raise ValueError((m, bench, convention, who))
    return cells

def wording(m, i, pool=False, subset='first1000', bench=STA):
    if not pool and bench==STA:
        return a.controlled(m, 'W'+str(i))
    return a.one(run='pool' if pool else 'paired', model_id='tl8' if m=='tl' else m,
                 benchmark=bench, subset=subset, template='W'+str(i))

@functools.lru_cache(8)
def draws(n, seed=0):
    from array import array
    rng = random.Random(seed)
    videos = list(range(n))
    return [array('H', (rng.choice(videos) for _ in videos)) for _ in range(B)]

def ci(reps):
    s = sorted(reps)
    return s[B//40], s[-1-B//40]

def bootstrap(keys, columns, seed=0):
    """Columns are query-level contrasts. First entry is the observed estimate.
    Pack integer column totals into separate bit fields for fast joint sums."""
    groups = {}
    for j, (_,video) in enumerate(keys):
        g = groups.setdefault(video, [0]*(1+len(columns)))
        g[0] += 1
        for k,col in enumerate(columns,1):
            g[k] += col[j]
    rows = [groups[v] for v in sorted(groups)]
    offsets = [max(0,-min(col)) for col in zip(*rows)]
    width = max((len(rows)*(max(col)+off)).bit_length() for col,off in zip(zip(*rows), offsets))
    mask = (1<<width)-1
    packed = [sum((x+off)<<(width*k) for k,(x,off) in enumerate(zip(row, offsets))) for row in rows]
    def decode(total):
        n = total & mask
        return [100*(((total>>(k*width)) & mask)-len(rows)*off)/n
                for k,off in enumerate(offsets) if k]
    samples = [decode(sum(packed))]
    samples.extend(decode(sum(map(packed.__getitem__, ids))) for ids in draws(len(rows),seed))
    return list(zip(*samples))

@functools.lru_cache(256)
def data(path):
    rows = a.load({'file':path})
    keys = tuple((r['qid'], r['video']) for r in rows)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate query in '+path)
    return keys, {p:bytes(a.hit(r,p) for r in rows)
                  for p in ('strict','lenient','extended','point','format')}

def values(c, parser='extended'):
    return data(c['file'])[1][parser]

def aligned(cells):
    keys = data(cells[0]['file'])[0]
    if any(data(c['file'])[0]!=keys for c in cells):
        raise ValueError('Unpaired queries or videos')
    return keys

def diff(c,b,p='extended'):
    aligned([c,b])
    return [x-y for x,y in zip(values(c,p),values(b,p))]
