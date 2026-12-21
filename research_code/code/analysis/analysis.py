"""Analysis functions for the indexed cells. All recalls are percentages."""
import csv,gzip,json,sys,statistics as st,math,random,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(name):
    with (ROOT/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
cells=read('data/predictions/cells.csv')
def select(**keys):
    return [r for r in cells if all(r[k]==str(v) for k,v in keys.items())]
def one(**keys):
    rows=select(**keys)
    if len(rows)!=1:raise ValueError((keys,len(rows)))
    return rows[0]
def load(cell):
    with gzip.open(ROOT/cell['file'],'rt',encoding='utf8') as f:return [json.loads(x) for x in f]
def hit(r,parser='extended'):
    if parser=='point':return int(r['point_hit'])
    if parser=='format':return int(r['spans']['strict'] is not None)
    return int(r['iou'][parser]>=.5)
def recall(cell,parser='extended'):
    return 100*st.mean(hit(r,parser) for r in load(cell))
def controlled(m,t='timer1_default',order='video_first',benchmark='Charades-STA',library='vllm011'):
    return one(run='controlled',benchmark=benchmark,subset='all3363' if benchmark=='Charades-TL' else 'first1000',
               model_id=m,template=t,input_order=order,library=library)
def ranks(parser):
    models='qwen25 tz tr1 vc qwen3 tl mimo lv'.split()
    templates='timer1_default timer1_default lmms_eval timelens videoauto neutral qwen3_report vchat'.split()
    own='qwen25_cookbook tz_official timer1_r1_nothink tz_official qwen3_report timelens mimo_boxed lmms_eval'.split()
    matrix={m:[] for m in models}
    for i in range(9):
        scores={}
        for m,t in zip(models,own):
            q=i==1 or (i==8 and m in ('qwen25','tz','vc'))
            cell=controlled(m,t if i==8 else templates[i],'text_first' if q else 'video_first')
            scores[m]=recall(cell,parser)
        for m in models:matrix[m].append(1+sum(x>scores[m] for x in scores.values()))
    swaps=[(a,b) for a,b in itertools.combinations(models,2)
           if {1,-1} <= {(u>v)-(u<v) for u,v in zip(matrix[a],matrix[b])}]
    return matrix,swaps
def copies(cell):
    sys.path.insert(0,str(ROOT/'code/score'))
    from vtg_score_ext import parse_ext
    out={'exact':[],'rounded':[],'whole_12_17':[]}
    for r in load(cell):
        p=parse_ext(r['raw'],r['dur'],1)[0]
        if p==(12,17):out['whole_12_17'].append(r['qid'])
        if p in [(12.54,17.83),(24.3,30.4)]:out['exact'].append(r['qid'])
        elif p is not None and round(p[0])==12 and round(p[1]) in (17,18):out['rounded'].append(r['qid'])
    return out
def rescore(cell,name):
    from importlib import import_module
    module=import_module('parsers.'+name)
    return [(r['qid'],ours_iou(module.parse(r['raw'],r),r)) for r in load(cell)]
def literature():
    from collections import Counter
    codes=read('data/literature/codes.csv')
    return {scope:dict(Counter(x['code'] for x in codes if scope in x['benchmark_scope'])) for scope in ('','STA')}
def summarize(cell,parser='extended'):
    return dict(model=cell['model'],template=cell['template'],recall=recall(cell,parser))
def bootstrap(terms,parser='extended',B=2000,seed=0):
    """Weighted linear contrast of recalls. One video draw shared by all terms."""
    groups={}
    ref=None
    for coef,cell in terms:
        rows=load(cell)
        keys=[(r['qid'],r['video']) for r in rows]
        if ref is not None and ref!=keys:raise ValueError('unpaired')
        for r in rows:
            g=groups.setdefault(r['video'],[0,0])
            g[0]+=coef*hit(r,parser)
            if ref is None:g[1]+=1
        ref=keys
    vals=[groups[v] for v in sorted(groups)]
    rng=random.Random(seed)
    def rate(sample):
        y,n=zip(*sample)
        return 100*sum(y)/sum(n)
    reps=sorted(rate([rng.choice(vals) for v in vals]) for _ in range(B))
    return rate(vals),reps[int(.025*B)],reps[int(.975*B)-1]


def template_groups(model,subset='first1000'):
    """Pool reruns, compared with a paired Qwen2.5 reference model."""
    scores={}
    for i in range(1,19):
        def get(m):return one(model_id=m,benchmark='Charades-STA',template='W'+str(i),subset=subset,run='pool')
        scores[i]=recall(get(model))-recall(get('qwen25'))
    return scores,{k:split_stats(scores,list(scores),k) for k in (1,3,6,9)}

def contrast(model,base,parser='extended'):
    a,b=load(model),load(base)
    assert [(r['video'],r['qid']) for r in a]==[(r['video'],r['qid']) for r in b]
    if parser in ('strict','lenient','extended','point'):
        return 100*st.mean(hit(x,parser)-hit(y,parser) for x,y in zip(a,b))
    return 100*st.mean(int(x>=.5)-int(y>=.5) for (_,x),(_,y) in zip(rescore(model,parser),rescore(base,parser)))

def audit():
    rows=read('data/human_audit/answers.csv')
    agreed=[r for r in rows if r['ref_source']=='agreed']
    def weighted(k):
        subset=[r for r in agreed if r['ref_status']!='unclear' and r[k]!='']
        return 100*sum(float(r[k])*float(r['design_weight']) for r in subset)/sum(float(r['design_weight']) for r in subset)
    return len(agreed),len(rows),{k:weighted(k) for k in ['ext1_r05_hit','human_r05_hit','lenient_r05_hit']}

def breakdown(cell):
    from collections import Counter
    counts=Counter()
    for r in load(cell):
        p=r['spans']['strict']
        if hit(r,'strict'):key='H'
        elif p:key='S' if r['gs']<=sum(p)/2<=r['ge'] else 'L'
        else:key='F' if r['point_hit'] else 'N'
        counts[key]+=1
    return counts


def after_empty_tag(cell):
    """Audit sensitivity check, retry only when the original parse failed."""
    import re
    sys.path.insert(0,str(ROOT/'code/score'))
    from record import score
    pat=re.compile(r'<answer>\s*</answer>',re.I)
    rows=load(cell)
    for r in rows:
        if r['spans']['extended'] is None and pat.search(r['raw']):
            r.update(score(dict(r,raw=pat.sub(' ',r['raw'])),cell['strict_format']))
    return 100*st.mean(hit(r) for r in rows)


def _iou1(p, g):
    s, e = sorted(p)
    inter = max(0.0, min(e, g[1]) - max(s, g[0]))
    union = max(e, g[1]) - min(s, g[0])
    return inter / union if union > 0 else 0.0


def _iou_union(ws, g):
    ws = sorted(ws)
    merged = [list(ws[0])]
    for s, e in ws[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    la = sum(e - s for s, e in merged)
    inter = sum(max(0.0, min(e, g[1]) - max(s, g[0])) for s, e in merged)
    union = la + (g[1] - g[0]) - inter
    return inter / union if union > 0 else 0.0


def ours_iou(ws, r):
    """the frozen scorer's arithmetic (vtg_score.score_rows): clip to [0, dur], GT end clipped, iou() sorts endpoints."""
    dur = float(r.get('dur') or 0)
    gt = (float(r['gs']), min(float(r['ge']), dur) if dur > 0 else float(r['ge']))
    if ws is None:
        return 0.0
    if dur > 0:
        ws = [(max(0.0, min(a, dur)), max(0.0, min(b, dur))) for a, b in ws]
    if len(ws) == 1:
        return _iou1(ws[0], gt)
    return _iou_union([tuple(sorted(w)) for w in ws], gt)


def _splits(items, k):
    out = []
    for a in itertools.combinations(items, k):
        rest = [x for x in items if x not in a]
        for b in itertools.combinations(rest, k):
            if a < b:
                out.append((a, b))
    return out

def _q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]

def split_stats(g, items, k, cap=300000, nsamp=20000):
    n = len(items)
    total = math.comb(n, k) * math.comb(n - k, k) // 2 if 2 * k <= n else 0
    if total == 0:
        return None
    if total <= cap:
        sp = _splits(list(items), k); tag = ''
    else:
        rng = random.Random(0); sp = []
        for _ in range(nsamp):
            a = rng.sample(list(items), 2 * k); sp.append((a[:k], a[k:]))
        tag = f' ({nsamp} random splits of {total})'
    diffs = [abs(sum(g[x] for x in s1) / k - sum(g[x] for x in s2) / k) for s1, s2 in sp]
    return st.median(diffs), _q(diffs, .9), len(diffs), tag


def tau(a, b, ms):
    c = d = 0
    for x, y in itertools.combinations(ms, 2):
        p = (a[x] - a[y]) * (b[x] - b[y])
        c += p > 0
        d += p < 0
    return (c - d) / max(1, c + d)


