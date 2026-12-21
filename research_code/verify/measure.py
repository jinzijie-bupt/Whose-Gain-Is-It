"""Numerical recipes for the paper. Gains and scores are in percentage points."""
import sys, math, re, random, statistics as st, itertools as it
from collections import Counter, defaultdict
from paired import (a, PAIRS, METHODS, BASE, STA, TL, QVH, aligned, diff, values,
                    bootstrap, ci, wording, released)
V,Q='video_first','text_first'
REF='timer1_default'
OWN=dict(tz='tz_official',vc='tz_official',tr1='timer1_r1_nothink',qwen25='qwen25_cookbook',
         qwen3='qwen3_report',tl='timelens',mimo='mimo_boxed',mimosft='mimo_boxed')
MODELS='qwen25 tz tr1 vc qwen3 tl mimosft mimo qwen25_3b qwen3_4b cookbook'.split()
LIBS='vllm011 hftf5meta hftf5nometa vllm030'.split()
C=a.controlled
R={}

def put(prefix, names, vals):
    for k,x in zip(names.split(),vals,strict=True):
        R[prefix+'.'+k]=x

def rate(xs):
    return 100*sum(xs)/len(xs)

def score(c,p='extended'):
    return rate(values(c,p))

def off(m,bench):
    return C(m,OWN[m],Q if m in ('tz','vc','qwen25') else V,bench)

def pair(m,b,bench):
    own=off(m,bench)
    return [(own,off(b,bench)),(own,C(b,own['template'],own['input_order'],bench)),
            (C(m,benchmark=bench),C(b,benchmark=bench))]

def controlled():
    changes=[]
    single=[]
    widths=[]
    for tag,bench in zip(('sta','tl','qvh'),(STA,TL,QVH)):
        subset='all3363' if bench==TL else 'first1000'
        for m,b in PAIRS.items():
            cells=pair(m,b,bench)
            words=[(wording(m,i,False,subset,bench),wording(b,i,False,subset,bench)) for i in range(1,7)]
            keys=aligned([c for two in cells+words for c in two])
            extended=bootstrap(keys,[diff(*two) for two in cells+words])
            if tag=='sta':
                for rep in extended[3:]:
                    lo,hi=ci(rep[1:])
                    single.append((hi-lo)/2)
            med=[st.median(x) for x in zip(*extended[3:])]
            for x in extended[:3]+[med]:
                l,h=ci(x[1:])
                widths.append((round(h,1)-round(l,1))/2)
            for parser in ('strict','extended'):
                prefix=f'{parser}.{tag}.{m}'
                g=[rate(diff(*two,parser)) for two in cells+words]
                put(prefix,'own method ref median',g[:3]+[st.median(g[3:])])
                if parser=='extended':
                    for i,two in enumerate(cells):
                        old=rate(diff(*two,'lenient'))
                        changes.append((old,g[i]))
                        if i==2:R['original.'+tag+'.'+m]=old
                    R[prefix+'.gap']=g[2]-st.median(g[3:])
                    if tag=='sta':
                        for i,x in enumerate(g[3:],1):R[prefix+'.W'+str(i)]=x
                        for t in ('pw_fdash','pw_fmmss','pw_rthink'):
                            R[prefix+'.'+t]=rate(diff(C(m,t),C(b,t)))
                    if tag=='tl' and m=='tl':
                        put('copy','gap low high',[-R[prefix+'.gap'],*ci([x-y for x,y in zip(med[1:],extended[2][1:])])])
    put('single','minCI maxCI',[min(single),max(single)])
    put('pairs','minCI maxCI n moved flips',[min(widths),max(widths),len(changes),
        sum(abs(x-y)>1+1e-8 for x,y in changes),sum(x*y<0 for x,y in changes)])
    for key in ('own','ref'):
        z=[R['extended.sta.'+m+'.'+key] for m in ('tz','tr1','vc')]
        put('q25.'+key,'min max',[min(z),max(z)])
    R['q25.agree']=sum(abs(R['extended.sta.'+m+'.gap'])<=2 for m in ('tz','tr1','vc'))
    R['q25.negative']=sum(max(R['extended.tl.'+m+'.'+k] for k in ('ref','median'))<0 for m in ('tz','tr1','vc'))

def checkpoints():
    for m in METHODS:
        for d,bench in zip(('sta','tl'),(STA,TL)):
            for k,t in zip(('own','ref','mean'),('released protocol','reference','six-template mean')):
                key=f'release.{d}.{m}.{k}'
                groups=[released(m,bench,t,w) for w in (BASE[m],m)]
                aligned(sum(groups,[]))
                hits=[sum(sum(values(c)) for c in cs) for cs in groups]
                n=sum(int(c['n']) for c in groups[0])
                put(key,'base method',[100*x/n for x in hits])
                R[key]=100*(hits[1]-hits[0])/n
        key='release.sta.'+m
        R[key+'.change']=R[key+'.ref']-R[key+'.own']
    z=[abs(R['release.sta.'+m+'.change']) for m in METHODS]
    put('release','count above median negativeTL',[len(z),sum(x>10 for x in z),st.median(z),
        sum(R['release.tl.'+m+'.ref']<0 for m in METHODS)])

def pools():
    for m in ('tz','tr1','vc','tvgr1','tl7'):
        subset='all3720' if m in ('tvgr1','tl7') else 'first1000'
        cells=[(wording(m,i,True,subset),wording('qwen25',i,True,subset)) for i in range(1,19)]
        keys=aligned(sum(([x,y] for x,y in cells),[]))
        cols=[diff(*p) for p in cells]
        reps=bootstrap(keys,cols)
        g={i:r[0] for i,r in enumerate(reps)}
        mean=[sum(col)/len(col) for col in zip(*reps)]
        k='pool.'+m
        put(k,'n size mean low high min max positive',[len(keys),len(cols),mean[0],*ci(mean[1:]),
            min(g.values()),max(g.values()),sum(x>0 for x in g.values())])
        for size in (1,3,6,9):
            R[k+'.p'+str(size)]=a.split_stats(g,list(g),size)[1]
        if m=='tvgr1':
            ids=[i for i,(q,v) in enumerate(keys) if int(q)>=1000]
            z=bootstrap([keys[i] for i in ids],[[sum(col[i] for col in cols) for i in ids]])[0]
            z=[x/len(cols) for x in z]
            put('tail','n mean low high',[len(ids),z[0],*ci(z[1:])])
    hw=[(R['pool.'+m+'.high']-R['pool.'+m+'.low'])/2 for m in ('tvgr1','tl7')]
    p=[R['pool.'+m+'.p9'] for m in ('tz','tr1','vc')]
    put('pool','fullMin fullMax minP maxP ratio',
        [min(hw),max(hw),min(p),max(p),R['pool.tr1.mean']/R['pool.tr1.p9']])

def orders():
    for m in MODELS:
        cells=[C('qwen25','qwen25_cookbook',o) if m=='cookbook' else C(m,order=o) for o in (V,Q)]
        put('order.'+m,'sv sq pv pq loss',[score(c,p) for p in ('strict','point') for c in cells]+[rate(diff(*cells,'strict'))])
    R['order.fold']=R['strict.sta.tr1.ref']+R['order.qwen25.loss']-R['order.tr1.loss']
    R['order.ratio']=R['order.fold']/R['strict.sta.tr1.ref']
    R['order.baseMin']=min(R['order.'+m+'.loss'] for m in ('qwen25','qwen3'))
    R['order.derivedMax']=max(abs(R['order.'+m+'.loss']) for m in ('tz','tr1','vc','tl'))
    R['train.base']=rate(diff(a.one(usage='reference',benchmark=STA,model_id='qwen25'),
        a.one(run='released',model_id='qwen25',benchmark=STA,input_order=Q,subset='first1000')))
    for obj,order in it.product(('sft','grpo'),('VF','QF','MIX')):
        z=[rate(diff(*[a.one(run='trained',model_id=f'{obj}_{order}_s{i}',benchmark=STA,input_order=o)
                       for o in (V,Q)])) for i in (1,2,3)]
        R[f'train.{obj}.{order}']=st.mean(z)
        R['train.seeds']=len(z)
    for p in ('strict','extended'):
        mat,swaps=a.ranks(p)
        for m,row in mat.items():
            for i,val in enumerate(row,1):R[f'rank.{p}.{m}.{i}']=val
        R['rank.'+p]=len(swaps)
        put('rank','models protocols total',[len(mat),len(row),math.comb(len(mat),2)])

def stack():
    for m in 'qwen25 tz tr1 vc mimo qwen3 tl'.split():
        cells=[]
        for lib in LIBS:
            if m=='qwen25' and lib!='vllm011':c=a.one(run='stack-v2',library=lib)
            elif m in ('qwen3','tl') and lib=='hftf5nometa':c=a.one(run='mechanism',library=lib,model_id=m)
            else:c=C(m,library=lib)
            cells.append(c)
        put('stack.'+m,'v hf omit drop vf of',[score(c,'strict') for c in cells]+[score(c,'format') for c in cells[::2]])
    for lib in ('hf','omit'):
        R['stack.gain.'+lib]=R['stack.tr1.'+lib]-R['stack.qwen25.'+lib]
    R['metadata.loss']=score(a.one(run='metadata',library='tf524_pass'))-score(a.one(run='metadata',library='tf524_omit'))
    for tag in ('ref_vllm011','nometa_vllm030'):
        R['activity.'+tag]=rate(diff(*(a.one(run='activity',protocol=m+'__'+tag) for m in ('tr1','qwen25'))))
    def lm(tag):return a.one(protocol='qwen25__lmms_eval__video_first__'+tag)
    l=[C('qwen25','lmms_eval'),a.one(run='lmms073_chat')]+[lm(x) for x in (
        'hftf5meta__f32','hftf5meta__f32__ropefix','hftf457__f32','hftf457__f32__ropefix',
        'hftf451__f32','vllm011__f32','hftf5meta__fps1','vllm011__fps1')]
    for i,c in enumerate(l):
        put('lm.'+str(i),'score delta',[score(c,'strict'),rate(diff(c,l[0],'strict'))])
    R['lm.compliance']=min(score(l[i],'format') for i in (1,2,3,6,7))
    for i,(u,v,penalty) in enumerate([(3,2,0),(3,2,1),(3,7,0),(3,7,1),(3,6,0),(3,6,1),
                                       (4,6,0),(5,6,0),(7,0,0),(8,2,0),(8,9,0)]):
        x,y=[a.one(protocol=l[j]['protocol']+'__rp10') if penalty and j!=7 else l[j] for j in (u,v)]
        R['patch.'+str(i)]=rate(diff(x,y,'strict'))
        if i==0:
            z=bootstrap(aligned([x,y]),[diff(x,y,'strict')])[0]
            put('patch','low high',ci(z[1:]))
    r,s,t=[next(x for x in a.load(c) if int(x['qid'])==402) for c in (C('qwen25'),a.one(run='stack-v1',library='vllm030'),l[2])]
    put('door','gs ge dur vs ve ms me ts te step',[r['gs'],r['ge'],r['dur'],*r['spans']['strict'],*s['spans']['strict'],*t['spans']['strict'],r['dur']/16])
    for i,c in enumerate([C('tz'),C('tz',library='vllm030'),l[6],l[4],C('tr1'),C('tr1','neutral'),
            C('qwen3','qwen3_report'),C('qwen3','qwen3_report',Q),C('mimo','mimo_boxed'),C('mimo','lmms_eval')]):
        R['decomp.'+str(i)]=score(c,'strict')
    rows=a.load(C('qwen25'))
    R['blind']=rate([a.ours_iou([(0,.3*x['dur'])],x)>=.5 for x in rows])
    R['stack.derivatives']=sum(R['stack.'+m+'.omit']<R['blind'] and R['stack.'+m+'.drop']<R['blind'] for m in ('tz','vc','tr1'))

def windows():
    import tempura
    for i,(t,o) in enumerate([('tempura_vtg',V)]*3+[(REF,V),(REF,Q),('neutral',V)]):
        scores=[]
        for m in ('ivl3','tempura'):
            c=a.one(run='overlay',model_id=m,template=t,input_order=o,library='hf')
            def hit(r):
                w=tempura.clean_windows(tempura.ensure_min_duration(tempura.parse_windows(r['raw']),4))
                return any(tempura.iou(x,[r['gs'],r['ge']])>=.5 for x in (w if i==0 else w[:1]))
            scores.append(rate([hit(r) for r in a.load(c)]) if i<2 else score(c))
        put('window.'+str(i),'base method gain',scores+[scores[1]-scores[0]])

def timing():
    sys.path.insert(0,str(a.ROOT/'code/timing_check'))
    import timing_kappa as t
    tests=[x for x in t.PAIRS if x[2]]
    expected=flagged=causes=uncertain=false=0
    for i,(test,ref,_,pred,cause) in enumerate(tests):
        s=t.stats(test,ref)
        # Prespecified arithmetic, independent of the measured verdict.
        factors=t.factors(test)
        if i<12:
            prefix=f'prediction.{i}'
            frames=a.one(run='timing',protocol=test)['frames']
            R[prefix+'.sampling']=float(frames.split('cap')[1] if i in (5,6) else frames.split('fps')[0])
            if i in (1,4,5,6,7):
                for j,d in enumerate(t.DURS):
                    R[prefix+'.'+str(j)]=factors[d]['trunc']
            elif i==2:R[prefix+'.0']=factors[20]['meta']
            elif i==8:R[prefix+'.0']=math.floor(2/24)
            elif i in (9,10):
                from fractions import Fraction
                frac=Fraction(factors[20]['meta']).limit_denominator(1000)
                put(prefix,'0 1',[frac.numerator,frac.denominator])
            else:R[prefix+'.0']=1

        R['validation.'+str(i)]=s['all']['g']
        broken=pred=='incompatible'
        fail=t.verdict(s)=='incompatible'
        expected+=broken
        flagged+=broken and fail
        false+=fail and not broken
        uncertain+=t.verdict(s)=='inconclusive'
        causes+=int(fail and cause!='none' and cause in t.attribution(test,s))
    put('timing','n expected flagged other false uncertain causes',[len(tests),expected,flagged,len(tests)-expected,false,uncertain,causes])
    for tag in ('vllm011','vllm030','hftf451__fps105','hftf5meta__fps105','hftf457__fps105','hftf457__fps105__ropefix'):
        R['timing.'+tag]=t.kap(t.c('qwen25',tag),t.qids)
    for m in ('ivl3','tempura'):
        for f in ('05','105','2','2_nooverlay'):
            R['overlay.'+m+'.'+f]=t.kap(t.c(m,'hf__fps'+f),t.qids)
    for m in ('qwen25','glm41v','keye15','vllama3','llava_nv'):
        for x,tag in zip(('yes','no'),('tf524_pass','tf524_omit') if m=='qwen25' else ('correct','nometa')):
            c=a.one(run='timing',protocol=m+'__'+tag)
            z=t.load(a.ROOT/c['file'])
            put('transfer.'+m+'.'+x,'r recall',[st.median(y['x'] for y in z.values()),score(c,'lenient')])
    groups=defaultdict(list)
    for r in a.read('data/timing_check/closed_trials.csv'):
        groups[r['provider']+'.'+r['condition']].append(round((float(r['ps'])+float(r['pe']))/(float(r['gs'])+float(r['ge'])),4))
    for k,z in groups.items():R['closed.'+k]=round(st.median(z),3)

def literature():
    ledger=a.read('data/literature/ledger.csv')
    codes={r['paper']:r['code'] for r in a.read('data/literature/codes.csv')}
    plotted={x['paper']:x for x in ledger if x['benchmark']==STA and x['primary']=='yes'
             and x['base_model'].startswith('Qwen2.5-VL-7B') and x['base_R@0.5']}
    for name,x in plotted.items():
        R['lit.'+name+'.base']=float(x['base_R@0.5'])
        R['lit.'+name+'.final']=float(x['method_R@0.5'])
        R['lit.'+name+'.table']=re.search(r'Table (\d+)',x['source_table'])[1]
        R['lit.'+name+'.version']=x['version'].split()[0]
    base=[float(x['base_R@0.5']) for x in plotted.values()]
    md=st.median(float(x['method_R@0.5'])-float(x['base_R@0.5']) for x in plotted.values())
    counts=a.literature()
    n=sum(counts['STA'].values())
    put('lit','all sta plot min max range median ratio half',[len(codes),n,len(plotted),min(base),max(base),
        max(base)-min(base),md,(max(base)-min(base))/md,counts['STA']['I']/(n-counts['STA']['E'])])
    for k in 'ECIDS':
        put('lit.'+k,'sta all plot',[counts['STA'][k],counts[''][k],sum(codes[name]==k for name in plotted)])
    audit=Counter(x['classification'] for x in a.read('data/literature/code_review.csv'))
    put('lit','assessable minor other default',[sum(audit.values())-audit['U'],audit['minor'],audit['K (2f)'],audit['default']])
    gt=[float(x['gain_R@0.5']) for x in ledger if x['paper']=='GroundVTS' and x['benchmark']==STA and x['gain_R@0.5']]
    tr=[float(x['gain_mIoU']) for x in ledger if x['paper']=='Temporal-RLT' and x['benchmark']==STA]
    R['lit.ground']=min(gt)/float(plotted['GroundVTS']['gain_R@0.5'])
    R['lit.rlt']=1-tr[1]/tr[0]
    claims=[x for x in a.read('data/literature/claims.csv') if x['metric']=='R@0.5' and x['claimed_gain'].startswith('+')]
    far=[]
    for m,prefix in dict(taro7='TaRO-7B',taro8='TaRO-8B',vcr15='VideoChat-R1.5',evo='EvoGround (2.5K',
        vauto='VideoAuto-R1',tvgr1='TVG-R1',tl7='TimeLens-7B',vssr='VideoSSR-8B (48',oneth='OneThinker',
        tl2='TimeLens2',vssr32='VideoSSR-8B (32').items():
        r=next(x for x in claims if x['method'].startswith(prefix))
        gain=float(r['method_value'])-float(r['base_value'])
        R['claim.'+m]=gain
        if m in ('tl2','vssr32'):continue
        key='release.sta.'+m
        if round(gain-R[key+'.mean'])>2:
            far.append(abs(R[key+'.mean.method']-float(r['method_value']))<=1 and R[key+'.mean.base']>float(r['base_value']))
    R['claim.tl7tl']=float(next(x['gain_R@0.5'] for x in ledger if x['paper']=='TimeLens' and x['benchmark']=='Charades-TimeLens' and x['primary']=='yes'))
    put('claim','close far higher',[len(METHODS)-2-len(far),len(far),sum(far)])

def audit():
    rows=a.read('data/human_audit/answers.csv')
    n=len(rows)
    same=sum(x['A_status']==x['B_status'] for x in rows)
    ca,cb=[Counter(x[u+'_status'] for x in rows) for u in 'AB']
    pe=sum(ca[k]*cb[k] for k in ca)/n**2
    groups=defaultdict(list)
    agree=0
    for x in rows:
        if x['A_status']!=x['B_status']:continue
        if x['A_s']:
            u,v=[sorted(float(x[i+'_'+k]) for k in 'se') for i in 'AB']
            if max(abs(t-s) for s,t in zip(u,v))>max(.5,float(x['dur'])*.01)+1e-9:continue
        agree+=1
        if x['A_status']=='unclear':continue
        groups[x['stratum'],x['hard_class']].append(x)
    rng=random.Random(1)
    reps=[0.]*2000
    total=gap=0
    for block in groups.values():
        size=int(block[0]['N_cell'])
        d=[int(x['human_r05_hit'])-int(x['ext1_r05_hit']) for x in block]
        total+=size
        gap+=size*st.mean(d)
        for i in range(len(reps)):reps[i]+=size*sum(rng.choice(d) for _ in d)/len(d)
    put('audit','kappa agree n percent disagree gap low high',[(same/n-pe)/(1-pe),agree,n,
        100*agree/n,n-agree,100*gap/total,*ci([100*y/total for y in reps])])
    retry=a.after_empty_tag(C('mimo'))-a.after_empty_tag(C('mimosft'))
    put('audit','retry improvement',[retry,retry-R['extended.sta.mimo.ref']])

def rescoring():
    # The contrast register supplies only membership. Parse raw text again.
    changes=defaultdict(list)
    cache={}
    def external(c,p):
        key=(c['file'],p)
        if key not in cache:
            cache[key]=rate([iou>=.5 for qid,iou in a.rescore(c,p)])
        return cache[key]
    n=0
    for r in a.read('data/figures/released_rescoring.csv'):
        if r['parser']!='ext1':continue
        bench=STA if r['dir']=='charades_sta' else TL
        m,b=[a.one(benchmark=bench,subset='first1000',protocol=r[k+'_cell']) for k in ('method','base')]
        g=rate(diff(m,b))
        n+=1
        for p in ('timelens','lmms_eval'):
            x=external(m,p)-external(b,p)
            if g*x<0:changes[p].append(abs(g))
    put('rescore','n timelens max lmms',[n,len(changes['timelens']),max(changes['timelens']),len(changes['lmms_eval'])])

def copies():
    def ref(m):return a.one(run='paired',benchmark=TL,model_id='tl8' if m=='tl' else m,template=REF)
    qs=set(a.copies(ref('tl'))['whole_12_17'])
    def on(c):return rate([a.hit(x) for x in a.load(c) if x['qid'] in qs])
    word=[on(wording('tl',i,False,'all3363',TL)) for i in range(1,7)]
    drops=[]
    for c in a.select(run='controlled',template=REF,input_order=V,library='vllm011'):
        if c['model_id'] in ('tl','qwen25_3b','qwen3_4b','lv'):continue
        ids=set(a.copies(c)['rounded'])
        drops.append(rate([x['qid'] in ids and a.hit(x) for x in a.load(c)]))
    R['copy.drop']=max(drops)
    put('concurrent','n base ref lowWord highWord count',[len(qs),100*len(a.copies(ref('qwen3'))['whole_12_17'])/int(ref('qwen3')['n']),
        on(ref('tl')),min(word),max(word),len(word)])

def inventory():
    for bench,tag in zip((STA,TL,QVH),('sta','tl','qvh')):
        c=wording('qwen25',1,True,'all3720') if bench==STA else C('qwen25',benchmark=bench)
        keys=aligned([c])
        put('size.'+tag,'initial all n',[len(set(v for q,v in keys if int(q)<1000)),len(set(v for q,v in keys)),len(keys)])
    R['size.first']=len(values(C('qwen25')))
    R['size.controlled']=len(PAIRS)
    for r in a.read('prompts/checkpoints.csv'):R['revision.'+r['checkpoint']]=r['revision']
    manifest=a.read('data/protocol_manifest.csv')
    for t in set(x['template'] for x in a.cells):
        limits=Counter(x['max_new_tokens'] for x in manifest if x['template']==t and x['max_new_tokens'])
        if limits:R['limit.'+t]=limits.most_common(1)[0][0]
    for o in (V,Q):R['size.'+o]=len(a.select(run='controlled',benchmark=STA,library='vllm011',template=REF,input_order=o))

def matrix():
    cells=[c for c in a.select(run='controlled',benchmark=STA)
           if not c['template'].startswith(('W','pw_'))]
    cells.extend(c for c in a.select(run='stack-v1') if c['library']!='vllm011')
    cells.extend(a.select(run='mechanism',library='hftf5nometa',benchmark=STA,template=REF,model_id=m)[0] for m in ('qwen3','tl'))
    return {(c['model_id'],c['template'],c['input_order'],c['library']):c for c in cells}

def swings():
    scores={key+(p,):sum(values(c,p))/len(values(c,p)) for key,c in matrix().items() for p in ('strict','extended')}
    for i,index in enumerate((3,3,4,2,1,1)):
        groups=defaultdict(list)
        for key,v in scores.items():
            m,t,o,lib,p=key
            # Library panel includes two extra omission trials and the updated base.
            if i>=2 and lib=='hftf5nometa' and m in ('qwen3','tl'):continue
            if i<2 and m=='qwen25' and lib!='vllm011':
                v=sum(values(a.one(run='stack-v2',library=lib),p))/1000
            if i==1 and lib not in ('vllm011','hftf451','hftf5meta'):continue
            if i>=3 and (lib!='vllm011' or p!=('strict' if i==4 else 'extended')):continue
            groups[key[:index]+key[index+1:]].append(v)
        z=sorted(max(x)-min(x) for x in groups.values() if len(x)>1)
        put('swing.'+str(i),'n median p90 max',[len(z),100*st.median(z),100*z[int(.9*(len(z)-1))],100*max(z)])

def checklist():
    src=matrix()
    rank='lv mimo qwen25 qwen3 tl tr1 tz vc'.split()
    for row,k in enumerate((1,3,1,3,1,3,3)):
        p='strict' if row<2 else 'extended'
        models=rank if row<4 else ['qwen25','qwen3',*PAIRS]+(['mimosft'] if row!=6 else [])
        s={(m,(t,o)):score(c,p) for (m,t,o,lib),c in src.items() if lib=='vllm011' and (row<2 or o==V)}
        old=sorted({t for m,t in s})
        new=list(range(1,7))
        if row>=4:
            s.update({(m,i):score(wording(m,i)) for m in models+['mimosft'] for i in new})
        def splits(ms):
            shared=[t for t in old if all((m,t) in s for m in ms)]
            if row==6:return it.product(it.combinations(new,k),it.combinations(shared,k))
            return a._splits(new if row>=4 else shared,k)
        med,p90=[],[]
        for m,b in PAIRS.items():
            def gain(group):return sum(s[m,t]-s[b,t] for t in group)/k
            ds=[abs(gain(u)-gain(v)) for u,v in splits([m,b])]
            if ds:
                med.append(st.median(ds))
                p90.append(a._q(ds,.9))
        def avg(ts):return {m:sum(s[m,t] for t in ts)/k for m in models}
        tau=st.median(a.tau(avg(u),avg(v),models) for u,v in splits(models))
        put('split.'+str(row),'minP maxP minM maxM tl'+(' mimo' if len(p90)==5 else '')+' tau',
            [min(p90[:3]),max(p90[:3]),min(med[:3]),max(med[:3]),*p90[3:],tau])

def reml(keys,cols):
    # Full cluster covariance with finite-video correction. Maximize the
    # restricted likelihood via Cholesky solves for the intercept and gain.
    cols=list(dict.fromkeys(map(tuple,cols)))
    n=len(keys)
    y=list(map(rate,cols))
    groups=defaultdict(list)
    for j,(_,v) in enumerate(keys):groups[v].append(j)
    g=len(groups)
    res=[[sum(100*col[j]-mean for j in ids)/n for ids in groups.values()] for col,mean in zip(cols,y)]
    def dot(u,v):return sum(x*y for x,y in zip(u,v))
    cov=[[dot(u,v)*g/(g-1) for u in res] for v in res]
    def objective(t):
        L=[]; u=[]; z=[]
        for i,row in enumerate(cov):
            r=[]
            for j,h in enumerate(L):r.append((row[j]-dot(h,r))/h[j])
            d=math.sqrt(row[i]+t*t+1e-6-dot(r,r))
            u.append((1-dot(r,u))/d)
            z.append((y[i]-dot(r,z))/d)
            L.append(r+[d])
        return 2*sum(math.log(r[-1]) for r in L)+math.log(dot(u,u))+dot(z,z)-dot(u,z)**2/dot(u,u)
    step=(2.5*st.stdev(y)+5)/800
    best=min(range(801),key=lambda i:objective(i*step))
    return min((step*(best+j/200) for j in range(-200,201) if best+j/200>=0),key=objective)

def spread():
    src=matrix()
    for row in a.read('data/figures/tau_rungs.csv'):
        m=row['pair']; b=PAIRS[m]; rung=int(row['rung'][1])
        cols=[]
        cells=[]
        for member in row['members'].split(' | '):
            if rung==5:
                x,y=[wording(w,int(member[4:])) for w in (m,b)]
                p='extended'
            else:
                label,p=member.split('|')
                if p=='lenient':p='extended'
                if label.startswith('official'):
                    x,y=off(m,STA),off(b,STA)
                else:
                    t,o,*libs=label.split('/')
                    x=src[m,t,o,libs[-1].split(':')[-1]]
                    y=src[b,t,o,libs[0].split(':')[-1]]
            cells.extend([x,y])
            cols.append(diff(x,y,p))
        keys=aligned(cells)
        z=bootstrap(keys,cols)
        obs=[c[0] for c in z]
        def variance(u):
            mu=sum(u)/len(u)
            return sum((x-mu)**2 for x in u)/(len(u)-1)
        noise=st.mean(variance([x-y for x,y in zip(rep,obs)]) for rep in list(zip(*z))[1:])
        key=f'sd.{m}.{rung}'
        put(key,'n excess',[len(cols),math.sqrt(max(0,variance(obs)-noise))])
        if rung>=3:R[key+'.reml']=reml(keys,cols)
    for j in (1,2):
        R['reduction.'+str(j)]=st.mean(1-R[f'sd.{m}.{j+1}.excess']/R[f'sd.{m}.{j}.excess'] for m in ('tz','tr1','vc'))

def extra():
    from paired import B
    import tempura
    def blind(x):
        windows=tempura.ensure_min_duration([[i,i+1] for i in range(0,int(x['dur']),2)],4.)
        return any(tempura.iou(w,(x['gs'],x['ge']))>=.5 for w in tempura.clean_windows(windows))
    R['window.blind']=rate([blind(x) for x in a.load(C('qwen25'))])
    configs=a.read('data/protocol_manifest.csv')
    for i,lib in enumerate(['vllm011','vllm030','hftf5meta','hftf451','hftf457__f32','lmms-eval 0.7.3'],14):
        c=next((x for x in configs if x['stack']==lib),None)
        if not c:continue
        R[f'config.tf{i}']=c['transformers'].removesuffix('.0') if i==19 else c['transformers']
        R[f'config.torch{i}']=c['torch'].split('+')[0].removesuffix('.0')
    for i,lib in enumerate(('vllm011','vllm030','hftf5meta','hftf451','hftf457__f32','lmms-eval 0.7.3'),14):
        row=next(x for x in configs if x['stack']==lib)
        full=row['engine'].split()[1] if i<16 else row['transformers']
        if i==19:
            full=row['stack'].split()[1]
            R['config.engine19']=full
        else:R[f'config.engine{i}']='.'.join(full.split('.')[:2])
        R[f'config.full{i}']=full
    R['config.modern']=a.one(run='metadata',library='tf524_pass')['transformers']
    R['config.cap']=int(next(x['max_frames'] for x in configs if x['stack']=='hftf5meta__f32'))
    ref=next(x for x in configs if x['file']==C('qwen25')['file'])
    put('config','fps budget draws',[float(ref['fps']),int(ref['visual_token_budget']),B])
    subset=(a.ROOT/'code/order_training/make_subset.py').read_text('utf8')
    R['config.train']=int(re.search(r"'--n'.*?default=(\d+)",subset)[1])
    R['audit.readers']=sum(k.endswith('_status') and k[0].isupper() for k in a.read('data/human_audit/answers.csv')[0])
    cells=released('taro7',STA,'six-template mean','taro7')
    put('size','multi new six',[len(cells),sum(c['template'].startswith('W') for c in cells),
        len([c for c in a.select(model_id='tr1',run='controlled',benchmark=STA) if c['template'].startswith('W')])])
    R['pool.fullCount']=len({x['model_id'] for x in a.select(run='pool',subset='all3720',template='W18') if x['model_id'] in METHODS})
    d=[r['dur'] for r in a.load(a.one(run='timing',protocol='qwen25__tf524_pass'))]
    R['timing.min'],R['timing.max']=min(d),max(d)
    R['closed.ratio']=st.median(x for k,x in R.items() if k.endswith('.fps_x12'))
    shifts=[]
    diffs=[]
    for m in ('tz','tr1','vc'):
        g=R['extended.sta.'+m+'.ref']
        hf=rate(diff(C(m,library='hftf5meta'),a.one(run='stack-v2',library='hftf5meta')))
        shifts.append(abs(g-hf))
        diffs.append(R['extended.sta.'+m+'.own']-g)
    R['library.ratio']=st.mean(diffs)/max(shifts)

def compute():
    for fn in (controlled,checkpoints,pools,orders,stack,windows,timing,literature,
               audit,rescoring,copies,inventory,swings,checklist,spread,extra):
        fn()
    return R

