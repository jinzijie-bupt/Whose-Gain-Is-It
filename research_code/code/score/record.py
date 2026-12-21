import re
import vtg_score_v2 as V
import vtg_score_ext as X
def span(raw,fmt,d):
    # Four additional strict formats concern released prompts only. No paper strict
    # comparison uses these supplemental rules.
    if fmt in V.STRICT or fmt=='free':return V.parse_strict(raw,fmt)
    if fmt=='a_to_b_s':
        m=re.search(r'(\d+(?:\.\d+)?)\s*s?\s*to\s*(\d+(?:\.\d+)?)\s*s?',V.answer_region(raw),re.I)
        return tuple(map(float,m.groups())) if m else None
    pat={'time_tag':r'<time>\s*\[\s*@\s*,\s*@\s*\]\s*</time>',
         'boxed_bracket':r'\\boxed\{\s*\[\s*@\s*,\s*@\s*\]\s*\}',
         'json_time':r'"(?:time|timestamp)"\s*:\s*\[\s*@\s*,\s*@\s*\]'}[fmt]
    m=re.search(pat.replace('@',r'(\d+(?:\.\d+)?)'),raw,re.I)
    return tuple(map(float,m.groups())) if m else None

def score(r,fmt):
    raw=r['raw'];d=float(r.get('dur') or 0)
    gt=(float(r['gs']),min(float(r['ge']),d) if d>0 else float(r['ge']))
    z={k:v for k,v in r.items() if k in ('qid','video','query','raw','gs','ge','dur','nframes','fps_used','n_out_tokens','n_in_tokens','foil_qid','true_ts','model_ts')}
    z['video']=re.split(r'[\\/]',str(z['video']))[-1]
    z['spans']={};z['iou']={}
    ext=X.parse_ext(raw,d,1)[0]
    for key,pair in [('strict',span(raw,fmt,d)),('lenient',V.parse_lenient(raw)),('extended',ext)]:
        if pair is not None and d>0:pair=[max(0,min(v,d)) for v in pair]
        z['spans'][key]=pair
        z['iou'][key]=V.iou(pair,gt) if pair is not None else 0.
    # Point hit uses the unclipped extended midpoint and falls back to the first time.
    pt=sum(ext)/2 if ext is not None else V.parse_point(raw)
    z['point_hit']=pt is not None and gt[0]<=pt<=gt[1]
    return z
