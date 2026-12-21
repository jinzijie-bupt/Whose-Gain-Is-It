"""Create text-only, data-driven SVG panels. Run from the analysis directory."""
from analysis import *
from html import escape

def panel(name,heading,rows,unit='R@0.5 (%)',width=1020):
    series=list(rows)
    assert series,name
    lo=min(0,min(v for k,v in series))
    hi=max(0,max(v for k,v in series))
    def x(v):return 338+(v-lo)*600/(hi-lo)
    h=94+23*len(series)
    with open(name+'.svg','w',encoding='utf8') as out:
        def put(s):print(s,file=out)
        put(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {h}" font-family="sans-serif" font-size="14" fill="#21354c">')
        put('<rect width="100%" height="100%" fill="white"/>')
        put(f'<text x="16" y="30" font-weight="bold" font-size="20">{escape(heading)}</text><text x="16" y="54">{escape(unit)}</text>')
        for i,(label,v) in enumerate(series):
            y=73+i*23
            color='#006e72' if v>=0 else '#bc4720'
            put(f'<text x="16" y="{y+10}">{escape(label)}</text><rect x="{min(x(v),x(0))}" y="{y}" width="{abs(x(v)-x(0))}" height="11" fill="{color}"/><text x="996" y="{y+10}" text-anchor="end">{v:.2f}</text>')
        put(f'<path d="M{x(0)} 66V{h-16}" stroke="#738195"/></svg>')

def main():
    def data(name):return read('data/figures/'+name+'.csv')
    methods=json.loads((ROOT/'prompts/adapters.json').read_text())
    panel('released','Released pairs on Charades-STA',((r['method']+' / '+r['convention'],float(r['gain'])) for r in data('F2a_released') if r['benchmark']=='Charades-STA' and r['gain']),'Gain (points)')
    panel('lit','Published base scores',((r['method'][:40],float(r['base_r05'])) for r in data('F2c_lit')))
    panel('clock','Timing at each library setting',((r['run'][:40],float(r['ratio'])) for r in data('F3b_timing') if r['group']=='absolute' and r['ratio']),'Median midpoint ratio')
    panel('canary','Paired timing tests',((r['row'][:42],float(r['estimate'])) for r in read('data/intervals.csv') if r['current_table']=='tab:validation'),'Median ratio relative to reference')
    panel('decomp','Strict hits by condition',((r['row'].replace('video_first','V').replace('timer1_default','ref')[:42],100*float(r['H'])) for r in data('decomp_main') if r['H']))
    panel('paradox','Strict recall under the reference prompt',((names+' / '+r['library'],recall(r,'strict')) for names in ('Qwen2.5-VL-7B','Time-R1') for r in select(model=names,benchmark='Charades-STA',template='timer1_default',input_order='video_first',subset='first1000') if r['run'] in ('controlled','stack-v2')))
    panel('rewards','Order training',((r['row']+' / '+r['column'],float(r['estimate'])) for r in read('data/intervals.csv') if r['table_label']=='tab:order' and r['column'] in ('SFT','GRPO')),'Video first minus query first (points)')
    panel('precision','Disagreement between template groups',((r['pair']+' / k = '+r['k'],float(r['p90'])) for r in data('F4c_templates') if r['series']=='18 rewordings' and r['p90']),'90th percentile (points)')
if __name__=='__main__':main()

