"""Parser sensitivity on the original six wordings and the independent pool."""
from paired import PAIRS, NAMES, wording, aligned, diff, bootstrap, ci, save

def main():
    rows, counts = [], []
    lines = ['# Parser sensitivity on Charades-STA', '',
             'First 1,000 queries. Gains are method minus base in R@0.5 points. '
             'Intervals use 2,000 paired video draws with seed 0. A reversal requires opposite nonzero signs. '
             'The 18-wording experiment reran the first six wordings independently.', '',
             '|Pair|Six wordings|18 wordings|','|---|---:|---:|']
    for m,b in PAIRS.items():
        counts = []
        for pool,n in [(False,6),(True,18)]:
            if pool and m not in ('tz','tr1','vc'):
                counts.append('unavailable')
                continue
            cells = [(wording(m,i,pool),wording(b,i,pool)) for i in range(1,n+1)]
            keys = aligned([c for pair in cells for c in pair])
            reps = bootstrap(keys,[diff(c,d,p) for c,d in cells for p in ('lenient','extended')])
            count = 0
            for j,(x,y) in enumerate(zip(reps[::2],reps[1::2]),1):
                flip = x[0]*y[0]<0
                count += flip
                row = dict(method=NAMES[m],base=NAMES[b],wordings=n,wording='W'+str(j),sign_change=int(flip))
                for p,z in [('original',x),('extended',y)]:
                    row[p],row[p+'_low'],row[p+'_high'] = z[0],*ci(z[1:])
                rows.append(row)
            counts.append(f'{count}/{n}')
        lines.append(f'|{NAMES[m]} vs {NAMES[b]}|'+ '|'.join(counts)+'|')
    lines += ['', 'Asterisks mark sign reversals. See the CSV for both 95% intervals per wording.', '',
              '|Method|Pool size|Wording|Original|Extended|','|---|---:|---|---:|---:|']
    for r in rows:
        lines.append('|{method}|{wordings}|{wording}'.format(**r)+(' *' if r['sign_change'] else '')+
                     '|{original:+.1f}|{extended:+.1f}|'.format(**r))
    save('parser_wording',rows,lines)

if __name__=='__main__':
    main()
