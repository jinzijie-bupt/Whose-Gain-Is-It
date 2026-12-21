"""Figure 3. Signed change and magnitude, using a common draw for all methods."""
from statistics import median
from paired import a, METHODS, BASE, STA, NAMES, released, aligned, bootstrap, ci, diff, save

def main():
    cells = [released(m,STA,t,w)[0] for m in METHODS for t in ('released protocol','reference')
             for w in (m,BASE[m])]
    keys = aligned(cells)
    gains = bootstrap(keys,[diff(c,b) for c,b in zip(cells[::2],cells[1::2])])
    # Validate the selected first-thousand runs against the two plotted columns.
    figure = {(r['method'],r['convention']):float(r['gain'])
              for r in a.read('data/figures/F2a_released.csv') if r['benchmark']==STA
              and r['convention'] in ('released','common') and r['availability']=='reported'}
    for i,m in enumerate(METHODS):
        for j,t in enumerate(('released','common')):
            if gains[2*i+j][0] != figure[NAMES[m],t]:
                raise ValueError(f'Figure 3 input disagreement for {m} under {t}')
    changes = [[y-x for x,y in zip(own,ref)] for own,ref in zip(gains[::2],gains[1::2])]
    rows = []
    lines = ['# Change in gain on Charades-STA', '',
             'Reference minus released gain, in extended R@0.5 points on the first 1,000 queries. '
             'All methods and protocols share each video resample (2,000 replicates, seed 0). '
             'The threshold and median use magnitudes. The flag requires a lower 95% bound above 10.', '',
             '|Method|Released|Reference|Signed change [95% CI]|Magnitude [95% CI]|Flag|',
             '|---|---:|---:|---:|---:|---|']
    for i,m in enumerate(METHODS+['median']):
        if m=='median':
            mag = [median(map(abs,col)) for col in zip(*changes)]
            row = dict(method='Median magnitude',released='',reference='',signed='',signed_low='',signed_high='')
            prefix = '|Median magnitude||||'
        else:
            z = changes[i]
            mag = list(map(abs,z))
            l,h = ci(z[1:])
            row = dict(method=NAMES[m],released=gains[2*i][0],reference=gains[2*i+1][0],
                       signed=z[0],signed_low=l,signed_high=h)
            prefix = '|{method}|{released:+.1f}|{reference:+.1f}|{signed:+.1f} [{signed_low:+.1f}, {signed_high:+.1f}]|'.format(**row)
        l,h = ci(mag[1:])
        flag = 'yes' if mag[0]>10 and l>10 else 'no'
        row.update(magnitude=mag[0],low=l,high=h,above10=int(mag[0]>10),lower_above10=flag)
        # Suppress floating point tails only after all comparisons and quantiles.
        rows.append({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})
        lines.append(prefix+f'{mag[0]:.1f} [{l:.1f}, {h:.1f}]|{flag}|')
    save('gain_change',rows,lines)

if __name__=='__main__':
    main()
