"""Run from the release directory with python verify/recompute.py."""
import sys,csv
from collections import Counter
from decimal import Decimal,ROUND_HALF_UP,ROUND_HALF_EVEN
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/analysis'))
import measure

words={k:i for i,k in enumerate('zero one two three four five six seven eight nine ten eleven twelve'.split())}
words.update(none=0,sixfold=6,twelvefold=12,half=.5,quarter=.25,third=1/3,twelfth=1/12,fourth=4)
words['four fifths']=.8

def compare(row,results):
    key=row['key']
    printed=row['printed']
    doc=key.startswith('!') or key=='-'
    if key=='-':return 'DOCUMENTARY','no independent value'
    k=key.lstrip('!<>~')
    if k not in results:return 'MISMATCH','missing recipe '+k
    x=results[k]
    shown=printed.lower().replace(',','')
    if isinstance(x,str):
        ok=printed==x
        val=x
    else:
        target=words[shown] if shown in words else float(shown)
        digits=len(shown.partition('.')[2])
        if key.startswith(('>','<','~')) or shown in ('half','quarter','third','twelfth'):
            if key.startswith('>'):ok=x>target
            elif key.startswith('<'):ok=x<target
            else:ok=abs(x-target)<=abs(target)*.1
            val=f'{x:.5g}'
        else:
            if k.startswith(('transfer.','pool.','swing.')) or (k.startswith('extended.qvh.') and k.endswith('.gap')) or (k.startswith('release.') and k.endswith('.mean')):
                val=f'{x:.{digits}f}'
            else:
                # Decimal half-up after removing subtraction noise at exact halves.
                val=str(Decimal(str(round(x,10))).quantize(Decimal(1).scaleb(-digits),rounding=ROUND_HALF_EVEN if k.startswith('strict.') else ROUND_HALF_UP))
            ok=float(val)==target
            if printed.startswith('+') and float(val)>0:val='+'+val
    return ('DOCUMENTARY' if doc else 'OK') if ok else 'MISMATCH',val

def verify(results):
    counts=Counter()
    with (ROOT/'verify/numbers.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            status,value=compare(row,results)
            counts[status]+=1
            print(status,'{file}:{line}.{position} {label} {key} printed={printed}'.format(**row),'recomputed='+value)
    print(' '.join(f'{s}={counts[s]}' for s in ('OK','MISMATCH','DOCUMENTARY')))
    return int(bool(counts['MISMATCH']))

if __name__=='__main__':
    sys.exit(verify(measure.compute()))
