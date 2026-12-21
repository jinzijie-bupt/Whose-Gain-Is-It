import argparse,json,shlex,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
methods=json.loads((here.parents[1]/'prompts/adapters.json').read_text())
p=argparse.ArgumentParser()
p.add_argument('method',choices=methods)
p.add_argument('--dataset',required=True)
args,rest=p.parse_known_args()
cfg=methods[args.method]
flags=shlex.split(cfg['flags'])
if args.dataset=='charades_sta' and args.method=='TVG-R1':
    flags[flags.index('--max-frames')+1]='64'
subprocess.run([sys.executable,str(here/cfg['script']),'--dataset',args.dataset,'--backend',cfg['backend'],*flags,*rest],check=True)
