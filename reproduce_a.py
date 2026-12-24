"""Reproduce A from the repository root. All generated files go to a fresh run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/replay_A'))
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    parser.add_argument('--lead',type=Path,help='Optional compatible lead32 run')
    parser.add_argument('--bank',type=Path,help='Reuse previously encoded A images')
    args=parser.parse_args()
    root=args.out
    if root.exists():
        parser.error('Choose a new output path')
    if not all((args.assets/n).is_file() for n in ('cifar10.tar.gz','ViT-B-32.pt')):
        parser.error('Run python run.py fetch first')
    if args.lead and not (args.lead/'prompt.pt').is_file():
        parser.error('Missing lead32 checkpoint')
    root.mkdir(parents=True)

    def call(*params,env=None):
        subprocess.run([sys.executable,*map(str,params)],check=True,env=env)

    def stage(name,folder):
        call('run.py',name,'--config',folder/'config.json','--out',folder,'--assets',args.assets)

    lead=args.lead or root/'lead32'
    equal=root/'a_equal'
    if not args.lead:
        call('fork.py','lead',lead,'prompt_steps=32')
        stage('lead',lead)
    call('fork.py','A',equal,'rank=8','alpha=16','bottleneck=10')
    stage('A',equal)
    call('combine.py',lead,equal,root/'integration')
    stage('merge',root/'integration')
    bank=args.bank or root/'bank'
    if not args.bank:
        call('-m','lab.a_bank','--assets',args.assets,'--out',bank)
    call('-m','lab.a_fit','--bank',bank,'--out',root/'fits')
    call('-m','lab.a_eval','--bank',bank,'--fits',root/'fits','--equal',equal,
         '--lead',lead,'--out',root/'results')
    call('-m','lab.a_view','--results',root/'results')
    env=dict(os.environ,FIVELENS_ASSETS=str(args.assets),FIVELENS_A_RESULTS=str(root/'results'))
    call('-m','unittest','discover','-s','tests','-v',env=env)
    print('A dashboard:',root/'index.html')


if __name__=='__main__':
    main()
