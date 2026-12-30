from pathlib import Path
from itertools import product
import os, json, hashlib
HERE=Path(__file__).resolve().parent
REF=HERE/'reference'
HOME=Path(os.environ.get('RAMM_HOME','/workspace/RAMM')).resolve()
DATES=json.loads((REF/'protocol.json').read_text())['dates']['test']
ASSETS=['BTC','ETH','SOL']
FEES=[(0.,0.),(.25,.25),(.25,1.5),(.25,3.),(.25,5.),(1.,5.),(2.,5.)]
SWAPS=['forecast','aux','conditional','controller','curve']
CONTROLS=['fixed_gamma','ungated','symmetric','as_reference','relax_margin']
SAMPLE=[(d,a) for d in [DATES[0],DATES[46]] for a in ASSETS]
SAMPLE_DATES=sorted({d for d,a in SAMPLE})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
VERSION=hashlib.sha256(''.join(sha(p) for p in sorted([*HERE.glob('*.py'),*REF.glob('*')])).encode()).hexdigest()[:12]
ROOT=HOME/'reruns'/('v2_1_'+VERSION)
OUT=ROOT/'results'
def experiments(target):
    for source in ASSETS:
        for m,t in FEES:yield (source,'standard',m,t,1e7,5,.1)
        for label in CONTROLS: yield (source,label,.25,.25,1e7,5,.1)
        if source!=target:
            for label in ['matched_full',*SWAPS]: yield (source,label,.25,.25,1e7,5,.1)
        # One common specification across all pairs, with a separate fee-only comparator.
        yield (source,'risk_v2',.25,5.,100000.,10,.1)
        if source=='SOL' and target!='SOL':
            for b,n,h in product([10000.,50000.,1e5,5e5,1e6,3e6,6e6],[5,10,15,20,25],[.01,.05,.10]):
                yield (source,'capacity',.25,.25,b,n,h)
KEY=['source','experiment_v2','fee_bp','taker_bp','inventory_ceiling','limit','share']
def route(target,e):
    s,label,*_=e
    if label in SWAPS:return (target,tuple(s if k==label else target for k in SWAPS))
    return (target if label=='matched_full' else s,(s,)*5)
def daypath(f,d,a):return ROOT/'checkpoints'/f/(a+'-'+d+'.parquet')
def validate(z,f,d,a):
    assert set(z.family)=={f} and set(z.target)=={a} and set(z.date)=={d}
    assert len(z)==len(set(experiments(a))) and set(z[KEY].itertuples(index=False,name=None))==set(experiments(a))
    assert (z.peak_lots<=z.limit).all() and (z.peak_cost<=z.inventory_ceiling+.01).all()
    assert ((z.net-z.gross-z.funding+z.fees).abs()<1e-6).all()
    assert ((z.ioc_turn>=0)&(z.ioc_turn<=z.turnover+1e-7)).all()
    assert ((z.fees-((z.turnover-z.ioc_turn)*z.fee_bp+z.ioc_turn*z.taker_bp)/10000).abs()<.00001).all()
    assert (z.skew_unit==10000).all() and (z.stop_loss_usdt==10000).all()
