import ast,sys
from pathlib import Path
import numpy as np
from fixtures import curve,synthetic
source=Path(__file__).with_name('engine.py').read_text()
env={'np':np}
jit='--jit' in sys.argv
if jit:
    from numba import njit
    env['njit']=njit
for node in ast.parse(source).body:
    if isinstance(node,ast.FunctionDef) and (node.name in ['run_case','counters'] or ast.unparse(node).startswith('@njit')):
        if not jit:node.decorator_list=[]
        exec(compile(ast.Module(body=[node],type_ignores=[]),'engine.py','exec'),env)
    if isinstance(node,ast.Assign) and ast.unparse(node).split()[0] in 'CAPITAL SKEW_UNIT DAILY_STOP NAMES HORIZON AGE LIMITS AUDIT TICKS STEPS FEES MODES TRACE FIELDS DIST KNOTS STATES'.split():exec(ast.unparse(node),env)
def case(v,m,t,exit=True,budget=None,share=.1,depth=1000,edge=15.,lots=5):
    prints=[(0,180,98.,50.,-1)]
    if exit:prints.append((1,190,102.,50.,1))
    args=synthetic(prints,live=2,depth=depth)
    n=len(args[0])
    args[2][:,0]=args[0]+170
    ft=np.zeros((n,32));ft[:,0]=1.
    ft[:,16:]=np.tile([.1,0.,0.,.02,.1,.05,-999.,.2],2)
    model=curve();model[...,1]=edge
    r,tr=env['run_case'](tuple(args[:8]),ft,*args[9:],'ETH',3,model,np.full(n,177.),np.full(n,178.),fee=float(m),log=True,taker=float(t),variant=v,budget=budget or 1e7,dynamic_size=bool(budget),share=share,limit=lots)
    assert not len(tr) or (tr[-1,6]==0 and (tr[:,1]>tr[:,0]).all())
    if len(tr):
        vol=abs(tr[:,4])*.001*tr[:,5]
        cost=(vol*np.where(tr[:,2]==2,t,m)).sum()/1e4
        assert np.isclose(r['fees'],cost)
        assert np.isclose(r['net'],r['sells']-r['buys']+r['funding']-cost)
    assert r['peak_cost']<=r['inventory_ceiling']+.01
    assert r["skew_unit"]==10000. and r["stop_loss_usdt"]==10000.
    return r
if __name__=='__main__':
    for v in range(6):
        for m,t in [(0,0),(.25,.25),(.25,1.5),(.25,3),(.25,5),(1,5),(2,5)]:
            for ex in (True,False):
                r=case(v,m,t,ex)
                assert r['fills']>0 and (ex or r['ioc_turn']>0)
                if v==1:assert np.isclose(r['gamma_mean'],.17)
    for b in [10000.,50000.,1e5,5e5,1e6,3e6,6e6]:
        for n in [5,10,15,20,25]:
            for share in [.01,.05,.1]:
                r=case(0,.25,5,False,b,share,lots=n)
                assert r['peak_cost'] <= share*50*100 + .01
    assert case(0,.25,.25,edge=2.)['fills']>0
    assert case(0,.25,5,edge=2.)['fills']==0
    assert case(5,.25,5,edge=2.)['fills']>0
    if jit and not getattr(env["replay"],"nopython_signatures",None):raise RuntimeError("JIT compilation was disabled")
    print('Passed synthetic fee, timing, exit, margin and capacity checks. JIT',jit)
