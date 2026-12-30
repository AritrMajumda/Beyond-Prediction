"""Accounting-only IOC stress on archived fills. No GPU or remote access."""
from plan import *
import pandas as pd
def stress():
    data=pd.concat([pd.read_parquet(REF/(f+'_paired_daily_025bp_fund3.parquet')) for f in ['lstm','tree']])
    base=data[data.fee_bp==.25]
    assert len(base)==18*91 and not base.duplicated(['family','source','target','date']).any()
    g=base.groupby(['family','source','target'])[['net','turnover','ioc_turn']].sum()
    g['ioc_pct']=100*g.ioc_turn/g.turnover
    for t in (1.5,3.,5.):g[f'net_ioc_{t:g}bp']=g.net-g.ioc_turn*(t-.25)/10000
    return g.reset_index()
if __name__=='__main__':print(stress().round(3).to_string(index=False))
