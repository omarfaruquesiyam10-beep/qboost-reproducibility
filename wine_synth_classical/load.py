import pandas as pd, numpy as np
def load():
    df=pd.read_csv('mits/dataset/optimal_dataset.csv')
    for c in ['p_dep','p_gate','p_res','p_read']: df[c]=df[c].round(6)
    df['grp']=df.groupby(['p_dep','p_gate','p_res']).ngroup()
    return df
