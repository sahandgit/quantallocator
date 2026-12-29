"""Publisher data and deterministic offline fixture."""
import io
import hashlib
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import pandas as pd

SOURCE="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_daily_CSV.zip"
def fetch(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(SOURCE,timeout=45) as f:
            path.write_bytes(f.read())
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    path=Path(path)
    with zipfile.ZipFile(path) as z:
        text=z.read(z.namelist()[0]).decode("latin1")
    lines=text.splitlines()
    start=next(i for i,l in enumerate(lines) if "Average Value Weighted Returns -- Daily" in l)+1
    rows=[lines[start]]
    for line in lines[start+1:]:
        if not line[:8].isdigit():break
        rows.append(line)
    df=pd.read_csv(io.StringIO("\n".join(rows)),index_col=0)
    df.index=pd.to_datetime(df.index.astype(str),format="%Y%m%d")
    df=df.replace([-99.99,-999],np.nan).div(100).loc["1998":"2025"]
    df=df.dropna()
    validate(df)
    return df,dict(source=SOURCE,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   archive_description=lines[0].strip(),rows=len(df),assets=list(df.columns))
def validate(df):
    if df.shape[1]<4 or not df.index.is_unique or not df.index.is_monotonic_increasing or not np.isfinite(df).all().all() or (df<=-1).any().any():
        raise ValueError("Returns must have at least four finite assets, sorted unique dates and r > -1")
def synthetic(seed=42):
    rng=np.random.default_rng(seed); idx=pd.bdate_range("1998-01-01","2025-12-31"); n=len(idx)
    factor=rng.standard_t(6,n)*.006
    scale=np.where((idx.year==2008)|(idx.year==2020),2.,1.)
    r=.0002+scale[:,None]*(factor[:,None]*rng.uniform(.6,1.3,12)+rng.normal(0,.009,(n,12)))
    return pd.DataFrame(r,index=idx,columns=[f"A{i:02d}" for i in range(12)]),dict(source="synthetic fixture",seed=seed,rows=n)
