"""Frozen upstream function excerpts for review, not an executable pipeline.
Dependencies/globals are intentionally not initialized; see DATA_SOURCES.md.
Source: experiments/task013/engine.py; original SHA256 fef1c09c24c786b46a50b0e962e0f9ecdf94d7965d80d66f4511d908400ff19b
"""

def load(ds):
 src=R/'experiments/task005'/(ds+('_qc' if ds=='Weather' else '')+'_data.npz');v=np.load(src)['values'].copy();b=CFG['datasets'][ds];mu=np.nanmean(v[:b[0]],0,dtype=np.float64);sd=np.maximum(np.nanstd(v[:b[0]],0,dtype=np.float64),1e-8);z=((v-mu)/sd).astype(np.float32)
 old=read(R/'experiments/task007'/f'{ds}_data.json');info=dict(dataset=ds,source=str(src.relative_to(R)),source_sha256=sha(src),raw_sha256=old['raw_sha256'],variables=v.shape[1],rows=len(v),boundaries=b,normalizer_fit=[0,b[0]],status='all exploratory previously inspected source',sample_interval_ns=old['sample_interval_ns']);np.savez_compressed(E/f'{ds}_data.npz',scaled=z,mean=mu,std=sd)
 return z,info

def origins(z,lo,hi,stride):
 o=np.arange(max(96,lo),hi-96+1,stride);bad=np.r_[0,np.cumsum(~np.isfinite(z).all(1))];return o[(bad[o+96]-bad[o-96])==0]

def mask(z,b,rate,kind,seed):
 rng=np.random.default_rng(seed);M=np.zeros(z.shape,dtype=bool)
 for lo,hi in zip([0]+b[:-1],b):
  for c in range(z.shape[1]):
   valid=np.flatnonzero(np.isfinite(z[lo:hi,c]));n=int(round(rate*len(valid)))
   if kind=='point':M[lo+rng.choice(valid,n,replace=False),c]=True
   elif kind=='block':
    left=n;attempt=0
    while left:
     length=left if left<=24 else int(rng.integers(8,25))
     if 0<left-length<8:length-=8-(left-length)
     assert 8<=length<=24
     s=int(rng.integers(lo,hi-length+1));attempt+=1
     if not M[max(0,s-1):min(len(z),s+length+1),c].any() and np.isfinite(z[s:s+length,c]).all():M[s:s+length,c]=True;left-=length
     if attempt>100000:raise RuntimeError('block mask placement failed')
   assert M[lo:hi,c].sum()==n
 return M

def fill(z,M,strategy):
 valid=(~M)&np.isfinite(z);out=np.where(valid,z,0).astype(np.float32)
 if strategy=='ffill':
  ix=np.maximum.accumulate(np.where(valid,np.arange(len(z))[:,None],-1),axis=0);out=np.where(ix>=0,np.take_along_axis(out,np.maximum(ix,0),axis=0),0).astype(np.float32)
 return out
