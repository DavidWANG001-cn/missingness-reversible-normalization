"""Generalized existing baselines and explicitly diagnostic mask/time branches; no original model claim."""
import importlib.util,sys
from types import SimpleNamespace
import torch
from torch import nn
from common import EXP

class ITransformer(nn.Module):
    def __init__(self,L,H,width):
        super().__init__();self.embedding=nn.Linear(L,width)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,.1,activation='gelu',batch_first=True),2,norm=nn.LayerNorm(width),enable_nested_tensor=False);self.head=nn.Linear(width,H)
    def forward(self,x):
        mu=x.mean(1,keepdim=True).detach();sd=(x.var(1,keepdim=True,unbiased=False)+1e-5).sqrt().detach()
        return self.head(self.encoder(self.embedding(((x-mu)/sd).transpose(1,2)))).transpose(1,2)*sd+mu
class CrossVarLinear(nn.Module):
    def __init__(self,L,H,C):super().__init__();self.linear=nn.Linear(L*C,H*C);self.H=H;self.C=C
    def forward(self,x):return self.linear(x.flatten(1)).reshape(-1,self.H,self.C)
class PatchWrapper(nn.Module):
    def __init__(self,L,H,C):
        super().__init__();sys.path.insert(0,str(EXP/'vendor/patchtst'))
        from layers.PatchTST_backbone import PatchTST_backbone
        self.backbone=PatchTST_backbone(c_in=C,context_window=L,target_window=H,patch_len=16,stride=8,n_layers=2,d_model=32,n_heads=4,d_ff=64,norm='BatchNorm',dropout=.1,attn_dropout=0.,head_dropout=0.,padding_patch='end',revin=True,affine=True,subtract_last=False)
    def forward(self,x):return self.backbone(x.transpose(1,2)).transpose(1,2)
def base_model(name,L,H,C):
    if name.startswith('iTransformer'):return ITransformer(L,H,64 if name.endswith('64') else 32)
    if name=='CrossVarLinear':return CrossVarLinear(L,H,C)
    if name=='PatchTST':return PatchWrapper(L,H,C)
    if name=='DLinear':
        spec=importlib.util.spec_from_file_location('task005_reviewed_dlinear',EXP/'vendor/dlinear/models/DLinear.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        return m.Model(SimpleNamespace(seq_len=L,pred_len=H,individual=False,enc_in=C))
    raise ValueError(name)
class DiagnosticBaseline(nn.Module):
    def __init__(self,name,L,H,C,aux=0):
        super().__init__();self.base=base_model(name,L,H,C);self.aux=aux
        if aux:
            self.mask_head=nn.Linear(L,H);nn.init.zeros_(self.mask_head.weight);nn.init.zeros_(self.mask_head.bias)
        if aux==2:
            self.distance_head=nn.Linear(L,H);nn.init.zeros_(self.distance_head.weight);nn.init.zeros_(self.distance_head.bias)
    def forward(self,x,mask,distance):
        y=self.base(x)
        if self.aux:y=y+self.mask_head(mask.transpose(1,2)).transpose(1,2)
        if self.aux==2:y=y+self.distance_head(distance.transpose(1,2)).transpose(1,2)
        return y
