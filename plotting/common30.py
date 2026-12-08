from pathlib import Path
import json,hashlib,csv,re,datetime
import numpy as np
R=Path(__file__).resolve().parent;O=R.parent;P=O
O.mkdir(parents=True,exist_ok=True)
def load(f):return json.loads(Path(f).read_text(encoding='utf8'))
def save(f,v):
 Path(f).parent.mkdir(parents=True,exist_ok=True);Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as s:
  for b in iter(lambda:s.read(2**20),b''):h.update(b)
 return h.hexdigest()
def write(n,s):(O/n).parent.mkdir(parents=True,exist_ok=True);(O/n).write_text(s,encoding='utf8')
