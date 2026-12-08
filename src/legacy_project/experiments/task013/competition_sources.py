from pathlib import Path
import urllib.request,json,hashlib,zipfile,io
R=Path(__file__).resolve().parents[2];P=R/'literature/processed/task013';L=R/'logs/task013';rows=[]
for name,url in [('COSA_master.zip','https://codeload.github.com/bigbases/COSA_ICLR2026/zip/refs/heads/master'),('CRC_v3.pdf','https://arxiv.org/pdf/2512.22428v3'),('CRC_readme.md','https://raw.githubusercontent.com/Xavian1-oss/CRC/main/README.md')]:
 rec=dict(file=name,url=url)
 try:
  b=urllib.request.urlopen(url,timeout=60).read();(P/name).write_bytes(b);rec.update(status='success',sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
  if name.endswith('.zip'):
   z=zipfile.ZipFile(io.BytesIO(b));rec['zip_comment']=z.comment.decode(errors='replace')
   for n in z.namelist():
    if n.endswith('.py') and ('tta/' in n or n.endswith('predictor.py')) or n.endswith('/README.md') or n.endswith('/LICENSE'):
     (P/('COSA_'+n.replace('/','_'))).write_bytes(z.read(n));print(n,flush=True)
 except Exception as e:rec.update(status='failed',error=str(e))
 rows.append(rec)
(L/'competition_retrieval.json').write_text(json.dumps(rows,indent=2))
from pypdf import PdfReader
for name in ['CRC_v3.pdf']:
 if (P/name).exists():
  a=[dict(page=i+1,text=p.extract_text()) for i,p in enumerate(PdfReader(P/name).pages)];(P/(Path(name).stem+'_pages.json')).write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
  for r in a:
   if r['page'] in [3,4,5]:print('CRC PAGE',r['page'],r['text'][:6500])
