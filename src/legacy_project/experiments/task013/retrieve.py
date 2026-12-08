import pathlib,json,hashlib,urllib.request
R=pathlib.Path(__file__).resolve().parents[2];P=R/'literature/processed/task013';E=R/'experiments/task013';L=R/'logs/task013'
urls={
 'cosa_tree.json':'https://api.github.com/repos/bigbases/COSA_ICLR2026/git/trees/main?recursive=1',
 'cosa_readme.md':'https://raw.githubusercontent.com/bigbases/COSA_ICLR2026/main/README.md',
 'ett_readme.md':'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/README.md',
 'ett_license.txt':'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/LICENSE',
 'ETTm2.csv':'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv',
 'new_crc.html':'https://arxiv.org/search/?query=Robust+Residual+Correction+via+Selective+Deployment&searchtype=title',
 'new_quality.html':'https://www.mdpi.com/1999-4893/19/11/917'
}
rows=[]
for name,url in urls.items():
 dest=E/'confirmation_reserved'/name if name=='ETTm2.csv' else P/name;dest.parent.mkdir(parents=True,exist_ok=True);r=dict(file=str(dest.relative_to(R)),url=url)
 try:
  dest.write_bytes(urllib.request.urlopen(url,timeout=60).read());r.update(status='success',bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
 except Exception as ex:r.update(status='failed',error=str(ex))
 rows.append(r);print(name,r['status'],flush=True)
(L/'retrieval.json').write_text(json.dumps(rows,indent=2))
tree=P/'cosa_tree.json'
if tree.exists():
 for x in json.loads(tree.read_text()).get('tree',[]):
  n=x['path']
  if n.endswith('.py') and any(t in n.lower() for t in ['cosa','adapter','adapt','tta']):print('CODE',n)
