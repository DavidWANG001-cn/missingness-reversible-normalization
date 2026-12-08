from pathlib import Path
import urllib.request,json,hashlib
from pypdf import PdfReader
D=Path(__file__).resolve().parent/'literature';url='https://openreview.net/references/pdf?id=BaG93k41G5';q={'url':url,'web_tool_formal_PDF_verified':True,'web_pages':25,'normal_public_reference_endpoint':True}
try:
 b=urllib.request.urlopen(url,timeout=20).read(10_000_000);assert b.startswith(b'%PDF-');p=D/'RevIN.pdf';p.write_bytes(b);pages=[{'page':i+1,'text':v.extract_text() or ''} for i,v in enumerate(PdfReader(p).pages)];(D/'RevIN_pages.json').write_text(json.dumps(pages,ensure_ascii=False,indent=2),encoding='utf8');q.update(success=True,pages=len(pages),bytes=len(b),SHA256=hashlib.sha256(b).hexdigest())
except Exception as e:q.update(success=False,error=repr(e))
(D/'RevIN_fallback.json').write_text(json.dumps(q,indent=2),encoding='utf8');print(q)
