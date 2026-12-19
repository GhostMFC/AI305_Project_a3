"""只汇编已完成开发回合的原始回执，逐文件原样收纳，图像与物理证据保留在服务器。"""
from capture_plan import *
import zipfile
files=sorted([*O.glob('*.json'),*O.glob('*.log'),*O.glob('*/meta.json'),*O.glob('*/reset.json'),*O.glob('*/events.jsonl')]);name=O/('capture_receipts_'+now().replace(':','_').replace('+','_')+'.zip')
with zipfile.ZipFile(name,'x',zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,str(p.relative_to(O)))
with zipfile.ZipFile(name) as z:assert z.testzip() is None
print(name)
