#!/usr/bin/env python3
import ast,csv,gzip,hashlib,json,time,xml.etree.ElementTree as E
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests
OUT=Path(__file__).resolve().parent;BASE=OUT.parents[2]
ids=[f'SAMEA1221828{i}' for i in range(58,65)]+['ERX16613026','SAMN54725527','SRX31853717','SAMN15721495','SRX9382780','SAMN06265749','SRX7205651']
def fetch(a):
 u=f'https://www.ebi.ac.uk/ena/browser/api/xml/{a}'
 try:
  r=requests.get(u,timeout=25);r.raise_for_status();E.fromstring(r.content);p=OUT/'raw'/f'{a}.xml';p.write_bytes(r.content)
  return dict(accession=a,url=u,status=r.status_code,sha256=hashlib.sha256(r.content).hexdigest(),retrieved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
 except Exception as e:return dict(accession=a,url=u,error=str(e))
records=[]
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in as_completed([pool.submit(fetch,a) for a in ids]):
  x=f.result();records.append(x);print(x['accession'],x.get('status',x.get('error')),flush=True)
(OUT/'fetch_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
# Reuse the original read-prefix checker without running its top-level batch.
source=BASE/'pacbio_validation/check_qualifying_read_prefix.py'
tree=ast.parse(source.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check')
ena={}
for project in ['PRJEB108436','PRJNA1404836']:
 for r in csv.DictReader((BASE/'pacbio_validation/data/ena_files_20261005'/f'{project}.tsv').open(),delimiter='\t'):ena[r['run_accession']]=r
ns={'requests':requests,'gzip':gzip,'ena':ena};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
row=dict(panel='canonical_candidate',environment='soil',bioproject='PRJEB108436',biosample='SAMEA122182861',run='ERR17228982')
result=ns['check'](row);result['checker_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
(OUT/'mineral2_read_prefix_check.json').write_text(json.dumps(result,indent=2)+'\n');print('READ_CHECK',result,flush=True)
