#!/usr/bin/env python3
import csv,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests
OUT=Path(__file__).resolve().parent
ids=['SAMEA114493751','SAMN40517306','SAMN49011031','SAMN29384519','SAMEA122182859','SAMEA122182860','SAMEA118770165','SAMEA120139550','SAMN61046828','SAMEA122182863','SAMN20775162','SAMN20775167','SAMN48507310']
projects=['PRJEB66156','PRJNA1088973','PRJNA1275043','PRJNA853328','PRJEB108436','PRJEB88618','PRJEB97182','PRJNA1480958','PRJNA754443','PRJNA1263017']
urls={a:f'https://www.ebi.ac.uk/ena/browser/api/xml/{a}' for a in ids+projects}
urls.update({a:f'https://www.ebi.ac.uk/europepmc/webservices/rest/{a}/fullTextXML' for a in ['PMC13087279','PMC9176275','PMC9765425','PMC12379486']})
urls['soil_paper_search']='https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1186/s40793-026-00952-1&format=json'
def fetch(item):
 a,u=item;t=time.time()
 try:
  r=requests.get(u,timeout=25);r.raise_for_status();p=OUT/'raw'/f'{a}.txt';p.write_bytes(r.content)
  return dict(accession=a,url=u,status=r.status_code,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest(),retrieved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),elapsed=round(time.time()-t,2))
 except Exception as e:return dict(accession=a,url=u,error=str(e),elapsed=round(time.time()-t,2))
rows=[]
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in as_completed([pool.submit(fetch,x) for x in urls.items()]):
  r=f.result();rows.append(r);print(r['accession'],r.get('status',r.get('error')),flush=True)
(OUT/'fetch_manifest.json').write_text(json.dumps(sorted(rows,key=lambda r:r['accession']),indent=2)+'\n')
