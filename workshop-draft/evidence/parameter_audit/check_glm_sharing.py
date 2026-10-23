import concurrent.futures,hashlib,json,time
from pathlib import Path
import requests
p=Path(__file__).resolve().parent
r=json.loads((p/'glm_repository.json').read_text());h=json.loads((p/'glm_safetensors_header.json').read_text())
url=f"https://huggingface.co/{r['id']}/resolve/{r['sha']}/model.safetensors"
with requests.get(url+'?download=true&parameter_audit_header_size=true',headers={'Range':'bytes=0-7'},timeout=60) as q:
 q.raise_for_status();assert q.status_code==206;header_size=int.from_bytes(q.content,'little')
def digest_tensor(key):
 start,end=h[key]['data_offsets'];start+=8+header_size;end+=8+header_size
 size=end-start
 req_url=url+f'?download=true&parameter_audit_full_tensor_offset={start}'
 digest=hashlib.sha256();done=0;t=time.time()
 with requests.get(req_url,headers={'Range':f'bytes={start}-{end-1}'},stream=True,timeout=60) as q:
  q.raise_for_status();assert q.status_code==206
  assert q.headers['Content-Range'].startswith(f'bytes {start}-')
  for chunk in q.iter_content(1024*1024):
   done+=len(chunk);assert done<=size;digest.update(chunk)
 assert done==size
 result={'key':key,'sha256':digest.hexdigest(),'bytes':size,'seconds':time.time()-t}
 print(json.dumps(result),flush=True)
 return result
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 results=list(pool.map(digest_tensor,('language_model.lm_head.weight','language_model.model.embed_tokens.weight')))
assert results[0]['sha256']==results[1]['sha256'],'Checkpoint embedding and output weights differ'
(p/'glm_embedding_equality.json').write_text(json.dumps({'repo_id':r['id'],'revision':r['sha'],'weights_sha256':next(s['lfs']['sha256'] for s in r['siblings'] if s['rfilename']=='model.safetensors'),'fully_equal':True,'method':'Full SHA256 of both distinct serialized tensor byte ranges; streaming hashes only, no tensor files retained','results':results},indent=2)+'\n')
