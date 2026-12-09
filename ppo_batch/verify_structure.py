"""Portable asset/dataset checks, without CUDA or native simulation imports."""
import json,collections,hashlib
from .runtime import *

def physical(s):return hashlib.sha256(json.dumps(dict(q=s['initial_q'],goal=s['goal'],obstacles=s['obstacles']),sort_keys=True).encode()).hexdigest()
def main():
 manifest=read(PACKAGE/'FILE_SHA256.json')
 for name,expected_hash in manifest.items():assert sha(REPO_ROOT/name)==expected_hash,name
 expected=read(PACKAGE/'PROVENANCE.json')['original_ppo12_checkpoint_sha256'];assert sha(INITIAL_CHECKPOINT)==expected
 data={name:read(DATA_DIR/(name+'.json')) for name in ['train8000','test2000','validation500','test500','validation100','single_task300']}
 for name,count in [('train8000',8000),('test2000',2000),('validation500',500),('test500',500),('validation100',100),('single_task300',300)]:assert len(data[name])==count
 hashes={name:{physical(s) for s in scenes} for name,scenes in data.items()}
 assert len(hashes['train8000'])==8000 and not hashes['train8000']&hashes['test2000'] and not hashes['train8000']&hashes['validation500']
 assert hashes['test500']<=hashes['test2000'] and hashes['validation100']<=hashes['validation500']
 assert not hashes['single_task300']&hashes['train8000']
 counts=collections.Counter((s['family'],s['difficulty']) for s in data['single_task300'])
 for family in ['wrap','penetration','anchor']:
  assert [counts[(family,k)] for k in ['I','II','III']]==[34,33,33]
 for family in ['wrap','penetration','anchor','mixed']:
  folder=MODEL_DIR/family;assert all((folder/name).is_file() for name in ['model.xml','ReU_Mesh.STL','ENVIRONMENT.json'])
 result=dict(passed=True,verified_asset_data_files=len(manifest),checkpoint_sha256=expected,counts={k:len(v) for k,v in data.items()},train_test_disjoint=True,single_task_levels=dict(I=34,II=33,III=33),utc=utc());dump(ROOT/'STRUCTURE_VERIFICATION.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
