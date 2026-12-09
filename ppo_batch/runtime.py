"""Repository-relative paths and immutable protocol; no lab-machine imports."""
from pathlib import Path
import os,sys,json,gzip,hashlib,datetime,csv
PACKAGE=Path(__file__).resolve().parent
REPO_ROOT=PACKAGE.parent
ROOT=Path(os.environ.get('SNAKE_BATCH_OUT',REPO_ROOT/'results/batch')).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
MODEL_DIR=PACKAGE/'models'
DATA_DIR=Path(os.environ.get('SNAKE_BATCH_DATA',PACKAGE/'data')).resolve()
INITIAL_CHECKPOINT=Path(os.environ.get('SNAKE_BATCH_CHECKPOINT',REPO_ROOT/'ppo_reaching/ppo12_stable/checkpoints/ppo12_stable.zip')).resolve()

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def resolve(path):
 path=Path(path)
 return path if path.exists() else path.with_suffix(path.suffix+'.gz')
def read(path):
 path=resolve(path)
 if path.suffix=='.gz':
  with gzip.open(path,'rt') as f:return json.load(f)
 return json.loads(path.read_text())
def sha(path):
 h=hashlib.sha256()
 with resolve(path).open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def json_default(v):
 if hasattr(v,'tolist'):return v.tolist()
 if isinstance(v,Path):return str(v)
 raise TypeError(type(v).__name__)
def dump(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 with tmp.open('w') as f:json.dump(value,f,indent=2,allow_nan=False,default=json_default);f.flush();os.fsync(f.fileno())
 tmp.replace(path)
def append(path,rows):
 if not rows:return
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fresh=not path.exists()
 with path.open('a',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]))
  if fresh:writer.writeheader()
  writer.writerows(rows)
PROTOCOL=read(Path(os.environ.get('SNAKE_BATCH_CONFIG',PACKAGE/'config.json')))
os.environ['SNAKE_POLICY_VERSION']='PPO1.2'
def ident(percent,seed):return f'n{PROTOCOL["training_pool"]*percent//100:04d}_seed{seed}'
def jobs(phase=None,shard=None):
 rows=[dict(id=ident(p,s),percent=p,maps=PROTOCOL['training_pool']*p//100,seed=s,phase=i+1) for i,ps in enumerate(PROTOCOL['phases']) for p in ps for s in PROTOCOL['seeds']]
 if phase:rows=[j for j in rows if j['phase']==phase]
 if shard is not None:rows=[j for i,j in enumerate(rows) if i%2==shard]
 return rows
