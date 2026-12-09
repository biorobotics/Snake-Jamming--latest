"""Actual GPU physics + observation/reward/RNE, not a mock VecEnv benchmark."""
import argparse,time
import numpy as np,torch,warp as wp
from .runtime import *
from .batch_env import BatchSnakeVec
from .mixed_env import MixedBatch
from .neural import PPO

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',choices=['wrap','penetration','anchor','mixed'],default='mixed');p.add_argument('--device',default='cuda:0');p.add_argument('--worlds',type=int,default=8);p.add_argument('--steps',type=int,default=64);a=p.parse_args();torch.set_num_threads(1)
 if a.family=='mixed':scenes=read(DATA_DIR/'train8000.json')[:12];vec=MixedBatch(scenes,a.worlds,a.device)
 else:scenes=[s for s in read(DATA_DIR/'single_task300.json') if s['family']==a.family];vec=BatchSnakeVec(a.family,scenes,a.worlds,a.device,backend='mjlab')
 model=PPO.load(INITIAL_CHECKPOINT,device=a.device);obs=vec.reset();assert obs.shape==(a.worlds,97)
 for _ in range(8):obs,reward,done,info=vec.step(model.predict(obs,deterministic=True)[0])
 wp.synchronize_device(a.device);start=time.perf_counter();episodes=0
 for _ in range(a.steps):
  obs,reward,done,infos=vec.step(model.predict(obs,deterministic=True)[0]);assert np.isfinite(obs).all() and np.isfinite(reward).all();episodes+=int(done.sum())
  for r,info in zip(reward,infos):assert abs(float(r)-sum(info['reward_components'].values()))<1e-4
 wp.synchronize_device(a.device);wall=time.perf_counter()-start
 result=dict(passed=True,family=a.family,worlds=a.worlds,steps=a.steps,aggregate_transitions=a.worlds*a.steps,wall_s=wall,transitions_s=a.worlds*a.steps/wall,ended_episodes=episodes,includes='policy inference, real GPU dynamics, convex geometry, reward, limits, RNE; no PPO update',warmup_excluded=True,physics_variant=vec.model_variant,full_native_contact_parity=False,utc=utc());dump(ROOT/f'GPU_SMOKE_{a.family}.json',result);print(json.dumps(result,indent=2));vec.close()

if __name__=='__main__':main()
