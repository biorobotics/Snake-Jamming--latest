"""Strict native MuJoCo evaluation; same q/dq finite-difference RNE and policy."""
from pathlib import Path
import argparse,time,gc,collections
import numpy as np,mujoco as mj,torch
from .runtime import *
from .native_env import NativeSceneEnv
from .neural import PPO,DummyVecEnv,SpaceOnly

def policy(path):
 if Path(path).suffix=='.pth':
  hp=PROTOCOL['ppo'].copy();hp.pop('workers');model=PPO('MlpPolicy',DummyVecEnv([SpaceOnly]),device='cpu',verbose=0,**hp)
  model.policy.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 else:model=PPO.load(path,device='cpu')
 model.policy.set_training_mode(False);return model

def capture(env,model):
 obs,_=env.reset(seed=85000);trace=[];components=collections.defaultdict(float);ever=False;peak_ne=peak_actual=0.;joint_safe=True;minimum=1e9;inference=0.
 def sample(reward=0.):return np.r_[env.d.time,env.q,env.dq,env.command,env.d.ctrl,env.actual_torque,env.estimated_torque,env.marker,env.m1_velocity(),np.linalg.norm(env.marker-env.goal),reward]
 trace.append(sample())
 for k in range(1500):
  tick=time.perf_counter();action=model.predict(obs,deterministic=True)[0];inference+=time.perf_counter()-tick;obs,r,term,trunc,info=env.step(action)
  for key,value in info['reward_components'].items():components[key]+=float(value)
  assert abs(r-sum(info['reward_components'].values()))<1e-7
  ever|=bool(info.get('collision') or info['termination_flags'].get('collision') or info['termination_flags'].get('self_collision'))
  peak_ne=max(peak_ne,float(abs(env.estimated_torque).max()));peak_actual=max(peak_actual,float(abs(env.actual_torque).max()));joint_safe&=bool(np.all(env.q>=env.bounds[:,0]-1e-9) and np.all(env.q<=env.bounds[:,1]+1e-9))
  minimum=min(minimum,float(np.linalg.norm(env.marker-env.goal)));trace.append(sample(r))
  if term or trunc:break
 success=bool(info.get('strict_mixed_success') and not ever and joint_safe and peak_ne<=2+1e-9 and peak_actual<=2+1e-9)
 return np.asarray(trace),dict(success=success,status=info['status'],collision=ever,episode_steps=k+1,duration_s=float(env.d.time),reward_components=dict(components),final_goal_distance_m=float(np.linalg.norm(env.marker-env.goal)),minimum_goal_distance_m=minimum,peak_ne_torque_nm=peak_ne,peak_actual_torque_nm=peak_actual,joint_safe=joint_safe,gates_completed=env.tracker.k,gates_required=len(env.scene['gates']),endpoint_speed_is_success_criterion=False,inference_s=inference,mujoco_version=mj.__version__)

def main():
 p=argparse.ArgumentParser();p.add_argument('--maps',type=Path,default=DATA_DIR/'test500.json.gz');p.add_argument('--checkpoint',type=Path,default=INITIAL_CHECKPOINT);p.add_argument('--output',type=Path,default=ROOT/'native_evaluation');p.add_argument('--limit',type=int);a=p.parse_args()
 if mj.__version__!='3.3.7':raise RuntimeError('Use the separate requirements-native.txt environment (MuJoCo 3.3.7).')
 torch.set_num_threads(1);model=policy(a.checkpoint);scenes=read(a.maps);scenes=[scenes] if isinstance(scenes,dict) else scenes
 if a.limit:scenes=scenes[:a.limit]
 rows=[]
 for scene in scenes:
  out=a.output/scene['id'];out.mkdir(parents=True,exist_ok=True);env=NativeSceneEnv(scene)
  try:
   trace,metric=capture(env,model);metric.update(scene_id=scene['id'],family=scene.get('family'),difficulty=scene.get('difficulty'),checkpoint_sha256=sha(a.checkpoint));np.savez_compressed(out/'trajectory.npz',samples=trace,goal=env.goal);dump(out/'metrics.json',metric);rows.append(metric)
  finally:env.close();del env;gc.collect()
 dump(a.output/'SUMMARY.json',dict(maps=len(rows),successes=sum(r['success'] for r in rows),success_rate=sum(r['success'] for r in rows)/max(1,len(rows)),maps_file_sha256=sha(a.maps),limit=a.limit,terminal_speed_is_success_criterion=False,utc=utc()))

if __name__=='__main__':main()
