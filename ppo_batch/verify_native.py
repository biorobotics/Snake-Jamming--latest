"""Compare the portable adapter to archived full native trajectories."""
import gc,json
import numpy as np,mujoco as mj,torch
from .runtime import *
from .evaluate import policy,capture
from .native_env import NativeSceneEnv

def main():
 if mj.__version__!='3.3.7':raise RuntimeError('Run in requirements-native.txt environment')
 torch.set_num_threads(1);model=policy(INITIAL_CHECKPOINT);rows=[]
 for family in ['wrap','penetration','anchor']:
  folder=PACKAGE/'reference'/family;scene=read(folder/'scene.json');env=NativeSceneEnv(scene)
  try:
   trace,metric=capture(env,model);reference=np.load(folder/'trajectory.npz')['samples'];np.testing.assert_allclose(trace,reference,rtol=1e-9,atol=1e-9)
   old=read(folder/'metrics.json');assert metric['success']==old['success'] and metric['status']==old['status'];rows.append(dict(family=family,samples=len(trace),maximum_full_trace_difference=float(abs(trace-reference).max()),success=metric['success']))
  finally:env.close();del env;gc.collect()
 result=dict(passed=True,checkpoint_sha256=sha(INITIAL_CHECKPOINT),cases=rows,all_actual_q_dq_commands_torques_marker_velocity_reward_compared=True,utc=utc());dump(ROOT/'NATIVE_PORT_PARITY.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
