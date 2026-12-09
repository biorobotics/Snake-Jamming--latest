from .runtime import *
import argparse,time,math,collections,numpy as np,torch,warp as wp
from .neural import *
from .mixed_env import MixedBatch
from stable_baselines3.common.logger import configure
p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:1');p.add_argument('--smoke',action='store_true');p.add_argument('--phase',type=int,default=1);p.add_argument('--shard',type=int,default=0);a=p.parse_args()
torch.set_num_threads(1)
group=jobs(a.phase,a.shard);group=group[:2] if a.smoke else group;G=len(group);N=G*4;budget=4096 if a.smoke else PROTOCOL['timesteps_each'];stage=ROOT/('smoke_training' if a.smoke else 'arms');stage.mkdir(exist_ok=True)
state_dir=ROOT/('smoke_groups' if a.smoke else 'groups')/f'phase{a.phase}_shard{a.shard}';state_dir.mkdir(parents=True,exist_ok=True)
hp=PROTOCOL['ppo'].copy();hp.pop('workers');models=[];rngs=[];gaussians=[];before=[];episodes=np.zeros(G,int);ep=[dict(n=0,r=0.,c=collections.defaultdict(float),minimum=1e9) for _ in range(N)]
manifest=read(state_dir/'GROUP_CHECKPOINT.json') if (state_dir/'GROUP_CHECKPOINT.json').exists() else None
for j in group:
 out=stage/j['id'];out.mkdir(exist_ok=True);dummy=DummyVecEnv([SpaceOnly]*4)
 if manifest:m=PPO.load(out/'checkpoints'/f"step_{manifest['step']:09d}.zip",env=dummy,device=a.device)
 else:
  m=PPO('MlpPolicy',dummy,seed=j['seed'],device=a.device,verbose=0,**hp);teacher=PPO.load(INITIAL_CHECKPOINT,device='cpu');m.policy.load_state_dict(teacher.policy.state_dict());del teacher;m.set_random_seed(j['seed']);assert not m.policy.optimizer.state
 assert m.n_steps==256 and m.n_envs==4 and m.batch_size==256 and m.n_epochs==8 and not m.use_sde
 m.set_logger(configure(str(out/'ppo_logs'/utc().replace(':','_')),['csv']));models.append(m);rngs.append(np.random.get_state());gaussians.append(torch.Generator(device=a.device).manual_seed(j['seed']));before.append(torch.nn.utils.parameters_to_vector(m.policy.parameters()).detach().clone())
 dump(out/'config.json',dict(**j,protocol=PROTOCOL,initial_checkpoint_sha256=sha(INITIAL_CHECKPOINT),dataset=read(DATA_DIR/'dataset_frozen.json'),resumed_from=manifest,fresh_optimizer=not bool(manifest),utc=utc()))
 if manifest:
  path=out/'episodes.csv'
  if path.exists():
   with path.open() as f:old=list(csv.DictReader(f))
   kept=[r for r in old if int(r['step'])<=manifest['step']];path.unlink();append(path,kept);episodes[len(models)-1]=max((int(r['episode']) for r in kept),default=0)
if manifest:
 state=torch.load(state_dir/manifest.get('rng_file','rng_checkpoint.pt'),map_location='cpu',weights_only=False)
 assert state['step']==manifest['step']
 rngs=state['numpy']
 for gen,value in zip(gaussians,state['gaussian']):gen.set_state(value)
scenes=read(DATA_DIR/'train8000.json');vec=MixedBatch(scenes,N,a.device);vec.pool_limits=np.repeat([j['maps'] for j in group],4);vec.rngs=[np.random.default_rng(j['seed']+i) for j in group for i in range(4)]
if manifest and (state_dir/manifest.get('visits_file','visits.npz')).exists():vec.visit_counts[:]=np.load(state_dir/manifest.get('visits_file','visits.npz'))['counts']
began=time.perf_counter();obs=vec.reset().reshape(G,4,97);episode_starts=np.ones((G,4),bool);w=stack(models)
with torch.no_grad():
 mean,value=infer(torch.as_tensor(obs,device=a.device),w)
 for g,m in enumerate(models):
  ref=m.policy(torch.as_tensor(obs[g],device=a.device),deterministic=True);torch.testing.assert_close(mean[g],ref[0],atol=2e-6,rtol=2e-6);torch.testing.assert_close(value[g],ref[1].flatten(),atol=2e-6,rtol=2e-6)
setup=time.perf_counter()-began;initial=models[0].num_timesteps;chunks=[];start=time.perf_counter()
keys=['progress','success','action','smoothness','collision','safety','terminal_speed','approach_velocity']
for rollout in range((budget-initial)//1024):
 tick=time.perf_counter()
 for m in models:m.rollout_buffer.reset();m.policy.set_training_mode(False)
 for t in range(256):
  with torch.no_grad():
   means,values=infer(torch.as_tensor(obs,device=a.device),w);noise=torch.stack([torch.randn((4,6),generator=gen,device=a.device) for gen in gaussians]);logstd=w['log_std'][:,None,:];actions=means+noise*logstd.exp();logp=(-.5*(noise.square()+2*logstd+math.log(2*math.pi))).sum(-1);ac=actions.cpu().numpy();vc=values.cpu();lc=logp.cpu()
  newobs,reward,done,infos=vec.step(np.clip(ac.reshape(N,6),-1,1));newobs=newobs.reshape(G,4,97);reward=reward.reshape(G,4);done=done.reshape(G,4);terminal=np.zeros((G,4,97),np.float32);timeout=np.zeros((G,4),bool)
  for i,info in enumerate(infos):
   g,b=divmod(i,4);z=ep[i];z['n']+=1;z['r']+=float(reward[g,b]);z['minimum']=min(z['minimum'],info['distance_m'])
   for k in keys:z['c'][k]+=info['reward_components'].get(k,0.)
   if done[g,b]:
    assert z['c']['action']==0 and z['c']['terminal_speed']==0,'Original PPO1.2 reward altered'
    episodes[g]+=1;append(stage/group[g]['id']/'episodes.csv',[dict(episode=int(episodes[g]),step=models[g].num_timesteps+4,scene_id=info['scene_id'],return_raw=z['r'],length=z['n'],success=info['is_success'],status=info['status'],minimum_goal_distance_m=z['minimum'],m1_final_speed_m_s=info['m1_speed_m_s'],**{'reward_'+k:z['c'][k] for k in keys})]);ep[i]=dict(n=0,r=0.,c=collections.defaultdict(float),minimum=1e9)
   if info.get('TimeLimit.truncated'):terminal[g,b]=info['terminal_observation'];timeout[g,b]=True
  if timeout.any():
   with torch.no_grad():tv=infer(torch.as_tensor(terminal,device=a.device),w)[1].cpu().numpy()
   reward=reward+PROTOCOL['ppo']['gamma']*tv*timeout
  for g,m in enumerate(models):m.rollout_buffer.add(obs[g],ac[g],reward[g],episode_starts[g],vc[g],lc[g]);m.num_timesteps+=4
  obs=newobs;episode_starts=done
 with torch.no_grad():last_values=infer(torch.as_tensor(obs,device=a.device),w)[1].cpu()
 for g,m in enumerate(models):
  m.rollout_buffer.compute_returns_and_advantage(last_values[g],done[g]);m._current_progress_remaining=1-m.num_timesteps/budget;np.random.set_state(rngs[g]);m.train();rngs[g]=np.random.get_state();m.logger.dump(m.num_timesteps)
 w=stack(models);wp.synchronize_device(a.device);chunks.append(time.perf_counter()-tick);step=models[0].num_timesteps
 if step%PROTOCOL['checkpoint_interval']==0 and not a.smoke:
  for j,m in zip(group,models):out=stage/j['id']/'checkpoints';out.mkdir(exist_ok=True);m.save(out/f'step_{step:09d}.zip')
  visits_file=f'visits_{step:09d}.npz';rng_file=f'rng_{step:09d}.pt';np.savez_compressed(state_dir/visits_file,counts=vec.visit_counts)
  torch.save(dict(step=step,numpy=rngs,gaussian=[g.get_state() for g in gaussians]),state_dir/rng_file);dump(state_dir/'GROUP_CHECKPOINT.json',dict(step=step,rng_file=rng_file,visits_file=visits_file,resume_note='optimizer and action/minibatch RNG restored; environments reset on resume',utc=utc()))
 dump(state_dir/'PROGRESS.json',dict(state='training',steps_per_policy=step,budget_each=budget,policies=G,worlds=N,aggregate_steps=G*step,aggregate_steps_s=G*(step-initial)/(time.perf_counter()-start),episodes=episodes.tolist(),distinct_maps=[int((vec.visit_counts[4*g:4*g+4].sum(0)>0).sum()) for g in range(G)],job_ids=[j['id'] for j in group],utc=utc()))
for g,(j,m) in enumerate(zip(group,models)):
 out=stage/j['id'];np.savez_compressed(out/'map_visits.npz',scene_ids=np.array([s['id'] for s in scenes]),counts=vec.visit_counts[4*g:4*g+4].sum(0));m.save(out/'final.zip');torch.save({k:v.detach().cpu() for k,v in m.policy.state_dict().items()},out/'policy_state.pth');delta=float(torch.linalg.vector_norm(torch.nn.utils.parameters_to_vector(m.policy.parameters()).detach()-before[g]));assert delta>0 or initial==budget
 dump(out/'TRAINING_COMPLETE.json',dict(steps=m.num_timesteps,episodes=int(episodes[g]),parameter_delta_l2=delta,maps=j['maps'],percent=j['percent'],seed=j['seed'],distinct_maps_visited=int((vec.visit_counts[4*g:4*g+4].sum(0)>0).sum()),checkpoint_sha256=sha(out/'final.zip'),cpu_portable_state_sha256=sha(out/'policy_state.pth'),utc=utc()))
dump(state_dir/'COMPLETE.json',dict(policies=G,steps_each=budget,setup_compile_s=setup,wall_s=time.perf_counter()-start,aggregate_steps_s=G*(budget-initial)/(time.perf_counter()-start),utc=utc()));vec.close()
