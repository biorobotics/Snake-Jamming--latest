"""PPO1.2-batch: MJWarp dynamics, GPU geometry/reward/RNE, SB3 VecEnv.

Explicit migration variant: noslip=0 and MULTICCD disabled, margins retained.
CPU MuJoCo remains the independent strict evaluator. No anchoring/slip model.
"""
from .runtime import *
import numpy as np,torch,mujoco as mj,mujoco_warp as mw,warp as wp,gymnasium as gym
from scipy.spatial import ConvexHull
from stable_baselines3.common.vec_env import VecEnv

def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def closest_polygons(rv,ov):
 """Exact disjoint convex-polygon closest points, including overlap handling."""
 a=rv[:,:,None,:,None,:];b=ov[:,None,:,None,:,:]
 er=(torch.roll(rv,-1,dims=2)-rv)[:,:,None,:,None,:]
 eo=(torch.roll(ov,-1,dims=2)-ov)[:,None,:,None,:,:]
 to=((a-b)*eo).sum(-1)/eo.square().sum(-1).clamp_min(1e-15)
 por=b+to.clamp(0,1)[...,None]*eo
 tr=((b-a)*er).sum(-1)/er.square().sum(-1).clamp_min(1e-15)
 pro=a+tr.clamp(0,1)[...,None]*er
 d1=(a-por).square().sum(-1);d2=(b-pro).square().sum(-1)
 shape=d1.shape;flat1=d1.flatten(-2);flat2=d2.flatten(-2)
 m1,k1=flat1.min(-1);m2,k2=flat2.min(-1);first=m1<=m2
 def pick(points,k):
  pts=points.expand(*shape,2).flatten(-3,-2)
  return torch.gather(pts,-2,k[...,None,None].expand(*k.shape,1,2)).squeeze(-2)
 rp=torch.where(first[...,None],pick(a,k1),pick(pro,k2));op=torch.where(first[...,None],pick(por,k1),pick(b,k2))
 # Segment crossings plus containment cover intersecting convex polygons.
 den=cross2(er,eo);nonparallel=den.abs()>1e-12;safe=torch.where(nonparallel,den,torch.ones_like(den))
 t=cross2(b-a,eo)/safe;u=cross2(b-a,er)/safe
 edge_hit=(nonparallel&(t>=0)&(t<=1)&(u>=0)&(u<=1)).any(-1).any(-1)
 a_in=(cross2(eo,a-b)>=-1e-9).all(-1).any(-1)
 b_in=(cross2(er,b-a)>=-1e-9).all(-2).any(-1)
 overlap=edge_hit|a_in|b_in
 gap=torch.minimum(m1,m2).clamp_min(0).sqrt();gap=torch.where(overlap,torch.zeros_like(gap),gap)
 normal=(rp-op)/gap.clamp_min(1e-12)[...,None]
 return gap,rp,normal

def load_model(folder):
 import xml.etree.ElementTree as ET
 root=ET.parse(folder/'model.xml').getroot()
 for parent in root.iter():
  for child in list(parent):
   if child.tag=='camera':parent.remove(child)
 m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),{'ReU_Mesh.STL':(folder/'ReU_Mesh.STL').read_bytes()})
 m.opt.noslip_iterations=0
 if hasattr(mj.mjtDisableBit,'mjDSBL_MULTICCD'):m.opt.disableflags=int(m.opt.disableflags)|int(mj.mjtDisableBit.mjDSBL_MULTICCD)
 else:m.opt.enableflags=int(m.opt.enableflags)&~int(mj.mjtEnableBit.mjENBL_MULTICCD)
 return m

class BatchSnakeVec(VecEnv):
 def __init__(self,family,scenes,num_envs=64,device='cuda:1',seed=2026,compiled_geometry=False,backend='warp'):
  wp.init();wp.set_device(device);self.family=family;self.scenes=scenes;self.device=device;self.N=num_envs
  self.meta=read(MODEL_DIR/family/'ENVIRONMENT.json');self.cfg=self.meta['cfg'];self.spec=self.meta['spec']
  self.m=load_model(MODEL_DIR/family);self.model_variant='PPO1.2-batch_noslip0_MULTICCDoff_margin_retained'
  assert self.m.nq==self.m.nv==self.m.nu==6 and sorted(self.meta['q_indices'])==list(range(6)) and sorted(self.meta['v_indices'])==list(range(6))
  assert np.allclose(self.m.opt.gravity,0) and self.spec['reward']['action']==0 and self.spec['reward']['smoothness']==.0005
  fields=['geom_pos','geom_quat','geom_size','geom_rbound','geom_aabb']
  self.sim=None;self.backend=backend
  if backend=='mjlab':
   from mjlab.sim import Simulation,SimulationCfg
   cfg=SimulationCfg(nconmax=128,njmax=256)
   # Mjlab defaults include Earth gravity. Preserve all compiled model options.
   cfg.mujoco.apply=lambda model:None
   self.sim=Simulation(num_envs,cfg,model=self.m,device=device);self.sim.expand_model_fields(fields)
   self.wm=self.sim.wp_model;self.wd=self.sim.wp_data
  else:self.wm=mw.put_model(self.m,batch_sizes={x:num_envs for x in fields});self.wd=mw.make_data(self.m,nworld=num_envs,nconmax=128,njmax=256)
  self.views={x:wp.to_torch(getattr(self.wd,x)) for x in ['qpos','qvel','qacc','qacc_warmstart','ctrl','time','geom_xpos','geom_xmat','site_xpos','xanchor','xaxis','actuator_force','qfrc_passive','qfrc_bias']}
  self.model_views={x:wp.to_torch(getattr(self.wm,x)) for x in fields}
  self.cviews={x:wp.to_torch(getattr(self.wd.contact,x)) for x in ['worldid','geom','dist']};self.nacon=wp.to_torch(self.wd.nacon)
  self.robot=torch.tensor(self.meta['robot_geoms'],device=device,dtype=torch.long);self.mods=torch.tensor(self.meta['modules'],device=device,dtype=torch.long)
  self.obsids=torch.tensor(self.meta['obstacle_geoms'],device=device,dtype=torch.long);self.O=len(self.obsids)
  assert self.O==(5 if family=='mixed' else (1 if family=='wrap' else 2))
  def tensor(v,dtype=torch.float32):return torch.as_tensor(v,device=device,dtype=dtype)
  self.tensor=tensor;self.bounds=tensor(self.meta['bounds']);self.jscale=tensor(self.meta['joint_scale']);self.limits=tensor(self.meta['actuator_limits'])
  self.qids=tensor(self.meta['q_indices'],dtype=torch.long);self.vids=tensor(self.meta['v_indices'],dtype=torch.long)
  self.goal=torch.zeros((num_envs,2),device=device);self.previous=torch.zeros((num_envs,6),device=device);self.min_distance=torch.full((num_envs,),1e9,device=device)
  self.actual=torch.zeros((num_envs,6),device=device)
  self.steps=torch.zeros(num_envs,device=device,dtype=torch.long);self.any_contact=torch.zeros(num_envs,device=device,dtype=torch.bool)
  self.entered=torch.zeros_like(self.any_contact);self.centered=torch.zeros_like(self.any_contact);self.crossed=torch.zeros_like(self.any_contact)
  self.boxes=torch.zeros((num_envs,self.O,5),device=device);self.observation_features=torch.zeros((num_envs,56),device=device)
  self.gcenter=torch.zeros_like(self.goal);self.gnormal=torch.zeros_like(self.goal);self.gtangent=torch.zeros_like(self.goal)
  self.gap=torch.ones(num_envs,device=device);self.gdepth=torch.zeros(num_envs,device=device);self.usable=torch.ones(num_envs,device=device);self.target_depth=torch.zeros(num_envs,device=device)
  self.scene_index=np.zeros(num_envs,dtype=int);self.rngs=[np.random.default_rng(seed+i) for i in range(num_envs)]
  self.pool_limits=np.full(num_envs,len(scenes),dtype=int)
  self.reset_mask=torch.zeros(num_envs,device=device,dtype=torch.bool);self.reset_wp=wp.from_torch(self.reset_mask,dtype=wp.bool)
  self._prepare_hulls()
  self.geometry_fn=torch.compile(closest_polygons,dynamic=False,fullgraph=True) if compiled_geometry else closest_polygons
  self.compiled_geometry=compiled_geometry;self.ready=False;self.graph=None;self.step_graph=None;self.forward_graph=None;self.kin_graph=None;self.rne_graph=None
  super().__init__(num_envs,gym.spaces.Box(-1,1,(97,),np.float32),gym.spaces.Box(-1,1,(6,),np.float32))
 def _prepare_hulls(self):
  d=mj.MjData(self.m);mj.mj_forward(self.m,d);r0=d.geom_xmat[self.meta['robot_geoms']].reshape(-1,3,3);polys=[]
  for g,R in zip(self.meta['robot_geoms'],r0):
   mesh=self.m.geom_dataid[g];v=self.m.mesh_vert[self.m.mesh_vertadr[mesh]:self.m.mesh_vertadr[mesh]+self.m.mesh_vertnum[mesh]].astype(float)
   world=v@R.T;xy=world[:,[2,0]]*np.array([-1,1]);h=xy[ConvexHull(xy).vertices];polys.append(np.c_[h[:,1],np.zeros(len(h)),-h[:,0]])
  V=max(map(len,polys));verts=np.stack([np.concatenate([p,np.repeat(p[-1:],V-len(p),axis=0)]) for p in polys])
  self.hull=self.tensor(verts);self.r0T=self.tensor(np.transpose(r0,(0,2,1)))
  ancestor=np.zeros((len(polys),6),bool)
  for i,g in enumerate(self.meta['robot_geoms']):
   b=int(self.m.geom_bodyid[g]);parents=set()
   while b:parents.add(b);b=int(self.m.body_parentid[b])
   ancestor[i]=np.isin(self.m.jnt_bodyid,list(parents))
  self.ancestor=self.tensor(ancestor)
 def _rv(self):
  rot=self.views['geom_xmat'][:,self.robot]@self.r0T
  verts=torch.einsum('nrij,rvj->nrvi',rot,self.hull)+self.views['geom_xpos'][:,self.robot,None,:]
  return torch.stack([-verts[...,2],verts[...,0]],-1)
 def _ov(self):
  local=self.tensor([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])[None,None]*self.boxes[:,:,None,2:4]
  c=self.boxes[:,:,4].cos();s=self.boxes[:,:,4].sin();rot=torch.stack([c,-s,s,c],-1).reshape(self.N,self.O,2,2)
  return torch.einsum('noij,novj->novi',rot,local)+self.boxes[:,:,None,:2]
 def _geometry(self):
  rv=self._rv();gap,rp,normal=self.geometry_fn(rv,self._ov())
  cl=gap.min(-1).values.clamp(0,self.cfg['clearance_scale_m']);clearance=torch.empty_like(cl);clearance[:,self.mods]=cl
  in_box=((rv[...,0]>=0)&(rv[...,0]<=1)&(rv[...,1]>=-.5)&(rv[...,1]<=.5)).all(-1).all(-1)
  return gap,rp,normal,clearance,in_box
 def _marker(self):
  p=self.views['site_xpos'][:,self.meta['marker_id']];return torch.stack([-p[:,2],p[:,0]],-1)
 def _observation(self,clearance):
  return torch.cat([self.views['qpos'][:,self.qids]/self.jscale,self.views['qvel'][:,self.vids]/self.cfg['velocity_scale_rad_s'],self.goal-self._marker(),self.actual/self.limits,self.observation_features,clearance/self.cfg['clearance_scale_m'],self.views['site_xpos'][:,self.meta['marker_id']],self.previous/self.jscale],-1).clamp(-1,1)
 def _cost(self,gap,rp,normal):
  anchors=self.views['xanchor'];a=torch.stack([-anchors[...,2],anchors[...,0]],-1)
  rel=rp[:,:,:,None,:]-a[:,None,None,:,:]
  jvel=torch.stack([rel[...,1],-rel[...,0]],-1)*self.views['xaxis'][:,None,None,:,1,None]
  vel=(jvel*self.views['qvel'][:,None,None,:,None]*self.ancestor[None,:,None,:,None]).sum(-2)
  closing=(-(vel*normal).sum(-1)).clamp_min(0)
  w=((.030-gap)/.025).clamp(0,1).square();valid=(gap>1e-9)&(gap<.030)
  return .16*(w*(closing/.15).square()*valid).sum((-1,-2))
 def _contacts(self):
  wid=self.cviews['worldid'].long();geoms=self.cviews['geom'].long();dist=self.cviews['dist']
  assert int(self.nacon[0])<=wid.numel(),'Contact buffer overflow; refusing missed collisions'
  valid=(torch.arange(wid.numel(),device=self.device)<self.nacon[0])&(dist<=self.cfg['contact_clearance_m']+1e-10)&(wid>=0)&(wid<self.N)
  obs=((geoms[:,:,None]==self.obsids).any(-1)).any(-1)
  counts=torch.zeros((self.N,2),device=self.device)
  idx=wid.clamp(0,self.N-1)
  counts[:,0].scatter_add_(0,idx,(valid&obs).float());counts[:,1].scatter_add_(0,idx,(valid&~obs).float())
  return counts>0
 def _run(self,kind):
  graph=getattr(self,kind+'_graph')
  if graph is not None:wp.capture_launch(graph);return
  {'step':mw.step,'forward':mw.forward,'kin':mw.kinematics,'rne':lambda m,d:mw.rne(m,d,True)}[kind](self.wm,self.wd)
 def _graphs(self):
  for kind in ['step','forward','kin','rne']:
   self._run(kind);wp.synchronize_device(self.device)
   with wp.ScopedCapture(device=self.device) as cap:self._run(kind)
   setattr(self,kind+'_graph',cap.graph)
 def _reset_ids(self,ids,forced=None):
  if not len(ids):return
  chosen=[]
  for i in ids:
   k=int(self.rngs[i].integers(int(self.pool_limits[i]))) if forced is None else (forced[i] if isinstance(forced,(list,np.ndarray)) else forced)
   self.rngs[i].integers(2**31-1);chosen.append(self.scenes[k]);self.scene_index[i]=k
  ix=torch.as_tensor(ids,device=self.device,dtype=torch.long)
  arr=np.zeros((len(ids),self.O,5));arr[:,:,:2]=20.;arr[:,:,2:4]=.001
  obarr=arr.copy();valid=np.zeros((len(ids),self.O),bool)
  for k,s in enumerate(chosen):
   boxes=np.array([[*o['center'],o['length'],o['width'],o['yaw']] for o in s['obstacles']]);count=len(boxes);assert count<=self.O
   arr[k,:count]=boxes;obarr[k,:count]=s.get('observation_boxes',boxes);valid[k,:count]=True
  self.boxes[ix]=self.tensor(arr);self.goal[ix]=self.tensor([s['goal'] for s in chosen])
  b=self.tensor(arr);features=torch.zeros((len(ids),8,7),device=self.device)
  # Long-wall policies receive the exact bounded observation proxy, while
  # physical collision walls retain their full length beyond the sandbox.
  ob=self.tensor(obarr)
  features[:,:self.O]=torch.stack([2*ob[:,:,0]-1,2*ob[:,:,1],ob[:,:,2],ob[:,:,3],ob[:,:,4].sin(),ob[:,:,4].cos(),torch.ones_like(ob[:,:,0])],-1)
  features[:,:self.O]*=self.tensor(valid)[:,:,None];self.observation_features[ix]=features.flatten(1)
  for j,g in enumerate(self.obsids.tolist()):
   self.model_views['geom_pos'][ix,g,0]=b[:,j,1];self.model_views['geom_pos'][ix,g,2]=-b[:,j,0]
   self.model_views['geom_quat'][ix,g]=torch.stack([(b[:,j,4]/2).cos(),torch.zeros(len(ids),device=self.device),-(b[:,j,4]/2).sin(),torch.zeros(len(ids),device=self.device)],-1)
   size=torch.stack([b[:,j,3]/2,torch.full((len(ids),),.11,device=self.device),b[:,j,2]/2],-1)
   self.model_views['geom_size'][ix,g]=size;self.model_views['geom_aabb'][ix,g,0]=0;self.model_views['geom_aabb'][ix,g,1]=size;self.model_views['geom_rbound'][ix,g]=torch.linalg.vector_norm(size,dim=-1)
  self.reset_mask.zero_();self.reset_mask[ix]=1;mw.reset_data(self.wm,self.wd,reset=self.reset_wp)
  # MJWarp intentionally skips world-body static geoms in kinematics. Model
  # DR alone does NOT refresh their Data poses; update both cached arrays.
  # Without this, observations describe the new gate but physics keeps the
  # gate used when make_data ran. Test every randomized position/yaw.
  for j,g in enumerate(self.obsids.tolist()):
   self.views['geom_xpos'][ix,g]=self.model_views['geom_pos'][ix,g]
   c=b[:,j,4].cos();s=b[:,j,4].sin();zero=torch.zeros_like(c);one=torch.ones_like(c)
   self.views['geom_xmat'][ix,g]=torch.stack([c,zero,-s,zero,one,zero,s,zero,c],-1).reshape(-1,3,3)
  q=self.tensor([s['initial_q'] for s in chosen]);self.views['qpos'][ix[:,None],self.qids[None,:]]=q;self.views['qvel'][ix]=0;self.views['ctrl'][ix]=q;self.previous[ix]=q
  self.steps[ix]=0;self.actual[ix]=0;self.any_contact[ix]=False;self.entered[ix]=False;self.centered[ix]=False;self.crossed[ix]=False
  if self.family not in ('wrap','mixed'):
   gates=[s['gates'][0] for s in chosen];self.gcenter[ix]=self.tensor([g['center'] for g in gates]);self.gnormal[ix]=self.tensor([g['normal'] for g in gates]);self.gtangent[ix]=self.tensor([g['tangent'] for g in gates]);self.gap[ix]=self.tensor([g['width_m'] for g in gates])
   if self.family=='penetration':self.gdepth[ix]=self.tensor([g['depth_m']/2 for g in gates])
   else:self.usable[ix]=self.tensor([s['corridor']['usable_depth_m'] for s in chosen]);self.target_depth[ix]=self.tensor([s['corridor']['goal_depth_m'] for s in chosen])
  self._run('forward');self.min_distance[ix]=torch.linalg.vector_norm(self._marker()[ix]-self.goal[ix],dim=-1)
 @torch.no_grad()
 def reset(self):
  for i,s in enumerate(self._seeds):
   if s is not None:self.rngs[i]=np.random.default_rng(s)
  self._reset_seeds();self._reset_options();self._reset_ids(list(range(self.N)))
  if not self.ready:self._graphs();self.ready=True;self._reset_ids(list(range(self.N)))
  cl=self._geometry()[3];return self._observation(cl).cpu().numpy()
 def _task_ready(self,before,after):
  if self.family=='wrap':return torch.ones(self.N,device=self.device,dtype=torch.bool)
  p0=before-self.gcenter;p1=after-self.gcenter;z0=(p0*self.gnormal).sum(-1);z1=(p1*self.gnormal).sum(-1);l0=(p0*self.gtangent).sum(-1);l1=(p1*self.gtangent).sum(-1)
  den=z1-z0;forward=den>1e-12;safe=torch.where(forward,den,torch.ones_like(den))
  def crossing(z):return (z0<=z)&(z1>z)&forward&((l0+(l1-l0)*(z-z0)/safe).abs()<=self.gap/2+1e-9)
  if self.family=='anchor':
   self.entered|=crossing(torch.zeros_like(z0));self.entered&=(z1>=0)&(z1<=self.usable)&(l1.abs()<=self.gap/2+1e-10)
   return self.entered&(z1>=.03)&(z1>=self.target_depth-.02)&(l1.abs()<self.gap/2)
  near=crossing(-self.gdepth);self.entered|=near;self.centered=torch.where(near,False,self.centered);self.centered|=self.entered&crossing(torch.zeros_like(z0));self.crossed|=self.entered&self.centered&crossing(self.gdepth)
  invalid=(z1< -self.gdepth-1e-9)|((z1.abs()<=self.gdepth)&(l1.abs()>self.gap/2+1e-9));self.entered&=~invalid;self.centered&=~invalid
  return self.crossed
 def step_async(self,actions):self.actions=actions
 @torch.no_grad()
 def step_wait(self):
  cost=self._cost(*self._geometry()[:3]);before=self._marker().clone();distance0=torch.linalg.vector_norm(before-self.goal,dim=-1);velocity0=self.views['qvel'].clone()
  requested=self.bounds[:,0]+.5*(self.tensor(self.actions).clamp(-1,1)+1)*(self.bounds[:,1]-self.bounds[:,0])
  q=self.views['qpos'][:,self.qids];self.views['ctrl'].copy_(torch.clamp(q+(requested-q).clamp(-.05,.05),self.bounds[:,0],self.bounds[:,1]));self.steps+=1
  active=torch.ones(self.N,device=self.device,dtype=torch.bool);took=torch.zeros(self.N,device=self.device);obstacle=torch.zeros_like(active);self_collision=torch.zeros_like(active);joint=torch.zeros_like(active);out=torch.zeros_like(active)
  for _ in range(10):
   oldq=self.views['qpos'].clone();oldv=self.views['qvel'].clone();oldt=self.views['time'].clone();self._run('step')
   # Legacy observation samples actuator_force after the last mj_step, before
   # the final mj_forward. Keep that sampling instant exactly.
   self.actual.copy_(torch.where(active[:,None],self.views['actuator_force'],self.actual))
   for name,old in [('qpos',oldq),('qvel',oldv)]:self.views[name].copy_(torch.where(active[:,None],self.views[name],old))
   self.views['time'].copy_(torch.where(active,self.views['time'],oldt));took+=active.float()
   contacts=self._contacts();obstacle|=active&contacts[:,0];self_collision|=active&contacts[:,1]
   joint|=active&((self.views['qpos'][:,self.qids]<self.bounds[:,0]-1e-9)|(self.views['qpos'][:,self.qids]>self.bounds[:,1]+1e-9)).any(-1)
   self._run('kin');rv=self._rv();in_box=((rv[...,0]>=0)&(rv[...,0]<=1)&(rv[...,1]>=-.5)&(rv[...,1]<=.5)).all(-1).all(-1);out|=active&~in_box
   active&=~(self_collision|joint|out|(obstacle if self.family=='anchor' else torch.zeros_like(obstacle)))
  self._run('forward');final=self._contacts();obstacle|=final[:,0];self_collision|=final[:,1]
  accel=(self.views['qvel']-velocity0)/(took.clamp_min(1)*.002)[:,None];saveacc=self.views['qacc'].clone();self.views['qacc'].copy_(accel);self._run('rne');tau=(self.views['qfrc_bias']-self.views['qfrc_passive'])[:,self.vids].clone();self.views['qacc'].copy_(saveacc)
  torque=(tau.abs()>2+1e-9).any(-1);finite=torch.isfinite(self.views['qpos']).all(-1)&torch.isfinite(self.views['qvel']).all(-1)&torch.isfinite(tau).all(-1)
  gap,rp,norm,clearance,in_box=self._geometry();out|=~in_box;after=self._marker();distance=torch.linalg.vector_norm(after-self.goal,dim=-1);ready=self._task_ready(before,after)
  self.any_contact|=obstacle|self_collision;failure=obstacle|self_collision|joint|out|torque|~finite;success=(distance<.02)&ready&~failure&~self.any_contact;timeout=(self.steps>=1500)&~failure&~success
  progress=24*(distance0-distance);smooth=-.0005*(requested-self.previous).square().sum(-1)
  safety_fail=(joint|out|torque|~finite)&~self_collision
  if self.family=='anchor':safety_fail&=~obstacle
  safety=-8*safety_fail.float();collision=-8*self_collision.float();bonus=8*success.float()
  components=torch.stack([progress,bonus,torch.zeros_like(progress),smooth,collision,safety,torch.zeros_like(progress),-cost],-1)
  components=torch.where(finite[:,None],components,torch.zeros_like(components));components[:,5]=torch.where(finite,components[:,5],torch.full_like(safety,-8))
  reward=components.sum(-1);self.previous.copy_(requested);self.min_distance=torch.minimum(self.min_distance,distance)
  obs=self._observation(clearance).cpu().numpy();rw=reward.cpu().numpy();fl=torch.stack([obstacle,self_collision,joint,out,torque,success,timeout,~finite],-1).cpu().numpy();comp=components.cpu().numpy();dist=distance.cpu().numpy();mins=self.min_distance.cpu().numpy();tt=(self.steps*.02).cpu().numpy();torques=tau.cpu().numpy();cmd=requested.cpu().numpy()
  done=failure|success|timeout;dones=done.cpu().numpy();ready_cpu=ready.cpu().numpy();infos=[];names=['progress','success','action','smoothness','collision','safety','terminal_speed','approach_velocity'];statuses=['collision','self_collision','joint_limit','out_of_bounds','torque_limit','success','timeout','numerical_failure']
  for i in range(self.N):
   flags=dict(zip(statuses,map(bool,fl[i])));status=next((k for k in statuses if flags[k]),'running')
   info=dict(status=status,is_success=bool(fl[i,5]),strict_penetration_success=bool(fl[i,5]),scene_id=self.scenes[self.scene_index[i]]['id'],collision=bool(fl[i,0] or fl[i,1]),distance_m=float(dist[i]),minimum_distance_m=float(mins[i]),elapsed_sim_s=float(tt[i]),reward_components=dict(zip(names,map(float,comp[i]))),termination_flags=flags,estimated_torque=torques[i],desired_q_rad=cmd[i],gates_completed=int(self._last_gate_counts[i]) if self.family=='mixed' else int(ready_cpu[i]),m1_speed_m_s=float(torch.linalg.vector_norm(after[i]-before[i])/.02),endpoint_speed_is_success_criterion=False)
   info['TimeLimit.truncated']=bool(fl[i,6]);infos.append(info)
  ids=np.flatnonzero(dones).tolist()
  for i in ids:infos[i]['terminal_observation']=obs[i].copy()
  if ids:
   self._reset_ids(ids);newobs=self._observation(self._geometry()[3]).cpu().numpy();obs[ids]=newobs[ids]
  return obs,rw,dones,infos
 def close(self):pass
 def get_attr(self,name,indices=None):
  return [None if name=='render_mode' else getattr(self,name,None) for _ in self._get_indices(indices)]
 def set_attr(self,name,value,indices=None):setattr(self,name,value)
 def env_method(self,name,*args,indices=None,**kwargs):return [getattr(self,name)(*args,**kwargs) for _ in self._get_indices(indices)]
 def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
