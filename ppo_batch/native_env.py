"""Portable adapter around the unchanged archived native robot/control code."""
from copy import deepcopy
import sys,os,json,math
import numpy as np
import mujoco as mj
import xml.etree.ElementTree as ET
from .runtime import REPO_ROOT,MODEL_DIR,read
STABLE=REPO_ROOT/'ppo_reaching/ppo12_stable'
sys.path.insert(0,str(STABLE))
import bootstrap
from reaching_env import ReachingEnv,base_observation
import snake_env
from trajectory import REWARD_NAMES
from closing_speed import ClosingSpeed
from . import gate_geometry as cg
from .exact_geometry_cpu import attach,query
COLORS={'block':'.36 .48 .61 1','cylinder':'.72 .44 .24 1','parallelogram':'.48 .39 .66 1','trapezoid':'.27 .57 .48 1'}
OBSTACLE_MASK=__import__('collision').OBSTACLE_MASK
def config():
 c=deepcopy(read(MODEL_DIR/'mixed/ENVIRONMENT.json')['spec'])
 c['allow_obstacle_contact']=False
 return c
def polygon(shape,resolution=32):
 typ=shape['kind'];length,width=shape['length'],shape['width'];theta=shape['yaw']
 if typ=='cylinder':
  a=np.linspace(0,2*np.pi,resolution,endpoint=False);local=np.c_[np.cos(a),np.sin(a)]*shape['radius']
 elif typ=='parallelogram':
  s=shape['shear'];local=np.array([[-length/2-s/2,-width/2],[length/2-s/2,-width/2],[length/2+s/2,width/2],[-length/2+s/2,width/2]])
 elif typ=='trapezoid':
  top=shape['top_ratio']*length;local=np.array([[-length/2,-width/2],[length/2,-width/2],[top/2,width/2],[-top/2,width/2]])
 else:local=np.array([[-length/2,-width/2],[length/2,-width/2],[length/2,width/2],[-length/2,width/2]])
 R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
 return local@R.T+np.array(shape['center'])
def proxy(shape):
 length=shape['length']+(abs(shape['shear']) if shape['kind']=='parallelogram' else 0.)
 return [*shape['center'],length,shape['width'],shape['yaw']]
def block(center,length,width,yaw=0.):return dict(kind='block',center=list(map(float,center)),length=float(length),width=float(width),yaw=float(yaw))

class SceneEnv(ReachingEnv):
 def __init__(self,scene):
  self.scene=scene
  c=config();c.update(initial_q_rad=scene['initial_q'],target_witness_rad=scene['target_witness'])
  super().__init__(c,'B_single')
 @property
 def reward_names(self):return (*REWARD_NAMES,'reward_obstacle_clearance')
 @property
 def obstacle_clearance(self):return float(np.min(self.link_clearance))
 def task(self):
  return tuple(tuple(proxy(s)) for s in self.scene['obstacles']),np.asarray(self.scene['initial_q']),np.asarray(self.scene['goal']),None
 def build_sim(self,boxes):
  if not boxes:return super().build_sim(boxes)
  shapes=self.scene['obstacles'];assert len(shapes)==len(boxes)<=8
  old_template=self.template;root=ET.fromstring(old_template)
  for i,s in enumerate(shapes):
   if s['kind'] not in ['parallelogram','trapezoid']:continue
   points=polygon(s)-np.asarray(s['center']);verts=[]
   for y in [-.11,.11]:verts.extend([[float(T),y,float(-L)] for L,T in points])
   ET.SubElement(root.find('asset'),'mesh',name=f'robust_polygon_{i}',vertex=' '.join(map(str,np.ravel(verts))))
  self.template=ET.tostring(root)
  original=snake_env.make_obstacle
  def make(world,index,box,height,margin):
   s=shapes[index]
   common=dict(name=f'rl_obstacle_{index}',pos=f"{s['center'][1]} {height} {-s['center'][0]}",contype=str(OBSTACLE_MASK),conaffinity='0',margin=str(margin),rgba=COLORS[s['kind']])
   if s['kind']=='block':
    original(world,index,box,height,margin);world.find(f"geom[@name='rl_obstacle_{index}']").set('rgba',COLORS[s['kind']])
   elif s['kind']=='cylinder':ET.SubElement(world,'geom',type='cylinder',size=f"{s['radius']} .11",euler='-1.570796326794897 0 0',**common)
   else:ET.SubElement(world,'geom',type='mesh',mesh=f'robust_polygon_{index}',**common)
  try:
   snake_env.make_obstacle=make
   return super().build_sim(boxes)
  finally:snake_env.make_obstacle=original;self.template=old_template
 def step(self,action):
  obs,reward,terminated,truncated,info=super().step(action)
  info['obstacle_clearance_m']=self.obstacle_clearance
  info['reward_components']['reward_obstacle_clearance']=0.
  return obs,reward,terminated,truncated,info

class MixedTracker:
 def __init__(self,s,p):
  self.s=s;self.previous=np.asarray(p).copy();self.k=0;self.entered=False;self.centered=False
  self.cavity=cg.EntryTracker(s,p) if 'corridor' in s else None
 def update(self,p):
  a=self.previous;b=np.asarray(p);steps=max(1,int(np.ceil(np.linalg.norm(b-a)/.001)));prev=a
  for j in range(1,steps+1):
   cur=a+(b-a)*j/steps
   if self.k>=len(self.s['gates']):break
   g=self.s['gates'][self.k];c=np.asarray(g['center']);n=np.asarray(g['normal']);t=np.asarray(g['tangent']);half=g['width_m']/2;h=g.get('depth_m',0.)/2
   z0=float((prev-c)@n);z1=float((cur-c)@n);l1=float((cur-c)@t)
   def at(z):return float(((1-(z-z0)/(z1-z0))*prev+(z-z0)/(z1-z0)*cur-c)@t)
   if self.entered and ((-h<=z1<=h and abs(l1)>half+1e-9) or z1<-h-1e-9):self.entered=self.centered=False
   if z1>z0:
    if z0<=-h<z1 and abs(at(-h))<=half+1e-9:self.entered=True;self.centered=False
    if self.entered and z0<=0<z1 and abs(at(0))<=half+1e-9:self.centered=True
    if self.entered and self.centered and z0<=h<z1 and abs(at(h))<=half+1e-9:self.k+=1;self.entered=self.centered=False
   prev=cur
  self.previous=b.copy()
  if self.cavity:self.cavity.update(p)
 def ready(self,p):return bool(self.k==len(self.s['gates']) and (self.cavity is None or self.cavity.ready(p)))

class MixedEnv(SceneEnv):
 def __init__(self,s):
  self.observation_boxes=tuple(tuple(x) for x in s['observation_boxes']);super().__init__(s);self.cfg['allow_obstacle_contact']=False;self.spec['allow_obstacle_contact']=False
  self.cfg['max_steps']=self.spec['max_steps']=1500;self.use_boxes(tuple(proxy(o) for o in s['obstacles']))
  self.set_state(self.fixture['target_witness_q_rad']);error=np.max(np.abs(self.marker-s['goal']))
  if error>5e-11:
   from scipy.optimize import least_squares
   q=np.asarray(self.fixture['target_witness_q_rad']).copy()
   def residual(v):self.set_state(v);return self.marker-s['goal']
   r=least_squares(residual,q,bounds=(self.bounds[:,0]+1e-10,self.bounds[:,1]-1e-10),ftol=1e-14,xtol=1e-14,gtol=1e-14,max_nfev=60);assert np.max(np.abs(residual(r.x)))<5e-11 and np.linalg.norm(r.x-q)<1e-6 and self.geometric_failure() is None
   self.fixture['target_witness_q_rad']=r.x.copy()
  self.closing_speed=ClosingSpeed(self.m,self.spec['closing_speed'])
 @property
 def reward_names(self):return (*super().reward_names,'approach_velocity')
 def augment(self,observation):
  real=self.boxes
  try:self.boxes=self.observation_boxes;obs=base_observation(self,self.link_clearance)
  finally:self.boxes=real
  return super().augment(obs)
 def reset(self,**kwargs):
  obs,info=super().reset(**kwargs);self.tracker=MixedTracker(self.scene,self.marker);self.any_contact=False;return obs,info
 def step(self,a):
  cost=self.closing_speed.cost(self);obs,r,t,tr,info=super().step(a);f=info['termination_flags'];comp=info['reward_components'];contact=bool(info.get('collision') or f.get('collision') or f.get('self_collision'))
  refund=self.spec['reward']['obstacle_contact_cost_per_s']*info['obstacle_contact_s'] if 'obstacle_contact_s' in info else self.spec['reward']['collision']*int(bool(f.get('collision')) and not f.get('self_collision'))
  comp['collision']+=refund;comp['approach_velocity']=-cost;r+=refund-cost
  self.tracker.update(self.marker);self.any_contact|=contact;ready=self.tracker.ready(self.marker)
  if contact:
   r-=comp['success'];comp['success']=0.;info['is_success']=False;f['success']=False;t=True;tr=False;info['status']='self_collision' if f.get('self_collision') else 'collision'
  elif info.get('is_success') and not ready:
   r-=comp['success'];comp['success']=0.;info['is_success']=False;f['success']=False;t=False;tr=bool(f.get('timeout'));info['status']='timeout' if tr else 'running'
  info.update(strict_mixed_success=bool(info.get('is_success') and ready and not self.any_contact),gates_completed=self.tracker.k)
  assert abs(r-sum(comp.values()))<1e-8
  return obs,float(r),t,tr,info

class NativeSceneEnv(MixedEnv):
 def __init__(self,scene):
  scene=deepcopy(scene);scene.setdefault('gates',[])
  scene.setdefault('observation_boxes',[proxy(o) for o in scene['obstacles']])
  super().__init__(scene)
  bootstrap.verify_assets()
 def reset(self,**kwargs):
  _,info=super().reset(**kwargs);attach(self);self.link_clearance=query(self)[0]
  return self.augment(base_observation(self,self.link_clearance)),info
 def m1_velocity(self):
  spatial=np.zeros(6);mj.mj_objectVelocity(self.m,self.d,mj.mjtObj.mjOBJ_SITE,self.marker_id,spatial,0)
  return spatial[3:].copy()
