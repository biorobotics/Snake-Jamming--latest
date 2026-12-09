"""Independent float64 CPU convex-distance oracle for planar mesh/box pairs.

Preserves feature meaning while avoiding zero-distance returns observed from
legacy mj_geomDistance at some positively separated configurations.
"""
import numpy as np,mujoco as mj
from scipy.spatial import ConvexHull

def polygon_distance(A,B):
 edges=np.concatenate([np.roll(A,-1,axis=0)-A,np.roll(B,-1,axis=0)-B]);axes=np.c_[-edges[:,1],edges[:,0]]
 pa=A@axes.T;pb=B@axes.T;separated=bool(np.any((pa.max(0)<pb.min(0)-1e-12)|(pb.max(0)<pa.min(0)-1e-12)))
 if not separated:return 0.,A[0],B[0]
 best=(float('inf'),None,None)
 for source,target,swap in [(A,B,False),(B,A,True)]:
  v=target;edge=np.roll(target,-1,axis=0)-v;delta=source[:,None,:]-v[None,:,:]
  t=np.clip((delta*edge[None,:,:]).sum(-1)/np.maximum((edge*edge).sum(-1)[None,:],1e-24),0,1)
  q=v[None,:,:]+t[:,:,None]*edge[None,:,:];dist=np.linalg.norm(source[:,None,:]-q,axis=-1);i,j=np.unravel_index(np.argmin(dist),dist.shape);d=float(dist[i,j])
  if d<best[0]-1e-12:best=(d,q[i,j].copy(),source[i].copy()) if swap else (d,source[i].copy(),q[i,j].copy())
 return best

def query(env):
 key=(id(env.geometry),float(env.d.time),env.d.qpos.tobytes(),env.d.qvel.tobytes(),tuple(map(tuple,env.boxes)))
 cache=getattr(env,'_batch_query_cache',None)
 if cache is not None and cache[0]==key:return cache[1]
 clearance=np.full(12,env.cfg['clearance_scale_m']);cost=0.
 jac=np.zeros((3,env.m.nv));plane=np.array([[0.,0.,-1.],[1.,0.,0.]])
 hulls=getattr(env.geometry,'_batch_hull_indices',{})
 for ri,g in enumerate(env.geometry.robot):
  center=env.d.geom_xpos[g]@plane.T;near=[]
  for box in env.boxes:
   L,T,length,width,angle=box;cs,sn=np.cos(angle),np.sin(angle);R=np.array([[cs,-sn],[sn,cs]]);local=(center-[L,T])@R
   lower=np.linalg.norm(np.maximum(np.abs(local)-[length/2,width/2],0))-env.geometry.robot_radii[ri]
   if lower<env.cfg['clearance_scale_m']:near.append(box)
  if not near:continue
  vertices=env.geometry.mesh_vertices[g]
  if g not in hulls:
   world=vertices@env.d.geom_xmat[g].reshape(3,3).T+env.d.geom_xpos[g];xy=world@plane.T;hulls[g]=ConvexHull(xy).vertices
  world=vertices[hulls[g]]@env.d.geom_xmat[g].reshape(3,3).T+env.d.geom_xpos[g];robot=world@plane.T
  for box in near:
   L,T,length,width,angle=box;c=np.array([L,T]);cs,sn=np.cos(angle),np.sin(angle);R=np.array([[cs,-sn],[sn,cs]])
   obstacle=np.array([[-length/2,-width/2],[length/2,-width/2],[length/2,width/2],[-length/2,width/2]])@R.T+c
   gap,p,o=polygon_distance(robot,obstacle);module=env.geometry.modules[ri];clearance[module]=min(clearance[module],gap)
   if 1e-9<gap<.03:
    normal=(p-o)/gap;point=np.array([p[1],env.d.geom_xpos[g,1],-p[0]]);mj.mj_jac(env.m,env.d,jac,None,point,int(env.m.geom_bodyid[g]));vel=plane@(jac@env.d.qvel)
    close=max(0.,-float(normal@vel));weight=np.clip((.03-gap)/.025,0,1)**2;cost+=weight*(close/.15)**2
 env.geometry._batch_hull_indices=hulls;result=(clearance,float(cost*.16));env._batch_query_cache=(key,result);return result

def attach(env):
 env.geometry.link_clearance=lambda cap:np.minimum(query(env)[0],cap)
 env.closing_speed.cost=lambda e:query(e)[1]
 return env

def patch_reset(cls):
 """Portable batch-checkpoint input on original CPU physics, including resets."""
 original=cls.reset
 def reset(self,**kwargs):
  _,info=original(self,**kwargs);attach(self);self.link_clearance=query(self)[0]
  from reaching_env import base_observation
  return self.augment(base_observation(self,self.link_clearance)),info
 cls.reset=reset
