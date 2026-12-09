"""Entrance tracking and exact sandbox-equivalent rectangular observations."""
import numpy as np
LOW=np.array([0.,-.5]);HIGH=np.array([1.,.5])
def polygon(o):
 t=np.array([np.cos(o['yaw']),np.sin(o['yaw'])]);n=np.array([-t[1],t[0]]);c=np.array(o['center'])
 return np.array([c+u*t*o['length']/2+v*n*o['width']/2 for u,v in [(-1,-1),(1,-1),(1,1),(-1,1)]])
def clip_to_box(points):
 p=list(np.asarray(points,float))
 for axis,bound,sign in [(0,LOW[0],1),(0,HIGH[0],-1),(1,LOW[1],1),(1,HIGH[1],-1)]:
  output=[]
  if not p:break
  prev=p[-1];prev_in=sign*(prev[axis]-bound)>=-1e-12
  for current in p:
   current_in=sign*(current[axis]-bound)>=-1e-12
   if current_in!=prev_in:
    u=(bound-prev[axis])/(current[axis]-prev[axis]);output.append(prev+u*(current-prev))
   if current_in:output.append(current)
   prev=current;prev_in=current_in
  p=output
 return np.asarray(p)
def observation_proxy(o):
 axis=np.array([np.cos(o['yaw']),np.sin(o['yaw'])]);entry=np.array(o['center'])-axis*o['length']/2
 visible=clip_to_box(polygon(o));assert len(visible)>=3
 length=min(o['length'],float(np.max((visible-entry)@axis))+1e-9)
 assert 0.<length<=1.
 center=entry+axis*length/2
 assert np.all(center>=LOW) and np.all(center<=HIGH)
 return [*center.tolist(),length,o['width'],o['yaw']]
def ray_exit(entry,axis):
 e=np.asarray(entry);a=np.asarray(axis)
 return min((HIGH[k]-e[k])/a[k] if a[k]>0 else (LOW[k]-e[k])/a[k] for k in range(2) if abs(a[k])>1e-12)

class EntryTracker:
 def __init__(self,scene,point):
  self.s=scene['corridor'];self.previous=np.asarray(point).copy();self.entered=False;self.entry_count=0;self.k=0
 def coordinates(self,p):
  rel=np.asarray(p)-self.s['entry_center'];return float(rel@self.s['axis']),float(rel@self.s['lateral'])
 def update(self,point):
  a=self.previous;b=np.asarray(point);steps=max(1,int(np.ceil(np.linalg.norm(b-a)/.001)));prev=a
  for j in range(1,steps+1):
   cur=a+(b-a)*j/steps;s0,l0=self.coordinates(prev);s1,l1=self.coordinates(cur)
   if s0<=0<s1 and s1>s0:
    lateral=l0+(l1-l0)*(-s0)/(s1-s0)
    if abs(lateral)<=self.s['gap_m']/2+1e-10:self.entered=True;self.entry_count+=1
   if s1<0 or s1>self.s['usable_depth_m'] or abs(l1)>self.s['gap_m']/2+1e-10:self.entered=False
   prev=cur
  self.previous=b.copy();self.k=int(self.entered)
 def ready(self,point):
  depth,lateral=self.coordinates(point)
  return bool(self.entered and depth>=.03 and depth>=self.s['goal_depth_m']-.02 and depth<=self.s['usable_depth_m'] and abs(lateral)<self.s['gap_m']/2)

def unit_checks():
 scene=dict(corridor=dict(entry_center=[0.,0.],axis=[0.,1.],lateral=[1.,0.],gap_m=.10,usable_depth_m=.30,goal_depth_m=.15))
 cases=[('front_entry',[[0,-.05],[0,.15]],True),('outside_bypass',[[.10,-.05],[.10,.15]],False),('far_end_entry',[[0,.4],[0,.15]],False),('shallow_only',[[0,-.05],[0,.01]],False),('enter_then_back_out',[[0,-.05],[0,.15],[0,-.02]],False)]
 for name,path,expected in cases:
  tracker=EntryTracker(scene,path[0])
  for p in path[1:]:tracker.update(p)
  assert tracker.ready(path[-1])==expected,name
 # Proxy rectangles must have exactly the same occupied region inside the box.
 rng=np.random.default_rng(20261124);grid=rng.uniform(LOW,HIGH,(5000,2))
 for angle in np.deg2rad([55,75,90,110,125]):
  axis=np.array([np.cos(angle),np.sin(angle)]);entry=np.array([.45,.15]);o=dict(center=(entry+axis*.7).tolist(),length=1.4,width=.02,yaw=float(angle));proxy=observation_proxy(o)
  def inside(center,length,width):
   rel=grid-center;n=np.array([-axis[1],axis[0]]);return (np.abs(rel@axis)<=length/2)&(np.abs(rel@n)<=width/2)
  np.testing.assert_array_equal(inside(np.array(o['center']),o['length'],o['width']),inside(np.array(proxy[:2]),proxy[2],proxy[3]))
 return dict(entrance_cases=[x[0] for x in cases],long_wall_observation_equivalent_inside_box=True)
if __name__=='__main__':print(unit_checks())
