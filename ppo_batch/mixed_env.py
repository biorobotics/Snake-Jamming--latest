from .batch_env import BatchSnakeVec,torch,np
class MixedBatch(BatchSnakeVec):
 def __init__(self,scenes,N,device):
  super().__init__('mixed',scenes,N,device,backend='mjlab')
  z=lambda *shape:torch.zeros(shape,device=device)
  self.g_centers=z(N,2,2);self.g_normals=z(N,2,2);self.g_tangents=z(N,2,2)
  self.g_halfgaps=z(N,2);self.g_halfdepths=z(N,2);self.g_counts=z(N).long();self.g_k=z(N).long()
  self.c_center=z(N,2);self.c_axis=z(N,2);self.c_lateral=z(N,2);self.c_half=z(N);self.c_usable=z(N);self.c_target=z(N)
  self.has_cavity=z(N).bool();self.c_entered=z(N).bool();self._last_gate_counts=np.zeros(N,int)
  self.visit_counts=np.zeros((N,len(scenes)),np.int64)
 def _reset_ids(self,ids,forced=None):
  super()._reset_ids(ids,forced)
  for i in ids:
   s=self.scenes[self.scene_index[i]];gates=s.get('gates',[]);assert len(gates)<=2
   self.visit_counts[i,self.scene_index[i]]+=1
   self.g_counts[i]=len(gates);self.g_k[i]=0;self.c_entered[i]=False;self.has_cavity[i]='corridor' in s
   for k,g in enumerate(gates):
    self.g_centers[i,k]=self.tensor(g['center']);self.g_normals[i,k]=self.tensor(g['normal']);self.g_tangents[i,k]=self.tensor(g['tangent']);self.g_halfgaps[i,k]=g['width_m']/2;self.g_halfdepths[i,k]=g.get('depth_m',0.)/2
   if 'corridor' in s:
    c=s['corridor'];self.c_center[i]=self.tensor(c['entry_center']);self.c_axis[i]=self.tensor(c['axis']);self.c_lateral[i]=self.tensor(c['lateral']);self.c_half[i]=c['gap_m']/2;self.c_usable[i]=c['usable_depth_m'];self.c_target[i]=c['goal_depth_m']
 def _task_ready(self,before,after):
  # Match the established CPU MixedTracker's <=1mm subsegments, including
  # ordered multi-gate crossings and retreat/side-entry rejection.
  sizes=torch.ceil(torch.linalg.vector_norm(after-before,dim=-1)/.001).clamp_min(1).long();prev=before
  for j in range(1,int(sizes.max())+1):
   cur=before+(after-before)*(torch.minimum(torch.full_like(sizes,j),sizes)/sizes)[:,None];live=j<=sizes
   ids=torch.arange(self.N,device=self.device);k=self.g_k.clamp_max(1);valid=live&(self.g_k<self.g_counts)
   center=self.g_centers[ids,k];normal=self.g_normals[ids,k];tangent=self.g_tangents[ids,k];h=self.g_halfdepths[ids,k];half=self.g_halfgaps[ids,k]
   z0=((prev-center)*normal).sum(-1);z1=((cur-center)*normal).sum(-1);l0=((prev-center)*tangent).sum(-1);l1=((cur-center)*tangent).sum(-1);den=z1-z0;forward=den>0;safe=torch.where(forward,den,torch.ones_like(den))
   invalid=valid&self.entered&(((z1>=-h)&(z1<=h)&(l1.abs()>half+1e-9))|(z1<-h-1e-9));self.entered&=~invalid;self.centered&=~invalid
   def crossing(z):return valid&forward&(z0<=z)&(z1>z)&((l0+(l1-l0)*(z-z0)/safe).abs()<=half+1e-9)
   enter=crossing(-h);self.entered|=enter;self.centered&=~enter
   self.centered|=self.entered&crossing(torch.zeros_like(h));finish=self.entered&self.centered&crossing(h);self.g_k+=finish.long();self.entered&=~finish;self.centered&=~finish
   c0=prev-self.c_center;c1=cur-self.c_center;d0=(c0*self.c_axis).sum(-1);d1=(c1*self.c_axis).sum(-1);a0=(c0*self.c_lateral).sum(-1);a1=(c1*self.c_lateral).sum(-1);dd=d1-d0;f=dd>0;safe=torch.where(f,dd,torch.ones_like(dd))
   self.c_entered|=live&self.has_cavity&(d0<=0)&(d1>0)&f&((a0+(a1-a0)*(-d0)/safe).abs()<=self.c_half+1e-10)
   self.c_entered&=~(live&((d1<0)|(d1>self.c_usable)|(a1.abs()>self.c_half+1e-10)))
   prev=cur
  depth=((after-self.c_center)*self.c_axis).sum(-1);lat=((after-self.c_center)*self.c_lateral).sum(-1)
  cavity=self.c_entered&(depth>=.03)&(depth>=self.c_target-.02)&(depth<=self.c_usable)&(lat.abs()<self.c_half)
  self._last_gate_counts=self.g_k.cpu().numpy().copy()
  return (self.g_k==self.g_counts)&(~self.has_cavity|cavity)
