import numpy as np,torch,gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
class SpaceOnly(gym.Env):
 observation_space=gym.spaces.Box(-1,1,(97,),np.float32);action_space=gym.spaces.Box(-1,1,(6,),np.float32)
 def reset(self,seed=None,options=None):super().reset(seed=seed);return np.zeros(97,np.float32),{}
 def step(self,action):return np.zeros(97,np.float32),0.,False,False,{}
def stack(models):
 names=['mlp_extractor.policy_net.0.weight','mlp_extractor.policy_net.0.bias','mlp_extractor.policy_net.2.weight','mlp_extractor.policy_net.2.bias','action_net.weight','action_net.bias','mlp_extractor.value_net.0.weight','mlp_extractor.value_net.0.bias','mlp_extractor.value_net.2.weight','mlp_extractor.value_net.2.bias','value_net.weight','value_net.bias','log_std']
 return {n:torch.stack([m.policy.state_dict()[n].detach() for m in models]) for n in names}
def infer(obs,w):
 def lin(x,weight,bias):return torch.einsum('gbi,goi->gbo',x,w[weight])+w[bias][:,None,:]
 h=torch.tanh(lin(obs,'mlp_extractor.policy_net.0.weight','mlp_extractor.policy_net.0.bias'));h=torch.tanh(lin(h,'mlp_extractor.policy_net.2.weight','mlp_extractor.policy_net.2.bias'));mean=lin(h,'action_net.weight','action_net.bias')
 h=torch.tanh(lin(obs,'mlp_extractor.value_net.0.weight','mlp_extractor.value_net.0.bias'));h=torch.tanh(lin(h,'mlp_extractor.value_net.2.weight','mlp_extractor.value_net.2.bias'));value=lin(h,'value_net.weight','value_net.bias').squeeze(-1)
 return mean,value
