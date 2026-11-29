import numpy as np
import torch
from features import SceneFeatures
class CaptureData(SceneFeatures):
 def frame(self,t):
  f=super().frame(t);self.captured[t]=f;return f

class ZeroModel:
 def __call__(self,tensors):
  nv,na=tensors['pair'].shape[:2]
  return torch.zeros((nv,na+1),dtype=torch.float32)
