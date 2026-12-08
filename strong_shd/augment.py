import torch

class CleanAugment:
    def __init__(self,seed,warp=True):self.generator=torch.Generator().manual_seed(seed+7717);self.warp=warp
    def __call__(self,x):
        b,t,c=x.shape;g=self.generator;offset=torch.randint(-12,13,(b,1,1),generator=g)
        index=torch.arange(c).view(1,1,-1)-offset
        shifted=x.gather(2,index.clamp(0,c-1).expand(b,t,c))*((index>=0)&(index<c))
        scales=.85+.3*torch.rand((b,1),generator=g);delays=torch.randint(-3,4,(b,1),generator=g)
        if not self.warp:return shifted
        dest=(torch.arange(t).view(1,-1)*scales+delays).round().long();valid=(dest>=0)&(dest<t)
        result=torch.zeros_like(x);result.scatter_add_(1,dest.clamp(0,t-1).unsqueeze(-1).expand_as(x),shifted*valid.unsqueeze(-1))
        return result

