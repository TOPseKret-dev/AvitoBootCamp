"""Two list teachers: member-wise utilities and event-conditioned choice."""
import math
import torch
from torch import nn
from torch.nn import functional as F

# Adapted from Avito ML Cup scripts/tabm_ranker_180.py, experiment 180.
class BatchEnsembleLinear(nn.Module):
    """One weight matrix with trainable per-member input, output and bias factors."""

    def __init__(self, in_features, out_features, members, first_fields=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.r = nn.Parameter(torch.ones(members, in_features))
        self.s = nn.Parameter(torch.ones(members, out_features))
        self.bias = nn.Parameter(torch.empty(members, out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(in_features)
        with torch.no_grad():
            bias = torch.empty(out_features).uniform_(-bound, bound)
            self.bias.copy_(bias.expand_as(self.bias))
            if first_fields is not None:
                # The coordinates of one feature start with the same member sign.
                signs = torch.empty(members, first_fields).bernoulli_(.5).mul_(2).sub_(1)
                self.r.copy_(signs.repeat_interleave(in_features // first_fields, dim=-1))

    def forward(self, x):
        projected = F.linear(x * self.r.to(x.dtype), self.weight)
        return projected * self.s.to(projected.dtype) + self.bias.to(projected.dtype)



class Ensemble(nn.Module):
    def __init__(self,width,members=3):
        super().__init__()
        self.body=nn.Sequential(BatchEnsembleLinear(width,128,members,width),
            nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.15),
            BatchEnsembleLinear(128,96,members),nn.LayerNorm(96),nn.SiLU(),
            nn.Dropout(.10),BatchEnsembleLinear(96,1,members))

    def forward(self,x):
        return self.body(x[:,None,:]).squeeze(-1).float()


class Intent(nn.Module):
    """Shared path encoder. Two gates pool links to distinct past events.

    The null link competes with genuine paths, including when none exist.
    No user, item or position labels enter the network.
    """
    def __init__(self,width):
        super().__init__()
        self.link=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,18))
        self.context=nn.Sequential(nn.Linear(width-48,128),nn.LayerNorm(128),
                                   nn.SiLU(),nn.Dropout(.12),nn.Linear(128,96),nn.SiLU())
        self.preference=nn.Linear(96,32)
        self.combine=nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.SiLU(),
                                   nn.Dropout(.1),nn.Linear(96,5))

    def forward(self,x,mask):
        state=self.context(x[:,:-48])
        v=self.link(x[:,-48:].reshape(-1,4,12))
        hidden=v[:,:,:16]
        gates=(hidden@self.preference(state).view(-1,16,2))*.25+v[:,:,16:]
        gates=gates.float().masked_fill(~mask[:,:,None],-1e4)
        w=F.pad(gates,(0,0,0,1)).softmax(dim=1)
        z=(w[:,:4].transpose(1,2).to(hidden.dtype) @ hidden).flatten(1)
        scores=self.combine(torch.cat([state,z],1)).float()
        return scores,w


class Duo(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.tab=Ensemble(width)
        self.seq=Intent(width)

    def forward(self,x,mask):
        a=self.tab(x)
        b,w=self.seq(x,mask)
        return a,b,w


def list_loss(logits,q,n,y,weights):
    # q is local and contiguous. Clamp only extreme logits for numerical safety.
    logits=logits.clamp(-25,25)
    normalizer=logits.new_zeros(n,logits.shape[1])
    normalizer.index_add_(0,q,logits.exp()*weights[:,None])
    return (y*(normalizer[q].clamp_min(1e-20).log()-logits)).sum(dim=0)/n


def loss(a,b,q,n,y,weights):
    # Contact utility per member, then fast/return/save/single auxiliary tasks.
    primary=list_loss(a,q,n,y[:,:1],weights).mean()
    aux=list_loss(b,q,n,y,weights)
    return primary+aux@aux.new_tensor([1.,.30,.10,.20,.30])


def outputs(a,b,w,q,n):
    """Aligned statistics only. Never concatenate arbitrary hidden axes across fits."""
    out={'tab':a.mean(1),'intent':b[:,0],'fast':b[:,1],'view':b[:,2],
         'favorite':b[:,3],'single':b[:,4],'dispersion':a.std(1),
         'null_gate':w[:,4].mean(1),'gate_peak':w[:,:4].amax(1).mean(1),
         'gate_entropy':-(w*w.clamp_min(1e-8).log()).sum(1).mean(1)}
    scores=torch.stack(list(out.values())[:6],1)
    mx=scores.new_full((n,6),-1e6)
    mx.scatter_reduce_(0,q[:,None].expand_as(scores),scores,reduce='amax')
    delta=scores-mx[q]
    alpha=delta.exp()
    total=mx.new_zeros(mx.shape).index_add_(0,q,alpha)
    logp=delta-total[q].log()
    for j,k in enumerate(list(out)[:6]):
        out[k+'_margin']=delta[:,j]
        out[k+'_logp']=logp[:,j]
    out['disagreement']=logp[:,0]-logp[:,1]
    out['delay']=logp[:,1]-logp[:,2]
    out['interest']=logp[:,1]-logp[:,3]
    out['breadth']=logp[:,1]-logp[:,5]
    return list(out),torch.stack(list(out.values()),dim=1)
