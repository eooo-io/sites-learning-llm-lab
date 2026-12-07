"""Fit the two-block educational decoder. Run with NumPy from any directory."""
from pathlib import Path
import json
import numpy as np

rng = np.random.default_rng(104)
root = Path(__file__).resolve().parents[1]
animals = dict(dog="barks", puppy="barks", cat="purrs", kitten="purrs",
               bird="sings", robin="sings", cow="moos", calf="moos")
frames = ["the {} near the gate", "a {} by the window", "the {} in the garden",
          "the {} behind the fence", "a {} at the door", "the {}"]
lines = [(frame.format(animal) + " " + sound + " .").split()
         for animal, sound in animals.items() for frame in frames]
vocab = ["<unk>"] + sorted(set(w for line in lines for w in line))
batch, length, width, heads = len(lines), max(map(len, lines))-1, 8, 2
tokens = np.zeros((batch, length), dtype=int)
target = np.zeros_like(tokens)
for i, line in enumerate(lines):
    ids = [vocab.index(w) for w in line]
    tokens[i, :len(ids)-1], target[i, :len(ids)-1] = ids[:-1], ids[1:]
positions = np.arange(length)[:, None] / (10000 ** (np.arange(0,width,2) / width))
pos = np.zeros((length,width))
pos[:, ::2], pos[:, 1::2] = np.sin(positions), np.cos(positions)
params = {}
def matrix(name, a, b):
    params[name] = rng.normal(0, .35 / np.sqrt(a), (a,b))
matrix("embed",len(vocab),width)
for block in range(2):
    for name in ["q","k","v","o"]:
        matrix(str(block)+name,width,width)
    matrix(str(block)+"up",width,16)
    matrix(str(block)+"down",16,width)
matrix("readout",width,len(vocab)-1)
def norm(x):
    scale = np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)
    return x/scale, scale
def norm_back(g,z,scale):
    return (g-z*(g*z).mean(-1,keepdims=True))/scale
def softmax(x):
    v=np.exp(x-x.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)
def split(x):
    return x.reshape(batch,length,heads,width//heads).transpose(0,2,1,3)
def join(x):
    return x.transpose(0,2,1,3).reshape(batch,length,width)
def weight_grad(x,g):
    return x.reshape(-1,x.shape[-1]).T @ g.reshape(-1,g.shape[-1])

moment={k:np.zeros_like(v) for k,v in params.items()}
variance={k:np.zeros_like(v) for k,v in params.items()}
mask=np.triu(np.ones((length,length),dtype=bool),1)
valid=target>0
for step in range(1,501):
    x=params["embed"][tokens]+.25*pos
    tape=[]
    for i in range(2):
        prefix=str(i)
        qmat,kmat,vmat,omat,up,down=[params[prefix+n] for n in ("q","k","v","o","up","down")]
        z,scale=norm(x)
        q,k,v=[split(z @ mat) for mat in (qmat,kmat,vmat)]
        a=softmax(np.where(mask,-1e9,(q @ k.swapaxes(-1,-2))/2))
        mix=join(a @ v)
        y=x+mix @ omat
        z2,scale2=norm(y)
        act=np.maximum(0,z2 @ up)
        x=y+act @ down
        tape.append((z,scale,q,k,v,a,mix,z2,scale2,act))
    last,scale=norm(x)
    probs=softmax(last @ params["readout"])
    if step==500:
        print("Mean training loss:", -np.log(probs[valid,target[valid]-1]).mean())
    probs[valid,target[valid]-1]-=1
    probs*=valid[:,:,None]/valid.sum()
    grad={"readout":weight_grad(last,probs)}
    dx=norm_back(probs @ params["readout"].T,last,scale)
    for i in reversed(range(2)):
        z,scale,q,k,v,a,mix,z2,scale2,act=tape[i]
        prefix=str(i)
        grad[prefix+"down"]=weight_grad(act,dx)
        da=(dx @ params[prefix+"down"].T)*(act>0)
        grad[prefix+"up"]=weight_grad(z2,da)
        dy=dx+norm_back(da @ params[prefix+"up"].T,z2,scale2)
        grad[prefix+"o"]=weight_grad(mix,dy)
        dm=split(dy @ params[prefix+"o"].T)
        dweights=dm @ v.swapaxes(-1,-2)
        ds=a*(dweights-(dweights*a).sum(-1,keepdims=True))/2
        dz=np.zeros_like(z)
        for name,g in zip(("q","k","v"),(ds @ k,ds.swapaxes(-1,-2) @ q,a.swapaxes(-1,-2) @ dm)):
            g=join(g)
            grad[prefix+name]=weight_grad(z,g)
            dz+=g @ params[prefix+name].T
        dx=dy+norm_back(dz,z,scale)
    grad["embed"]=np.zeros_like(params["embed"])
    np.add.at(grad["embed"],tokens,dx)
    for name,g in grad.items():
        m,s=moment[name],variance[name]
        m*=.9
        m+=.1*g
        s*=.999
        s+=.001*g*g
        params[name]-=.012*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1e-8)

params["embed"][0]=0
model={"vocab":vocab, **{k:v.round(8).tolist() for k,v in params.items()}}
(root/"dist"/"decoder-weights.js").write_text("const decoderWeights="+json.dumps(model,separators=(",",":"))+";\n")
