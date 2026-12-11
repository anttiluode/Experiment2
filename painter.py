"""Experimental five-block conditioning bridge, not a validated SDXL Jacobian lens."""
import torch
import torch.nn.functional as F

def unit(x): return F.normalize(x.float(),dim=-1)

class Painter:
    def __init__(self,brain,words,device):
        from diffusers import AutoPipelineForText2Image
        self.device=device
        self.pipe=AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo",torch_dtype=torch.float16 if device=="cuda" else torch.float32)
        if device=="cuda": self.pipe.enable_model_cpu_offload()
        else: self.pipe.to(device)
        self.maps=[]; self.means=[]; self.scales=[]
        # Calibrate on shared object labels, never use runtime text as a diffusion prompt.
        blocks=[[],[],[],[],[]]
        with torch.no_grad():
            for i in range(0,len(words),16):
                prompts=["a photo of a "+w for w in words[i:i+16]]
                e,_,p,_=self.pipe.encode_prompt(prompts,device=torch.device(device),do_classifier_free_guidance=False)
                for j,(lo,hi) in enumerate([(0,768),(768,2048)]):
                    tok=[self.pipe.tokenizer,self.pipe.tokenizer_2][j]
                    for k,s in enumerate(prompts):
                        end=len(tok(s).input_ids)-1
                        start=len(tok("a photo of a").input_ids)-1
                        blocks[2*j].append(e[k,start:end,lo:hi].float().mean(0).cpu())
                        blocks[2*j+1].append(e[k,end:,lo:hi].float().mean(0).cpu())
                blocks[4].extend(p.float().cpu())
        Q=unit(torch.stack([brain.reader.V[brain.reader.index[w]].float().cpu() for w in words]))
        gen=torch.Generator().manual_seed(42); ix=torch.randperm(len(words),generator=gen); tr,te=ix[:int(.8*len(ix))],ix[int(.8*len(ix)):]
        self.qm=Q[tr].mean(0)
        self.metrics=[]
        for b in blocks:
            B=torch.stack(b); D=B-B[tr].mean(0); V=unit(D)
            def fit(y):
                u,s,w=torch.linalg.svd((Q[tr]-self.qm).T@y,full_matrices=False)
                k=int((s>s.max()*1e-5).sum()); return u[:,:k]@w[:k]
            R=fit(V[tr]); S=fit(V[tr][torch.randperm(len(tr),generator=gen)])
            self.maps.append((R,S)); self.scales.append(float(torch.pdist(B[tr]).median()))
            self.metrics.append([float((unit((Q[te]-self.qm)@m)*V[te]).sum(-1).mean()) for m in (R,S)])
        print("SDXL heldout real/shuffled",self.metrics,flush=True)
    @torch.no_grad()
    def paint(self,gist,shuffled=False,seed=0):
        e,_,p,_=self.pipe.encode_prompt("a photo of a thing",device=torch.device(self.device),do_classifier_free_guidance=False)
        q=unit(gist.cpu())-self.qm
        for j,(R,S) in enumerate(self.maps):
            d=(unit(q@(S if shuffled else R))*self.scales[j]*1.0).to(e)
            if j==4: p=p+d.to(p)
            else:
                lo,hi=(0,768) if j<2 else (768,2048)
                tok=self.pipe.tokenizer if j<2 else self.pipe.tokenizer_2
                start=len(tok("a photo of a").input_ids)-1
                end=len(tok("a photo of a thing").input_ids)-1
                sl=slice(start,end) if j%2==0 else slice(end,None)
                e[:,sl,lo:hi]+=d
        return self.pipe(prompt_embeds=e,pooled_prompt_embeds=p,num_inference_steps=4,guidance_scale=0.0,height=512,width=512,generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
