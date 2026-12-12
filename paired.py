"""Frozen-view diagnostic. No speech, rendering jobs or actions are dispatched."""
import base64
import hashlib
import io
import time
from datetime import datetime
import numpy as np

ROUNDS = 6
OPTIONS = ['observe', 'explore', 'remember', 'rest']
PROMPT = 'You are an explorer looking at a scene.'


def array(v):
    if hasattr(v,'detach'):
        v=v.detach().float().cpu().numpy()
    return np.asarray(v,dtype=float)


def cosine(a,b):
    if a is None or b is None: return None
    x,y=array(a),array(b)
    den=np.linalg.norm(x)*np.linalg.norm(y)
    if den<1e-10: return None
    return round(float(np.clip(x@y/den,-1,1)),6)


def snapshot(m):
    return dict(eye=m.eye,delta=m.readout,slow=m.frame,passive=m.passive_words,
                feedback_ratio=m.feedback_ratio,delta_norm=m.strength,bridge=m.bridge_info,
                last_recall=m.recalled)


class Trial:
    def __init__(self,people,source,cfg,step):
        self.people=[]
        self.control=[]
        for original in people:
            m=type(original)(original.name,original.pose.copy(),'grey')
            for k in ('memory','passive'):
                v=getattr(original,k)
                setattr(m,k,v.clone() if hasattr(v,'clone') else v.copy())
            self.people.append(m)
            self.control.append(array(m.memory).copy())
        self.im=people[int(source=='B')].view.copy()
        buf=io.BytesIO()
        self.im.save(buf,'JPEG')
        self.thumbnail=base64.b64encode(buf.getvalue()).decode()
        self.cfg=cfg.copy()
        self.next=0
        self.report=dict(start=datetime.now().isoformat(timespec='seconds'),step=step,
            source=source,sha256=hashlib.sha256(self.im.tobytes()).hexdigest(),
            settings=cfg.copy(),rounds=ROUNDS,initial={m.name:snapshot(m) for m in people},
            start_cosine=cosine(*self.control),samples=[],complete=False)

    def advance(self,engine):
        row={}
        for i,m in enumerate(self.people):
            engine.step(m,[self.im.copy()],self.cfg,True,'')
            self.control[i]=.85*self.control[i]+.15*array(m.delta)
            item=snapshot(m)
            if self.cfg['executive'] and self.cfg['mode']=='talk':
                votes=engine.decide(m,OPTIONS,PROMPT)
                item['votes']={k:round(p,5) for k,p in votes.items()}
            row[m.name]=item
        a,b=self.people
        samples=self.report['samples']
        row.update(round=len(samples)+1,image_cos=cosine(a.delta,b.delta),
                   active_cos=cosine(a.active,b.active),slow_cos=cosine(a.memory,b.memory),
                   no_feedback_cos=cosine(*self.control))
        self.report=dict(self.report,samples=samples+[row],complete=len(samples)+1==ROUNDS)
        self.next=time.monotonic()+self.cfg['interval']
