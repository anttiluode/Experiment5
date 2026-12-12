import argparse, base64, io, json, math, random, threading, time, traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from engine import Engine,Room,MOVES,LABELS

defaults=dict(scene='valley',radius=12,holdA=False,holdB=False,two=False,mode='eye',bridge='real',frame=0.,gain=.06,fatigue=.7,
              delay=1200,interval=10,clock=False,notify=False,peer=False,talk=90,
              paint='off',limit=3,cooldown=300,source='eye',minutes=30,paused=False)
ranges=dict(radius=(0,80),frame=(0,.1),gain=(0,.2),fatigue=(0,2),delay=(300,10000),
            interval=(2,180),talk=(30,1800),limit=(0,50),cooldown=(60,3600),minutes=(1,480))
choices=dict(scene=['valley','plain'],mode=['eye','silent','talk'],bridge=['real','shuffled','off'],
             paint=['off','manual','auto'],source=['eye','frame'])


def checked(key,value):
    if key in ranges:
        lo,hi=ranges[key]
        if type(value) in (float,int) and lo<=value<=hi: return type(defaults[key])(value)
    elif key in choices:
        if value in choices[key]: return value
    elif key in defaults and type(value)==bool: return value
    raise ValueError('Invalid setting')


class Mind:
    def __init__(self,name,pose,color):
        self.name=name
        self.pose=pose
        self.sprite=Image.new('RGB',(96,96),color)
        ImageDraw.Draw(self.sprite).text((44,40),name,fill='black')
        self.trail=[]
        self.clear()

    def clear(self):
        self.sample=None; self.sample_step=None
        self.fatigue=0.
        self.delta=self.memory=self.signal=self.mean=None
        self.frame=[]; self.readout=[]; self.eye=[]
        self.strength=0; self.vote={}
        self.question=self.reply=self.heard=self.last=''
        self.next=self.talk=0
        self.move='wait'
        self.turns=0


def load_world(folder,photos):
    folder.mkdir(exist_ok=True,parents=True)
    ims=[Image.open(p).convert('RGB').resize((224,224)) for p in sorted(photos.glob('*'))
         if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
    if len(ims)<4: raise SystemExit('Add at least four photos to photos/ or use --photos PATH')
    room=Room(ims)
    for path in sorted(folder.glob('art_*.png')):
        x,z=map(float,path.stem.split('_')[-2:])
        room.objects.append((x,z,Image.open(path).convert('RGB')))
    return room


def spawn(room,sign,other=None):
    for radius in np.arange(2,120,.5):
        for offset in (0,1,-1,2,-2):
            p=np.array([sign*radius,offset,sign*math.pi/2])
            if room.valid_pose(p) and (other is None or np.linalg.norm(p[:2]-other.pose[:2])>1): return p
    raise RuntimeError('No spawn available')


class Session:
    def __init__(self,room,folder,engine):
        self.room,self.folder,self.engine=room,folder,engine
        self.people=[Mind('A',spawn(room,-1),'skyblue'),Mind('B',spawn(room,1),'orange')]
        self.cfg=defaults.copy()
        self.lock=threading.Lock()
        self.commands={}
        self.count=0
        self.until=0
        self.started=time.monotonic()
        self.previous={}
        self.data=dict(status='Starting',agents={},events=[],step=0)

    def control(self,d):
        with self.lock:
            if 'key' in d:
                key=d['key']
                value=checked(key,d['value'])
                if key=='paused' and not value: self.started=time.monotonic()
                self.cfg[key]=value
                if key in ('two','mode','paused','paint'): self.commands.clear()
                return
            name=d['agent']; action=d['action']
            if name not in ('A','B') or (name=='B' and not self.cfg['two']): raise ValueError()
            if action not in ('clear','ask','paint','home') or self.cfg['paused']: raise ValueError()
            if action=='ask' and (self.cfg['mode']!='talk' or not str(d.get('text','')).strip()): raise ValueError()
            if action=='paint' and not self.allowed(self.cfg): raise ValueError()
            if name in self.commands: raise ValueError('Command pending')
            self.commands[name]=(action,str(d.get('text',''))[:300])

    def allowed(self,c):
        return (c['mode']!='eye' and c['bridge']!='off' and c['paint']!='off'
                and self.count<c['limit'] and len(self.room.objects)-len(self.room.photos)<100
                and time.monotonic()>=self.until)

    def state(self):
        with self.lock:
            return dict(self.data,cfg=self.cfg.copy(),painted=self.count,
                        remaining=max(0,math.ceil(self.until-time.monotonic())),
                        seconds=max(0,int(self.started+self.cfg['minutes']*60-time.monotonic())))

    def update(self,**values):
        with self.lock: self.data.update(values)

    def event(self,text):
        self.update(events=([datetime.now().strftime('%H:%M:%S ')+text]+self.data['events'])[:30])

    def place(self,m,other,c,manual):
        x,z,y=m.pose
        for distance in (2.,3.,4.,5.):
            X,Z=x+distance*math.sin(y),z+distance*math.cos(y)
            if other and math.hypot(X-other.pose[0],Z-other.pose[1])<1.2: continue
            if all(math.hypot(X-u,Z-v)>=1.7 for u,v,_ in self.room.objects): break
        else:
            if manual: self.event('No free space ahead')
            return
        seed=time.time_ns()%2147483647
        self.update(status='Painting for '+m.name+' · pause takes effect after this render')
        picture=self.engine.paint(m,c,seed)
        path=self.folder/f'art_{seed}_{X:.5f}_{Z:.5f}.png'
        picture.save(path)
        self.room.objects.append((X,Z,picture))
        with (self.folder/'paint.jsonl').open('a') as f:
            f.write(json.dumps(dict(file=path.name,agent=m.name,manual=manual,seed=seed,
                                    eye=m.eye,frame=m.frame,settings=c,time=time.time()))+'\n')
        self.count+=1
        self.until=time.monotonic()+c['cooldown']
        self.event(f'{m.name} painted · {"manual" if manual else "timer"} · {c["source"]} · seed {seed}')
        if self.count>=c['limit']: self.engine.release()

    def tick(self):
        with self.lock: c=self.cfg.copy()
        now=time.monotonic()
        if now>=self.started+c['minutes']*60 and not c['paused']:
            self.control(dict(key='paused',value=True))
            self.event('Time limit reached. Resume starts a fresh time window.')
            return
        if c['paused']: return
        if any(c[k]!=self.previous.get(k) for k in ('bridge','mode','gain','frame','scene')):
            for m in self.people: m.clear()
        if self.previous.get('two')!=c['two']:
            for m in self.people: m.heard=''
            b=self.people[1]
            if c['two'] and (not self.room.valid_pose(b.pose) or np.linalg.norm(b.pose[:2]-self.people[0].pose[:2])<.7):
                b.pose=spawn(self.room,1,self.people[0]); b.trail=[]
        if (c['paint']=='off' and self.previous.get('paint')!='off') or (c['mode']=='eye' and self.previous.get('mode')!='eye'):
            self.engine.release(c['mode']=='eye')
        if not c['peer']:
            for m in self.people: m.heard=''
        self.room.scenic=c['scene']=='valley'
        self.previous=c
        i=self.data['step']%2 if c['two'] else 0
        m=self.people[i]; other=self.people[1-i] if c['two'] else None
        with self.lock: action,msg=self.commands.pop(m.name,('',''))
        held=c['hold'+m.name]
        if action=='home':
            m.pose=spawn(self.room,-1 if m.name=='A' else 1,other)
            m.trail=[]; m.turns=0; m.next=0
            self.event(m.name+' returned to the gallery')
        if action=='clear': m.clear()
        if action=='ask' and c['mode']=='talk':
            m.question=msg; self.event('You → '+m.name+' · '+msg)
        poses=[self.room.step_pose(m.pose,a) for a in MOVES]
        if other: self.room.objects.append((*other.pose[:2],other.sprite))
        fixed=held or action=='home'
        try: views=[self.room.frame(p) for p in (poses[:1] if fixed else poses)]
        finally:
            if other: self.room.objects.pop()
        distance=float(np.linalg.norm(m.pose[:2]-other.pose[:2])) if other else None
        due=c['mode']!='eye' and (now>=m.next or bool(m.question) or action=='paint')
        peer=c['peer'] and other is not None and distance<=8
        prompt=''
        target='you'
        if c['mode']=='talk' and (m.question or (now>=m.talk and (c['notify'] or peer))):
            due=True
            if not m.question and peer and (not c['notify'] or random.random()<.5): target=other.name
            prompt=f'You are {m.name}. Last move was {m.move}. Recipient is {target}.'
            if c['clock']: prompt+=' Local clock '+datetime.now().isoformat(timespec='minutes')
            if m.heard: prompt+='\nLast message received from partner: '+m.heard
            if m.question: prompt+='\nUser asks: '+m.question
        self.update(status=m.name+(' · measuring Qwen' if due else ' · scanning'))
        scores=self.engine.step(m,views,c,due,prompt)
        if fixed: scores=np.zeros(len(poses))
        if due: m.next=time.monotonic()+c['interval']
        if prompt:
            m.talk=time.monotonic()+c['talk']
            if m.reply and (m.question or m.reply.casefold()!=m.last.casefold()):
                self.event(f'{m.name} → {target} · {m.reply}')
                if target!='you': other.heard=m.reply
                m.last=m.reply
            m.question=m.heard=''
        with self.lock: unchanged=self.cfg==c
        if unchanged and time.monotonic()<self.started+c['minutes']*60 and self.allowed(c) and (action=='paint' or (due and c['paint']=='auto' and now-self.started>=c['cooldown'])):
            self.place(m,other,c,action=='paint')
        self.room.pose=m.pose
        for k,p in enumerate(poses):
            if not self.room.can_move(p) or (other and np.linalg.norm(p[:2]-other.pose[:2])<.65):
                scores[k]=-np.inf
        scores[[1,5,6]]+=.035
        scores[[3,4]]-=min(.25,.03*m.turns)
        best=np.flatnonzero(np.isclose(scores,scores.max(),atol=1e-5))
        j=int(random.choice(best))
        guidance='roam'
        if fixed:
            j=0
            guidance='hold' if held else 'home'
        elif c['radius'] and np.linalg.norm(m.pose[:2])>c['radius']:
            # Explicit navigation aid, kept separate from Qwen and the visual score.
            x,z,y=m.pose
            angle=math.atan2(-x,-z)-y
            turn=3 if math.sin(angle)>=0 else 4
            j=turn
            if math.cos(angle)>.96:
                j=next((k for k in (1,5,6) if np.isfinite(scores[k])),turn)
            guidance='return'
        m.turns=m.turns+1 if j in (3,4) else 0
        m.move=LABELS[j]
        m.trail=(m.trail+[m.pose.tolist()])[-250:]
        buf=io.BytesIO(); views[0].save(buf,'JPEG')
        current=base64.b64encode(buf.getvalue()).decode()
        if due:
            m.sample=current; m.sample_step=self.data['step']
        record=dict(guidance=guidance,sample_step=m.sample_step,agent=m.name,pose=m.pose.tolist(),eye=m.eye,delta=m.readout,frame=m.frame,
                    norm=m.strength,next=m.move,measured=due,vote=m.vote,distance=distance)
        m.pose=poses[j]
        agents=self.data['agents'].copy()
        agents[m.name]=dict(record,image=current,sample=m.sample,trail=m.trail)
        if not other: agents.pop('B',None)
        self.update(agents=agents,step=self.data['step']+1,status='Resting',
                    objects=[[x,z] for x,z,_ in self.room.objects])
        log=self.folder/'steps.jsonl'
        if log.exists() and log.stat().st_size>8_000_000: log.replace(self.folder/'previous.jsonl')
        with log.open('a') as f: f.write(json.dumps(dict(record,time=time.time(),settings=c))+'\n')


def serve(session,port):
    html=Path(__file__).with_name('live.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/': data,kind=html,'text/html'
            elif self.path=='/state': data,kind=json.dumps(session.state()).encode(),'application/json'
            else: return self.send_error(404)
            self.send_response(200); self.send_header('Content-type',kind)
            self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            if self.path!='/control' or self.headers.get('Content-Type')!='application/json': return self.send_error(400)
            try:
                n=int(self.headers['Content-Length'])
                if not 0<n<=2048: raise ValueError()
                session.control(json.loads(self.rfile.read(n)))
            except (TypeError,KeyError,ValueError): return self.send_error(400)
            self.send_response(204); self.end_headers()
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print(f'Open http://127.0.0.1:{port}',flush=True)
    try:
        while True:
            try: session.tick()
            except Exception as e:
                traceback.print_exc()
                session.control(dict(key='paused',value=True))
                session.update(status='Paused after error: '+str(e))
                session.engine.release(True)
            time.sleep(.25 if session.cfg['paused'] else session.cfg['delay']/1000)
    finally: server.shutdown(); server.server_close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--world',type=Path,default=Path('world5'))
    p.add_argument('--photos',type=Path,default=Path('photos'))
    p.add_argument('--port',type=int,default=7862)
    a=p.parse_args()
    if a.photos==Path('photos') and not a.photos.exists() and Path('../Experiment4/photos').is_dir():
        a.photos=Path('../Experiment4/photos')
        print('Reading photos from',a.photos)
    serve(Session(load_world(a.world,a.photos),a.world,Engine()),a.port)
