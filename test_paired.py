import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from live import Room,Session
from paired import cosine,ROUNDS

class Stub:
    def __init__(self): self.inputs=[]
    def release(self,*args): pass
    def step(self,m,views,c,due,prompt):
        if len(views)==1:
            self.inputs.append(views[0].tobytes())
        if due:
            m.delta=np.array([1.,0.])
            m.strength=1.
            m.passive=m.delta
            if m.memory is None: m.memory=np.array([0.,1. if m.name=='A' else -1.])
            m.active=m.delta+c['frame']*m.memory
            m.memory=.85*m.memory+.15*m.active
        return np.zeros(len(views))
    def decide(self,m,options,context):
        return {k:.25 for k in options}

class Paired(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Session(Room([]),Path(tmp.name),Stub())
        self.s.cfg.update(mode='silent',two=True,frame=.08)
    def test_isolation(self):
        s=self.s
        with self.assertRaises(ValueError): s.control(dict(test='B'))
        s.tick();s.tick()
        pose=[m.pose.copy() for m in s.people]
        history=[m.memory.copy() for m in s.people]
        s.control(dict(test='B'))
        with self.assertRaises(ValueError):s.control(dict(key='frame',value=0))
        for i in range(ROUNDS):
            if i:s.trial.next=0
            s.tick()
        s.tick()
        self.assertEqual(len(s.engine.inputs),2*ROUNDS)
        self.assertEqual(set(s.engine.inputs),{s.people[1].view.tobytes()})
        self.assertEqual(s.state()['step'],2)
        for i,m in enumerate(s.people):
            np.testing.assert_array_equal(m.pose,pose[i])
            np.testing.assert_array_equal(m.memory,history[i])
        result=json.loads((s.folder/'last_test.json').read_text())
        self.assertTrue(result['complete'])
        self.assertEqual(result['samples'][0]['image_cos'],1.)
        self.assertLess(result['samples'][0]['active_cos'],1.)
        s.control(dict(test=False))
        s.tick()
        self.assertEqual(s.state()['step'],3)

    def test_no_feedback(self):
        s=self.s
        s.cfg.update(frame=0.,mode='talk')
        s.tick();s.tick()
        s.cfg['executive']=True
        s.control(dict(test='A'))
        s.tick()
        row=s.state()['trial']['samples'][0]
        self.assertEqual(row['slow_cos'],row['no_feedback_cos'])
        self.assertEqual(row['A']['votes'],row['B']['votes'])
        self.assertIsNone(cosine(np.zeros(2),np.ones(2)))
