import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from src.preprocessing import choose_gamma,apply_gamma,apply_clahe
from src.replay import sync,render

class Tests(unittest.TestCase):
    def test_gamma(self):
        dark=Image.fromarray(np.full((32,32,3),10,np.uint8)); bright=Image.fromarray(np.full((32,32,3),240,np.uint8))
        self.assertEqual(choose_gamma(dark),.7); self.assertEqual(choose_gamma(bright),1)
        self.assertGreater(np.asarray(apply_gamma(dark)).mean(),np.asarray(dark).mean())
        np.testing.assert_array_equal(np.asarray(apply_gamma(bright)),np.asarray(bright))
        self.assertEqual(apply_clahe(dark).size,dark.size)
    def test_sync(self):
        f=np.arange(6); d=sync(f,[0,3],[.1,.99],[0,2,4],['OPEN','CLOSED_SHORT','UNKNOWN'],np.array([.1,.4,.4,.4,np.nan,.1]),[0,1,1,1,1,0])
        self.assertEqual(d.phone_source_frame.tolist(),[0,0,0,3,3,3]); self.assertEqual(d.eye_source_frame.tolist(),[0,0,2,2,4,4]); self.assertEqual(d.yawn_state.tolist(),['NOT_FLAGGED','CANDIDATE','CANDIDATE','CANDIDATE','UNKNOWN','NOT_FLAGGED'])
        self.assertEqual(d.phone_candidate.tolist(),[False]*3+[True]*3)
    def test_render(self):
        with tempfile.TemporaryDirectory() as td:
            video=Path(td)/'in.avi'; out=Path(td)/'out.mp4'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),30,(640,480))
            self.assertTrue(writer.isOpened())
            for i in range(6): writer.write(np.full((480,640,3),i*20,np.uint8))
            writer.release()
            f=np.arange(6); d=sync(f,[0,3],[.1,.99],[0,3],['OPEN','ALERT'],np.full(6,.4),np.ones(6,bool)); d['time_s']=f/30
            render(video,d,out,30,640,480); self.assertTrue(out.stat().st_size>0)
    def test_checkpoint(self):
        import torch
        from torchvision import models
        from torch import nn
        from src.inference import load_model,scores
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as td:
            ck=Path(td)/'random.pth'; model=models.mobilenet_v3_small(weights=None); model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
            torch.save({'model_state_dict':model.state_dict(),'label_mapping':{'0':'open','1':'closed'},'image_size':96},ck)
            im=Image.fromarray(np.full((64,64,3),100,np.uint8))
            for eye in (False,True):
                net=load_model(ck,eye=eye); p=scores(net,[im],eye=eye); self.assertEqual(len(p),1); self.assertTrue(0<=p[0]<=1)
if __name__=='__main__': unittest.main()
