"""Step 72 offline replay: fresh phone inference + cached eye and mouth results."""
from pathlib import Path
import json, shutil, subprocess, tempfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image

PHONE_THRESHOLD=.968746


def sync(frames, phone_frames, phone_scores, eye_frames, eye_states, mouth, yawn):
    def latest(indices):
        indices=np.asarray(indices)
        if not len(indices) or indices[0]!=0 or np.any(np.diff(indices)<=0) or indices[-1]>frames[-1]:
            raise ValueError('Invalid source frame indices')
        return np.searchsorted(indices, frames, side='right')-1
    pi,ei=latest(phone_frames),latest(eye_frames)
    p=np.asarray(phone_scores)[pi]
    es=np.asarray(eye_states)[ei]
    ys=np.where(~np.isfinite(mouth),'UNKNOWN',np.where(yawn,'CANDIDATE','NOT_FLAGGED'))
    return pd.DataFrame(dict(frame=frames,phone_source_frame=np.asarray(phone_frames)[pi],p_phone=p,
        phone_candidate=p>=PHONE_THRESHOLD,eye_source_frame=np.asarray(eye_frames)[ei],eye_state=es,
        eye_alert=es=='ALERT',mouth_ratio=mouth,yawn_state=ys,yawn_candidate=ys=='CANDIDATE',
        any_candidate=(p>=PHONE_THRESHOLD)|(es=='ALERT')|(ys=='CANDIDATE')))


def render(video, df, output, fps, w, h):
    if not shutil.which('ffmpeg'):
        raise RuntimeError('ffmpeg is required on PATH')
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        raw=Path(td)/'raw.mp4'; encoded=Path(td)/'encoded.mp4'
        cap=cv2.VideoCapture(str(video)); writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w+380,h))
        try:
            if not cap.isOpened() or not writer.isOpened(): raise RuntimeError('Cannot open video/writer')
            for r in df.itertuples(index=False):
                ok,bgr=cap.read()
                if not ok: raise RuntimeError(f'Decode failed at {r.frame}')
                canvas=np.full((h,w+380,3),25,np.uint8); canvas[:,:w]=bgr
                def text(s,y,c=(225,225,225),scale=.55):
                    cv2.putText(canvas,s,(w+15,y),cv2.FONT_HERSHEY_SIMPLEX,scale,c,1,cv2.LINE_AA)
                amber=(0,170,255); normal=(225,225,225)
                text('DRIVER MONITORING - PILOT',32,scale=.62); text(f'Time: {r.time_s:.2f} s',62)
                text('PHONE / MobileNetV3 E4',105); text(f'P(phone): {r.p_phone:.4f}',133)
                text('CANDIDATE' if r.phone_candidate else 'NOT FLAGGED',161,amber if r.phone_candidate else normal)
                text('EYE / MobileNetV3 MRL',210); text(str(r.eye_state),240,amber if r.eye_alert else normal)
                text('YAWN / MediaPipe',289); text(f'Mouth ratio: {r.mouth_ratio:.3f}',318)
                text(str(r.yawn_state),347,amber if r.yawn_candidate else normal)
                text('OFFLINE REPLAY - NOT REALTIME',421,scale=.48); text('NOT A VALIDATED SAFETY SYSTEM',449,scale=.48)
                writer.write(canvas)
        finally:
            cap.release(); writer.release()
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(raw),'-an','-c:v','libx264','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(encoded)],check=True)
        cap=cv2.VideoCapture(str(encoded)); count=0
        try:
            if not cap.isOpened(): raise RuntimeError('Output cannot open')
            while True:
                ok,frame=cap.read()
                if not ok: break
                if frame.shape[:2]!=(h,w+380): raise ValueError('Output size mismatch')
                count+=1
        finally: cap.release()
        if count!=len(df): raise ValueError(f'Output decoded {count}/{len(df)} frames')
        shutil.copy2(encoded,output)


def run(project, output, device='cpu'):
    from .inference import load_model, scores
    P=Path(project); B=P/'Results/MediaPipe_Eye_Yawn'; R=B/'Step72_Input_Recovery'; OUT=Path(output)
    video=B/'Video_Cache/1-FemaleNoGlasses.avi'
    ck=P/'Models/mobilenetv3_adaptive_gamma_epoch4.pth'
    f=pd.read_csv(R/'yawdd_1_FemaleNoGlasses_EAR_Mouth.csv').sort_values('frame')
    e=pd.read_csv(R/'step52_candidate_events.csv')
    recovery=json.loads((R/'step72_input_recovery.json').read_text())
    eye=pd.read_csv(B/'Step68_Eye_Alert_Rule/step68_eye_alert_replay.csv').sort_values('frame')
    ec=json.loads((B/'Step68_Eye_Alert_Rule/step68_eye_alert_config.json').read_text())
    yc=json.loads((B/'Step57/step57_candidate_config_frozen.json').read_text())
    if (ec['cnn_both_eyes_threshold'],ec['min_observed_closure_seconds'],yc['mouth_threshold'],yc['mouth_min_seconds'],yc['mouth_gap_seconds'])!=(.5,.8,.32,1.2,.35):
        raise ValueError('Frozen configuration mismatch')
    cap=cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened(): raise FileNotFoundError(video)
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally: cap.release()
    if (n,w,h)!=(2741,640,480) or abs(fps-30)>.1: raise ValueError('Expected original female YawDD pilot video')
    frames=np.arange(n); times=frames/fps
    if not np.array_equal(f.frame,frames) or not np.allclose(f.time_seconds,times,atol=.01,rtol=0): raise ValueError('Mouth frame alignment mismatch')
    if not np.array_equal(eye.frame,frames[::3]) or not np.allclose(eye.time_s,times[::3],atol=.01,rtol=0): raise ValueError('Eye frame alignment mismatch')
    if not set(eye.eye_state).issubset({'OPEN','CLOSED_SHORT','ALERT','UNKNOWN'}): raise ValueError('Invalid eye states')
    mouth=pd.to_numeric(f.mouth_open_ratio,errors='raise').to_numpy(); yawn=np.zeros(n,bool)
    segments=e.loc[e.event.eq('mouth_open')]
    if recovery['frames']!=n or recovery['mouth_events']!=len(segments): raise ValueError('Recovery provenance mismatch')
    for ev in segments.itertuples():
        a,b=float(ev.start_seconds),float(ev.end_seconds)
        if not 0<=a<b<=n/fps+.1: raise ValueError('Invalid mouth interval')
        yawn|=(times>=a)&(times<b)
    net=load_model(ck,device); pf=frames[::max(1,round(fps/2))]; ps=[]; batch=[]
    cap=cv2.VideoCapture(str(video))
    try:
        for idx in pf:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx)); ok,bgr=cap.read()
            if not ok: raise RuntimeError(f'Decode failed at {idx}')
            batch.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
            if len(batch)>=32:
                ps.extend(scores(net,batch,device)); batch=[]
        ps.extend(scores(net,batch,device))
    finally: cap.release()
    if len(ps)!=len(pf) or not np.isfinite(ps).all() or not ((np.array(ps)>=0)&(np.array(ps)<=1)).all(): raise ValueError('Invalid phone scores')
    df=sync(frames,pf,ps,eye.frame,eye.eye_state,mouth,yawn); df.insert(1,'time_s',times)
    OUT.mkdir(parents=True,exist_ok=True)
    render(video,df,OUT/'integrated_demo.mp4',fps,w,h)
    df.to_csv(OUT/'frame_timeline.csv',index=False)
    pd.DataFrame({'frame':pf,'p_phone':ps,'phone_candidate':np.array(ps)>=PHONE_THRESHOLD}).to_csv(OUT/'phone_scores.csv',index=False)
    report=dict(status='OFFLINE REPLAY ONLY',frames=n,fps=fps,phone_samples=len(pf),phone_samples_flagged=int((np.array(ps)>=PHONE_THRESHOLD).sum()),eye_samples=len(eye),eye_alert_samples=int(eye.eye_state.eq('ALERT').sum()),mouth_candidate_intervals=len(segments),phone_threshold=PHONE_THRESHOLD,recovery_provenance=recovery)
    (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
