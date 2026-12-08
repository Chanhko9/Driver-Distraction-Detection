"""Run in Colab (e.g. %run scripts/export_private_demo_colab.py). Keep the ZIP private."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from google.colab import drive, files
P=Path('/content/drive/MyDrive/Driver Distraction-Detection')
if not P.is_dir(): drive.mount('/content/drive')
B='Results/MediaPipe_Eye_Yawn/'
required=[
    'Models/mobilenetv3_adaptive_gamma_epoch4.pth',
    'Models/MediaPipe_Eye_Yawn/mobilenetv3_mrl_eye_best.pth',
    B+'Video_Cache/1-FemaleNoGlasses.avi',
    B+'Step72_Input_Recovery/yawdd_1_FemaleNoGlasses_EAR_Mouth.csv',
    B+'Step72_Input_Recovery/step52_candidate_events.csv',
    B+'Step72_Input_Recovery/step72_input_recovery.json',
    B+'Step68_Eye_Alert_Rule/step68_eye_alert_replay.csv',
    B+'Step68_Eye_Alert_Rule/step68_eye_alert_config.json',
    B+'Step57/step57_candidate_config_frozen.json',
    B+'Step72_Integrated_Demo/step72_integrated_demo.mp4',
]
missing=[r for r in required if not (P/r).is_file() or (P/r).stat().st_size==0]
if missing: raise FileNotFoundError('\n'.join(missing))
out=P/'Results/Step78_Private_Demo_Inputs.zip'
with ZipFile(out,'w',compression=ZIP_DEFLATED) as z:
    for r in required: z.write(P/r,r)
with ZipFile(out) as z:
    if z.testzip() is not None: raise RuntimeError('ZIP integrity error')
print('PRIVATE DEMO INPUTS:',len(required),'files |',out)
files.download(str(out))
