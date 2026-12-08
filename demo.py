"""CLI for the academic prototype; no training or live monitoring."""
import argparse,json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    replay=sub.add_parser('replay',help='Rebuild Step 72 from original pilot and cached results')
    replay.add_argument('--project',required=True,type=Path); replay.add_argument('--output',type=Path,default=Path('outputs/replay')); replay.add_argument('--device',default='cpu')
    for name in ('phone','eye'):
        cmd=sub.add_parser(name,help='Predict a driver image or an already cropped eye image')
        cmd.add_argument('--image',required=True,type=Path); cmd.add_argument('--checkpoint',required=True,type=Path); cmd.add_argument('--device',default='cpu')
        if name=='phone': cmd.add_argument('--gamma',action='store_true',help='Use Gamma input as in matched recall Validation; default Original as in demo')
    args=parser.parse_args()
    if args.mode=='replay':
        from src.replay import run
        run(args.project,args.output,args.device)
    else:
        from PIL import Image
        from src.inference import load_model,scores,PHONE_THRESHOLD,EYE_THRESHOLD
        eye=args.mode=='eye'; gamma=getattr(args,'gamma',False)
        net=load_model(args.checkpoint,args.device,eye=eye)
        with Image.open(args.image) as im: score=scores(net,[im],args.device,eye=eye,gamma=gamma)[0]
        t=EYE_THRESHOLD if eye else PHONE_THRESHOLD
        print(json.dumps(dict(image=str(args.image),positive_class='closed' if eye else 'phone_use',score=score,threshold=t,predicted_positive=score>=t,input_mode='grayscale eye crop' if eye else ('Adaptive Gamma' if gamma else 'Original'),scope='image classifier only'),indent=2))
if __name__=='__main__': main()
