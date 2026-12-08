"""Classifier inference only. Use trusted checkpoints from the project."""
import torch
from torch import nn
from torchvision import models, transforms
from .preprocessing import apply_gamma

PHONE_THRESHOLD = 0.968746
EYE_THRESHOLD = 0.5

def load_model(path, device='cpu', eye=False):
    # Original checkpoints include training state; never load untrusted pickle files.
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if eye:
        if ck.get('label_mapping') != {'0':'open','1':'closed'} or int(ck.get('image_size',0)) != 96:
            raise ValueError('Unexpected MRL checkpoint metadata')
    net = models.mobilenet_v3_small(weights=None)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2)
    net.load_state_dict(ck.get('model_state_dict',ck),strict=True)
    return net.to(device).eval()

def transform(eye=False):
    steps = [transforms.Resize((96,96) if eye else (224,224))]
    if eye:
        steps.append(transforms.Grayscale(num_output_channels=3))
    steps.extend([transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    return transforms.Compose(steps)

@torch.inference_mode()
def scores(net, images, device='cpu', eye=False, gamma=False):
    if eye and gamma:
        raise ValueError('Gamma is not the frozen MRL input')
    if not images:
        return []
    prep = transform(eye)
    batch = torch.stack([prep(apply_gamma(im) if gamma else im.convert('RGB')) for im in images]).to(device)
    return torch.softmax(net(batch).float(),dim=1)[:,1].cpu().tolist()
