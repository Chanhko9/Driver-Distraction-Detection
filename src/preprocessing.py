"""Frozen image processing from notebook 06 and original demo transforms."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

CONFIG = Path(__file__).resolve().parents[1] / 'configs/eda_adaptive_gamma_v1_config.json'

def choose_gamma(image, config=None):
    c = config if config is not None else json.loads(CONFIG.read_text())
    l = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2LAB)[:,:,0]
    dark = (l < c['dark_pixel_threshold']).mean()*100
    bright = (l > c['bright_pixel_threshold']).mean()*100
    if not (l.mean() < c['brightness_q1'] and dark > c['dark_q3'] and bright <= c['bright_q3']):
        return c['gamma_identity']
    return c['gamma_strong'] if dark > c['dark_upper'] else c['gamma_mild']

def apply_gamma(image, config=None):
    image = image.convert('RGB')
    gamma = choose_gamma(image, config)
    if gamma == 1.0:
        return image.copy()
    l,a,b = cv2.split(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2LAB))
    lut = np.clip(255.0*(np.arange(256,dtype=np.float32)/255.0)**gamma,0,255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(cv2.merge((cv2.LUT(l,lut),a,b)),cv2.COLOR_LAB2RGB))

def apply_clahe(image):
    l,a,b = cv2.split(cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l,a,b)),cv2.COLOR_LAB2RGB))
