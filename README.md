
# Driver Distraction and Drowsiness Detection

## Project Overview
A student project using Deep Learning and Computer Vision
to detect distracted and drowsy driving behaviors from
pre-recorded videos.

## Objectives
- Detect mobile phone usage.
- Detect prolonged eye closure.
- Detect repeated yawning within a time window.
- Display detection labels and warnings on output videos.

## Technologies
- Python
- PyTorch
- MobileNetV3
- OpenCV
- MediaPipe
- Google Colab

## Project Structure
- notebooks/: Google Colab notebooks
- src/phone/: Phone usage detection
- src/drowsiness/: Eye closure and yawning detection
- src/utils/: Shared video processing functions
- experiments/: Experiment configurations and evaluation
- reports/: Project documentation

## Planned Pipeline
Input Video -> Frame Extraction -> Image Processing
-> Phone Detection / Drowsiness Detection
-> Temporal Analysis -> Warning Output

## Team Responsibilities
- Member A: Phone detection and CNN training.
- Member B: Drowsiness detection and temporal analysis.
- Both: Integration, evaluation and reporting.

## Project Status
Phase 1: Environment setup and project preparation.
