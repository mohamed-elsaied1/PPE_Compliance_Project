# 

# \# Automated PPE Compliance Monitoring System

# 

# \## Project Overview

# An AI-based system for monitoring Personal Protective Equipment (PPE) compliance in industrial environments using deep learning and computer vision.

# 

# The system detects workers and PPE items, identifies potential missing safety equipment, tracks workers in videos, and evaluates PPE compliance over time.

# 

# \## Objectives

# \- Detect workers in images and videos.

# \- Detect PPE equipment and missing PPE indicators.

# \- Track workers across video frames.

# \- Match PPE detections with workers.

# \- Evaluate compliance using temporal evidence.

# \- Generate reports for image and video analysis.

# 

# \## Technologies

# \- Python

# \- PyTorch

# \- YOLOv8

# \- Ultralytics

# \- OpenCV

# \- NumPy

# \- Pandas

# \- Matplotlib

# \- ByteTrack

# \- Jupyter Notebook

# 

# \## PPE Classes

# The detection model supports 12 classes:

# 

# 1\. Helmet

# 2\. Gloves

# 3\. Vest

# 4\. Boots

# 5\. Goggles

# 6\. Person

# 7\. No Helmet

# 8\. No Goggles

# 9\. No Gloves

# 10\. No Boots

# 11\. Forklift

# 12\. No Vest

# 

# \## Model Training

# \- Model: YOLOv8n

# \- Training epochs: 50

# \- Image size: 640

# \- Batch size: 8

# \- Dataset: Construction PPE Dataset

# \- Training images: 800

# \- Validation images: 200

# 

# \## Model Validation Results

# 

# | Metric | Result |

# |---|---:|

# | Precision | 83.51% |

# | Recall | 63.24% |

# | mAP50 | 68.78% |

# | mAP50-95 | 46.66% |

# 

# \## System Architecture

# The project includes the following modules:

# 

# \- Worker Detection

# \- PPE Detection

# \- Pose Estimation

# \- PPE Matching

# \- Compliance Evaluation

# \- Video Processing

# \- Main Pipeline

# 

# Pose estimation was implemented and tested separately and is not currently integrated into the main pipeline.

# 

# \## Project Structure

# 

# ```text

# PPE\_Compliance\_Project/

# │

# ├── configs/

# ├── notebooks/

# ├── src/

# │   ├── detection/

# │   ├── pose/

# │   ├── matching/

# │   ├── compliance/

# │   ├── video/

# │   └── pipeline.py

# │

# ├── results/

# │   └── reports/

# │

# ├── main.py

# ├── requirements.txt

# └── README.md

# ```

# 

# \## Installation

# 

# Clone the repository:

# 

# ```bash

# git clone https://github.com/mohamed-elsaied1/PPE\_Compliance\_Project.git

# cd PPE\_Compliance\_Project

# ```

# 

# Install dependencies:

# 

# ```bash

# pip install -r requirements.txt

# ```

# 

# Install PyTorch separately with the appropriate CUDA configuration if GPU acceleration is required:

# https://pytorch.org/get-started/locally/

# 

# \## Running the System

# 

# Run the main pipeline:

# 

# ```bash

# python main.py --source path/to/image\_or\_video

# ```

# 

# Replace the source path with your image or video file.

# 

# \## Evaluation

# The project includes:

# \- Image-based PPE evaluation.

# \- Video-based worker tracking and PPE evaluation.

# \- Temporal evidence analysis.

# \- JSON evaluation reports.

# 

# \## Limitations

# \- Detection performance depends on image quality, lighting, and camera angle.

# \- Some PPE categories may require more training data.

# \- Uncertain detections require further review.

# \- Pose estimation is currently separate from the main pipeline.

# 

# \## Future Improvements

# \- Improve detection accuracy.

# \- Expand and balance the dataset.

# \- Integrate pose estimation into the main pipeline.

# \- Improve PPE matching and tracking.

# \- Develop a real-time monitoring dashboard.

# 

# \## Author

# Mohamed Elsaied

# 

# \## Project

# Automated PPE Compliance Monitoring in Industrial Environments



