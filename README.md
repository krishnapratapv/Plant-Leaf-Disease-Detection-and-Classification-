# Plant-Leaf-Disease-Detection-and-Classification-
1. Title
Optimal Deep Learning-Based Potato Leaf Disease Detection and Classification (ODL-PLDDC)


2. Description
This project implements a deep learning–based framework for automated detection and classification of potato leaf diseases. It integrates U2Net for background removal, SRGAN for image enhancement, segmentation techniques (thresholding and color index difference), and disease classification using Single Shot MultiBox Detector (SSD) with Optimal Multi-Feature Fusion (OMFF).
The approach is optimized using the RMSProp optimizer, achieving superior accuracy and robustness compared to existing CNN and transfer learning methods.


3. Dataset Information
Dataset Used: PLD dataset (Potato Leaf Disease dataset)
Source: Yuzi Organic Dry Farming Experimental Site imagery and Kaggle resource
Kaggle link: Potato Disease Leaf Dataset (PLD)
Size: 3,256 images categorized into three classes:
Healthy
Early blight
Late blight
Preprocessing: Random rotations, cropping, and horizontal flips were applied for augmentation.


4. Code Information
Main implementation: Code.py
Language: Python 3.6+
Frameworks: TensorFlow/Keras, OpenCV
Includes:
Data preprocessing (background removal, enhancement, segmentation)
SSD-MFF classification model
Training and evaluation with metrics (Accuracy, Precision, Recall, F1, Specificity, MCC)


5.Usage Instructions
Clone the repository and install dependencies.
Prepare dataset in this structure:
data/
  healthy/
  early_blight/
  late_blight/
Run training:
python odl_plddc.py --data_dir ./data --epochs 30 --batch_size 16 --img_size 300
Outputs:
best_model.keras → trained model
results.json → performance metrics


6. Requirements
Python ≥ 3.6
TensorFlow ≥ 2.8
Keras
OpenCV ≥ 4.5
NumPy, SciPy
Install all dependencies:
pip install tensorflow keras opencv-python numpy scipy


7. Methodology
Steps for data processing and modeling:
Background removal using U2Net (proxy in code with HSV masking).
Image enhancement using SRGAN (proxy in code with bicubic upscaling).
Segmentation via thresholding and color index difference.
Classification using SSD with multi-feature fusion.
Optimization with RMSProp and 10-fold cross-validation



8. Citations
Kaggle PLD dataset: Potato Disease Leaf Dataset
https://www.kaggle.com/datasets/rizwan123456789/potato-disease-leaf-datasetpld/data



