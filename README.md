cat << 'EOF' > README.md
# Visual Odometry & Edge AI Segmentation 🚜👁️

An end-to-end perception and ego-motion tracking pipeline designed for agricultural robotics. 

This project tackles the challenge of running highly accurate computer vision models on constrained edge hardware (like a tractor's onboard computer) by marrying custom Deep Learning architectures with Classical Computer Vision techniques.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005C84?style=flat&logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)

---

## 🧠 System Architecture

This pipeline is split into three core engineering pillars:

### 1. The Brain: Attention U-Net (PyTorch)
Agricultural environments are highly noisy (mud, weeds, erratic lighting). Standard U-Nets suffer from false positives because high-frequency noise from the encoder is passed directly via skip connections. 
* **The Solution:** I implemented an **Attention U-Net** from scratch. It uses Additive Attention Gates to spatially filter the encoder's feature maps. By utilizing the decoder's semantic context as a gating signal, the network learns to mathematically erase background noise *before* concatenation.

### 2. The Inner Ear: Visual Odometry (OpenCV)
Running heavy deep learning models at 30 FPS on edge devices is often impossible, resulting in dropped frames. 
* **The Solution:** To maintain real-time tracking between AI inference frames, I implemented a classical **Lucas-Kanade Optical Flow** tracker. By calculating the differential flow vectors of ground textures (Good Features to Track), the system natively derives the robot's forward velocity and steering angle, plotting its trajectory without relying on an external IMU.

### 3. Edge Deployment (MLOps)
A raw `.pth` PyTorch file contains massive overhead for gradient tracking and backpropagation, making it too slow for production inference.
* **The Solution:** I traced the PyTorch execution graph, froze the weights, and exported the model to **ONNX (Open Neural Network Exchange)**. This strips the PyTorch bloat and compiles the model into a hyper-optimized mathematical graph, allowing it to run efficiently on CPU/Edge hardware via `onnxruntime`.

---

## 📂 Repository Structure

* `unet_model.py` - Contains the custom PyTorch implementation of the Attention Gates and the Attention U-Net architecture.
* `export_to_onnx.py` - The MLOps script used to convert the trained `.pth` model into a production-ready `.onnx` graph.
* `production_inference.py` - The final deployment loop. This script ingests video, handles ONNX preprocessing/inference, calculates Optical Flow vectors, and outputs the live telemetry map.

---

## 🚀 How to Run Locally

**1. Clone the repository**
```bash
git clone [https://github.com/AdityaX18/Visual-odometry-and-segmentation.git](https://github.com/AdityaX18/Visual-odometry-and-segmentation.git)
cd Visual-odometry-and-segmentation
