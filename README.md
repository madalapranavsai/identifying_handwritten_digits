# # 🧠 Handwritten Digit Recognition using Logistic Regression in PyTorch

A beginner-friendly machine learning project that classifies handwritten digits (0–9) from the MNIST dataset using Logistic Regression implemented in PyTorch.

---

## 📌 Overview

This project demonstrates the complete pipeline of an image classification task:

- Loading dataset (MNIST)
- Preprocessing images
- Building a Logistic Regression model
- Training using gradient descent
- Evaluating model accuracy

---

## ✨ Features

- Uses MNIST dataset
- Built with PyTorch
- Multiclass Logistic Regression
- Training + Evaluation pipeline
- Beginner-friendly project

---

## 🛠️ Tech Stack

- Python  
- PyTorch  
- Torchvision  
- Jupyter Notebook  

---

## 📂 Dataset

**MNIST Dataset**

- 60,000 training images  
- 10,000 testing images  
- Image size: 28 × 28  
- Classes: 10 (digits 0–9)  

Each image is flattened into a 784-dimensional vector.

---

## 🔄 Workflow

1. Load dataset using torchvision  
2. Convert images to tensors  
3. Flatten images (28×28 → 784)  
4. Define Logistic Regression model  
5. Train using CrossEntropyLoss + SGD  
6. Evaluate accuracy on test data  

---

## 🧠 Model Architecture

Input (28×28 image)  
↓  
Flatten (784)  
↓  
Linear Layer (784 → 10)  
↓  
Output (Digit 0–9)

### Model Code

```python
import torch
import torch.nn as nn

class LogisticRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)

    def forward(self, x):
        return self.linear(x)
