# Machine Learning & Computer Vision Portfolio

**Néstor Enrique Quispe Apaza** · Mechatronics Engineering · Universidad de Tarapacá, Chile

This repository collects hands-on experiments in machine learning, numerical computing and computer vision. Its purpose is to explore how mathematical foundations, neural networks and practical image-processing pipelines can be applied to engineering problems, including automated inspection and intelligent sensing.

## Featured projects

| Project | Approach | Source |
|---|---|---|
| **Clothing image classification** | A fully connected neural network (MLP) trained on Fashion-MNIST; image preprocessing and inference on external images. | [clothes_classifier.py](clothes_classifier.py) |
| **Convolutional image classification** | A CNN with convolution, max pooling, dropout and a 10-class output; preprocessing for grayscale and transparent images. | [clothes_classifier_convolutional.py](clothes_classifier_convolutional.py) |
| **Simulated industrial quality classification** | An Adam-optimized neural network classifies synthetic component measurements into three quality categories. | [adam_example.py](adam_example.py) |
| **Logistic regression** | A NumPy implementation of sigmoid classification, gradient descent, polynomial feature mapping and L2 regularization; a scikit-learn baseline. | [logistic,py](logistic%2Cpy) · [scikit.py](scikit.py) |
| **Linear regression** | Mean-squared-error cost, analytic gradients and batch gradient descent implemented with NumPy. | [FIRSTMACHINE.PY](FIRSTMACHINE.PY) |
| **Neural-network fundamentals** | Exploratory dense layers, normalization, activations and softmax implementations. | [Tensorflow.py](Tensorflow.py) |
| **Numerical interpolation** | Two-point linear interpolation and inverse interpolation. | [interpolar.py](interpolar.py) |

For architecture, data, reproducibility and current limitations, see [Technical project notes](docs/EXPERIMENTS.md).

## Technical stack

- **Python** for numerical methods, data preparation and experimentation.
- **NumPy** and **Matplotlib** for mathematical implementations and visualization.
- **TensorFlow / Keras** for training and evaluating neural networks.
- **scikit-learn** for classical machine-learning baselines.
- **Pillow** for image preprocessing and conversion.

## Getting started

Create an isolated environment from the repository root. The following commands are an illustrative starting point; dependency versions have not been pinned or independently tested against every script.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install numpy matplotlib tensorflow keras scikit-learn pillow
```

Start with a small baseline:

```bash
python scikit.py
python FIRSTMACHINE.PY
```

For the Fashion-MNIST dense-network experiment:

```bash
python clothes_classifier.py
```

The image-classification scripts may download Fashion-MNIST and an external example image, so internet access may be needed. See the technical notes for prerequisites and known limitations.

## Scope and status

These are learning experiments, not production systems. Some files preserve coursework-style exercises and early exploratory implementations; they are included as evidence of practice rather than a claim of original algorithm authorship. Reported model performance is not independently benchmarked here.

Separate computer-vision work explores YOLO-based object counting and model fine-tuning. The source code and training artifacts for that prototype are not included in this repository at present.

## Related research

[RESEARCH-CEI-2026](https://github.com/nesenqa-portfolio/RESEARCH-CEI-2026) — a low-cost GNSS data-logging platform for environmental monitoring, connecting embedded systems, instrumentation and applied research.

## Author

**Néstor Enrique Quispe Apaza**  
Mechatronics Engineering, Universidad de Tarapacá, Chile  
[GitHub profile](https://github.com/nesenqa-portfolio)
