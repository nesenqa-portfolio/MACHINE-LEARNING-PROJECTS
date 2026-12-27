# Technical project notes

[Back to portfolio overview](../README.md)

These notes describe the implementation currently present in this repository. The scripts are educational experiments and different stages of the same learning process. No new benchmark results or source-code changes accompany these notes.

## 1. Image classification: dense network vs. CNN

**Files:** [clothes_classifier.py](../clothes_classifier.py) · [clothes_classifier_convolutional.py](../clothes_classifier_convolutional.py)

**Objective:** Explore two neural-network architectures for recognizing clothing in grayscale images, then investigate how the models handle images outside the training distribution.

| Aspect | Dense network | Convolutional network |
|---|---|---|
| Training data | Fashion-MNIST | Fashion-MNIST |
| Input | 28 × 28 normalized grayscale image | 28 × 28 × 1 normalized grayscale image |
| Feature extraction | Flattened pixels; two dense ReLU layers (128 units each) | Two convolutional blocks (32 and 64 filters), each with 2 × 2 max pooling |
| Classifier | 10 output logits | Dense ReLU layer (128 units), dropout (0.25), 10 output logits |
| Loss | Sparse categorical cross-entropy, from logits | Sparse categorical cross-entropy, from logits |
| Optimizer | Adam (learning rate 0.001) | Adam (learning rate 0.001) |
| Training configuration | 5 epochs, batch size 32 | 5 epochs, batch size 32 |
| Evaluation | Calls model.evaluate on the Fashion-MNIST test set | Logs training accuracy; does not currently evaluate the full test set |

The dense experiment resizes external images to 28 × 28, converts them to grayscale and inverts them. The CNN experiment additionally handles transparent images, estimates the background from corner pixels, and applies a low-intensity threshold. Both use softmax to convert model logits into class probabilities for display.

**Run from the repository root:**

```bash
python clothes_classifier.py
python clothes_classifier_convolutional.py
```

The scripts load Fashion-MNIST through Keras and fetch an external example image via an embedded URL. Network access, dataset availability and a graphical display for Matplotlib may affect execution. Image URLs can change or become unavailable.

**Next validation:** Evaluate both architectures on the same held-out test set, record accuracy and per-class confusion matrices, and repeat training with fixed random seeds. Test external photos separately, since their backgrounds and viewpoints differ from the dataset. The confidence of a single prediction is not a measurement of overall model accuracy.

## 2. Industrial component grading (simulated data)

**File:** [adam_example.py](../adam_example.py)

**Objective:** Explore how a neural-network classifier could support quality inspection using engineered measurements. This is a simulated proof of concept, not a validated factory inspection system.

- Generates 300 synthetic samples for each of three component-quality classes (900 total).
- Uses four synthetic features representing component characteristics such as reflectance, board resistance, thickness and temperature shift.
- Trains a neural network with ReLU hidden layers of 25 and 15 units, L2 regularization, and three output logits.
- Applies Adam optimization and sparse categorical cross-entropy (from logits).
- Produces a predicted quality class and per-class scores for a synthetic example component.

```bash
python adam_example.py
```

**Next validation:** Use a fixed train/validation/test split; assess generalization, class-specific error rates and input scaling. Real inspection would require calibrated sensors, labeled components, traceable measurement units and independent acceptance criteria.

## 3. Classical machine-learning and optimization

| File | Concepts explored | Status |
|---|---|---|
| [FIRSTMACHINE.PY](../FIRSTMACHINE.PY) | Synthetic linear data; squared-error cost; partial derivatives with respect to weight and bias; batch gradient-descent function. | Prints initial cost and gradients; the descent function is defined but not called in the script. |
| [logistic,py](../logistic%2Cpy) | Sigmoid classification, binary cross-entropy, vector weights, gradient descent, polynomial mapping and L2-regularized cost/gradient functions. | Learning script with toy data; no held-out evaluation. The filename uses a comma. |
| [scikit.py](../scikit.py) | Logistic regression using scikit-learn on a small synthetic feature matrix. | Predicts and scores on its training data only. |
| [Tensorflow.py](../Tensorflow.py) | Normalization, Keras Sequential layers, sigmoid/softmax, manual dense-layer operations with NumPy, and logits conventions. | Exploratory notes: references to undefined or mismatched variables mean this is not currently a standalone runnable example. |
| [interpolar.py](../interpolar.py) | Linear interpolation and inverse interpolation from two points. | Simple numerical-methods utility; distinct input coordinates are required. |
| [linear_example.py](../linear_example.py) | Reserved file. | Empty placeholder, not an implemented experiment. |

Some functions retain educational assignment markers; these should be read as learning exercises, not claims of original research. Before sharing or reusing course materials, confirm the applicable course policies and attribution requirements.

Example entry points:

```bash
python FIRSTMACHINE.PY
python "logistic,py"
python scikit.py
python interpolar.py
```

## 4. Separate computer-vision prototype: YOLO object counting

**Status:** Separate experimental project; implementation and trained weights are not included in this repository.

This prototype investigates using object detection for counting physical items in camera images. Its high-level workflow comprises:

1. Capture and label representative images.
2. Train a YOLO detector and export the trained weights.
3. Perform inference and count detected objects by category.
4. Record counts along with measurement timestamps.
5. Refine the model with additional labeled samples, retaining earlier samples to reduce forgetting of previous classes.

A separate version explores fine-tuning from previous weights and GPU training through Google Colab, with local capture and inference. Model accuracy, training duration and deployment reliability have not been established by a public benchmark. The architecture and source should be reviewed before adding them here; datasets, business records and model weights are not needed for this documentation.

**Engineering evaluation plan:** Measure precision, recall and counting error on held-out images with varied lighting, viewpoints and occlusion. Record performance by class, inference time and the training configuration alongside each model version.

## Reproducibility checklist

- Pin Python and library versions once a clean environment has been verified.
- Record dataset provenance, split strategy, random seed and model configuration.
- Report held-out metrics separately from training metrics and single-image confidence.
- Add representative non-sensitive demo images and expected command outputs.
- Keep generated weights, environments, credentials and private datasets outside version control.

These steps describe prospective improvements rather than completed work.
