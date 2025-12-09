import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf

from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
)

def plot_model_history(history):
  # Plot losses
  plt.figure(figsize=(6, 4))
  plt.plot(history.epoch, history.history['logits_loss'], label='train CE')
  plt.plot(history.epoch, history.history['val_logits_loss'], label='val CE')
  plt.plot(history.epoch, history.history['feat_vec_loss'], label='train Lfs')
  plt.plot(history.epoch, history.history['val_feat_vec_loss'], label='val Lfs')
  plt.title('ICN-T losses')
  plt.xlabel('epoch')
  plt.ylabel('loss')
  plt.legend()
  plt.tight_layout()
  plt.show()

  # Plot accuracy
  plt.figure(figsize=(6, 4))
  plt.plot(history.epoch, history.history['logits_accuracy'],     label='train acc')
  plt.plot(history.epoch, history.history['val_logits_accuracy'], label='val acc')
  plt.title('ICN-T accuracy')
  plt.xlabel('epoch')
  plt.ylabel('accuracy')
  plt.legend()
  plt.tight_layout()
  plt.show()

def get_predictions(model, dataset):
    y_true, logits_list = [], []

    for imgs, lbs in dataset:
        raw = model.predict(imgs, verbose=0)

        logits_list.append(raw)
        y_true.append(lbs.numpy())

    logits = np.concatenate(logits_list, axis=0)
    y_true = np.concatenate(y_true, axis=0)

    y_pred_proba = tf.nn.softmax(logits).numpy()
    y_pred = np.argmax(y_pred_proba, axis=1)

    return y_true, y_pred_proba, y_pred

def calculate_roc_auc(model, test_dataset, classes):
    n_classes = len(classes)
    y_true, y_pred_proba, y_pred = get_predictions(model, test_dataset)

    # Binarise ground-truth
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    fpr, tpr, roc_auc = dict(), dict(), dict()

    # Per-class ROC/AUC
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(),
                                               y_pred_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # Macro-average
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    return fpr, tpr, roc_auc, y_true, y_pred_proba, y_pred

def plot_roc_curves(fpr, tpr, roc_auc, classes):
    plt.figure(figsize=(6, 5))

    # Plot individual classes
    colors = ['cyan', 'orange', 'green', 'red']
    for i, color in zip(range(len(classes)), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=1.5, alpha=0.6,
                label=f'{classes[i]} (AUC = {roc_auc[i]:.3f})')

    # Plot random line
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Multi-class ROC Curve (ICN-T)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion matrix (ICN-T)'):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(classes)))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=classes)
    disp.plot(cmap='Blues', values_format='d')
    plt.title(title)
    plt.tight_layout()
    plt.show()

def evaluate_test_set(model, test_ds):
    results = model.evaluate(test_ds, verbose=1, return_dict=True)
    return results['accuracy']