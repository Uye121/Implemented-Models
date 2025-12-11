import os
import numpy as np
import tensorflow as tf
import keras_tuner as kt

from icnt import HyperModel, build_model
from evaluate import (
    plot_model_history, plot_roc_curves, plot_confusion_matrix,
    calculate_roc_auc, evaluate_test_set
)

from google.colab import drive
drive.mount('/content/drive')

def preprocess_data(data_dir: str) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Preprocess the image dataset

    Args:
        data_dir (str): the directory of the dataset

    Returns:
        tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]: the processed training, validation,
        and test dataset
    """
    batch_size = 32
    seed = 2022
    input_shape = (224, 224)
    rng = np.random.default_rng(seed)
    tf.random.set_seed(seed)

    train_ds = tf.keras.utils.image_dataset_from_directory(os.path.join(data_dir, 'Training'),
                                                           seed=rng.integers(500000),
                                                           image_size=input_shape,
                                                           color_mode='grayscale',
                                                           batch_size=batch_size)

    test_val_ds = tf.keras.utils.image_dataset_from_directory(os.path.join(data_dir, 'Testing'),
                                                              seed=rng.integers(500000),
                                                              image_size=input_shape,
                                                              color_mode='grayscale',
                                                              batch_size=batch_size)

    train_ds = train_ds.map(lambda x, y: (x / 255.0, y))

    test_val_ds = test_val_ds.map(lambda x, y: (x / 255.0, y))

    dataset_size = tf.data.experimental.cardinality(test_val_ds).numpy()
    first_half_batches = dataset_size // 2

    val_ds = test_val_ds.take(first_half_batches)
    test_ds = test_val_ds.skip(first_half_batches)

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = (train_ds
                .shuffle(1000)
                .prefetch(AUTOTUNE))

    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds

def main():
    classes = ["No Tumor", "Meningioma", "Glioma", "Pituitary"]
    data_dir = 'drive/MyDrive/Model/Brain Tumor MRI Dataset'

    train_ds, val_ds, test_ds = preprocess_data(data_dir)

    hyper_model = HyperModel()

    checkpoint_dir = 'drive/MyDrive/Model/tmp'

    # Hyperparameter Tuning
    tuner = kt.BayesianOptimization(
        hyper_model,
        objective='val_accuracy',
        max_trials=30,
        directory=checkpoint_dir,
        project_name='ICN-T')
    tuner.reload()

    es = tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)

    tuner.search(train_ds,
                 epochs=25,
                 validation_data=val_ds,
                 callbacks=[es])
    
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print(f"Best hyper-parameters:\n"
          f"lr={best_hps.get('lr'):.2e}  "
          f"dropout={best_hps.get('dropout'):.2f}  "
          f"reduction_ratio={best_hps.get('reduction_ratio')}  "
          f"freeze_stages={best_hps.get('freeze_stages')}")

    # Final training with optimal hyperparameters
    best_model = build_model(**best_hps.values, aux_loss=False)

    # Need to duplicate the y for the auxiliary loss
    train_ds_aux = train_ds.map(lambda x, y: (x, (y, y)))
    val_ds_aux   = val_ds.map(lambda x, y: (x, (y, y)))

    history = best_model.fit(train_ds_aux, epochs=50, validation_data=val_ds_aux,
                             callbacks=[es])
    best_model.save_weights('drive/MyDrive/Model/icnt_best_model.weights.h5')

    # Evaluate model
    plot_model_history(history)

    fpr, tpr, roc_auc, y_true, _, y_pred = calculate_roc_auc(best_model, test_ds, classes)

    print("ROC-AUC Scores:")
    print("-" * 50)
    for i, class_name in enumerate(classes):
        print(f"{class_name}: {roc_auc[i]:.4f}")
    print(f"\nMicro-average ROC-AUC: {roc_auc['micro']:.4f}")
    print(f"Macro-average ROC-AUC: {roc_auc['macro']:.4f}")

    plot_roc_curves(fpr, tpr, roc_auc, classes)
    plot_confusion_matrix(y_true, y_pred, classes)

    test_accuracy = evaluate_test_set(best_model, test_ds)
    print(f"Test Set Accuracy: {test_accuracy:.4f}") # Test accuracy of 98.21%
    
if __name__ == "__main__":
    main()