import tensorflow as tf
import keras_tuner as kt
from tensorflow.keras import layers, Model

from feature_smoothing_loss import FeatureSmoothingLoss

class GlobalMaxPool2D(layers.Layer):
    """Channel-wise global max pooling (keeps channel dim)."""
    def call(self, x: tf.Tensor) -> tf.Tensor:
        """
        Apply global max pooling across spatial dimensions

        Args:
            x (tf.Tensor): input tensor of shape (batch_size, height, width, channels)

        Returns:
            tf.Tensor: pooled tensor of shape (batch_size, channels)
        """
        return tf.reduce_max(x, axis=[1, 2])

class GAGMFusion(layers.Layer):
    """
    Global Average and Global Max Fusion layer
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gap = layers.GlobalAveragePooling2D(keepdims=False)
        self.gmp = GlobalMaxPool2D()

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Fuse global average and max pooled features

        Args:
            inputs (tf.Tensor): input feature map of shape (batch_size, height, width, channels)

        Returns:
            tf.Tensor: concatenated features of shape (batch_size, 2 * channels)
        """
        v_avg = self.gap(inputs)
        v_max = self.gmp(inputs)
        return tf.concat([v_avg, v_max], axis=1) # concat along channel dim

class SEVector(layers.Layer):
    """
    Lightweight channel attention layer that uses a simplified version of
    the Squeeze-and-Excitation mechanism to speed up computation
    """
    def __init__(self, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction

    def build(self, input_shape: tf.TensorShape) -> None:
        """
        Build layer components based on input shape

        Args:
            input_shape (tf.TensorShape): shape of the input tensor, expected
            to be (batch_size, 2C), where 2C is the concatenated GAP and GMP features
        """
        C2 = int(input_shape[-1]) # 2C
        r  = max(8, C2 // self.reduction)
        # ReLU(W1 * v_fused)
        self.fc1 = layers.Dense(r, activation='relu', use_bias=False)
        # Sigmoid(W_2 * ReLU(...))
        self.fc2 = layers.Dense(C2, activation='sigmoid', use_bias=False)
        super().build(input_shape)

    def call(self, x: tf.Tensor) -> tf.Tensor: # x is v_fused
        """
        Forward pass through the SEVector attention layer

        Args:
            x (tf.Tensor): input tensor from GAGM fusion layer

        Returns:
            tf.Tensor: Reweighted features with the same shape as input
        """
        w = self.fc2(self.fc1(x))
        return x * w

def build_model(*,
                lr: float,
                dropout: float,
                reduction_ratio: int,
                freeze_stages: int,
                weight_decay: float,
                lambda_fs: float = 0.05,
                aux_loss: bool = False) -> tf.keras.Model:
    """
    Build and compile an ICN-T model

    Args:
        lr (float): learning rate for the AdamW optimizer
        dropout (float): dropout rate applied to the final classifier layer
        reduction_ratio (int): reduction ratio for the SEVector layer to reduce
        connections to improve computation speed
        freeze_stages (int): Number of stage blocks of the ConvNeXT-Tiny backbone
        to freeze
        weight_decay (float): weight decay coefficient for L2 regularization in
        AdaW optimizer
        lambda_fs (float, optional): Weight for the feature smoothing term of the
        auxiliary loss. Defaults to 0.05.
        aux_loss (bool, optional): whether to use auxiliary loss. Defaults to False.

    Returns:
        tf.keras.Model: compiled keras model
    """
    num_classes = 4
    input_size  = (224, 224, 3)

    # ----- 1. backbone: feature extraction -----
    base = tf.keras.applications.ConvNeXtTiny(
        include_top=False, weights='imagenet', input_shape=input_size)
    if freeze_stages > 0:
        for layer in base.layers[:freeze_stages*90]:
            layer.trainable = False

    # ----- 2. GAGM -----
    x = GAGMFusion()(base.output)
    # ----- 3. SEVector -----
    x = SEVector(reduction=reduction_ratio)(x)
    # ----- 4. Classifier -----
    feat_vec = layers.Dense(256, activation='relu', name='feat_vec')(x)
    x = layers.Dropout(dropout)(feat_vec)
    logits = layers.Dense(num_classes, name='logits')(x)

    if aux_loss:
        model = Model(base.input, [logits, feat_vec], name='ICNT_aux')
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay),
            loss={
                'logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                'feat_vec': FeatureSmoothingLoss(lambda_fs=lambda_fs)
            },
            loss_weights={'logits': 1.0, 'feat_vec': 1.0},
            metrics={'logits': 'accuracy'})
    else:
        model = Model(base.input, logits, name='ICNT_tuned')
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy'])

    return model

class HyperModel(kt.HyperModel):
    """
    Keras Tuner HyperModel for hyperparameter optimization of ICN-T model using
    predefined search space
    """
    def build(self, hp: kt.HyperParameters) -> tf.keras.Model:
        """
        Build a model instance with hyperparameters from the search space

        Args:
            hp (kt.HyperParameters): hyperparameters instance with the current
            hyperparameter values sampled from a predefined search space

        Returns:
            tf.keras.Model: Compiled ICN-T model configured with predefined 
            hyperparameters
        """
        return build_model(
            lr=hp.Float('lr', 1e-5, 1e-2, sampling='log'),
            dropout=hp.Float('dropout', 0.1, 0.5, step=0.1),
            reduction_ratio=hp.Int('reduction_ratio', 8, 32, step=8),
            freeze_stages=hp.Int('freeze_stages', 0, 3, step=1),
            weight_decay=hp.Float('weight_decay', 1e-5, 1e-2, sampling='log'),
            aux_loss=False
        )
