import tensorflow as tf
from tensorflow.keras import losses

class FeatureSmoothingLoss(losses.Loss):
    """
    Feature smoothing loss for intra-class feature
    """
    def __init__(self, lambda_fs: float = 0.05, name: str = 'feature_smooth'):
        super().__init__(name=name)
        self.lambda_fs = lambda_fs

    def call(self, y_true: tf.Tensor, f_vec: tf.Tensor) -> tf.Tensor:
        """
        Compute the feature smoothing loss

        Args:
            y_true (tf.Tensor): true class labels
            f_vec (tf.Tensor): feature vectors from model's penultimate layer

        Returns:
            tf.Tensor: loss value weighted by lambda_fs
        """
        classes, _ = tf.unique(y_true)          # (C,)
        num_classes = tf.shape(classes)[0]

        def per_class_loss(c: tf.Tensor):
            """
            Compute feature smoothing loss for a single class.

            Args:
                c (tf.Tensor): Class index for which to compute loss

            Returns:
                tf.Tensor: Per-class loss
            """
            mask   = tf.cast(tf.equal(y_true, c), tf.float32)   # (B,)
            count  = tf.reduce_sum(mask)

            def compute() -> tf.Tensor:
                """
                Compute the intra-class feature variance

                Returns:
                    tf.Tensor: mean squared distance of class features from their
                    class centroid
                """
                feats_c = tf.boolean_mask(f_vec, mask)          # (N_c, 256)
                center  = tf.reduce_mean(feats_c, axis=0, keepdims=True)
                diff    = feats_c - center
                return tf.reduce_sum(diff ** 2) / count
            return tf.cond(count > 0., compute, lambda: 0.)

        total = tf.reduce_sum(tf.map_fn(per_class_loss, classes, fn_output_signature=tf.float32))
        L_fs  = total / tf.cast(num_classes, tf.float32)
        return self.lambda_fs * L_fs

    @tf.function
    def _per_class_loss(self, f_vec: tf.Tensor, mask: tf.Tensor,
                        count: tf.Tensor, total: tf.Tensor) -> tf.Tensor:
        """
        Compute the per-class loss

        Args:
            f_vec (tf.Tensor): Feature vector of shape (batch size, feature dim)
            mask (tf.Tensor): boolean mask of shape (batch size,)
            count (tf.Tensor): scalar count of samples in current class
            total (tf.Tensor): total accumulated loss

        Returns:
            tf.Tensor: updated total accumulated loss
        """
        feats_c = tf.boolean_mask(f_vec, mask)
        center  = tf.reduce_mean(feats_c, axis=0, keepdims=True)
        diff    = feats_c - center
        return total + tf.reduce_sum(diff ** 2) / count