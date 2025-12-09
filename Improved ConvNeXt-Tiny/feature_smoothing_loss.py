import tensorflow as tf
from tensorflow.keras import losses

class FeatureSmoothingLoss(losses.Loss):
    def __init__(self, lambda_fs=0.05, name='feature_smooth'):
        super().__init__(name=name)
        self.lambda_fs = lambda_fs

    def call(self, y_true, f_vec):
        classes, _ = tf.unique(y_true)          # (C,)
        num_classes = tf.shape(classes)[0]

        def per_class_loss(c):
            mask   = tf.cast(tf.equal(y_true, c), tf.float32)   # (B,)
            count  = tf.reduce_sum(mask)

            def compute():
                feats_c = tf.boolean_mask(f_vec, mask)          # (N_c, 256)
                center  = tf.reduce_mean(feats_c, axis=0, keepdims=True)
                diff    = feats_c - center
                return tf.reduce_sum(diff ** 2) / count
            return tf.cond(count > 0., compute, lambda: 0.)

        total = tf.reduce_sum(tf.map_fn(per_class_loss, classes, fn_output_signature=tf.float32))
        L_fs  = total / tf.cast(num_classes, tf.float32)
        return self.lambda_fs * L_fs

    @tf.function
    def _per_class_loss(self, f_vec, mask, count, total):
        feats_c = tf.boolean_mask(f_vec, mask)
        center  = tf.reduce_mean(feats_c, axis=0, keepdims=True)
        diff    = feats_c - center
        return total + tf.reduce_sum(diff ** 2) / count