import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Conv2DTranspose, BatchNormalization, Dropout, Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import MeanIoU
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras import backend as K
# imports the Keras backend functions with alias K
# backend is the low-level tensor engine that performs math operations on tensors

def dice_coefficient(y_true, y_pred, smooth=1.0):
    # soft dice - doesnt binarize predictions
    # smooth prevents 0/0 division incase there are no foreground pixels for prediction or GT (ground truth)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def iou_metric(y_true, y_pred, smooth=1.0, threshold=0.5):
    # binarize predictions (0-1) at threshold 0.5
    y_pred_bin = K.cast(K.greater_equal(y_pred, threshold), dtype='float32')
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred_bin)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

def dice_loss(y_true, y_pred, smooth=1.0):
    # Dice loss (1 - dice_coefficient)
    return 1.0 - dice_coefficient(y_true, y_pred, smooth)

def bce_dice_loss(y_true, y_pred):
    # Combined Binary Crossentropy + Dice loss.
    bce = BinaryCrossentropy()(y_true, y_pred)
    dloss = dice_loss(y_true, y_pred)
    return bce + dloss

def binary_focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25, eps=1e-7):
    # FL = - alpha * (1 - p_t)^gamma * log(p_t)
    # where p_t = y_pred if y_true == 1 else 1 - y_pred
    # clip predictions to prevent log(0) error
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(K.clip(y_pred, eps, 1.0 - eps))
    p_t       = tf.where(K.equal(y_true_f, 1), y_pred_f, 1 - y_pred_f)
    alpha_t   = tf.where(K.equal(y_true_f, 1), alpha, 1 - alpha)
    focal_weight = alpha_t * K.pow(1.0 - p_t, gamma)
    loss = - focal_weight * K.log(p_t)
    return K.mean(loss)

def build_unet(IMG_H, IMG_W, IMG_CHANNELS):

    input = Input((IMG_H, IMG_W, IMG_CHANNELS))
    kernel_initializer = 'he_uniform'   # good for ReLU activation

    # Downsampling blocks
    c1 = Conv2D(16, (3,3), padding='same', activation='relu', kernel_initializer='he_uniform')(input)       # 16 filters, (3,3) kernel
    c1 = Dropout(0.1)(c1)       # randomly turn off 10% of neurons in c1 to prevent overfitting
    c1 = Conv2D(16, (3,3), padding='same', activation='relu', kernel_initializer='he_uniform')(c1)      
    p1 = MaxPooling2D((2,2))(c1)
    # Conv -> Dropout -> Conv -> MaxPooling
    # Each Conv with same padding to keep image dimensions same
    # MaxPooling halves the image dimensions

    c2 = Conv2D(32, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p1)
    c2 = Dropout(0.1)(c2)
    c2 = Conv2D(32, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)
    # No of filters are doubled

    c3 = Conv2D(64, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p2)
    c3 = Dropout(0.2)(c3)
    c3 = Conv2D(64, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c3)
    p3 = MaxPooling2D((2, 2))(c3)
    
    c4 = Conv2D(128, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p3)
    c4 = Dropout(0.2)(c4)
    c4 = Conv2D(128, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c4)
    p4 = MaxPooling2D(pool_size=(2, 2))(c4)

    # Bottleneck
    c5 = Conv2D(256, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p4)
    c5 = Dropout(0.3)(c5)
    c5 = Conv2D(256, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c5)

    # Upsampling blocks
    u6 = Conv2DTranspose(128, (2,2), strides=(2,2), padding='same')(c5)
    u6 = concatenate([u6, c4])      # skip connection
    c6 = Conv2D(128, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u6)
    c6 = Dropout(0.2)(c6)
    c6 = Conv2D(128, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c6)
    # ConvTranspose doubles the image dimensions (like undoing of maxpooling)
    
    u7 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = concatenate([u7, c3])
    c7 = Conv2D(64, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u7)
    c7 = Dropout(0.2)(c7)
    c7 = Conv2D(64, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c7)
    
    u8 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = concatenate([u8, c2])
    c8 = Conv2D(32, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u8)
    c8 = Dropout(0.1)(c8)
    c8 = Conv2D(32, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c8)
    
    u9 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = concatenate([u9, c1])
    c9 = Conv2D(16, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u9)
    c9 = Dropout(0.1)(c9)
    c9 = Conv2D(16, (3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c9)

    # output layer
    # use sigmoid for binary segmentation (object vs background), or softmax if there are multiple classes
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c9)

    model = Model(inputs=[input], outputs=[outputs])
    model.compile(
    optimizer=Adam(learning_rate=1e-3),
    # OPTION 1: FOCAL LOSS
    loss=binary_focal_loss,
    # OPTION 2: BCE + DICE LOSS
    # loss=bce_dice_loss,
    metrics=[dice_coefficient, iou_metric]
    )
    model.summary()

    return model