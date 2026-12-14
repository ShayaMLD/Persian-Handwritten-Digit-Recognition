
# ============================================================
# Persian Handwritten Digit Recognition
# Stage 7: CNN Model Architecture and Training
# ============================================================

# کتابخانه os برای ساخت پوشه‌ها و مدیریت مسیر فایل‌ها
import os

# کتابخانه matplotlib برای رسم نمودارهای آموزش
import matplotlib.pyplot as plt

# TensorFlow برای ساخت و آموزش شبکه عصبی
import tensorflow as tf

# ابزارهای لازم برای ساخت مدل
from tensorflow.keras import layers, models

# Callbackهای موردنیاز برای کنترل فرایند آموزش
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    CSVLogger
)

# توابع آماده‌شده در مرحله ششم را وارد می‌کنیم
from data_pipeline import (
    check_dataset_directories,
    load_training_data,
    load_testing_data,
    create_augmentation_layer
)


# ============================================================
# 1. Project paths and training configuration
# ============================================================

# مسیر پوشه اصلی پروژه
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# مسیر ذخیره مدل‌های آموزش‌دیده
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

# مسیر ذخیره نمودارها و گزارش‌ها
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# آدرس فایل مدل نهایی
MODEL_PATH = os.path.join(MODEL_DIR, "persian_digit_cnn.keras")

# آدرس فایل ثبت نتایج هر Epoch
LOG_PATH = os.path.join(RESULTS_DIR, "training_log.csv")

# تعداد کلاس‌ها: ارقام صفر تا نه
NUM_CLASSES = 10

# تعداد Epochهای حداکثری آموزش
EPOCHS = 30


# ============================================================
# 2. Create required directories
# ============================================================

def create_project_directories():

    # اگر پوشه models وجود نداشته باشد، آن را ایجاد می‌کنیم
    os.makedirs(MODEL_DIR, exist_ok=True)

    # اگر پوشه results وجود نداشته باشد، آن را ایجاد می‌کنیم
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Project directories are ready.")


# ============================================================
# 3. Build CNN model
# ============================================================

def build_cnn_model(augmentation_layer):

    # ورودی مدل:
    # 28 = ارتفاع تصویر
    # 28 = عرض تصویر
    # 1 = تعداد کانال‌های تصویر خاکستری
    input_layer = layers.Input(shape=(28, 28, 1), name="input_image")

    # در زمان آموزش، تغییرات کنترل‌شده روی تصاویر اعمال می‌شود
    # در زمان اعتبارسنجی و پیش‌بینی، این تغییرات غیرفعال هستند
    x = augmentation_layer(input_layer)

    # تبدیل محدوده پیکسل‌ها از 0 تا 255 به 0 تا 1
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(x)

    # ----------------------------
    # Convolutional Block 1
    # ----------------------------

    # استخراج 32 نوع ویژگی تصویری با فیلترهای 3 در 3
    x = layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2d_1"
    )(x)

    # پایدارتر کردن توزیع مقادیر خروجی لایه قبلی
    x = layers.BatchNormalization(name="batch_norm_1")(x)

    # استخراج مجدد ویژگی‌های سطح پایین و ترکیبی
    x = layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2d_2"
    )(x)

    # کاهش ابعاد نقشه ویژگی
    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        name="max_pool_1"
    )(x)

    # جلوگیری از بیش‌برازش
    x = layers.Dropout(0.20, name="dropout_1")(x)

    # ----------------------------
    # Convolutional Block 2
    # ----------------------------

    # افزایش تعداد فیلترها به 64 برای استخراج ویژگی‌های پیچیده‌تر
    x = layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2d_3"
    )(x)

    # نرمال‌سازی خروجی لایه
    x = layers.BatchNormalization(name="batch_norm_2")(x)

    # استخراج ویژگی‌های تکمیلی
    x = layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2d_4"
    )(x)

    # کاهش دوباره ابعاد ویژگی‌ها
    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        name="max_pool_2"
    )(x)

    # کنترل بیش‌برازش
    x = layers.Dropout(0.25, name="dropout_2")(x)

    # ----------------------------
    # Classification Block
    # ----------------------------

    # تبدیل نقشه‌های ویژگی چندبعدی به یک بردار یک‌بعدی
    x = layers.Flatten(name="flatten")(x)

    # لایه متراکم با 128 نورون برای یادگیری الگوهای نهایی
    x = layers.Dense(
        units=128,
        activation="relu",
        name="dense_1"
    )(x)

    # کنترل بیش‌برازش در بخش طبقه‌بندی
    x = layers.Dropout(0.35, name="dropout_3")(x)

    # لایه خروجی با 10 نورون، یکی برای هر رقم
    # Softmax احتمال تعلق تصویر به هر کلاس را تولید می‌کند
    output_layer = layers.Dense(
        units=NUM_CLASSES,
        activation="softmax",
        name="output"
    )(x)

    # اتصال لایه ورودی و خروجی و ساخت مدل نهایی
    model = models.Model(
        inputs=input_layer,
        outputs=output_layer,
        name="Persian_Digit_CNN"
    )

    # تنظیم روش یادگیری و معیارهای ارزیابی
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),

        # چون برچسب‌ها عدد صحیح 0 تا 9 هستند،
        # از sparse_categorical_crossentropy استفاده می‌کنیم
        loss="sparse_categorical_crossentropy",

        # دقت طبقه‌بندی را هنگام آموزش و اعتبارسنجی محاسبه می‌کنیم
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 4. Configure training callbacks
# ============================================================

def create_callbacks():

    # اگر val_loss برای 5 دوره بهتر نشود، آموزش متوقف می‌شود
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    # اگر val_loss برای 3 دوره بهتر نشود،
    # نرخ یادگیری نصف می‌شود
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )

    # فقط بهترین نسخه مدل بر اساس کمترین val_loss ذخیره می‌شود
    model_checkpoint = ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    # نتایج هر دوره آموزش در فایل CSV ثبت می‌شوند
    csv_logger = CSVLogger(
        filename=LOG_PATH,
        append=False
    )

    return [
        early_stopping,
        reduce_lr,
        model_checkpoint,
        csv_logger
    ]


# ============================================================
# 5. Plot training history
# ============================================================

def plot_training_history(history):

    # اطلاعات دقت و خطا از تاریخچه آموزش دریافت می‌شوند
    accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]

    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    # شماره دوره‌های آموزش
    epochs_range = range(1, len(accuracy) + 1)

    # ایجاد دو نمودار کنار یکدیگر
    plt.figure(figsize=(14, 5))

    # نمودار دقت
    plt.subplot(1, 2, 1)

    plt.plot(
        epochs_range,
        accuracy,
        label="Training Accuracy"
    )

    plt.plot(
        epochs_range,
        val_accuracy,
        label="Validation Accuracy"
    )

    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # نمودار خطا
    plt.subplot(1, 2, 2)

    plt.plot(
        epochs_range,
        loss,
        label="Training Loss"
    )

    plt.plot(
        epochs_range,
        val_loss,
        label="Validation Loss"
    )

    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    # ذخیره نمودار در پوشه results
    plot_path = os.path.join(
        RESULTS_DIR,
        "training_history.png"
    )

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)

    print(f"Training chart saved: {plot_path}")

    # نمایش نمودارها
    plt.show()


# ============================================================
# 6. Main training process
# ============================================================

def main():

    print("\n========== Persian Digit CNN Training ==========\n")

    # ساخت پوشه‌های موردنیاز
    create_project_directories()

    # اطمینان از صحیح بودن ساختار پوشه‌های دیتاست
    check_dataset_directories()

    # بارگذاری داده‌های آموزش و اعتبارسنجی
    print("\nLoading training and validation datasets...")

    train_dataset, validation_dataset = load_training_data()

    # بارگذاری مجموعه تست مستقل
    print("\nLoading test dataset...")

    test_dataset = load_testing_data()

    # ساخت لایه افزایش داده
    augmentation_layer = create_augmentation_layer()

    # ساخت مدل CNN
    print("\nBuilding CNN model...")

    model = build_cnn_model(augmentation_layer)

    # نمایش ساختار مدل و تعداد پارامترها
    model.summary()

    # آماده‌سازی Callbackها
    callbacks = create_callbacks()

    # شروع آموزش
    print("\nStarting model training...\n")

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # پس از پایان آموزش، بهترین مدل ذخیره‌شده را بارگذاری می‌کنیم
    print("\nLoading the best saved model...")

    best_model = tf.keras.models.load_model(MODEL_PATH)

    # ارزیابی نهایی فقط روی مجموعه Test
    # این مجموعه در آموزش و اعتبارسنجی استفاده نشده است
    print("\nEvaluating model on the independent test dataset...")

    test_loss, test_accuracy = best_model.evaluate(
        test_dataset,
        verbose=1
    )

    # نمایش نتیجه ارزیابی
    print("\n========== Final Test Results ==========")

    print(f"Test Loss: {test_loss:.4f}")

    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    print(f"\nBest model saved at: {MODEL_PATH}")

    # رسم و ذخیره نمودارهای آموزش
    plot_training_history(history)

    print("\nTraining process completed successfully.")


# اجرای تابع اصلی فقط زمانی که این فایل مستقیماً اجرا شود
if __name__ == "__main__":
    main()
