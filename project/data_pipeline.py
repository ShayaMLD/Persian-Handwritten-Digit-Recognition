
# ============================================================
# Persian Handwritten Digit Recognition
# Data Pipeline and Data Augmentation
#
# Project: PersianDigitAI
# Python: 3.12
# TensorFlow: 2.21
#
# وظایف این فایل:
# 1. بارگذاری تصاویر Train
# 2. تقسیم Train به Training و Validation
# 3. بارگذاری مستقل تصاویر Test
# 4. تبدیل تصاویر به Grayscale
# 5. آماده‌سازی داده‌ها برای CNN
# 6. اجرای Data Augmentation
# 7. نمایش نمونه تصاویر اصلی و تغییر یافته
#
# نکته بسیار مهم:
# هیچ تصویری از Test وارد فرآیند آموزش نمی‌شود.
# ============================================================


# ------------------------------------------------------------
# بخش 1: وارد کردن کتابخانه‌ها
# ------------------------------------------------------------

from pathlib import Path
# برای مدیریت مسیر پوشه‌ها و فایل‌ها

import tensorflow as tf
# موتور اصلی یادگیری عمیق پروژه

import matplotlib.pyplot as plt
# برای نمایش تصاویر و نمودارها

import numpy as np
# برای محاسبات عددی و بررسی آرایه تصاویر


# ------------------------------------------------------------
# بخش 2: تنظیمات اصلی پروژه
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
# مسیر پوشه project

ROOT_DIR = PROJECT_DIR.parent
# مسیر پوشه اصلی PersianDigitAI

DATASET_DIR = ROOT_DIR / "dataset"
# مسیر اصلی دیتاست

TRAIN_DIR = DATASET_DIR / "Train"
# مسیر تصاویر آموزشی

TEST_DIR = DATASET_DIR / "Test"
# مسیر تصاویر آزمایشی


IMAGE_HEIGHT = 28
# ارتفاع استاندارد تصاویر

IMAGE_WIDTH = 28
# عرض استاندارد تصاویر

IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)
# ابعاد موردنیاز مدل

CHANNELS = 1
# تعداد کانال‌ها
# عدد 1 یعنی تصویر Grayscale

BATCH_SIZE = 128
# تعداد تصاویر در هر مرحله از آموزش

VALIDATION_SPLIT = 0.10
# ده درصد از Train برای اعتبارسنجی

RANDOM_SEED = 42
# عدد ثابت برای تکرارپذیری تقسیم داده‌ها

NUM_CLASSES = 10
# تعداد کلاس‌های تشخیص ارقام صفر تا نه

CLASS_NAMES = [f"class_{i}" for i in range(NUM_CLASSES)]
# نام دقیق پوشه‌های کلاس‌ها


# ------------------------------------------------------------
# بخش 3: بررسی اولیه مسیرها
# ------------------------------------------------------------

def check_dataset_directories():
    """
    بررسی می‌کند که پوشه‌های Train و Test وجود داشته باشند.
    """

    # بررسی پوشه اصلی دیتاست
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    # بررسی پوشه Train
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"Training directory not found: {TRAIN_DIR}"
        )

    # بررسی پوشه Test
    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Testing directory not found: {TEST_DIR}"
        )

    # بررسی وجود تمام کلاس‌ها در هر دو مجموعه
    for directory in [TRAIN_DIR, TEST_DIR]:

        # دریافت نام پوشه‌های موجود
        existing_classes = {
            folder.name
            for folder in directory.iterdir()
            if folder.is_dir()
        }

        # مقایسه کلاس‌های موجود با کلاس‌های مورد انتظار
        missing_classes = set(CLASS_NAMES) - existing_classes

        # اگر کلاسی وجود نداشته باشد، خطا ایجاد می‌کنیم.
        if missing_classes:
            raise ValueError(
                f"Missing classes in {directory}: {missing_classes}"
            )

        # اطمینان از اینکه کلاس اضافه‌ای وجود ندارد.
        extra_classes = existing_classes - set(CLASS_NAMES)

        if extra_classes:
            raise ValueError(
                f"Unexpected classes in {directory}: {extra_classes}"
            )

    print("[SUCCESS] Dataset directories verified.")


# ------------------------------------------------------------
# بخش 4: تنظیم بهینه‌سازی بارگذاری داده‌ها
# ------------------------------------------------------------

AUTOTUNE = tf.data.AUTOTUNE
# TensorFlow به صورت خودکار تعداد عملیات موازی را تنظیم می‌کند.


# ------------------------------------------------------------
# بخش 5: بارگذاری تصاویر Train
# ------------------------------------------------------------

def load_training_data():
    """
    تصاویر Train را بارگذاری می‌کند.

    ده درصد تصاویر Train برای Validation کنار گذاشته می‌شوند.

    هیچ تصویری از پوشه Test در این تابع استفاده نمی‌شود.
    """

    print("\nLoading Training Dataset...")

    # بارگذاری بخش آموزش
    train_dataset = tf.keras.utils.image_dataset_from_directory(

        # مسیر تصاویر آموزشی
        directory=str(TRAIN_DIR),

        # نام دقیق کلاس‌ها و ترتیب برچسب‌ها
        class_names=CLASS_NAMES,

        # تصاویر به صورت Grayscale خوانده شوند.
        color_mode="grayscale",

        # اندازه ورودی تمام تصاویر
        image_size=IMAGE_SIZE,

        # نوع خروجی برچسب‌ها عدد صحیح باشد.
        label_mode="int",

        # تعداد تصاویر هر Batch
        batch_size=BATCH_SIZE,

        # استفاده از ده درصد داده‌ها برای Validation
        validation_split=VALIDATION_SPLIT,

        # انتخاب قسمت آموزشی
        subset="training",

        # عدد ثابت برای یکسان بودن تقسیم داده‌ها
        seed=RANDOM_SEED,

        # تصاویر آموزشی به صورت تصادفی خوانده شوند.
        shuffle=True
    )

    # بارگذاری بخش اعتبارسنجی
    validation_dataset = tf.keras.utils.image_dataset_from_directory(

        # همان پوشه Train
        directory=str(TRAIN_DIR),

        # همان ترتیب کلاس‌ها
        class_names=CLASS_NAMES,

        # تبدیل تصاویر به Grayscale
        color_mode="grayscale",

        # اندازه تصاویر
        image_size=IMAGE_SIZE,

        # برچسب‌های عدد صحیح
        label_mode="int",

        # اندازه هر Batch
        batch_size=BATCH_SIZE,

        # همان نسبت تقسیم
        validation_split=VALIDATION_SPLIT,

        # انتخاب قسمت اعتبارسنجی
        subset="validation",

        # همان Seed برای جلوگیری از هم‌پوشانی
        seed=RANDOM_SEED,

        # ترتیب تصاویر Validation ثابت باشد.
        shuffle=False
    )

    # آماده‌سازی بارگذاری سریع‌تر داده‌ها
    train_dataset = train_dataset.prefetch(
        buffer_size=AUTOTUNE
    )

    validation_dataset = validation_dataset.prefetch(
        buffer_size=AUTOTUNE
    )

    print("[SUCCESS] Training and Validation datasets loaded.")

    return train_dataset, validation_dataset


# ------------------------------------------------------------
# بخش 6: بارگذاری مستقل تصاویر Test
# ------------------------------------------------------------

def load_testing_data():
    """
    تمام تصاویر Test را بارگذاری می‌کند.

    این مجموعه فقط برای ارزیابی نهایی مدل است.
    """

    print("\nLoading Independent Test Dataset...")

    # بارگذاری تصاویر Test
    test_dataset = tf.keras.utils.image_dataset_from_directory(

        # مسیر پوشه Test
        directory=str(TEST_DIR),

        # ترتیب دقیق کلاس‌ها
        class_names=CLASS_NAMES,

        # تصاویر خاکستری
        color_mode="grayscale",

        # اندازه تصاویر
        image_size=IMAGE_SIZE,

        # برچسب عدد صحیح
        label_mode="int",

        # تعداد تصاویر در هر Batch
        batch_size=BATCH_SIZE,

        # ترتیب تصاویر ثابت بماند.
        shuffle=False
    )

    # آماده‌سازی بارگذاری سریع‌تر
    test_dataset = test_dataset.prefetch(
        buffer_size=AUTOTUNE
    )

    print("[SUCCESS] Independent Test Dataset loaded.")

    return test_dataset


# ------------------------------------------------------------
# بخش 7: تعریف Data Augmentation
# ------------------------------------------------------------

def create_augmentation_layer():
    """
    مجموعه تغییرات کنترل‌شده روی تصاویر را می‌سازد.

    این تغییرات فقط هنگام آموزش مدل فعال می‌شوند.
    تصاویر اصلی دیتاست تغییر نمی‌کنند.
    """

    augmentation = tf.keras.Sequential(

        [

            # چرخش تصادفی حداکثر حدود 10.8 درجه
            tf.keras.layers.RandomRotation(
                factor=0.03,
                fill_mode="reflect"
            ),

            # جابه‌جایی افقی و عمودی حداکثر 8 درصد
            tf.keras.layers.RandomTranslation(
                height_factor=0.08,
                width_factor=0.08,
                fill_mode="reflect"
            ),

            # تغییر تصادفی اندازه تصویر
            tf.keras.layers.RandomZoom(
                height_factor=(-0.08, 0.08),
                width_factor=(-0.08, 0.08),
                fill_mode="reflect"
            ),

            # تغییر ملایم کنتراست تصویر
            tf.keras.layers.RandomContrast(
                factor=0.15
            )

        ],

        name="image_augmentation"
    )

    return augmentation


# ------------------------------------------------------------
# بخش 8: نمایش اطلاعات یک Batch
# ------------------------------------------------------------

def inspect_batch(dataset):
    """
    شکل تصاویر، نوع داده و محدوده مقادیر پیکسل را بررسی می‌کند.
    """

    # دریافت اولین Batch از دیتاست
    images, labels = next(iter(dataset))

    print("\n---------- BATCH INFORMATION ----------")

    # شکل آرایه تصاویر
    print("Image Shape:", images.shape)

    # شکل آرایه برچسب‌ها
    print("Label Shape:", labels.shape)

    # نوع داده تصاویر
    print("Image Data Type:", images.dtype)

    # کمترین مقدار پیکسل
    print("Minimum Pixel Value:", tf.reduce_min(images).numpy())

    # بیشترین مقدار پیکسل
    print("Maximum Pixel Value:", tf.reduce_max(images).numpy())

    # نمایش چند برچسب
    print("Sample Labels:", labels[:10].numpy())

    # نمایش شکل یک تصویر
    print("Single Image Shape:", images[0].shape)

    return images, labels


# ------------------------------------------------------------
# بخش 9: نمایش تصاویر اصلی و Augmented
# ------------------------------------------------------------

def show_augmentation_examples(images, augmentation):
    """
    پنج تصویر اصلی و نسخه تغییر یافته آنها را نمایش می‌دهد.

    ردیف اول: تصاویر اصلی
    ردیف دوم: تصاویر Augmented
    """

    # انتخاب پنج تصویر از Batch
    original_images = images[:5]

    # اعمال تغییرات تصادفی روی تصاویر
    augmented_images = augmentation(
        original_images,
        training=True
    )

    # ساخت صفحه نمایش دو ردیفی
    figure, axes = plt.subplots(
        2,
        5,
        figsize=(14, 6)
    )

    # بررسی پنج تصویر
    for index in range(5):

        # نمایش تصویر اصلی
        axes[0, index].imshow(
            original_images[index].numpy().squeeze(),
            cmap="gray",
            vmin=0,
            vmax=255
        )

        # عنوان تصویر اصلی
        axes[0, index].set_title(
            f"Original {index + 1}"
        )

        # حذف محورهای اضافی
        axes[0, index].axis("off")

        # نمایش تصویر تغییر یافته
        axes[1, index].imshow(
            augmented_images[index].numpy().squeeze(),
            cmap="gray",
            vmin=0,
            vmax=255
        )

        # عنوان تصویر تغییر یافته
        axes[1, index].set_title(
            f"Augmented {index + 1}"
        )

        # حذف محورهای اضافی
        axes[1, index].axis("off")

    # تنظیم فاصله تصاویر
    plt.tight_layout()

    # نمایش تصاویر
    plt.show()


# ------------------------------------------------------------
# بخش 10: تابع اصلی اجرای برنامه
# ------------------------------------------------------------

def main():

    print("=" * 60)
    print("PERSIAN DIGIT - DATA PIPELINE")
    print("=" * 60)

    # بررسی سلامت مسیرهای دیتاست
    check_dataset_directories()

    # بارگذاری Train و Validation
    train_dataset, validation_dataset = load_training_data()

    # بارگذاری Test به صورت کاملاً مستقل
    test_dataset = load_testing_data()

    # ایجاد لایه Data Augmentation
    augmentation = create_augmentation_layer()

    # بررسی اطلاعات Batch آموزشی
    images, labels = inspect_batch(train_dataset)

    # نمایش تصاویر اصلی و تغییر یافته
    show_augmentation_examples(
        images,
        augmentation
    )

    print("\n---------- PIPELINE SUMMARY ----------")

    print("Image Size:", IMAGE_SIZE)

    print("Channels:", CHANNELS)

    print("Classes:", NUM_CLASSES)

    print("Batch Size:", BATCH_SIZE)

    print("Validation Split:", VALIDATION_SPLIT)

    print("Training Samples: 90000")

    print("Validation Samples: 10000")

    print("Testing Samples: 50000")

    print("\n[SUCCESS] Data Pipeline is ready.")

    # برگرداندن دیتاست‌ها برای مراحل بعدی پروژه
    return train_dataset, validation_dataset, test_dataset, augmentation


# ------------------------------------------------------------
# نقطه شروع برنامه
# ------------------------------------------------------------

if __name__ == "__main__":

    # اجرای برنامه و دریافت دیتاست‌های آماده
    train_dataset, validation_dataset, test_dataset, augmentation = main()
