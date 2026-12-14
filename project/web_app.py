
# ============================================================
# Persian Handwritten Digit Recognition - Web Application
# Streamlit + TensorFlow
# ============================================================

# کتابخانه مدیریت مسیرها
from pathlib import Path

# کتابخانه محاسبات عددی
import numpy as np

# کتابخانه پردازش تصاویر
from PIL import Image, ImageOps

# کتابخانه ساخت رابط کاربری تحت وب
import streamlit as st

# کتابخانه یادگیری عمیق
import tensorflow as tf


# ============================================================
# 1. Project settings
# ============================================================

# مسیر اصلی پروژه
ROOT_DIR = Path(__file__).resolve().parent.parent

# مسیر مدل آموزش‌دیده
MODEL_PATH = ROOT_DIR / "models" / "persian_digit_cnn.keras"

# ارقام فارسی
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

# اندازه ورودی شبکه CNN
IMAGE_SIZE = 28


# ============================================================
# 2. Web page configuration
# ============================================================

st.set_page_config(
    page_title="Persian Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

st.title("🔢 تشخیص ارقام دست‌نویس فارسی")

st.write(
    "یک تصویر شامل یک رقم دست‌نویس فارسی انتخاب کنید "
    "تا مدل CNN آن را تشخیص دهد."
)


# ============================================================
# 3. Load trained model
# ============================================================

# cache_resource باعث می‌شود مدل در هر بار تعامل
# با صفحه مجدداً از روی دیسک بارگذاری نشود
@st.cache_resource
def load_trained_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    return model


# ============================================================
# 4. Image preprocessing
# ============================================================

def prepare_image(image, image_type):

    # اصلاح جهت تصویر
    image = ImageOps.exif_transpose(image)

    # تبدیل تصویر به خاکستری
    image = image.convert("L")

    if image_type == "Dataset":

        # برای تصاویر دیتاست هیچ تغییر اضافی اعمال نمی‌کنیم
        # تا ورودی شبیه تصاویر زمان آموزش باشد
        final_image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

    else:

        # حالت تصویر واقعی گوشی:
        # رقم تیره روی زمینه روشن

        # معکوس کردن رنگ‌ها
        image = ImageOps.invert(image)

        # افزایش کنتراست
        image = ImageOps.autocontrast(image)

        # حذف بخش‌های کم‌رنگ پس‌زمینه
        image = image.point(
            lambda pixel: 255 if pixel > 90 else 0
        )

        # پیدا کردن محدوده رقم
        bbox = image.getbbox()

        if bbox is None:
            raise ValueError(
                "هیچ رقمی در تصویر پیدا نشد."
            )

        # برش تصویر اطراف رقم
        image = image.crop(bbox)

        # تغییر اندازه با حفظ نسبت تصویر
        image.thumbnail(
            (20, 20),
            Image.Resampling.LANCZOS
        )

        # ساخت تصویر 28 در 28 با زمینه مشکی
        final_image = Image.new(
            "L",
            (IMAGE_SIZE, IMAGE_SIZE),
            0
        )

        # محاسبه موقعیت مرکزی رقم
        x = (IMAGE_SIZE - image.width) // 2
        y = (IMAGE_SIZE - image.height) // 2

        # قرار دادن رقم در مرکز
        final_image.paste(image, (x, y))

    # تبدیل تصویر به آرایه عددی
    image_array = np.asarray(
        final_image,
        dtype=np.float32
    )

    # تبدیل به ابعاد موردنیاز مدل
    image_array = image_array.reshape(
        1, IMAGE_SIZE, IMAGE_SIZE, 1
    )

    # مدل خودش Rescaling دارد؛ بنابراین
    # اینجا پیکسل‌ها را بر 255 تقسیم نمی‌کنیم
    return image_array, final_image


# ============================================================
# 5. Select image source
# ============================================================

st.subheader("۱. انتخاب نوع تصویر")

image_type = st.radio(
    "نوع تصویر ورودی:",
    ["عکس گوشی", "تصویر دیتاست"],
    horizontal=True
)

# تبدیل انتخاب کاربر به مقدار داخلی
if image_type == "تصویر دیتاست":
    selected_type = "Dataset"
else:
    selected_type = "Phone"


# ============================================================
# 6. Upload image
# ============================================================

st.subheader("۲. انتخاب یا گرفتن عکس")

uploaded_file = st.file_uploader(
    "تصویر رقم را انتخاب کنید",
    type=["jpg", "jpeg", "png", "bmp"]
)

# در صورت انتخاب تصویر
if uploaded_file is not None:

    try:

        # بارگذاری تصویر
        original_image = Image.open(uploaded_file)

        # نمایش تصویر اصلی
        st.image(
            original_image,
            caption="تصویر اصلی",
            width=250
        )

        # آماده‌سازی تصویر
        image_array, processed_image = prepare_image(
            original_image,
            selected_type
        )

        # نمایش تصویر پردازش‌شده
        st.subheader("۳. تصویر آماده‌شده")

        st.image(
            processed_image.resize(
                (140, 140),
                Image.Resampling.NEAREST
            ),
            caption="ورودی مدل CNN - اندازه 28×28",
            width=140
        )

        # دکمه تشخیص
        if st.button(
            "تشخیص رقم",
            type="primary",
            use_container_width=True
        ):

            # بارگذاری مدل آموزش‌دیده
            model = load_trained_model()

            # پیش‌بینی
            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            # پیدا کردن رقم با بیشترین احتمال
            predicted_digit = int(
                np.argmax(predictions)
            )

            # محاسبه درصد اطمینان
            confidence = float(
                np.max(predictions) * 100
            )

            # نمایش نتیجه
            st.success(
                f"رقم تشخیص داده شده: "
                f"{PERSIAN_DIGITS[predicted_digit]}"
            )

            st.metric(
                label="میزان اطمینان مدل",
                value=f"{confidence:.2f}%"
            )

    except Exception as error:

        st.error(f"خطا در پردازش تصویر: {error}")


# ============================================================
# 7. Footer
# ============================================================

st.divider()

st.caption(
    "Persian Handwritten Digit Recognition | "
    "CNN + TensorFlow + Streamlit"
)
