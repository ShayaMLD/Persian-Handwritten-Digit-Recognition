<div dir="rtl" align="right" lang="fa">

<h1>تشخیص ارقام دست‌نویس فارسی</h1>

<p>تصویر یک رقم فارسی از ۰ تا ۹ را در برنامه بارگذاری کنید تا شبکهٔ عصبی کانولوشنی (CNN) آن را تشخیص دهد. مدل آموزش‌دیده همراه پروژه است و برای اجرای برنامه به مجموعه‌داده نیاز ندارید.</p>

<h2>نصب و اجرای برنامه</h2>

<p>ابتدا پایتون ۳٫۱۲ نسخهٔ ۶۴ بیتی را نصب کنید. فایل ZIP مخزن را از منوی <bdi>Code → Download ZIP</bdi> بگیرید و از حالت فشرده خارج کنید. ترمینال را در پوشه‌ای باز کنید که فایل <code>requirements.txt</code> در آن است.</p>

<p><strong>ویندوز</strong></p>
<pre dir="ltr" align="left"><code>py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run project/web_app.py</code></pre>

<p><strong>لینوکس یا مک با پایتون ۳٫۱۲</strong></p>
<pre dir="ltr" align="left"><code>python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run project/web_app.py</code></pre>

<p>نشانی محلی نمایش‌داده‌شده در ترمینال را در مرورگر باز کنید. تصویر یک رقم را با قالب PNG، JPEG یا BMP انتخاب کنید و دکمهٔ تشخیص را بزنید.</p>

<h2>مجموعه‌دادهٔ ارقام فارسی</h2>

<p>مجموعهٔ <bdi>Persian HandWritten Digits</bdi> را کاربر <bdi>amirmahdiabbootalebi</bdi> در کگل با مجوز <bdi>CC0</bdi> منتشر کرده است. طبق توضیح سازنده، تصاویر با یک شبکهٔ مولد تخاصمی (GAN) برای شبیه‌سازی ظاهر دست‌خط فارسی تولید شده‌اند. مجموعه شامل ۱۵۰٬۰۰۰ تصویر ۲۸×۲۸ پیکسلی است و از هر رقم ۰ تا ۹ دقیقاً ۱۵٬۰۰۰ نمونه دارد.</p>

<p><a href="https://github.com/ShayaMLD/Persian-Handwritten-Digit-Recognition/releases/download/dataset-v1/persian-handwritten-digits.zip">دانلود فایل ZIP دیتاست از گیت‌هاب</a> · <a href="https://www.kaggle.com/datasets/amirmahdiabbootalebi/persian-handwritten-digits">صفحهٔ اصلی دیتاست در کگل</a></p>

<p>برای آموزش با این داده‌ها، فایل ZIP را باز کنید و دو پوشهٔ <code>Train</code> و <code>Test</code> را در پوشهٔ <code>dataset</code> کنار <code>README.md</code> قرار دهید. هر تصویر یک رقم دارد و نام پوشهٔ آن برچسب رقم را مشخص می‌کند. بخش آموزش ۱۰۰٬۰۰۰ تصویر و بخش آزمون ۵۰٬۰۰۰ تصویر دارد.</p>
<h2>آموزش دوبارهٔ مدل</h2>

<p>برای آموزش، تصاویر برچسب‌دار خود را در پوشهٔ <code>dataset</code> در ریشهٔ پروژه قرار دهید. در هر دو بخش زیر ده زیرپوشه با نام‌های <code>class_0</code> تا <code>class_9</code> بسازید و تصویر هر رقم را در پوشهٔ همان رقم بگذارید. تصاویر آزمون را جدا از تصاویر آموزش انتخاب کنید.</p>
<pre dir="ltr" align="left"><code>dataset/Train/class_0/ … class_9/
dataset/Test/class_0/  … class_9/</code></pre>

<p>فایل <code>project/data_pipeline.py</code> تصاویر را به اندازهٔ ۲۸×۲۸ و تک‌کاناله تبدیل می‌کند و ۱۰٪ از تصاویر بخش آموزش را برای اعتبارسنجی کنار می‌گذارد. برای افزایش تنوع داده‌های آموزشی از چرخش، جابه‌جایی، بزرگ‌نمایی و تغییر کنتراست استفاده می‌شود.</p>

<p>فایل <code>project/model_trainer.py</code> شبکه‌ای با چهار لایهٔ کانولوشن را با بهینه‌ساز Adam، اندازهٔ دستهٔ ۱۲۸ و حداکثر ۳۰ دوره آموزش می‌دهد. توقف زودهنگام و انتخاب بهترین مدل بر اساس خطای اعتبارسنجی انجام می‌شود. در پایان، مدل ذخیره‌شده روی بخش آزمون ارزیابی می‌شود.</p>

<p>آموزش دوباره فایل <code>models/persian_digit_cnn.keras</code> را بازنویسی می‌کند. اگر می‌خواهید مدل اولیه را نگه دارید، پیش از اجرای دستور زیر یک کپی از آن بردارید.</p>
<pre dir="ltr" align="left"><code>.\.venv\Scripts\python.exe project/model_trainer.py</code></pre>
<p>در لینوکس و مک به‌جای مسیر پایتون ویندوز از <code>.venv/bin/python</code> استفاده کنید. گزارش دوره‌ها در <code>results/training_log.csv</code> و نمودار آموزش در <code>results/training_history.png</code> ذخیره می‌شود.</p>

</div>

