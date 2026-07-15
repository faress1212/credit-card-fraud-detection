"""
إعدادات ومسارات المشروع.

الفكرة إن كل المسارات المهمة متجمعة هنا في مكان واحد،
عشان لو حبينا نغير حاجة (اسم ملف، مكان الفولدر...) نغيرها من هنا بس
مش من جوه كل ملف كود.
"""

import os

# مسار جذر المشروع (الفولدر الرئيسي credit-card-fraud-detection/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# مسارات البيانات
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "creditcard.csv")

# مسار حفظ الموديلات المدربة
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# مسار حفظ الرسومات
FIGURES_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")

# إعدادات ثابتة يستخدمها أكتر من ملف
TARGET_COLUMN = "Class"
TEST_SIZE = 0.2
RANDOM_STATE = 42
