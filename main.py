"""
نقطة تشغيل المشروع بالكامل، خطوة بخطوة.

يتطلب وجود data/raw/creditcard.csv (شوف data/README.md لطريقة التحميل).

تشغيل:
    python main.py
"""

from src.data.load_data import check_data_quality, load_data
from src.features.preprocessing import split_data
from src.models.train_models import (
    build_performance_table,
    get_models,
    print_detailed_report,
    save_model,
    train_model,
)
from src.visualization.eda_plots import (
    plot_amount_distribution,
    plot_class_distribution,
    plot_time_distribution,
)


def main():
    # 1. تحميل البيانات وفحص جودتها
    df = load_data()
    check_data_quality(df)

    # 2. رسومات استكشافية (EDA)
    plot_class_distribution(df)
    plot_amount_distribution(df)
    plot_time_distribution(df)

    # 3. تقسيم البيانات لتدريب واختبار
    X_train, X_test, y_train, y_test = split_data(df)

    # 4. تدريب الموديلات
    models = get_models()
    for name, model in models.items():
        models[name] = train_model(model, X_train, y_train)
        print(f"Training Model: {name} Done")

    # 5. مقارنة أداء الموديلات
    performance_table = build_performance_table(models, X_test, y_test)
    print("\nمقارنة أداء الموديلات:")
    print(performance_table.round(4))

    # 6. تقرير تفصيلي لأفضل موديل حسب roc_auc
    best_model_name = performance_table["roc_auc"].idxmax()
    print(f"\nتقرير تفصيلي لأفضل موديل (حسب ROC-AUC): {best_model_name}")
    print_detailed_report(models[best_model_name], X_test, y_test)

    # 7. حفظ أفضل موديل
    save_model(models[best_model_name], "best_model.pkl")


if __name__ == "__main__":
    main()
