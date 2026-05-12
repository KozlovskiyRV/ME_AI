import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix, 
                             classification_report, roc_curve, 
                             roc_auc_score)
import pickle
import os

# Кэшируем загрузку датасета
@st.cache_resource
def load_data():
    """Загрузить датасет с использованием ucimlrepo или из локального файла"""
    try:
        # Сначала пытаемся загрузить с UCI
        try:
            from ucimlrepo import fetch_ucirepo
            dataset = fetch_ucirepo(id=601)
            X = dataset.data.features
            y = dataset.data.targets
            
            # Объединяем признаки и целевую переменную
            data = pd.concat([X, y], axis=1)
            st.info("✓ Данные загружены с UCI Machine Learning Repository")
            return data
        except Exception as uci_error:
            st.warning(f"Не удалось загрузить с UCI: {uci_error}")
            # Пытаемся загрузить локальный файл
            local_path = "data/predictive_maintenance.csv"
            if os.path.exists(local_path):
                data = pd.read_csv(local_path)
                st.info(f"✓ Данные загружены из файла: {local_path}")
                return data
            else:
                raise Exception(f"Файл {local_path} не найден и не удалось загрузить с UCI")
    except Exception as e:
        st.error(f"Ошибка при загрузке датасета: {e}")
        return None

def preprocess_data(data):
    """Предобработка данных"""
    # Копируем данные
    data = data.copy()
    
    # Удаляем ненужные столбцы
    columns_to_drop = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    data = data.drop(columns=[col for col in columns_to_drop if col in data.columns])
    
    # Переименуем целевую переменную если нужно
    if 'Machine failure' in data.columns:
        y = data['Machine failure']
        X = data.drop(columns=['Machine failure'])
    elif 'Target' in data.columns:
        y = data['Target']
        X = data.drop(columns=['Target'])
    else:
        # Предполагаем, что последний столбец - целевая переменная
        y = data.iloc[:, -1]
        X = data.iloc[:, :-1]
    
    # Преобразование категориальной переменной Type
    if 'Type' in X.columns:
        le = LabelEncoder()
        X['Type'] = le.fit_transform(X['Type'])
    
    # Проверка на пропущенные значения
    X = X.fillna(X.mean())
    
    return X, y

def evaluate_model(model, X_test, y_test, model_name=""):
    """Оценить модель и вернуть метрики"""
    # Предсказания
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Метрики
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred, output_dict=True)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    
    return {
        'accuracy': accuracy,
        'conf_matrix': conf_matrix,
        'class_report': class_report,
        'roc_auc': roc_auc,
        'fpr': fpr,
        'tpr': tpr,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

def analysis_and_model_page():
    st.title("🔧 Анализ данных и модель предиктивного обслуживания")
    
    # Инициализируем session state для всех необходимых переменных
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'X_train_scaled' not in st.session_state:
        st.session_state.X_train_scaled = None
    if 'X_test_scaled' not in st.session_state:
        st.session_state.X_test_scaled = None
    if 'y_train' not in st.session_state:
        st.session_state.y_train = None
    if 'y_test' not in st.session_state:
        st.session_state.y_test = None
    if 'scaler' not in st.session_state:
        st.session_state.scaler = None
    if 'best_model' not in st.session_state:
        st.session_state.best_model = None
    if 'best_model_name' not in st.session_state:
        st.session_state.best_model_name = None
    
    # Выбор источника данных
    st.subheader("📥 Загрузка данных")
    data_source = st.radio("Выберите источник данных:", 
                           ["Загрузить с UCI", "Загрузить CSV файл"])
    
    if data_source == "Загрузить с UCI":
        if st.button("Загрузить датасет с UCI Machine Learning Repository"):
            with st.spinner("Загрузка датасета..."):
                data = load_data()
                if data is not None:
                    st.session_state.data = data
                    st.success(f"Датасет загружен! Размер: {data.shape}")
                    st.dataframe(data.head())
    else:
        uploaded_file = st.file_uploader("Загрузите CSV файл", type="csv")
        if uploaded_file is not None:
            data = pd.read_csv(uploaded_file)
            st.session_state.data = data
            st.success(f"Файл загружен! Размер: {data.shape}")
            st.dataframe(data.head())
    
    # Если данные загружены, показываем следующие шаги
    if st.session_state.data is not None:
        data = st.session_state.data
        # Предобработка данных
        st.header("📊 Предобработка данных")
        
        X, y = preprocess_data(data)
        
        st.write(f"Количество признаков: {X.shape[1]}")
        st.write(f"Количество записей: {X.shape[0]}")
        st.write(f"Целевая переменная (класс 0): {(y == 0).sum()} | (класс 1): {(y == 1).sum()}")
        
        # Проверка на пропущенные значения
        if X.isnull().sum().sum() > 0:
            st.warning("Обнаружены пропущенные значения, они заполнены средним значением")
        
        # Разделение данных
        st.header("🔄 Разделение данных")
        test_size = st.slider("Размер тестовой выборки (%):", 10, 40, 20) / 100
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        st.write(f"Обучающая выборка: {X_train.shape[0]} записей")
        st.write(f"Тестовая выборка: {X_test.shape[0]} записей")
        
        # Масштабирование данных
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Сохраняем в session state
        st.session_state.X_test = X_test_scaled
        st.session_state.y_test = y_test
        st.session_state.scaler = scaler
        
        # Обучение моделей
        st.header("🤖 Обучение моделей")
        
        models_to_train = st.multiselect(
            "Выберите модели для обучения:",
            ["Логистическая регрессия", "Случайный лес", "SVM"],
            default=["Логистическая регрессия", "Случайный лес"]
        )
        
        if st.button("Обучить модели"):
            model_results = {}
            
            with st.spinner("Обучение моделей..."):
                if "Логистическая регрессия" in models_to_train:
                    log_reg = LogisticRegression(max_iter=1000, random_state=42)
                    log_reg.fit(X_train_scaled, y_train)
                    model_results["Логистическая регрессия"] = log_reg
                    st.success("✓ Логистическая регрессия обучена")
                
                if "Случайный лес" in models_to_train:
                    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                    rf.fit(X_train_scaled, y_train)
                    model_results["Случайный лес"] = rf
                    st.success("✓ Случайный лес обучен")
                
                if "SVM" in models_to_train:
                    svm = SVC(kernel='linear', random_state=42, probability=True)
                    svm.fit(X_train_scaled, y_train)
                    model_results["SVM"] = svm
                    st.success("✓ SVM обучена")
            
            # Оценка моделей
            st.header("📈 Оценка моделей")
            
            best_model_name = None
            best_accuracy = 0
            
            for model_name, model in model_results.items():
                st.subheader(f"Результаты: {model_name}")
                
                metrics = evaluate_model(model, X_test_scaled, y_test, model_name)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
                with col2:
                    st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
                with col3:
                    st.metric("F1-Score", f"{metrics['class_report']['1']['f1-score']:.4f}")
                
                # Матрица ошибок
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.heatmap(metrics['conf_matrix'], annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_xlabel('Предсказано')
                ax.set_ylabel('Действительное')
                ax.set_title(f'Матрица ошибок ({model_name})')
                st.pyplot(fig)
                
                # Classification Report
                st.text(f"Classification Report:\n{classification_report(y_test, metrics['y_pred'])}")
                
                # Сохраняем лучшую модель
                if metrics['accuracy'] > best_accuracy:
                    best_accuracy = metrics['accuracy']
                    best_model_name = model_name
                    st.session_state.best_model = model
                    st.session_state.best_model_name = model_name
            
            # ROC-кривые
            st.subheader("ROC-кривые всех моделей")
            fig, ax = plt.subplots(figsize=(10, 6))
            
            for model_name, model in model_results.items():
                metrics = evaluate_model(model, X_test_scaled, y_test, model_name)
                ax.plot(metrics['fpr'], metrics['tpr'], 
                       label=f"{model_name} (AUC = {metrics['roc_auc']:.2f})")
            
            ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guess')
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title('ROC-кривые')
            ax.legend()
            st.pyplot(fig)
            
            st.info(f"✓ Лучшая модель: {best_model_name} с Accuracy = {best_accuracy:.4f}")
        
        # Интерфейс для предсказания
        if st.session_state.best_model is not None:
            st.header("🔮 Предсказание по новым данным")
            
            st.write("Введите значения признаков для предсказания отказа оборудования:")
            
            with st.form("prediction_form"):
                col1, col2 = st.columns(2)
                
                with col1:
                    product_type = st.selectbox("Тип продукта", ["L", "M", "H"])
                    air_temp = st.number_input("Температура воздуха [K]", 
                                              value=300.0, step=0.1)
                    process_temp = st.number_input("Температура процесса [K]", 
                                                  value=310.0, step=0.1)
                    rotational_speed = st.number_input("Скорость вращения [rpm]", 
                                                      value=2500.0, step=1.0)
                
                with col2:
                    torque = st.number_input("Крутящий момент [Nm]", 
                                           value=40.0, step=0.1)
                    tool_wear = st.number_input("Износ инструмента [мин]", 
                                               value=0.0, step=1.0)
                
                submit_button = st.form_submit_button("🔍 Предсказать")
            
            if submit_button:
                # Кодирование типа продукта
                type_mapping = {"L": 0, "M": 1, "H": 2}
                type_encoded = type_mapping[product_type]
                
                # Создание входных данных
                input_data = np.array([
                    [type_encoded, air_temp, process_temp, 
                      rotational_speed, torque, tool_wear]
                ])
                
                # Масштабирование
                input_scaled = st.session_state.scaler.transform(input_data)
                
                # Предсказание
                prediction = st.session_state.best_model.predict(input_scaled)[0]
                prediction_proba = st.session_state.best_model.predict_proba(input_scaled)[0]
                
                st.subheader("Результат предсказания:")
                
                if prediction == 0:
                    st.success("✓ Оборудование в хорошем состоянии (отказа не ожидается)")
                    st.write(f"Вероятность отказа: {prediction_proba[1]:.2%}")
                else:
                    st.error("⚠️ Внимание! Возможен отказ оборудования")
                    st.write(f"Вероятность отказа: {prediction_proba[1]:.2%}")
                    st.write("Рекомендуется провести техническое обслуживание")


if __name__ == "__main__":
    analysis_and_model_page()
