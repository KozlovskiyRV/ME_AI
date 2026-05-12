import streamlit as st
from analysis_and_model import analysis_and_model_page
from presentation import presentation_page

# Настройка страницы
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS для улучшения внешнего вида
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.2rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Заголовок приложения
st.sidebar.title("🔧 Predictive Maintenance")
st.sidebar.markdown("---")

# Навигация
page = st.sidebar.radio(
    "Выберите страницу:",
    ["Анализ и модель", "Презентация"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.info(
    """
    **О проекте:**
    
    Это приложение предсказывает отказы оборудования 
    на основе датасета AI4I 2020 Predictive Maintenance.
    
    Используются различные алгоритмы машинного обучения 
    для классификации состояния оборудования.
    """
)

# Отображение выбранной страницы
if page == "Анализ и модель":
    analysis_and_model_page()
elif page == "Презентация":
    presentation_page()

# Подвал
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style='text-align: center; color: #888; font-size: 0.8em;'>
    <p>Made with ❤️ using Streamlit</p>
    <p>© 2024 Predictive Maintenance Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
