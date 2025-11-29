import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
import warnings
import pickle
import os
from datetime import datetime
warnings.filterwarnings('ignore')

# Konfigurasi Streamlit
st.set_page_config(
    page_title="Sleep Disorder Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "Sleep Disorder Analysis v1.0"
    }
)

# Custom CSS untuk desain yang lebih baik
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    * {
        margin: 0;
        padding: 0;
        font-family: 'Poppins', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%);
    }
    
    .stMainBlockContainer {
        padding: 2rem;
        background: #D6A169;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #8B5A2B 0%, #6B4423 100%);
        padding: 2rem 1rem;
    }
    
    [data-testid="stSidebar"] h1 {
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    [data-testid="stSidebar"] .stRadio > label {
        color: white;
        font-weight: 500;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e7ff;
    }
    
    h1 {
        color: #B27A43;
        text-align: center;
        padding: 1rem 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    h2 {
        color: #8B5A2B;
        padding-top: 1rem;
        border-top: 3px solid #B27A43;
        padding-bottom: 0.5rem;
    }
    
    h3 {
        color: #B27A43;
        margin-top: 1.5rem;
    }
    
    h4 {
        margin-top: 1rem;
        font-weight: 600;
    }
    
    h5, h6 {
        font-weight: 500;
    }
    
    p, ul, li {
        line-height: 1.6;
    }
    
    strong, b {
        font-weight: 600;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        font-weight: 600;
        margin: 0.5rem 0;
    }
    
    .success-box {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 6px;
        margin: 1rem 0;
        color: #155724;
        font-weight: 500;
    }
    
    .info-box {
        background: #d1ecf1;
        border-left: 4px solid #17a2b8;
        padding: 1rem;
        border-radius: 6px;
        margin: 1rem 0;
        color: #0c5460;
        font-weight: 500;
    }
    
    .warning-box {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 6px;
        margin: 1rem 0;
        color: #856404;
        font-weight: 500;
    }
    
    .divider {
        border-top: 2px solid #B27A43;
        margin: 2rem 0;
    }
    
    /* Styling untuk tab buttons */
    [data-testid="stTabs"] button {
        color: #2C2C2C;
    }
    
    /* Styling untuk dataframe */
    .dataframe {
        color: #2C2C2C;
    }
    
    /* Styling untuk metrics */
    [data-testid="stMetricContainer"] {
        background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%);
        border-radius: 10px;
        padding: 1rem;
    }
    
    [data-testid="stMetricValue"] {
        color: white;
    }
    
    [data-testid="stMetricLabel"] {
        color: rgba(255, 255, 255, 0.9);
    }
    
    /* Styling untuk button */
    button {
        color: white !important;
        font-weight: 600;
        background-color: #B27A43 !important;
        border: 1px solid #8B5A2B !important;
    }
    
    button:hover {
        background-color: #8B5A2B !important;
        border: 1px solid #6B4423 !important;
    }
    
    [data-testid="stBaseButton-primary"] {
        color: white !important;
        background-color: #B27A43 !important;
    }
    
    [data-testid="stBaseButton-primary"]:hover {
        background-color: #8B5A2B !important;
    }
</style>
""", unsafe_allow_html=True)

# ===== SIDEBAR NAVIGATION =====
with st.sidebar:
    st.markdown("<h1 style='color: white; text-align: center; margin-bottom: 2rem;'>📋 Navigasi</h1>", unsafe_allow_html=True)
    nav_section = st.radio("Pilih Tahapan:", 
        ["🏠 Beranda",
         "📊 Business Understanding", 
         "📂 Load Data", 
         "🔍 Data Understanding", 
         "📈 EDA", 
         "🤖 Modeling & Comparison"],
        index=0,
        key="nav_radio"
    )
    st.markdown("<hr style='border-color: rgba(255,255,255,0.3);'>", unsafe_allow_html=True)
    st.markdown("<p style='color: #e0e7ff; font-size: 0.9rem; text-align: center;'>💡 Gunakan menu di atas untuk navigasi antar tahapan analisis Sleep Disorder</p>", unsafe_allow_html=True)

# ===== MAIN TITLE =====
st.markdown("<h1>🛌 Analisis Gangguan Tidur</h1>", unsafe_allow_html=True)

# ===== SECTION: BERANDA =====
if nav_section == "🏠 Beranda":
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <div style='font-size: 2rem; margin-bottom: 0.5rem;'>📊</div>
            <div>Business Understanding</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <div style='font-size: 2rem; margin-bottom: 0.5rem;'>🤖</div>
            <div>Machine Learning</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <div style='font-size: 2rem; margin-bottom: 0.5rem;'>📈</div>
            <div>Data Analysis</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Selamat Datang di Sleep Disorder Analysis!
    
    Aplikasi ini dirancang untuk membantu Anda menganalisis data gangguan tidur dengan menggunakan 
    teknik **Machine Learning** yang canggih. Kami menyediakan pengalaman analisis data yang komprehensif 
    dan mudah digunakan.
    
    ---
    
    ### 🚀 Fitur Unggulan
    
    """)
    
    feat_col1, feat_col2 = st.columns(2)
    
    with feat_col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px; margin-bottom: 1rem;'>
            <h4 style='color: white; border: none; margin-top: 0; margin-bottom: 0.5rem;'>📊 Business Understanding</h4>
            <p style='color: rgba(255,255,255,0.95); margin: 0;'>Memahami tujuan bisnis, target analitik, dan konteks masalah yang akan dipecahkan.</p>
        </div>
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px; margin-bottom: 1rem;'>
            <h4 style='color: white; border: none; margin-top: 0; margin-bottom: 0.5rem;'>📂 Load Data</h4>
            <p style='color: rgba(255,255,255,0.95); margin: 0;'>Upload file CSV dengan format data Sleep Health and Lifestyle untuk analisis.</p>
        </div>
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px;'>
            <h4 style='color: white; border: none; margin-top: 0; margin-bottom: 0.5rem;'>🔍 Data Understanding</h4>
            <p style='color: rgba(255,255,255,0.95); margin: 0;'>Eksplorasi struktur data, statistik deskriptif, dan identifikasi missing values.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with feat_col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px; margin-bottom: 1rem;'>
            <h4 style='color: white; border: none; margin-top: 0; margin-bottom: 0.5rem;'>📈 Exploratory Data Analysis</h4>
            <p style='color: rgba(255,255,255,0.95); margin: 0;'>Visualisasi distribusi variabel dan hubungan antar fitur menggunakan grafik interaktif.</p>
        </div>
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px; margin-bottom: 1rem;'>
            <h4 style='color: white; border: none; margin-top: 0; margin-bottom: 0.5rem;'>🤖 Modeling & Comparison</h4>
            <p style='color: rgba(255,255,255,0.95); margin: 0;'>Training model machine learning dan membandingkan performa berbagai algoritma.</p>
        </div>
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px;'>
            <h4 style='color: white; border: none; margin-top: 0; margin-bottom: 0.5rem;'>📊 Advanced Metrics</h4>
            <p style='color: rgba(255,255,255,0.95); margin: 0;'>Analisis mendalam dengan classification report, AUC, dan cross-validation scores.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); padding: 2rem; border-radius: 10px; margin-bottom: 2rem;'>
        <div style='color: white;'>
            <h3 style='margin-top: 0; font-size: 1.5rem; font-weight: 700; color: white;'>📋 Cara Memulai</h3>
            <ol style='margin: 0; padding-left: 1.5rem; font-weight: 500; color: white;'>
                <li style='color: white; margin-bottom: 0.5rem;'><strong style='color: white;'>Klik "Business Understanding"</strong> di sidebar untuk memahami tujuan analisis</li>
                <li style='color: white; margin-bottom: 0.5rem;'><strong style='color: white;'>Klik "Load Data"</strong> dan upload file CSV Anda</li>
                <li style='color: white; margin-bottom: 0.5rem;'><strong style='color: white;'>Jelajahi data</strong> melalui tab "Data Understanding"</li>
                <li style='color: white; margin-bottom: 0.5rem;'><strong style='color: white;'>Lihat visualisasi</strong> di tab "EDA"</li>
                <li style='color: white;'><strong style='color: white;'>Train model</strong> dan bandingkan di tab "Modeling & Comparison"</li>
            </ol>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ---
    
    **Versi**: 1.0 | **Dibuat**: 2025 | **Status**: ✅ Production Ready
    """)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Tahapan", "6")
    with col2:
        st.metric("Model Tersedia", "2")
    with col3:
        st.metric("Metrik Evaluasi", "8+")

# ===== SECTION: BUSINESS UNDERSTANDING =====
elif nav_section == "📊 Business Understanding":
    st.markdown("<h2>📊 Business Understanding</h2>", unsafe_allow_html=True)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px;'>
            <h3 style='color: white; border: none; margin-top: 0; font-weight: 600;'>🎯 Tujuan Bisnis</h3>
            <ul style='list-style-position: inside; color: white; font-weight: 500;'>
                <li>Memprediksi gangguan tidur berdasarkan faktor gaya hidup</li>
                <li>Mengidentifikasi faktor paling berpengaruh terhadap gangguan tidur</li>
                <li>Membantu pencegahan dan penanganan dini gangguan tidur</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px;'>
            <h3 style='color: white; border: none; margin-top: 0; font-weight: 600;'>📊 Tujuan Analitik</h3>
            <ul style='list-style-position: inside; color: white; font-weight: 500;'>
                <li>Membangun model klasifikasi untuk prediksi gangguan tidur</li>
                <li>Membandingkan performa Logistic Regression dan Random Forest</li>
                <li>Optimalisasi model dengan hyperparameter tuning</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); padding: 2rem; border-radius: 10px; margin-bottom: 2rem;'>
        <div style='color: white;'>
            <h4 style='margin-top: 0; font-size: 1.3rem; font-weight: 600; color: white;'>📈 Dataset Overview</h4>
            <p style='margin-bottom: 1rem; font-weight: 500; color: white;'>Dataset <strong style='color: white;'>Sleep Health and Lifestyle</strong> mencakup informasi tentang:</p>
            <ul style='margin: 0; padding-left: 1.5rem; font-weight: 500; color: white;'>
                <li style='color: white;'><strong style='color: white;'>Demografi</strong>: Usia, Jenis Kelamin, Pekerjaan</li>
                <li style='color: white;'><strong style='color: white;'>Kesehatan</strong>: BMI Category, Blood Pressure, Heart Rate</li>
                <li style='color: white;'><strong style='color: white;'>Gaya Hidup</strong>: Sleep Duration, Stress Level, Physical Activity Level, Sleep Quality</li>
                <li style='color: white;'><strong style='color: white;'>Target</strong>: Sleep Disorder Classification</li>
            </ul>
        </div>
    </div>
    
    <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); padding: 2rem; border-radius: 10px;'>
        <div style='color: white;'>
            <h4 style='margin-top: 0; font-size: 1.3rem; font-weight: 600; color: white;'>🔬 Metodologi</h4>
            <p style='margin-bottom: 1rem; font-weight: 500; color: white;'>Kami menggunakan pendekatan <strong style='color: white;'>End-to-End Machine Learning Pipeline</strong>:</p>
            <ol style='margin: 0; padding-left: 1.5rem; font-weight: 500; color: white;'>
                <li style='color: white;'><strong style='color: white;'>Data Loading & Validation</strong></li>
                <li style='color: white;'><strong style='color: white;'>Exploratory Data Analysis (EDA)</strong></li>
                <li style='color: white;'><strong style='color: white;'>Data Preprocessing & Feature Engineering</strong></li>
                <li style='color: white;'><strong style='color: white;'>Model Training dengan Hyperparameter Tuning</strong></li>
                <li style='color: white;'><strong style='color: white;'>Model Evaluation & Comparison</strong></li>
                <li style='color: white;'><strong style='color: white;'>Performance Visualization</strong></li>
            </ol>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("✅ Sudah siap? Lanjut ke **Load Data** untuk memulai analisis!")

# ===== SECTION: LOAD DATA =====
elif nav_section == "📂 Load Data":
    st.markdown("<h2>📂 Memuat Dataset</h2>", unsafe_allow_html=True)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    st.markdown("""
    Upload file CSV dengan format **Sleep Health and Lifestyle** untuk memulai analisis.
    Pastikan file Anda memiliki kolom yang sesuai dengan dataset standar.
    """)
    
    uploaded_file = st.file_uploader("📁 Pilih file CSV:", type=["csv"], label_visibility="collapsed")
    
    if uploaded_file is not None:
        st.session_state.df = pd.read_csv(uploaded_file)
        
        st.markdown("""
        <div class='success-box'>
            <strong>✅ File berhasil dimuat!</strong><br>
            File: <code>{}</code>
        </div>
        """.format(uploaded_file.name), unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{st.session_state.df.shape[0]:,}")
        with col2:
            st.metric("Total Kolom", f"{st.session_state.df.shape[1]}")
        with col3:
            st.metric("Missing Values", f"{st.session_state.df.isnull().sum().sum()}")
        
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown("#### 📊 Preview Data")
        st.dataframe(st.session_state.df.head(10), use_container_width=True)
    else:
        st.markdown("""
        <div class='warning-box'>
            <strong>⚠️ Belum ada file yang di-upload</strong><br>
            Silakan upload file CSV untuk melanjutkan ke tahap berikutnya.
        </div>
        """, unsafe_allow_html=True)

# ===== SECTION: DATA UNDERSTANDING =====
elif nav_section == "🔍 Data Understanding":
    st.markdown("<h2>🔍 Data Understanding</h2>", unsafe_allow_html=True)
    
    if 'df' not in st.session_state:
        st.markdown("""
        <div class='warning-box'>
            <strong>❌ Data belum dimuat</strong><br>
            Silakan upload file di <strong>Load Data</strong> terlebih dahulu.
        </div>
        """, unsafe_allow_html=True)
    else:
        df = st.session_state.df
        
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        
        # Metrics dalam box
        st.markdown("""
        <div style='background: linear-gradient(135deg, #B27A43 0%, #8B5A2B 100%); color: white; padding: 2rem; border-radius: 10px; margin-bottom: 2rem;'>
            <div style='display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.5rem;'>
                <div style='text-align: center;'>
                    <div style='font-size: 0.9rem; opacity: 0.9; margin-bottom: 0.5rem;'>📊 Total Baris</div>
                    <div style='font-size: 2rem; font-weight: 700;'>{:,}</div>
                </div>
                <div style='text-align: center;'>
                    <div style='font-size: 0.9rem; opacity: 0.9; margin-bottom: 0.5rem;'>📋 Total Kolom</div>
                    <div style='font-size: 2rem; font-weight: 700;'>{}</div>
                </div>
                <div style='text-align: center;'>
                    <div style='font-size: 0.9rem; opacity: 0.9; margin-bottom: 0.5rem;'>❓ Missing Values</div>
                    <div style='font-size: 2rem; font-weight: 700;'>{}</div>
                </div>
                <div style='text-align: center;'>
                    <div style='font-size: 0.9rem; opacity: 0.9; margin-bottom: 0.5rem;'>✅ Complete Rows</div>
                    <div style='font-size: 2rem; font-weight: 700;'>{}</div>
                </div>
            </div>
        </div>
        """.format(df.shape[0], df.shape[1], df.isnull().sum().sum(), df.dropna().shape[0]), unsafe_allow_html=True)
        
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        
        # Tab untuk Data Understanding
        tab1, tab2, tab3, tab4 = st.tabs(["📄 Preview", "📊 Statistik", "❓ Missing Values", "🏷️ Data Types"])
        
        with tab1:
            st.markdown("#### Preview Data (10 baris pertama)")
            st.dataframe(df.head(10), use_container_width=True)
        
        with tab2:
            st.markdown("#### Statistik Deskriptif")
            st.dataframe(df.describe(), use_container_width=True)
        
        with tab3:
            st.markdown("#### Missing Values Analysis")
            missing_data = df.isnull().sum()
            if missing_data.sum() == 0:
                st.markdown("<div class='success-box'>✅ Tidak ada missing values dalam dataset</div>", unsafe_allow_html=True)
            else:
                st.bar_chart(missing_data[missing_data > 0])
        
        with tab4:
            st.markdown("#### Data Types & Column Info")
            col_info = pd.DataFrame({
                'Kolom': df.columns,
                'Tipe Data': df.dtypes.values,
                'Non-Null Count': df.count().values
            })
            st.dataframe(col_info, use_container_width=True)

# ===== SECTION: EDA =====
elif nav_section == "📈 EDA":
    st.header("📈 Exploratory Data Analysis (EDA)")
    
    if 'df' not in st.session_state:
        st.error("❌ Data belum dimuat. Silakan upload file di **Load Data** terlebih dahulu.")
    else:
        df = st.session_state.df
        
        # Visualisasi dalam layout grid 2x2
        col1, col2 = st.columns(2)
        numeric_cols = ['Sleep Duration', 'Stress Level', 'Physical Activity Level', 'Age']
        
        # Chart 1: Distribusi Gangguan Tidur
        with col1:
            st.subheader("Distribusi Gangguan Tidur")
            fig, ax = plt.subplots(figsize=(8, 5))
            df['Sleep Disorder'].value_counts().plot(kind='bar', ax=ax, color='skyblue')
            ax.set_xlabel('Sleep Disorder')
            ax.set_ylabel('Count')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()
        
        # Chart 2: Sleep Duration vs Sleep Disorder
        with col2:
            st.subheader("Sleep Duration vs Disorder")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x='Sleep Disorder', y=numeric_cols[0], ax=ax, palette='Set2')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()
        
        # Chart 3: Stress Level vs Sleep Disorder
        with col1:
            st.subheader("Stress Level vs Disorder")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x='Sleep Disorder', y=numeric_cols[1], ax=ax, palette='Set2')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()
        
        # Chart 4: Physical Activity vs Sleep Disorder
        with col2:
            st.subheader("Physical Activity vs Disorder")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x='Sleep Disorder', y=numeric_cols[2], ax=ax, palette='Set2')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()

# ===== SECTION: MODELING & COMPARISON =====
elif nav_section == "🤖 Modeling & Comparison":
    st.header("🤖 Pemodelan Machine Learning")
    
    if 'df' not in st.session_state:
        st.error("❌ Data belum dimuat. Silakan upload file di **Load Data** terlebih dahulu.")
    else:
        df = st.session_state.df
        
        # ===== Preprocessing =====
        st.subheader("📊 Preprocessing Data")
        
        # Handle missing values
        df_clean = df.copy()
        df_clean['Sleep Disorder'].fillna('None', inplace=True)
        
        # Encode categorical variables
        categorical_cols = ['Gender', 'Occupation', 'BMI Category', 'Blood Pressure']
        label_encoders = {}
        
        for col in categorical_cols:
            le = LabelEncoder()
            df_clean[col] = le.fit_transform(df_clean[col].astype(str))
            label_encoders[col] = le
        
        le_target = LabelEncoder()
        df_clean['Sleep Disorder'] = le_target.fit_transform(df_clean['Sleep Disorder'])
        
        # Feature selection
        X = df_clean.drop(['Sleep Disorder', 'Person ID'], axis=1)
        y = df_clean['Sleep Disorder']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        st.success("✅ Data preprocessing selesai")
        
        # ===== Model Selection =====
        st.markdown("---")
        st.subheader("🤖 Pilih Model untuk Training:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            train_lr = st.checkbox("Logistic Regression", value=True)
        with col2:
            train_rf = st.checkbox("Random Forest", value=True)
        
        if st.button("▶️ Train & Compare Models", use_container_width=True):
            models_results = {}
            
            # ===== LOGISTIC REGRESSION =====
            if train_lr:
                with st.spinner("⏳ Training Logistic Regression..."):
                    lr_model = LogisticRegression(max_iter=1000)
                    param_grid_lr = {'C': [0.1, 1, 10]}
                    grid_search_lr = GridSearchCV(lr_model, param_grid_lr, cv=5)
                    grid_search_lr.fit(X_train_scaled, y_train)
                    y_pred_lr = grid_search_lr.predict(X_test_scaled)
                    
                    # Classification report string
                    class_report_lr = classification_report(y_test, y_pred_lr, target_names=le_target.classes_, zero_division=0)
                    # AUC (multiclass)
                    try:
                        proba_lr = grid_search_lr.predict_proba(X_test_scaled)
                        auc_lr = roc_auc_score(y_test, proba_lr, multi_class='ovr', average='weighted')
                    except Exception:
                        auc_lr = None
                    # Cross-validation scores (accuracy)
                    try:
                        cv_scores_lr = cross_val_score(grid_search_lr.best_estimator_, X, y, cv=5, scoring='accuracy')
                        cv_mean_lr = cv_scores_lr.mean()
                        cv_std_lr = cv_scores_lr.std()
                    except Exception:
                        cv_mean_lr = None
                        cv_std_lr = None

                    models_results['Logistic Regression'] = {
                        'model': grid_search_lr,
                        'y_pred': y_pred_lr,
                        'accuracy': accuracy_score(y_test, y_pred_lr),
                        'precision': precision_score(y_test, y_pred_lr, average='weighted', zero_division=0),
                        'recall': recall_score(y_test, y_pred_lr, average='weighted', zero_division=0),
                        'f1': f1_score(y_test, y_pred_lr, average='weighted', zero_division=0),
                        'confusion_matrix': confusion_matrix(y_test, y_pred_lr),
                        'classification_report': class_report_lr,
                        'auc': auc_lr,
                        'cv_mean': cv_mean_lr,
                        'cv_std': cv_std_lr
                    }
            
            # ===== RANDOM FOREST =====
            if train_rf:
                with st.spinner("⏳ Training Random Forest..."):
                    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
                    param_grid_rf = {'n_estimators': [100, 200]}
                    grid_search_rf = GridSearchCV(rf_model, param_grid_rf, cv=5)
                    grid_search_rf.fit(X_train_scaled, y_train)
                    y_pred_rf = grid_search_rf.predict(X_test_scaled)
                    
                    # Classification report string
                    class_report_rf = classification_report(y_test, y_pred_rf, target_names=le_target.classes_, zero_division=0)
                    # AUC (multiclass)
                    try:
                        proba_rf = grid_search_rf.predict_proba(X_test_scaled)
                        auc_rf = roc_auc_score(y_test, proba_rf, multi_class='ovr', average='weighted')
                    except Exception:
                        auc_rf = None
                    # Cross-validation scores (accuracy)
                    try:
                        cv_scores_rf = cross_val_score(grid_search_rf.best_estimator_, X, y, cv=5, scoring='accuracy')
                        cv_mean_rf = cv_scores_rf.mean()
                        cv_std_rf = cv_scores_rf.std()
                    except Exception:
                        cv_mean_rf = None
                        cv_std_rf = None

                    models_results['Random Forest'] = {
                        'model': grid_search_rf,
                        'y_pred': y_pred_rf,
                        'accuracy': accuracy_score(y_test, y_pred_rf),
                        'precision': precision_score(y_test, y_pred_rf, average='weighted', zero_division=0),
                        'recall': recall_score(y_test, y_pred_rf, average='weighted', zero_division=0),
                        'f1': f1_score(y_test, y_pred_rf, average='weighted', zero_division=0),
                        'confusion_matrix': confusion_matrix(y_test, y_pred_rf),
                        'classification_report': class_report_rf,
                        'auc': auc_rf,
                        'cv_mean': cv_mean_rf,
                        'cv_std': cv_std_rf
                    }
            
            if not models_results:
                st.error("❌ Silakan pilih minimal satu model")
            else:
                # ===== HASIL PERBANDINGAN =====
                st.markdown("---")
                st.header("📊 Hasil Perbandingan Model")
                
                # 1. BAR CHART PERBANDINGAN METRICS
                st.subheader("📊 Bar Chart - Perbandingan Metrics")
                
                metrics_data = []
                for model_name, results in models_results.items():
                    metrics_data.append({
                        'Model': model_name,
                        'Accuracy': results['accuracy'],
                        'Precision': results['precision'],
                        'Recall': results['recall'],
                        'F1-Score': results['f1']
                    })
                
                metrics_df = pd.DataFrame(metrics_data)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    metrics_df.set_index('Model')[['Accuracy', 'Precision', 'Recall', 'F1-Score']].plot(
                        kind='bar', ax=ax, width=0.8, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
                    )
                    ax.set_title('Perbandingan Metrics Antar Model', fontsize=14, fontweight='bold')
                    ax.set_ylabel('Score', fontsize=12)
                    ax.set_xlabel('Model', fontsize=12)
                    ax.legend(loc='lower right')
                    ax.set_ylim([0, 1])
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                
                # 2. RADAR CHART
                with col2:
                    fig = plt.figure(figsize=(10, 8))
                    ax = fig.add_subplot(111, projection='polar')
                    
                    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
                    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
                    angles += angles[:1]
                    
                    colors = ['#FF6B6B', '#4ECDC4']
                    
                    for idx, (model_name, results) in enumerate(models_results.items()):
                        values = [
                            results['accuracy'],
                            results['precision'],
                            results['recall'],
                            results['f1']
                        ]
                        values += values[:1]
                        
                        ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[idx])
                        ax.fill(angles, values, alpha=0.15, color=colors[idx])
                    
                    ax.set_xticks(angles[:-1])
                    ax.set_xticklabels(categories, size=11)
                    ax.set_ylim(0, 1)
                    ax.set_title('Radar Chart - Perbandingan Model', fontsize=14, fontweight='bold', pad=20)
                    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
                    ax.grid(True)
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                
                # 3. RINGKASAN PERFORMA & CLASSIFICATION REPORT
                st.markdown("---")
                st.subheader("📋 Ringkasan Performa & Classification Report per Model")
                for model_name, results in models_results.items():
                    st.markdown(f"### {model_name}")
                    rcol1, rcol2 = st.columns([2, 1])
                    with rcol1:
                        st.text("Classification Report:")
                        st.code(results.get('classification_report', 'Tidak tersedia'))
                    with rcol2:
                        st.text("Ringkasan Performa:")
                        acc = results.get('accuracy')
                        auc = results.get('auc')
                        cvm = results.get('cv_mean')
                        cvs = results.get('cv_std')
                        if acc is not None:
                            st.write(f"- Accuracy: **{acc:.4f}**")
                        if auc is not None:
                            st.write(f"- AUC: **{auc:.4f}**")
                        if cvm is not None:
                            st.write(f"- CV_Mean: **{cvm:.4f}**")
                            st.write(f"- CV_Std: **{cvs:.4f}**")
                    st.markdown("---")
                
                # 4. CONFUSION MATRIX
                st.subheader("🔲 Confusion Matrix Setiap Model")
                
                cols = st.columns(len(models_results))
                
                for idx, (model_name, results) in enumerate(models_results.items()):
                    with cols[idx]:
                        st.write(f"**{model_name}**")
                        fig, ax = plt.subplots(figsize=(4, 3))
                        sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', ax=ax, cmap='Blues', cbar=False, square=True)
                        ax.set_title(f'Confusion Matrix - {model_name}', fontsize=10)
                        st.pyplot(fig)
                        plt.close()
                
                # 5. TABLE HASIL DETAIL
                st.markdown("---")
                st.subheader("📊 Tabel Hasil Perbandingan")
                st.dataframe(metrics_df.set_index('Model'), use_container_width=True)
                
                # 6. KESIMPULAN
                st.markdown("---")
                st.subheader("🎯 Kesimpulan")
                best_model = metrics_df.loc[metrics_df['Accuracy'].idxmax()]
                st.success(f"**Model Terbaik:** {best_model['Model']} dengan Accuracy **{best_model['Accuracy']:.4f}**")

else:
    st.info("Silakan upload file CSV untuk memulai analisis")
    st.markdown("""
    **Format file yang didukung:**
    - CSV dengan kolom sesuai dataset Sleep Health and Lifestyle
    """)
