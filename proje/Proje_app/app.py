import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Sayfa Ayarları
st.set_page_config(page_title="Öğrenci Başarı Tahmini", layout="wide")

st.title("🎓 Öğrenci Sınav Puanı Tahmin Paneli")
st.markdown("""
Bu uygulama, **Linear Regression** ve **Gradient Boosting** modellerini kullanarak öğrenci başarısını tahmin eder ve modellerin sonuçlarını karşılaştırır.
""")

# --- 1. Modelleri Yükleme ---
@st.cache_resource 
def load_models():
    lr_model = joblib.load("final_pipeline_lr.pkl")
    gb_model = joblib.load("final_pipeline_gb.pkl")
    return lr_model, gb_model

try:
    model_lr, model_gb = load_models()
    st.success("Modeller başarıyla yüklendi!")
except Exception as e:
    st.error(f"Modeller yüklenirken hata oluştu: {e}")

# --- 2. Kullanıcı Giriş Paneli (Sidebar) ---
st.sidebar.header("Öğrenci Bilgilerini Giriniz")

def get_user_input():
    # Girişleri Alıyoruz
    cinsiyet = st.sidebar.selectbox("Cinsiyet", ["Erkek", "Kız"])
    haftada_calisilan_saat = st.sidebar.number_input("Haftada Çalışılan Saat", min_value=0, max_value=20, step=1)
    ozel_ders = st.sidebar.selectbox("Özel Ders", ["Alıyor", "Almıyor"])
    bolge = st.sidebar.selectbox("Bölge", ["Kırsal", "Kentsel"])
    katilim = st.sidebar.slider("Katılım (%)", 50, 100, 75)
    ebe_egitim = st.sidebar.radio("Ebeveyn Eğitim Düzeyi", ["İlkokul", "Ortaokul", "Yükseköğretim"])
    
    # Sütun isimleri (Eğitimdeki X_train.columns ile birebir aynı olmalı)
    feature_names = [
        'Cinsiyet', 
        'Haftada_Calisilan_Saat',
        'Ozel_ders', 
        'Bolge', 
        'Katilim',
        'EbE_İlkokul',
        'EbE_Ortaokul',
        'EbE_Yuksekogretim'
    ]

    # Veriyi modele uygun formata dönüştürme (0 ve 1'ler)
    input_data = [
        1 if cinsiyet == "Kız" else 0,
        haftada_calisilan_saat,
        1 if ozel_ders == "Alıyor" else 0,
        1 if bolge == "Kentsel" else 0,
        katilim,
        1 if ebe_egitim == "İlkokul" else 0,
        1 if ebe_egitim == "Ortaokul" else 0,
        1 if ebe_egitim == "Yükseköğretim" else 0
    ]
    
    # DataFrame oluşturup geri döndürüyoruz
    return pd.DataFrame([input_data], columns=feature_names)

# Fonksiyonu çağırıp sonucu alıyoruz
input_df = get_user_input()

# --- 3. Tahmin ve Karşılaştırma Ekranı ---
st.subheader("📊 Tahmin Sonuçları Karşılaştırması")

if st.button("Puanı Tahmin Et"):
    # Tahminleri Al
    pred_lr = model_lr.predict(input_df)[0]
    pred_gb = model_gb.predict(input_df)[0]
    
    # Puanların 0-100 arasında kalmasını sağla
    pred_lr = np.clip(pred_lr, 0, 100)
    pred_gb = np.clip(pred_gb, 0, 100)
    
    # Görselleştirme (Sütunlar)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(label="Linear Regression (LR)", value=f"{pred_lr:.2f}")
        st.info("💡 Doğrusal tahmin.")

    with col2:
        st.metric(label="Gradient Boosting (GB)", value=f"{pred_gb:.2f}")
        st.info("🚀 Karmaşık tahmin.")

    with col3:
        fark = abs(pred_lr - pred_gb)
        st.metric(label="Modeller Arası Fark", value=f"{fark:.2f}")
        if fark < 5:
            st.success("✅ Modeller uyumlu.")
        else:
            st.warning("⚠️ Farklılık var.")

    # Analiz Notu
    st.divider()
    st.write(f"**Neden Fark Var?** Modellerin çalışma mantıkları farklıdır. Aradaki fark **{fark:.2f}** puandır.")   