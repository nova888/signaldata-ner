import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from openai import OpenAI
import hashlib
import os
import warnings
import torch
from transformers import BertForTokenClassification, BertTokenizerFast, pipeline
from huggingface_hub import login

warnings.filterwarnings('ignore')
st.set_page_config(page_title="Safe Analytics Layer", layout="wide")

# --- 1. LOAD MODEL NER (Global Setup) ---

@st.cache_resource
def load_ner_pipeline():
    """Memuat model dan tokenizer sekali saja saat aplikasi dimulai."""
    try:
        hf_token = st.secrets.get("general", {}).get("HF_TOKEN", "")
        if hf_token:
            login(token=hf_token)
            
        model_id = "awgo28/masking_customer"
        device = 0 if torch.cuda.is_available() else -1
        
        tokenizer = BertTokenizerFast.from_pretrained(model_id)
        model = BertForTokenClassification.from_pretrained(model_id)
        
        nlp = pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
            device=device
        )
        return nlp
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        st.stop()

# Load API Key OpenAI
api_key = st.secrets.get("general", {}).get("OPENAI_API_KEY", "")
if not api_key:
    st.error("FATAL ERROR: OPENAI_API_KEY tidak ditemukan di secrets")
    st.stop()

# --- 2. FUNGSI MASKING (Sesuai Colab) ---

def mask_column_efficiently(df, column_name, expected_entity, nlp_pipeline, batch_size=64):
    """
    Fungsi masking efisien sesuai referensi Colab.
    """
    texts = df[column_name].fillna("").astype(str).tolist()
    
    # Progress Bar Streamlit
    progress_bar = st.progress(0)
    status_text = st.empty()
    status_text.text(f"🔒 Scanning kolom '{column_name}'...")

    # Proses Batch Inference
    # Note: pipeline HF sudah handle batching internal jika kita pass list & batch_size
    ner_results = nlp_pipeline(texts, batch_size=batch_size)
    
    # Post-processing: Mapping hasil NER ke output masked
    masked_outputs = []
    total = len(texts)
    
    for i, (original_text, results) in enumerate(zip(texts, ner_results)):
        if not original_text or original_text == "" or original_text == "nan":
            masked_outputs.append(original_text)
            continue

        is_masked = False
        for entitas in results:
            if entitas['entity_group'] == expected_entity:
                masked_outputs.append(f"[{expected_entity}_REDACTED]")
                is_masked = True
                break
        
        if not is_masked:
            masked_outputs.append(original_text)
            
        # Update progress bar setiap beberapa iterasi agar tidak terlalu berat
        if i % 10 == 0:
            progress_bar.progress((i + 1) / total)
            
    progress_bar.empty()
    status_text.empty()
    
    return masked_outputs

# --- 3. FUNGSI ANALYTICS (RFM & MBA) ---

@st.cache_data
def calculate_rfm_auto(df_trans, col_cid, col_date, col_amt):
    df = df_trans[[col_cid, col_date, col_amt]].copy()
    df.rename(columns={col_cid:'customer_id', col_date:'transaction_date', col_amt:'amount'}, inplace=True)
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    ref_date = df['transaction_date'].max() + pd.Timedelta(days=1)
    
    rfm = df.groupby('customer_id').agg({
        'transaction_date': lambda x: (ref_date - x.max()).days,
        'customer_id': 'count', 
        'amount': 'sum'
    }).rename(columns={'transaction_date':'recency', 'customer_id':'frequency', 'amount':'monetary'})
    
    try:
        rfm['r_score'] = pd.qcut(rfm['recency'], q=5, labels=[5,4,3,2,1]).astype(int)
        rfm['f_score'] = pd.qcut(rfm['frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5]).astype(int)
        rfm['m_score'] = pd.qcut(rfm['monetary'], q=5, labels=[1,2,3,4,5]).astype(int)
    except ValueError:
        rfm['r_score'] = pd.cut(rfm['recency'], bins=5, labels=[5,4,3,2,1]).astype(int)
        rfm['f_score'] = pd.cut(rfm['frequency'], bins=5, labels=[1,2,3,4,5]).astype(int)
        rfm['m_score'] = pd.cut(rfm['monetary'], bins=5, labels=[1,2,3,4,5]).astype(int)
        
    def seg(row):
        if row['r_score']>=4 and row['f_score']>=4 and row['m_score']>=4: return 'Champions'
        elif row['r_score']>=3 and row['f_score']>=3: return 'Loyal Customers'
        elif row['r_score']>=4 and row['f_score']<=2: return 'Recent Customers'
        elif row['r_score']<=2 and row['f_score']>=3: return 'At Risk'
        return 'Others'
    rfm['segment_name'] = rfm.apply(seg, axis=1)
    return rfm

@st.cache_data
def run_mba_auto(df_trans, col_tid, col_prod):
    df = df_trans[[col_tid, col_prod]].copy()
    df.rename(columns={col_tid:'transaction_id', col_prod:'product_name'}, inplace=True)
    if 'quantity' not in df.columns: df['quantity']=1
    
    basket = df.groupby(['transaction_id','product_name'])['quantity'].sum().unstack().fillna(0)
    basket_sets = basket.map(lambda x: 1 if x>0 else 0)
    
    freq = apriori(basket_sets, min_support=0.01, use_colnames=True)
    if len(freq)==0: return pd.DataFrame()
    
    rules = association_rules(freq, metric="lift", min_threshold=1)
    if not rules.empty:
        rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
    
    return rules.sort_values('lift', ascending=False)[['antecedents','consequents','support','confidence','lift']].head(10)

def get_genai_insight(api_key, rfm_summary, mba_summary, query):
    system_instruction = """
    Anda adalah Data Scientist Marketing. Jawab berdasarkan data statistik yang diberikan.
    ATURAN:
    - Gunakan bullet points.
    - JANGAN melakukan de-anonymization. Data sudah di-mask [ENTITY_REDACTED].
    - Jika data tidak ada, jawab: "Maaf, data tidak mencakup informasi tersebut."
    """
    try:
        client = OpenAI(api_key=api_key)
        prompt = f"""
        Ringkasan RFM:
        {rfm_summary}

        Top MBA Rules:
        {mba_summary}

        Pertanyaan: {query}
        """
        res = client.chat.completions.create(
            model="gpt-4o-mini", 
            messages=[
                {"role":"system","content":system_instruction},
                {"role":"user","content":prompt}
            ], 
            temperature=0
        )
        return res.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

# --- 4. UI STREAMLIT ---

st.title("🛡️ Safe Analytics Layer (Simple NER)")

st.markdown("""
### Cara Kerja
Sistem ini meniru pendekatan efisien dari Colab:
1. Load Model NER `awgo28/masking_customer`.
2. Scan kolom target (`name`, `email`, `phone`) secara batch.
3. Ganti nilai terdeteksi dengan `[ENTITY_REDACTED]`.
""")

st.divider()

# Init Model
with st.spinner("Memuat Model NER..."):
    nlp_ner = load_ner_pipeline()
    # st.success("✅ Model Siap") # Opsional, bisa agak spammy

with st.sidebar:
    st.header("📂 Upload Data")
    csv_profile = st.file_uploader("1. Data Profil (CSV)", type="csv", key="prof")
    csv_trans = st.file_uploader("2. Data Transaksi (CSV)", type="csv", key="trans")
    
    # Tombol reset sesi jika user ingin upload file baru
    if st.button("🔄 Reset Data & Mulai Ulang"):
        keys_to_delete = ['df_safe', 'df_trans_raw', 'rfm_res', 'mba_rules']
        for key in keys_to_delete:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# --- LOGIKA UTAMA DENGAN SESSION STATE ---

# Cek apakah data sudah ada di session state
if 'df_safe' not in st.session_state and csv_profile and csv_trans:
    try:
        # 1. Load Data Mentah
        df_cust = pd.read_csv(csv_profile)
        df_trans = pd.read_csv(csv_trans)
        
        # Simpan data transaksi mentah ke session state agar tidak perlu load ulang
        st.session_state['df_trans_raw'] = df_trans
        
        # 2. Proses Masking (HANYA BERJALAN SEKALI SAAT UPLOAD)
        st.info("🚀 Memulai proses masking otomatis pada kolom target...")
        
        df_safe = df_cust.copy()
        BATCH_SIZE = 64
        
        targets = [
            ("name", "PER"),
            ("email", "EMAIL"),
            ("phone", "PHONE")
        ]
        
        for col_name, entity_type in targets:
            if col_name in df_safe.columns:
                df_safe[col_name] = mask_column_efficiently(
                    df_safe, 
                    col_name, 
                    entity_type, 
                    nlp_ner, 
                    batch_size=BATCH_SIZE
                )
                
        # 3. Simpan Hasil Masking ke Session State
        st.session_state['df_safe'] = df_safe
        st.success("✅ Data berhasil diamankan dan disimpan di memori!")
        
    except Exception as e:
        st.error(f"Error saat memproses data: {e}")
        st.exception(e)

# --- TAMPILAN ANALYTICS (Mengambil dari Session State) ---

if 'df_safe' in st.session_state and 'df_trans_raw' in st.session_state:
    df_safe = st.session_state['df_safe']
    df_trans = st.session_state['df_trans_raw']
    
    tab1, tab2 = st.tabs(["📊 RFM Analysis", "🧺 MBA & AI Insight"])
    
    with tab1:
        st.subheader("Analisis RFM")
        cid_opts = df_trans.columns.tolist()
        cdate_opts = df_trans.columns.tolist()
        camt_opts = df_trans.columns.tolist()
        
        cid_def = cid_opts.index('customer_id') if 'customer_id' in cid_opts else 0
        cdate_def = cdate_opts.index('transaction_date') if 'transaction_date' in cdate_opts else 0
        camt_def = camt_opts.index('amount') if 'amount' in camt_opts else 0

        c1, c2, c3 = st.columns(3)
        cid = c1.selectbox("Customer ID", cid_opts, index=cid_def, key="rfm_cid")
        cdate = c2.selectbox("Tanggal", cdate_opts, index=cdate_def, key="rfm_date")
        camt = c3.selectbox("Amount", camt_opts, index=camt_def, key="rfm_amt")
        
        # Hitung RFM (di-cache oleh @st.cache_data, jadi cepat)
        rfm_res = calculate_rfm_auto(df_trans, cid, cdate, camt)
        final_df = df_safe.merge(rfm_res, on='customer_id', how='left')
        
        st.bar_chart(final_df['segment_name'].value_counts())
        st.dataframe(final_df.head(10))
        
        # Simpan summary untuk AI
        st.session_state['rfm_summary_str'] = final_df['segment_name'].value_counts().to_string()

    with tab2:
        st.subheader("Market Basket Analysis")
        cprod_opts = df_trans.columns.tolist()
        ctid_opts = df_trans.columns.tolist()
        
        cprod_def = cprod_opts.index('product_name') if 'product_name' in cprod_opts else 0
        ctid_def = ctid_opts.index('transaction_id') if 'transaction_id' in ctid_opts else 0

        c1, c2 = st.columns(2)
        cprod = c1.selectbox("Produk", cprod_opts, index=cprod_def, key="mba_prod")
        ctid = c2.selectbox("Transaction ID", ctid_opts, index=ctid_def, key="mba_tid")
        
        # Hitung MBA (di-cache)
        mba_rules = run_mba_auto(df_trans, ctid, cprod)
        
        if not mba_rules.empty:
            st.dataframe(mba_rules)
            st.session_state['mba_summary_str'] = mba_rules.head().to_string()
        else:
            st.session_state['mba_summary_str'] = "No rules found."
        
        st.divider()
        st.subheader("💬 Tanya AI")
        q = st.text_area("Pertanyaan:", key="ai_query")
        
        if st.button("Dapatkan Insight"):
            if q:
                with st.spinner("Analisis..."):
                    # Chat TIDAK akan memicu masking ulang karena data sudah di session_state
                    res = get_genai_insight(
                        api_key, 
                        st.session_state.get('rfm_summary_str', ''), 
                        st.session_state.get('mba_summary_str', ''), 
                        q
                    )
                    st.markdown(res)
            else:
                st.warning("Silakan masukkan pertanyaan terlebih dahulu.")

elif csv_profile and csv_trans:
    # Kasus jika upload ada tapi processing gagal atau belum selesai
    st.info("Sedang memproses data...")
else:
    st.info("👈 Upload CSV di sidebar untuk mulai.")