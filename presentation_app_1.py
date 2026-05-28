import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(
    page_title="Predicción de Cáncer de Mama | ML Project",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg: #0a0f1a;
    --bg2: #111827;
    --bg3: #1a2438;
    --accent: #00d4aa;
    --accent2: #e74c6f;
    --accent3: #4a9eff;
    --text: #e8edf5;
    --text2: #8a9bb5;
    --border: rgba(0,212,170,0.15);
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0.5rem 2rem 1rem 2rem !important; max-width: 100% !important; }
[data-testid="stAppViewContainer"] { background: var(--bg) !important; }
[data-testid="stHeader"] { display: none !important; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* NAV BAR */
.nav-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.6rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.8rem;
}

.progress-bar {
    flex: 1;
    height: 3px;
    background: var(--bg3);
    border-radius: 4px;
    margin: 0 1.5rem;
    overflow: hidden;
}

.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent3));
    border-radius: 4px;
}

.slide-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--accent);
    white-space: nowrap;
}

/* SLIDE CONTAINER */
.slide {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.8rem 2.5rem;
    position: relative;
    overflow: hidden;
}

.slide::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent3));
}

.slide-title-bg {
    background: linear-gradient(135deg, #0a0f1a 0%, #0d1f3c 50%, #0a1628 100%);
    border: 1px solid rgba(0,212,170,0.25);
    border-radius: 12px;
    padding: 2.5rem;
    text-align: center;
}

/* TYPOGRAPHY */
.slide-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--accent);
    letter-spacing: 0.2em;
    text-transform: uppercase;
}

h1.main-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    color: var(--text);
    line-height: 1.1;
    margin: 0.5rem 0;
}

h2.slide-heading {
    font-family: 'DM Serif Display', serif;
    font-size: 1.7rem;
    color: var(--text);
    margin: 0.2rem 0;
}

.accent-line {
    width: 50px; height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--accent3));
    border-radius: 2px;
    margin: 0.6rem 0;
}

.accent-line-center { margin: 0.6rem auto; }

/* CARDS */
.metric-card {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    margin: 0.4rem 0;
}

.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 600;
    color: var(--accent);
}

.metric-label {
    font-size: 0.8rem;
    color: var(--text2);
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

.step-card {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
}

.step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--accent);
    background: rgba(0,212,170,0.1);
    border: 1px solid rgba(0,212,170,0.3);
    border-radius: 5px;
    padding: 0.15rem 0.4rem;
    white-space: nowrap;
    margin-top: 0.1rem;
}

.step-text { font-size: 0.88rem; color: var(--text); line-height: 1.4; }
.step-sub { font-size: 0.78rem; color: var(--text2); margin-top: 0.15rem; }

.tag {
    display: inline-block;
    background: rgba(0,212,170,0.1);
    border: 1px solid rgba(0,212,170,0.3);
    color: var(--accent);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    margin: 0.15rem;
}

.highlight-box {
    background: rgba(0,212,170,0.05);
    border: 1px solid rgba(0,212,170,0.2);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.6rem 0;
}

.winner-badge {
    background: linear-gradient(135deg, rgba(0,212,170,0.12), rgba(74,158,255,0.08));
    border: 1px solid var(--accent);
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    margin: 0.4rem 0;
}

/* Streamlit button styling */
div[data-testid="column"] button {
    background: #1a2438 !important;
    border: 1px solid rgba(0,212,170,0.2) !important;
    color: #e8edf5 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
}

div[data-testid="column"] button:hover {
    border-color: #00d4aa !important;
    color: #00d4aa !important;
}
</style>
""", unsafe_allow_html=True)

# ─── DATA ───
@st.cache_data
def load_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    df['diagnosis'] = df['target'].map({0: 'Malignant', 1: 'Benign'})
    return df

@st.cache_data
def prepare_data():
    df = load_data()
    corr_matrix = df.drop(columns=['diagnosis']).corr(numeric_only=True)
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col].abs() > 0.95)]
    df_clean = df.drop(columns=to_drop)
    X = df_clean.drop(columns=['target', 'diagnosis'])
    y = df_clean['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = MinMaxScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    return X_train_s, X_test_s, y_train, y_test, to_drop

@st.cache_data
def run_models():
    X_train, X_test, y_train, y_test, _ = prepare_data()
    models = {
        'KNN Base': KNeighborsClassifier(),
        'Bagging': BaggingClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'AdaBoost': AdaBoostClassifier(random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        results[name] = {'accuracy': acc, 'model': model}
    return results, X_test, y_test

# ─── STATE ───
SLIDES = ["Portada","Descripción general","Dataset","Feature Engineering",
          "Modelos evaluados","Resultados","Mejor modelo",
          "Aplicación clínica","Desafíos y aprendizajes","Trabajo futuro","Cierre"]

if 'slide' not in st.session_state:
    st.session_state.slide = 0

# ─── NAV ───
c1, c2, c3 = st.columns([1, 5, 1])
with c1:
    if st.button("← Anterior", use_container_width=True):
        if st.session_state.slide > 0:
            st.session_state.slide -= 1
with c3:
    if st.button("Siguiente →", use_container_width=True):
        if st.session_state.slide < len(SLIDES) - 1:
            st.session_state.slide += 1
with c2:
    pct = (st.session_state.slide + 1) / len(SLIDES) * 100
    st.markdown(f"""
    <div style='text-align:center; padding:0.2rem 0;'>
        <span class='slide-label'>{st.session_state.slide+1} / {len(SLIDES)} — {SLIDES[st.session_state.slide]}</span>
        <div class='progress-bar'><div class='progress-fill' style='width:{pct:.0f}%'></div></div>
    </div>
    """, unsafe_allow_html=True)

slide = st.session_state.slide

# ─────────────────────────────────────────────
# SLIDE 0 — PORTADA
# ─────────────────────────────────────────────
if slide == 0:
    st.markdown("""
    <div class='slide-title-bg'>
        <div class='slide-number' style='margin-bottom:0.5rem;'>IRONHACK · DATA ANALYTICS BOOTCAMP · 2026</div>
        <h1 class='main-title'>Predicción de Cáncer de Mama</h1>
        <div class='accent-line accent-line-center'></div>
        <p style='color:#8a9bb5; font-size:1rem; margin:0.5rem 0;'>Machine Learning aplicado al diagnóstico biomédico</p>
        <div style='margin:1rem 0;'>
            <span class='tag'>Clasificación Binaria</span>
            <span class='tag'>KNN</span>
            <span class='tag'>Ensemble Methods</span>
            <span class='tag'>AdaBoost</span>
            <span class='tag'>GridSearchCV</span>
        </div>
        <p style='color:#8a9bb5; font-size:0.9rem; margin-top:1rem;'>Melany Salomé Samaniego Carriel</p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 1 — DESCRIPCIÓN
# ─────────────────────────────────────────────
elif slide == 1:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>01 · DESCRIPCIÓN GENERAL</div>
        <h2 class='slide-heading'>¿Qué problema resolvemos?</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        <div style='background:#111827; border:1px solid rgba(0,212,170,0.15); border-radius:10px; padding:1.2rem 1.5rem;'>
        <p style='color:#e8edf5; font-size:0.95rem; line-height:1.7; margin:0 0 0.8rem;'>
        El cáncer de mama es una de las enfermedades oncológicas más frecuentes. El diagnóstico precoz es determinante para la supervivencia.
        </p>
        <p style='color:#e8edf5; font-size:0.95rem; line-height:1.7; margin:0;'>
        Este proyecto aplica <strong style='color:#00d4aa;'>ML supervisado</strong> para clasificar tumores
        como <strong style='color:#e74c6f;'>malignos</strong> o <strong style='color:#00d4aa;'>benignos</strong>
        a partir de medidas de biopsias.
        </p>
        </div>
        <div class='highlight-box' style='margin-top:0.8rem;'>
            <p style='font-size:0.8rem; color:#8a9bb5; margin:0 0 0.3rem;'>OBJETIVO</p>
            <p style='font-size:0.88rem; color:#e8edf5; margin:0; line-height:1.5;'>
            Minimizar los <strong style='color:#e74c6f;'>falsos negativos</strong> — tumor maligno diagnosticado
            como benigno — el error más grave en contexto clínico.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        for label, val, color in [("Muestras","569","#00d4aa"),("Features","30","#4a9eff"),("Clases","2","#e74c6f")]:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value' style='color:{color};'>{val}</div>
                <div class='metric-label'>{label}</div>
            </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 2 — DATASET
# ─────────────────────────────────────────────
elif slide == 2:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>02 · DATASET</div>
        <h2 class='slide-heading'>Breast Cancer Wisconsin</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    df = load_data()
    col1, col2 = st.columns([2, 3])
    with col1:
        for label, val in [("Fuente","sklearn.datasets"),("Muestras","569"),("Features","30 numéricas"),
                           ("Target","0=Maligno / 1=Benigno"),("Nulos","0"),("Balance","37% / 63%")]:
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;padding:0.45rem 0;
                        border-bottom:1px solid rgba(0,212,170,0.08);'>
                <span style='color:#8a9bb5;font-size:0.85rem;'>{label}</span>
                <span style='color:#e8edf5;font-size:0.85rem;font-family:JetBrains Mono,monospace;'>{val}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown("<p style='color:#8a9bb5;font-size:0.78rem;margin-top:0.8rem;'>Features: radio, textura, perímetro, área, suavidad, concavidad y simetría — en media, error estándar y valor máximo.</p>", unsafe_allow_html=True)
    with col2:
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
        fig.patch.set_facecolor('#111827')
        counts = df['diagnosis'].value_counts()
        colors = ['#e74c6f', '#00d4aa']
        axes[0].bar(counts.index, counts.values, color=colors, width=0.45, edgecolor='none')
        axes[0].set_facecolor('#111827')
        axes[0].tick_params(colors='#8a9bb5', labelsize=8)
        for sp in ['top','right']: axes[0].spines[sp].set_visible(False)
        for sp in ['bottom','left']: axes[0].spines[sp].set_color('#1a2438')
        axes[0].set_title('Distribución del target', color='#e8edf5', fontsize=9)
        for i, v in enumerate(counts.values):
            axes[0].text(i, v+4, str(v), ha='center', color='#e8edf5', fontsize=8, fontweight='bold')
        axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%', colors=colors,
                    startangle=90, textprops={'color':'#e8edf5','fontsize':8})
        axes[1].set_facecolor('#111827')
        axes[1].set_title('Proporción', color='#e8edf5', fontsize=9)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig)
        plt.close()

# ─────────────────────────────────────────────
# SLIDE 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────
elif slide == 3:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>03 · PREPARACIÓN DE DATOS</div>
        <h2 class='slide-heading'>Feature Engineering y Selección</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    _, _, _, _, to_drop = prepare_data()
    col1, col2 = st.columns(2)
    with col1:
        for num, title, desc in [
            ("01","Análisis exploratorio (EDA)","Distribución, estadísticas descriptivas, boxplots por diagnóstico"),
            ("02","Eliminar features redundantes",f"Correlación > 0.95 → {len(to_drop)} eliminadas · 30 → 23 features"),
            ("03","Train/Test Split 80/20","stratify=y → preserva proporción de clases en ambos conjuntos"),
            ("04","Normalización MinMaxScaler","fit solo en train → evita data leakage · rango [0, 1]"),
        ]:
            st.markdown(f"""
            <div class='step-card'>
                <span class='step-num'>{num}</span>
                <div><div class='step-text'><strong>{title}</strong></div>
                <div class='step-sub'>{desc}</div></div>
            </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("<p style='color:#8a9bb5;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;'>Features eliminadas (correlación > 0.95)</p>", unsafe_allow_html=True)
        for f in to_drop:
            st.markdown(f"<div style='font-family:JetBrains Mono,monospace;font-size:0.78rem;color:#e74c6f;padding:0.25rem 0;border-bottom:1px solid rgba(231,76,111,0.08);'>✕ {f}</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='highlight-box' style='margin-top:0.8rem;'>
            <p style='font-size:0.78rem;color:#8a9bb5;margin:0 0 0.3rem;'>¿POR QUÉ?</p>
            <p style='font-size:0.82rem;color:#e8edf5;margin:0;line-height:1.5;'>
            <code style='color:#00d4aa;'>mean perimeter</code> y <code style='color:#00d4aa;'>mean area</code>
            son equivalentes a <code style='color:#00d4aa;'>mean radius</code> — no añaden información nueva.
            </p>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 4 — MODELOS
# ─────────────────────────────────────────────
elif slide == 4:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>04 · MODELOS EVALUADOS</div>
        <h2 class='slide-heading'>De KNN a Ensemble Methods</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    for name, full, desc, color in [
        ("KNN","K-Nearest Neighbors","Modelo base. Clasifica por distancia a los K vecinos más cercanos.","#4a9eff"),
        ("Bagging","Bootstrap Aggregating","Múltiples modelos en subconjuntos aleatorios — reduce varianza.","#00d4aa"),
        ("Random Forest","Ensemble de árboles","Bagging + selección aleatoria de features en cada split.","#00d4aa"),
        ("Gradient Boosting","Boosting secuencial","Modelos secuenciales — cada árbol corrige los errores del anterior.","#f39c12"),
        ("AdaBoost","Adaptive Boosting","Más peso a muestras mal clasificadas — ideal para casos límite.","#e74c6f"),
    ]:
        st.markdown(f"""
        <div class='step-card' style='border-left:3px solid {color};'>
            <div style='min-width:110px;'>
                <span style='font-family:JetBrains Mono,monospace;font-size:0.82rem;color:{color};font-weight:600;'>{name}</span>
                <div style='font-size:0.72rem;color:#8a9bb5;margin-top:0.1rem;'>{full}</div>
            </div>
            <div class='step-text' style='font-size:0.85rem;color:#8a9bb5;'>{desc}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown("""
    <div class='highlight-box' style='margin-top:0.6rem;'>
        <p style='color:#8a9bb5;font-size:0.78rem;margin:0 0 0.3rem;'>OPTIMIZACIÓN</p>
        <p style='color:#e8edf5;font-size:0.85rem;margin:0;'>
        <strong style='color:#00d4aa;'>GridSearchCV</strong> con 5-fold Cross Validation para KNN y AdaBoost.
        </p>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 5 — RESULTADOS
# ─────────────────────────────────────────────
elif slide == 5:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>05 · RESULTADOS</div>
        <h2 class='slide-heading'>Comparación de modelos</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    results, X_test, y_test = run_models()
    col1, col2 = st.columns([3, 2])
    with col1:
        names = list(results.keys())
        accs = [results[n]['accuracy'] for n in names]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        colors_bar = ['#4a9eff','#00d4aa','#00d4aa','#f39c12','#e74c6f']
        bars = ax.barh(names, accs, color=colors_bar, height=0.45, edgecolor='none')
        ax.axvline(x=0.9561, color='#4a9eff', linestyle='--', linewidth=1, alpha=0.4)
        ax.set_xlim(0.92, 1.00)
        ax.tick_params(colors='#8a9bb5', labelsize=8)
        for sp in ['top','right']: ax.spines[sp].set_visible(False)
        for sp in ['bottom','left']: ax.spines[sp].set_color('#1a2438')
        ax.set_title('Accuracy por modelo', color='#e8edf5', fontsize=9)
        for bar, val in zip(bars, accs):
            ax.text(val+0.001, bar.get_y()+bar.get_height()/2, f'{val:.2%}', va='center', color='#e8edf5', fontsize=8)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig)
        plt.close()
    with col2:
        for name, data in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
            is_best = name == 'AdaBoost'
            border = 'border:1px solid #00d4aa;' if is_best else 'border:1px solid rgba(0,212,170,0.1);'
            bg = 'background:rgba(0,212,170,0.08);' if is_best else 'background:#1a2438;'
            badge = ' 🏆' if is_best else ''
            st.markdown(f"""
            <div style='{bg}{border}border-radius:8px;padding:0.6rem 0.8rem;margin:0.3rem 0;
                        display:flex;justify-content:space-between;align-items:center;'>
                <span style='font-size:0.85rem;color:#e8edf5;'>{name}{badge}</span>
                <span style='font-family:JetBrains Mono,monospace;font-size:0.9rem;
                             color:{"#00d4aa" if is_best else "#8a9bb5"};
                             font-weight:{"600" if is_best else "400"};'>
                    {data["accuracy"]:.2%}
                </span>
            </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 6 — MEJOR MODELO
# ─────────────────────────────────────────────
elif slide == 6:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>06 · MEJOR MODELO</div>
        <h2 class='slide-heading'>¿Por qué AdaBoost?</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    results, X_test, y_test = run_models()
    ada_model = results['AdaBoost']['model']
    y_pred = ada_model.predict(X_test)
    col1, col2 = st.columns([3, 2])
    with col1:
        for i, (title, desc) in enumerate([
            ("Enfoque en casos difíciles","Asigna más peso a tumores mal clasificados — los casos ambiguos reciben más atención."),
            ("Alto recall en clase Maligno","Minimiza falsos negativos: tumor maligno → diagnosticado como benigno."),
            ("Dataset ideal para AdaBoost","Datos limpios, balanceados y bien separados tras el preprocesamiento."),
            ("Complementa la normalización","Con features en [0,1], identifica mejor los casos límite entre clases."),
        ]):
            st.markdown(f"""
            <div class='step-card'>
                <span class='step-num'>0{i+1}</span>
                <div><div class='step-text'><strong>{title}</strong></div>
                <div class='step-sub'>{desc}</div></div>
            </div>""", unsafe_allow_html=True)
    with col2:
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                    xticklabels=['Maligno','Benigno'], yticklabels=['Maligno','Benigno'],
                    ax=ax, cbar=False, annot_kws={'size':13,'weight':'bold','color':'white'})
        ax.set_title('Matriz de Confusión', color='#e8edf5', fontsize=9)
        ax.set_xlabel('Predicho', color='#8a9bb5', fontsize=8)
        ax.set_ylabel('Real', color='#8a9bb5', fontsize=8)
        ax.tick_params(colors='#8a9bb5', labelsize=8)
        plt.tight_layout(pad=0.3)
        st.pyplot(fig)
        plt.close()
        acc = accuracy_score(y_test, y_pred)
        st.markdown(f"""
        <div class='winner-badge'>
            <div style='font-family:JetBrains Mono,monospace;font-size:1.8rem;color:#00d4aa;font-weight:600;'>{acc:.2%}</div>
            <div style='color:#8a9bb5;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.1em;'>Accuracy final</div>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 7 — APLICACIÓN CLÍNICA
# ─────────────────────────────────────────────
elif slide == 7:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>07 · APLICACIÓN EN EL MUNDO REAL</div>
        <h2 class='slide-heading'>Impacto clínico potencial</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<p style='color:#00d4aa;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;'>Aplicación potencial</p>", unsafe_allow_html=True)
        for num, txt in [
            ("01","Apoyo al diagnóstico — segunda opinión computarizada para el radiólogo"),
            ("02","Triaje en centros con alta carga asistencial o recursos limitados"),
            ("03","Integración en sistemas de gestión de laboratorio de anatomía patológica"),
        ]:
            st.markdown(f"""<div class='step-card'>
                <span class='step-num'>{num}</span>
                <div class='step-text'>{txt}</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("<p style='color:#e74c6f;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;'>Consideraciones éticas y limitaciones</p>", unsafe_allow_html=True)
        for txt in [
            "El modelo no reemplaza al médico — es una herramienta de apoyo",
            "Necesita validación en datasets clínicos reales y diversificados",
            "Cumplimiento regulatorio (GDPR) antes de cualquier despliegue",
        ]:
            st.markdown(f"""<div class='step-card' style='border-left:3px solid #e74c6f;'>
                <span class='step-num' style='color:#e74c6f;background:rgba(231,76,111,0.1);border-color:rgba(231,76,111,0.3);'>!</span>
                <div class='step-text' style='font-size:0.85rem;'>{txt}</div></div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 8 — DESAFÍOS
# ─────────────────────────────────────────────
elif slide == 8:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>08 · DESAFÍOS Y APRENDIZAJES</div>
        <h2 class='slide-heading'>Lo que aprendimos en el camino</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<p style='color:#e74c6f;font-size:0.78rem;text-transform:uppercase;margin-bottom:0.5rem;'>Desafíos</p>", unsafe_allow_html=True)
        for title, desc in [
            ("Data leakage","Entender por qué el scaler debe ajustarse solo en train."),
            ("Selección de features","Decidir el umbral de correlación sin perder información relevante."),
            ("Interpretación de métricas","En medicina, el recall de la clase maligna importa más que el accuracy."),
        ]:
            st.markdown(f"""<div class='step-card' style='border-left:3px solid #e74c6f;'>
                <div><div class='step-text'><strong>{title}</strong></div>
                <div class='step-sub'>{desc}</div></div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("<p style='color:#00d4aa;font-size:0.78rem;text-transform:uppercase;margin-bottom:0.5rem;'>Aprendizajes clave</p>", unsafe_allow_html=True)
        for title, desc in [
            ("El preprocesamiento lo es todo","Feature engineering impacta más que la elección del modelo."),
            ("Ensemble > modelos simples","Combinar múltiples modelos reduce varianza y sesgo."),
            ("El contexto define la métrica","En salud, un falso negativo es más costoso que un falso positivo."),
        ]:
            st.markdown(f"""<div class='step-card' style='border-left:3px solid #00d4aa;'>
                <div><div class='step-text'><strong>{title}</strong></div>
                <div class='step-sub'>{desc}</div></div></div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 9 — TRABAJO FUTURO
# ─────────────────────────────────────────────
elif slide == 9:
    st.markdown("""
    <div class='slide'>
        <div class='slide-number'>09 · TRABAJO FUTURO</div>
        <h2 class='slide-heading'>Líneas de mejora</h2>
        <div class='accent-line'></div>
    </div>
    """, unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    items = [
        ("🔧","Optimización avanzada","RandomizedSearchCV y BayesianOptimization para mayor espacio de búsqueda."),
        ("📊","Más modelos","XGBoost, LightGBM y SVM — alto rendimiento en datasets biomédicos."),
        ("⚖️","Optimizar recall Maligno","class_weight='balanced' y threshold tuning para priorizar detección."),
        ("🌐","Datos reales","Validar con datasets clínicos hospitalarios más diversos."),
        ("🚀","Despliegue","API REST con FastAPI + Streamlit Cloud como herramienta clínica."),
    ]
    for i, (icon, title, desc) in enumerate(items):
        col = col1 if i % 2 == 0 else col2
        with col:
            st.markdown(f"""<div class='step-card'>
                <span style='font-size:1.3rem;'>{icon}</span>
                <div><div class='step-text'><strong>{title}</strong></div>
                <div class='step-sub'>{desc}</div></div></div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SLIDE 10 — CIERRE
# ─────────────────────────────────────────────
elif slide == 10:
    st.markdown("""
    <div class='slide-title-bg' style='padding:2rem;'>
        <div class='slide-number' style='margin-bottom:0.5rem;'>IRONHACK · DATA ANALYTICS BOOTCAMP · 2026</div>
        <h1 class='main-title' style='font-size:3rem;'>Gracias</h1>
        <div class='accent-line accent-line-center'></div>
        <p style='color:#8a9bb5;font-size:0.95rem;margin:0.5rem 0;'>Predicción de Cáncer de Mama con Machine Learning</p>
        <p style='color:#8a9bb5;font-size:0.88rem;margin-top:0.8rem;'>Melany Salomé Samaniego Carriel</p>
        <div style='margin:1rem 0;'>
            <span class='tag'>AdaBoost</span>
            <span class='tag'>97.37% accuracy</span>
            <span class='tag'>Breast Cancer Wisconsin</span>
        </div>
        <div class='highlight-box' style='max-width:450px;margin:1rem auto 0;'>
            <p style='color:#8a9bb5;font-size:0.78rem;margin:0 0 0.3rem;'>REPOSITORIO</p>
            <p style='font-family:JetBrains Mono,monospace;font-size:0.82rem;color:#00d4aa;margin:0;'>
                github.com/mssamaniegocarriel-ctrl/breast-cancer-ml
            </p>
        </div>
        <p style='color:#8a9bb5;margin-top:1.5rem;font-size:0.95rem;'>¿Preguntas?</p>
    </div>
    """, unsafe_allow_html=True)
