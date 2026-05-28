import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Cáncer de Mama | ML", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg: #060d1a;
    --card: #0d1626;
    --card2: #131f35;
    --accent: #00e5b0;
    --red: #ff4d6d;
    --blue: #4da6ff;
    --yellow: #ffd166;
    --text: #f0f4ff;
    --muted: #6b7fa3;
    --border: rgba(0,229,176,0.12);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0.8rem 2.5rem !important; max-width: 100% !important; }
[data-testid="stAppViewContainer"] { background: var(--bg) !important; }
[data-testid="stHeader"] { display: none !important; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background: var(--bg) !important; color: var(--text) !important; }

/* NAV */
.nav { display:flex; justify-content:space-between; align-items:center; padding:0.3rem 0 0.8rem; border-bottom:1px solid var(--border); margin-bottom:1rem; }
.nav-label { font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:var(--accent); }
.pbar { flex:1; height:2px; background:var(--card2); border-radius:2px; margin:0 1.5rem; overflow:hidden; }
.pfill { height:100%; background:linear-gradient(90deg,var(--accent),var(--blue)); border-radius:2px; }

/* SLIDE */
.slide { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:2rem 2.5rem; position:relative; overflow:hidden; }
.slide::after { content:''; position:absolute; top:0; right:0; width:300px; height:300px; background:radial-gradient(circle,rgba(0,229,176,0.04) 0%,transparent 70%); pointer-events:none; }

/* TITLE */
.hero { background:linear-gradient(135deg,#060d1a 0%,#0a1a35 60%,#060d1a 100%); border:1px solid rgba(0,229,176,0.2); border-radius:16px; padding:2.5rem; text-align:center; position:relative; overflow:hidden; }
.hero::before { content:''; position:absolute; width:600px; height:600px; border-radius:50%; border:1px solid rgba(0,229,176,0.06); top:50%; left:50%; transform:translate(-50%,-50%); }
.hero::after { content:''; position:absolute; width:400px; height:400px; border-radius:50%; border:1px solid rgba(77,166,255,0.06); top:50%; left:50%; transform:translate(-50%,-50%); }

.big-title { font-family:'Syne',sans-serif; font-size:3rem; font-weight:800; color:var(--text); line-height:1.05; margin:0.5rem 0; }
.slide-tag { font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:var(--accent); letter-spacing:0.2em; text-transform:uppercase; }
.section-title { font-family:'Syne',sans-serif; font-size:1.6rem; font-weight:700; color:var(--text); margin:0; }
.kw { font-family:'Syne',sans-serif; font-size:1.1rem; font-weight:700; }

/* VISUAL CARDS */
.vis-card { background:var(--card2); border:1px solid var(--border); border-radius:12px; padding:1.2rem; margin:0.4rem 0; }
.big-num { font-family:'Syne',sans-serif; font-size:3rem; font-weight:800; line-height:1; }
.label { font-size:0.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.08em; margin-top:0.2rem; }

/* PILL */
.pill { display:inline-block; padding:0.3rem 0.9rem; border-radius:20px; font-size:0.72rem; font-family:'JetBrains Mono',monospace; margin:0.15rem; }
.pill-g { background:rgba(0,229,176,0.1); border:1px solid rgba(0,229,176,0.3); color:var(--accent); }
.pill-r { background:rgba(255,77,109,0.1); border:1px solid rgba(255,77,109,0.3); color:var(--red); }
.pill-b { background:rgba(77,166,255,0.1); border:1px solid rgba(77,166,255,0.3); color:var(--blue); }

/* MODEL ROW */
.model-row { display:flex; align-items:center; gap:1rem; background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:0.7rem 1rem; margin:0.35rem 0; }
.model-dot { width:10px; height:10px; border-radius:50%; flex-shrink:0; }
.model-name { font-family:'Syne',sans-serif; font-size:0.9rem; font-weight:600; min-width:130px; }
.model-desc { font-size:0.8rem; color:var(--muted); flex:1; }
.model-acc { font-family:'JetBrains Mono',monospace; font-size:0.9rem; font-weight:600; }

/* WINNER */
.winner { background:linear-gradient(135deg,rgba(0,229,176,0.1),rgba(77,166,255,0.06)); border:1px solid var(--accent); border-radius:12px; padding:1.5rem; text-align:center; }

/* Streamlit buttons */
div[data-testid="column"] button { background:#0d1626 !important; border:1px solid rgba(0,229,176,0.2) !important; color:#f0f4ff !important; border-radius:8px !important; font-family:'Inter',sans-serif !important; font-size:0.85rem !important; }
div[data-testid="column"] button:hover { border-color:var(--accent) !important; color:var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

# ─── DATA ───
@st.cache_data
def get_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    df['diagnosis'] = df['target'].map({0: 'Malignant', 1: 'Benign'})
    return df

@st.cache_data
def get_models():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    corr = df.corr(numeric_only=True)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c].abs() > 0.95)]
    df = df.drop(columns=to_drop)
    X = df.drop(columns='target')
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = MinMaxScaler()
    Xtr = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    Xte = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    models = {
        'KNN': KNeighborsClassifier(),
        'Bagging': BaggingClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'AdaBoost': AdaBoostClassifier(random_state=42),
    }
    results = {}
    for name, m in models.items():
        m.fit(Xtr, y_train)
        results[name] = {'acc': accuracy_score(y_test, m.predict(Xte)), 'model': m}
    return results, Xte, y_test, X.columns.tolist()

# ─── STATE ───
SLIDES = ["Portada", "El Problema", "Pipeline", "Modelos", "Resultados", "AdaBoost", "Conclusiones"]
if 'slide' not in st.session_state:
    st.session_state.slide = 0

# ─── NAV ───
c1, c2, c3 = st.columns([1, 6, 1])
with c1:
    if st.button("← Atrás", use_container_width=True):
        if st.session_state.slide > 0: st.session_state.slide -= 1
with c3:
    if st.button("Siguiente →", use_container_width=True):
        if st.session_state.slide < len(SLIDES)-1: st.session_state.slide += 1
with c2:
    pct = (st.session_state.slide + 1) / len(SLIDES) * 100
    st.markdown(f"""<div class='nav'>
        <span class='nav-label'>{st.session_state.slide+1}/{len(SLIDES)}</span>
        <div class='pbar'><div class='pfill' style='width:{pct:.0f}%'></div></div>
        <span class='nav-label'>{SLIDES[st.session_state.slide].upper()}</span>
    </div>""", unsafe_allow_html=True)

s = st.session_state.slide

# ══════════════════════════════════════════════
# SLIDE 0 — PORTADA
# ══════════════════════════════════════════════
if s == 0:
    st.markdown("""
    <div class='hero'>
        <div style='position:relative;z-index:2;'>
            <div style='font-size:4rem;margin-bottom:0.5rem;'>🔬</div>
            <div class='slide-tag' style='margin-bottom:0.8rem;'>Ironhack · Data Analytics Bootcamp · 2026</div>
            <div class='big-title'>Predicción de<br>Cáncer de Mama</div>
            <div style='width:60px;height:3px;background:linear-gradient(90deg,#00e5b0,#4da6ff);border-radius:2px;margin:1rem auto;'></div>
            <p style='color:#6b7fa3;font-size:0.95rem;margin:0.5rem 0 1.5rem;'>Machine Learning aplicado al diagnóstico biomédico</p>
            <div>
                <span class='pill pill-g'>Clasificación Binaria</span>
                <span class='pill pill-b'>KNN</span>
                <span class='pill pill-g'>Ensemble Methods</span>
                <span class='pill pill-r'>AdaBoost</span>
                <span class='pill pill-b'>GridSearchCV</span>
            </div>
            <p style='color:#6b7fa3;font-size:0.85rem;margin-top:1.5rem;'>Melany Salomé Samaniego Carriel</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════
# SLIDE 1 — EL PROBLEMA
# ══════════════════════════════════════════════
elif s == 1:
    col1, col2 = st.columns([3, 2], gap="large")
    with col1:
        st.markdown("""<div class='slide'>
            <div class='slide-tag'>01 · EL PROBLEMA</div>
            <div class='section-title' style='margin:0.4rem 0 0.8rem;'>¿Maligno o Benigno?</div>
        </div>""", unsafe_allow_html=True)

        # Visual: dos círculos grandes representando las clases
        fig, ax = plt.subplots(figsize=(7, 3.5))
        fig.patch.set_facecolor('#060d1a')
        ax.set_facecolor('#060d1a')
        ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis('off')

        # Maligno
        circle1 = plt.Circle((2.5, 2.5), 1.8, color='#ff4d6d', alpha=0.15)
        ax.add_patch(circle1)
        circle1b = plt.Circle((2.5, 2.5), 1.8, fill=False, color='#ff4d6d', linewidth=2)
        ax.add_patch(circle1b)
        ax.text(2.5, 2.5, '212', ha='center', va='center', fontsize=28, fontweight='bold', color='#ff4d6d', fontfamily='monospace')
        ax.text(2.5, 0.4, 'MALIGNO', ha='center', fontsize=10, color='#ff4d6d', fontweight='bold')

        # Benigno
        circle2 = plt.Circle((7.5, 2.5), 1.8, color='#00e5b0', alpha=0.15)
        ax.add_patch(circle2)
        circle2b = plt.Circle((7.5, 2.5), 1.8, fill=False, color='#00e5b0', linewidth=2)
        ax.add_patch(circle2b)
        ax.text(7.5, 2.5, '357', ha='center', va='center', fontsize=28, fontweight='bold', color='#00e5b0', fontfamily='monospace')
        ax.text(7.5, 0.4, 'BENIGNO', ha='center', fontsize=10, color='#00e5b0', fontweight='bold')

        # Flecha en medio
        ax.annotate('', xy=(5.2, 2.5), xytext=(4.8, 2.5),
                    arrowprops=dict(arrowstyle='<->', color='#6b7fa3', lw=1.5))
        ax.text(5, 2.5, 'ML', ha='center', va='center', fontsize=12,
                color='#f0f4ff', fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#131f35', edgecolor='#6b7fa3'))

        # Dot pattern para maligno (irregular)
        np.random.seed(42)
        for _ in range(12):
            x = np.random.normal(2.5, 0.8)
            y = np.random.normal(2.5, 0.8)
            if (x-2.5)**2 + (y-2.5)**2 < 2.5:
                s_size = np.random.uniform(20, 60)
                ax.scatter(x, y, s=s_size, color='#ff4d6d', alpha=0.4, zorder=5)

        # Dot pattern para benigno (uniforme)
        for i in range(3):
            for j in range(3):
                ax.scatter(7.0 + i*0.4, 2.0 + j*0.4, s=30, color='#00e5b0', alpha=0.5, zorder=5)

        plt.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown("""
        <div style='background:#0d1626;border:1px solid rgba(255,77,109,0.2);border-radius:10px;padding:0.8rem 1.2rem;margin-top:0.5rem;'>
            <span style='color:#ff4d6d;font-size:0.8rem;font-weight:600;'>⚠ PRIORIDAD CLÍNICA</span>
            <p style='color:#f0f4ff;font-size:0.88rem;margin:0.3rem 0 0;'>
            Minimizar <strong style='color:#ff4d6d;'>falsos negativos</strong> — tumor maligno clasificado como benigno es el error más grave.
            </p>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        for val, label, color in [("569","muestras de biopsia","#00e5b0"),("30","features numéricas","#4da6ff"),("0","valores nulos","#ffd166")]:
            st.markdown(f"""<div class='vis-card' style='border-left:3px solid {color};'>
                <div class='big-num' style='color:{color};'>{val}</div>
                <div class='label'>{label}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class='vis-card' style='margin-top:0.5rem;'>
            <div class='label' style='margin-bottom:0.5rem;'>origen del dataset</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:0.78rem;color:#00e5b0;'>sklearn.datasets</div>
            <div style='font-size:0.8rem;color:#6b7fa3;margin-top:0.3rem;'>Breast Cancer Wisconsin</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# SLIDE 2 — PIPELINE
# ══════════════════════════════════════════════
elif s == 2:
    st.markdown("""<div class='slide'>
        <div class='slide-tag'>02 · PIPELINE</div>
        <div class='section-title' style='margin:0.3rem 0 1rem;'>Del dato crudo al modelo</div>
    </div>""", unsafe_allow_html=True)

    # Pipeline diagram
    fig, ax = plt.subplots(figsize=(12, 3.5))
    fig.patch.set_facecolor('#060d1a')
    ax.set_facecolor('#060d1a')
    ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.axis('off')

    steps = [
        (1.0, "📥", "DATOS\nCRUDOS", "#6b7fa3"),
        (3.0, "🔍", "EDA\nEXPLORACIÓN", "#4da6ff"),
        (5.0, "⚙️", "FEATURE\nENGINEERING", "#ffd166"),
        (7.0, "✂️", "TRAIN\nTEST SPLIT", "#00e5b0"),
        (9.0, "📏", "MIN-MAX\nSCALER", "#00e5b0"),
        (11.0, "🤖", "MODELO\nML", "#ff4d6d"),
    ]

    for i, (x, icon, label, color) in enumerate(steps):
        # Box
        rect = patches.FancyBboxPatch((x-0.7, 1.2), 1.4, 1.6,
                                       boxstyle="round,pad=0.1",
                                       facecolor=color + '18', edgecolor=color, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, 2.4, icon, ha='center', va='center', fontsize=16)
        ax.text(x, 1.5, label, ha='center', va='center', fontsize=7,
                color=color, fontweight='bold', multialignment='center')

        # Arrow
        if i < len(steps) - 1:
            ax.annotate('', xy=(x + 0.9, 2.0), xytext=(x + 0.7, 2.0),
                        arrowprops=dict(arrowstyle='->', color='#6b7fa3', lw=1.5))

    # Sub-labels below
    sublabels = ["Biopsia\nimagen", "Distribución\ncorrelación", "Eliminar\nredundantes\n30→23", "80% train\n20% test", "fit solo\nen train", "KNN\nEnsemble"]
    for i, (x, _, _, color) in enumerate(steps):
        ax.text(x, 0.8, sublabels[i], ha='center', va='center', fontsize=7,
                color='#6b7fa3', multialignment='center')

    plt.tight_layout(pad=0.2)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Key concepts row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class='vis-card' style='border-left:3px solid #ffd166; text-align:center;'>
            <div style='font-size:1.8rem;'>⚠️</div>
            <div class='kw' style='color:#ffd166;font-size:0.95rem;'>Correlación > 0.95</div>
            <div class='label'>7 features eliminadas</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class='vis-card' style='border-left:3px solid #00e5b0; text-align:center;'>
            <div style='font-size:1.8rem;'>🚫</div>
            <div class='kw' style='color:#00e5b0;font-size:0.95rem;'>Data Leakage</div>
            <div class='label'>scaler fit solo en train</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class='vis-card' style='border-left:3px solid #4da6ff; text-align:center;'>
            <div style='font-size:1.8rem;'>⚖️</div>
            <div class='kw' style='color:#4da6ff;font-size:0.95rem;'>Stratify=y</div>
            <div class='label'>proporción de clases preservada</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# SLIDE 3 — MODELOS
# ══════════════════════════════════════════════
elif s == 3:
    st.markdown("""<div class='slide'>
        <div class='slide-tag'>03 · MODELOS EVALUADOS</div>
        <div class='section-title' style='margin:0.3rem 0 1rem;'>5 modelos, 1 ganador</div>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2], gap="large")
    with col1:
        for name, color, desc, tipo in [
            ("KNN", "#4da6ff", "Clasifica por distancia a los K vecinos más cercanos", "BASE"),
            ("Bagging", "#00e5b0", "Múltiples modelos en subconjuntos aleatorios — reduce varianza", "ENSEMBLE"),
            ("Random Forest", "#00e5b0", "Bagging + selección aleatoria de features en cada split", "ENSEMBLE"),
            ("Gradient Boosting", "#ffd166", "Modelos secuenciales — cada árbol corrige errores del anterior", "BOOSTING"),
            ("AdaBoost", "#ff4d6d", "Más peso a muestras difíciles — ideal para diagnóstico médico", "BOOSTING"),
        ]:
            st.markdown(f"""
            <div class='model-row' style='border-left:3px solid {color};'>
                <div class='model-dot' style='background:{color};'></div>
                <div class='model-name' style='color:{color};'>{name}</div>
                <div class='model-desc'>{desc}</div>
                <span class='pill' style='background:{color}18;border:1px solid {color}44;color:{color};font-size:0.65rem;'>{tipo}</span>
            </div>""", unsafe_allow_html=True)

    with col2:
        # Visual: ensemble diagram
        fig, ax = plt.subplots(figsize=(4, 5))
        fig.patch.set_facecolor('#060d1a')
        ax.set_facecolor('#060d1a')
        ax.set_xlim(0, 4); ax.set_ylim(0, 6); ax.axis('off')

        # Input
        rect = patches.FancyBboxPatch((1.2, 5.0), 1.6, 0.6, boxstyle="round,pad=0.1",
                                       facecolor='#131f35', edgecolor='#6b7fa3', linewidth=1)
        ax.add_patch(rect)
        ax.text(2, 5.3, '📊  DATOS', ha='center', va='center', fontsize=9, color='#6b7fa3')

        # 3 models
        positions = [(0.6, 3.5), (2.0, 3.5), (3.4, 3.5)]
        model_colors = ['#00e5b0', '#ffd166', '#ff4d6d']
        model_labels = ['M1', 'M2', 'M3']
        for (mx, my), mc, ml in zip(positions, model_colors, model_labels):
            circle = plt.Circle((mx, my), 0.45, color=mc, alpha=0.15)
            ax.add_patch(circle)
            circle2 = plt.Circle((mx, my), 0.45, fill=False, color=mc, linewidth=1.5)
            ax.add_patch(circle2)
            ax.text(mx, my, ml, ha='center', va='center', fontsize=9, color=mc, fontweight='bold')
            ax.annotate('', xy=(mx, my+0.45), xytext=(2, 5.0),
                        arrowprops=dict(arrowstyle='->', color='#6b7fa3', lw=1, alpha=0.5))

        # Output
        rect2 = patches.FancyBboxPatch((1.2, 1.5), 1.6, 0.7, boxstyle="round,pad=0.1",
                                        facecolor='rgba(255,77,109,0.1)', edgecolor='#ff4d6d', linewidth=1.5)
        ax.add_patch(rect2)
        ax.text(2, 1.85, '🏆  PREDICCIÓN', ha='center', va='center', fontsize=9, color='#ff4d6d', fontweight='bold')

        for (mx, my) in positions:
            ax.annotate('', xy=(2, 2.2), xytext=(mx, my-0.45),
                        arrowprops=dict(arrowstyle='->', color='#6b7fa3', lw=1, alpha=0.5))

        ax.text(2, 0.9, 'ENSEMBLE', ha='center', fontsize=8, color='#6b7fa3')
        ax.text(2, 0.5, 'combina múltiples modelos', ha='center', fontsize=7, color='#6b7fa3', style='italic')

        plt.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)
        plt.close()

# ══════════════════════════════════════════════
# SLIDE 4 — RESULTADOS
# ══════════════════════════════════════════════
elif s == 4:
    st.markdown("""<div class='slide'>
        <div class='slide-tag'>04 · RESULTADOS</div>
        <div class='section-title' style='margin:0.3rem 0 1rem;'>Comparativa de accuracy</div>
    </div>""", unsafe_allow_html=True)

    results, Xte, yte, _ = get_models()

    col1, col2 = st.columns([4, 2], gap="large")
    with col1:
        names = list(results.keys())
        accs = [results[n]['acc'] for n in names]
        colors_bar = ['#4da6ff', '#00e5b0', '#00e5b0', '#ffd166', '#ff4d6d']

        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('#060d1a')
        ax.set_facecolor('#060d1a')

        y_pos = range(len(names))
        bars = ax.barh(y_pos, accs, color=colors_bar, height=0.55, edgecolor='none', zorder=3)

        # Background grid
        for x in [0.93, 0.95, 0.97, 0.99]:
            ax.axvline(x, color='#131f35', linewidth=1, zorder=2)

        ax.set_xlim(0.91, 1.005)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, color='#f0f4ff', fontsize=10, fontfamily='monospace')
        ax.tick_params(colors='#6b7fa3', labelsize=8)
        ax.xaxis.set_tick_params(colors='#6b7fa3')
        for sp in ax.spines.values(): sp.set_visible(False)

        # Accent best
        bars[-1].set_linewidth(2)

        for bar, val, color in zip(bars, accs, colors_bar):
            ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                   f'{val:.2%}', va='center', color=color, fontsize=10, fontweight='bold', fontfamily='monospace')

        # Winner star
        ax.text(1.001, len(names)-1, '←', va='center', color='#ff4d6d', fontsize=16)

        plt.tight_layout(pad=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        best_acc = results['AdaBoost']['acc']
        st.markdown(f"""
        <div class='winner' style='margin-bottom:0.8rem;'>
            <div style='font-size:2rem;margin-bottom:0.3rem;'>🏆</div>
            <div style='font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;color:#ff4d6d;'>AdaBoost</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:2.2rem;font-weight:700;color:#00e5b0;margin:0.3rem 0;'>{best_acc:.2%}</div>
            <div style='font-size:0.75rem;color:#6b7fa3;'>mejor accuracy</div>
        </div>""", unsafe_allow_html=True)

        improvement = best_acc - results['KNN']['acc']
        st.markdown(f"""
        <div class='vis-card' style='text-align:center;'>
            <div class='big-num' style='color:#ffd166;font-size:1.8rem;'>+{improvement:.2%}</div>
            <div class='label'>mejora vs KNN base</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class='vis-card' style='text-align:center;margin-top:0.4rem;'>
            <div style='font-size:1.5rem;'>✅</div>
            <div class='label'>5-fold cross validation</div>
            <div style='font-size:0.8rem;color:#00e5b0;font-weight:600;'>GridSearchCV</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# SLIDE 5 — ADABOOST
# ══════════════════════════════════════════════
elif s == 5:
    st.markdown("""<div class='slide'>
        <div class='slide-tag'>05 · MEJOR MODELO</div>
        <div class='section-title' style='margin:0.3rem 0 1rem;'>AdaBoost — ¿por qué gana?</div>
    </div>""", unsafe_allow_html=True)

    results, Xte, yte, feat_cols = get_models()
    ada = results['AdaBoost']['model']
    y_pred = ada.predict(Xte)
    cm = confusion_matrix(yte, y_pred)

    col1, col2, col3 = st.columns([2, 2, 2], gap="large")

    with col1:
        # AdaBoost visual explanation
        fig, ax = plt.subplots(figsize=(3.5, 4.5))
        fig.patch.set_facecolor('#060d1a')
        ax.set_facecolor('#060d1a')
        ax.set_xlim(0, 4); ax.set_ylim(0, 6); ax.axis('off')

        rounds = [(2, 5.0, 0.3, '#4da6ff', 'Ronda 1'),
                  (2, 3.7, 0.45, '#ffd166', 'Ronda 2'),
                  (2, 2.2, 0.6, '#ff4d6d', 'Ronda 3')]

        ax.text(2, 5.7, 'ITERACIONES', ha='center', fontsize=8, color='#6b7fa3', fontweight='bold')

        for x, y, size, color, label in rounds:
            # Scatter de puntos
            np.random.seed(int(y*10))
            for _ in range(15):
                px = np.random.uniform(0.3, 3.7)
                py_pos = np.random.uniform(y - 0.4, y + 0.4)
                s_point = np.random.uniform(20, 80) * size * 3
                c = '#ff4d6d' if np.random.random() > 0.7 else '#00e5b0'
                ax.scatter(px, py_pos, s=s_point, color=c, alpha=0.5, zorder=3)

            ax.text(3.9, y, label, ha='right', va='center', fontsize=7, color=color)
            ax.text(0.1, y, f'peso×{size*3:.0f}', ha='left', va='center', fontsize=7, color='#6b7fa3')

        ax.annotate('', xy=(2, 0.9), xytext=(2, 1.7),
                    arrowprops=dict(arrowstyle='->', color='#ff4d6d', lw=2))
        ax.text(2, 0.5, '🎯 PREDICCIÓN FINAL', ha='center', fontsize=8, color='#ff4d6d', fontweight='bold')

        plt.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown("""
        <div style='background:#0d1626;border:1px solid rgba(255,77,109,0.2);border-radius:8px;padding:0.6rem 0.8rem;text-align:center;'>
        <div style='font-size:0.8rem;color:#ff4d6d;font-weight:600;'>Más peso a errores difíciles</div>
        <div style='font-size:0.75rem;color:#6b7fa3;margin-top:0.2rem;'>cada ronda aprende de los fallos anteriores</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        # Confusion matrix
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        fig.patch.set_facecolor('#060d1a')
        ax.set_facecolor('#060d1a')
        sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
                    xticklabels=['Maligno', 'Benigno'],
                    yticklabels=['Maligno', 'Benigno'],
                    ax=ax, cbar=False,
                    annot_kws={'size': 18, 'weight': 'bold', 'color': 'white'})
        ax.set_title('Matriz de Confusión', color='#f0f4ff', fontsize=9, pad=8)
        ax.set_xlabel('Predicho', color='#6b7fa3', fontsize=8)
        ax.set_ylabel('Real', color='#6b7fa3', fontsize=8)
        ax.tick_params(colors='#6b7fa3', labelsize=8)
        plt.tight_layout(pad=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        # FN highlight
        fn = cm[0][1]
        st.markdown(f"""
        <div style='background:rgba(255,77,109,0.08);border:1px solid rgba(255,77,109,0.3);border-radius:8px;padding:0.6rem 0.8rem;text-align:center;'>
        <div style='font-family:JetBrains Mono,monospace;font-size:1.5rem;color:#ff4d6d;font-weight:700;'>{fn}</div>
        <div style='font-size:0.75rem;color:#6b7fa3;'>falsos negativos</div>
        <div style='font-size:0.7rem;color:#ff4d6d;margin-top:0.2rem;'>tumor maligno → benigno</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        acc = accuracy_score(yte, y_pred)
        # Metrics
        tn, fp, fn_val, tp = cm.ravel()
        recall_mal = tp / (tp + fn_val) if (tp + fn_val) > 0 else 0
        precision_mal = tp / (tp + fp) if (tp + fp) > 0 else 0

        st.markdown(f"""
        <div class='winner' style='margin-bottom:0.6rem;text-align:center;'>
            <div style='font-size:2.5rem;font-family:Syne,sans-serif;font-weight:800;color:#00e5b0;'>{acc:.2%}</div>
            <div class='label'>accuracy final</div>
        </div>""", unsafe_allow_html=True)

        for label, val, color in [
            ("Recall Maligno", f"{recall_mal:.2%}", "#ff4d6d"),
            ("Precisión Maligno", f"{precision_mal:.2%}", "#ffd166"),
            ("Muestras test", "114", "#4da6ff"),
        ]:
            st.markdown(f"""
            <div class='vis-card' style='display:flex;justify-content:space-between;align-items:center;padding:0.7rem 0.9rem;margin:0.3rem 0;'>
                <span style='font-size:0.78rem;color:#6b7fa3;'>{label}</span>
                <span style='font-family:JetBrains Mono,monospace;font-size:0.9rem;color:{color};font-weight:600;'>{val}</span>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# SLIDE 6 — CONCLUSIONES
# ══════════════════════════════════════════════
elif s == 6:
    col1, col2 = st.columns([3, 2], gap="large")
    with col1:
        st.markdown("""<div class='slide'>
            <div class='slide-tag'>06 · CONCLUSIONES</div>
            <div class='section-title' style='margin:0.3rem 0 0.8rem;'>Lo que aprendimos</div>
        </div>""", unsafe_allow_html=True)

        for icon, kw, desc, color in [
            ("🧹", "Preprocesamiento > modelo", "El feature engineering impacta más que la elección del algoritmo.", "#00e5b0"),
            ("🎯", "Contexto define la métrica", "En salud, recall de clase maligna > accuracy global.", "#ff4d6d"),
            ("🌲", "Ensemble gana siempre", "Combinar modelos reduce varianza y sesgo simultáneamente.", "#ffd166"),
            ("🚀", "Siguiente paso", "XGBoost, LightGBM, validación con datos clínicos reales.", "#4da6ff"),
        ]:
            st.markdown(f"""
            <div class='model-row' style='border-left:3px solid {color};margin:0.4rem 0;'>
                <span style='font-size:1.4rem;'>{icon}</span>
                <div>
                    <div class='kw' style='color:{color};font-size:0.88rem;'>{kw}</div>
                    <div style='font-size:0.8rem;color:#6b7fa3;margin-top:0.1rem;'>{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='hero' style='min-height:unset;padding:1.5rem;'>
            <div style='position:relative;z-index:2;text-align:center;'>
                <div style='font-size:3rem;margin-bottom:0.5rem;'>🔬</div>
                <div class='big-title' style='font-size:2rem;'>Gracias</div>
                <div style='width:40px;height:2px;background:linear-gradient(90deg,#00e5b0,#4da6ff);border-radius:2px;margin:0.8rem auto;'></div>
                <p style='color:#6b7fa3;font-size:0.82rem;margin:0.5rem 0;'>Melany Salomé Samaniego Carriel</p>
                <div style='margin:0.8rem 0;'>
                    <span class='pill pill-r'>AdaBoost</span>
                    <span class='pill pill-g'>97.37%</span>
                </div>
                <div style='background:#0d1626;border:1px solid rgba(0,229,176,0.15);border-radius:8px;padding:0.6rem 0.8rem;margin-top:0.8rem;'>
                    <div style='font-size:0.65rem;color:#6b7fa3;margin-bottom:0.2rem;'>REPOSITORIO</div>
                    <div style='font-family:JetBrains Mono,monospace;font-size:0.7rem;color:#00e5b0;'>github.com/mssamaniegocarriel-ctrl</div>
                </div>
                <p style='color:#6b7fa3;font-size:0.9rem;margin-top:1rem;'>¿Preguntas? 🙋</p>
            </div>
        </div>""", unsafe_allow_html=True)
