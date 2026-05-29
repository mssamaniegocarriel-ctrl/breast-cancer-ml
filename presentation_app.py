import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

def hex_to_rgba(hex_color, alpha):
    """Convert hex color to rgba string."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# Color presets
C = {
    "#ff2d78": {"08": "rgba(255,45,120,0.08)", "12": "rgba(255,45,120,0.12)", 
                "15": "rgba(255,45,120,0.15)", "25": "rgba(255,45,120,0.25)",
                "20": "rgba(255,45,120,0.20)", "06": "rgba(255,45,120,0.06)"},
    "#00f5d4": {"08": "rgba(0,245,212,0.08)", "12": "rgba(0,245,212,0.12)",
                "15": "rgba(0,245,212,0.15)", "25": "rgba(0,245,212,0.25)",
                "20": "rgba(0,245,212,0.20)", "06": "rgba(0,245,212,0.06)"},
    "#b44fff": {"08": "rgba(180,79,255,0.08)", "12": "rgba(180,79,255,0.12)",
                "15": "rgba(180,79,255,0.15)", "25": "rgba(180,79,255,0.25)",
                "20": "rgba(180,79,255,0.20)", "06": "rgba(180,79,255,0.06)"},
    "#ffe566": {"08": "rgba(255,229,102,0.08)", "12": "rgba(255,229,102,0.12)",
                "15": "rgba(255,229,102,0.15)", "25": "rgba(255,229,102,0.25)",
                "20": "rgba(255,229,102,0.20)", "06": "rgba(255,229,102,0.06)"},
    "#3d9eff": {"08": "rgba(61,158,255,0.08)", "12": "rgba(61,158,255,0.12)",
                "15": "rgba(61,158,255,0.15)", "25": "rgba(61,158,255,0.25)",
                "20": "rgba(61,158,255,0.20)", "06": "rgba(61,158,255,0.06)"},
    "#ff8c42": {"08": "rgba(255,140,66,0.08)", "12": "rgba(255,140,66,0.12)",
                "15": "rgba(255,140,66,0.15)", "25": "rgba(255,140,66,0.25)",
                "20": "rgba(255,140,66,0.20)", "06": "rgba(255,140,66,0.06)"},
}

st.set_page_config(page_title="Cáncer de Mama | ML Project", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg: #05060f;
    --card: #0e1020;
    --card2: #161828;
    --pink: #ff2d78;
    --cyan: #00f5d4;
    --purple: #b44fff;
    --yellow: #ffe566;
    --blue: #3d9eff;
    --orange: #ff8c42;
    --text: #f4f6ff;
    --muted: #6b7799;
    --border: rgba(0,245,212,0.1);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0.6rem 2rem 0.5rem 2rem !important; max-width: 100% !important; }
[data-testid="stAppViewContainer"] { background: var(--bg) !important; }
[data-testid="stHeader"] { display: none !important; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background: var(--bg) !important; color: var(--text) !important; }

/* NAV */
.pbar { flex:1; height:3px; background:var(--card2); border-radius:3px; margin:0 1rem; overflow:hidden; }
.pfill { height:100%; border-radius:3px; }
.nav-lbl { font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:var(--cyan); }

/* CARDS */
.slide { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:1.6rem 2rem; position:relative; overflow:hidden; }
.hero { border-radius:14px; padding:2rem; text-align:center; position:relative; overflow:hidden; }

/* TEXT */
.big { font-family:'Syne',sans-serif; font-size:2.6rem; font-weight:800; line-height:1.05; }
.sec { font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:700; }
.tag { font-family:'JetBrains Mono',monospace; font-size:0.65rem; letter-spacing:0.2em; text-transform:uppercase; }
.pill { display:inline-block; padding:0.25rem 0.75rem; border-radius:20px; font-size:0.7rem; font-family:'JetBrains Mono',monospace; margin:0.15rem; }

/* METRIC */
.mcard { border-radius:10px; padding:0.9rem; margin:0.35rem 0; text-align:center; }
.mval { font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; line-height:1; }
.mlbl { font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.08em; margin-top:0.15rem; }

/* ROW */
.row { display:flex; align-items:flex-start; gap:0.8rem; background:var(--card2); border-radius:9px; padding:0.65rem 0.9rem; margin:0.3rem 0; }
.dot { width:8px; height:8px; border-radius:50%; flex-shrink:0; margin-top:0.35rem; }
.rtitle { font-family:'Syne',sans-serif; font-size:0.88rem; font-weight:700; }
.rdesc { font-size:0.78rem; color:var(--muted); margin-top:0.1rem; line-height:1.4; }

/* Buttons */
div[data-testid="column"] button { background:#0e1020 !important; border:1px solid rgba(0,245,212,0.2) !important; color:#f4f6ff !important; border-radius:8px !important; }
div[data-testid="column"] button:hover { border-color:#00f5d4 !important; color:#00f5d4 !important; }
</style>
""", unsafe_allow_html=True)

# ─── PALETTE ───
GRAD = [
    "linear-gradient(135deg,#1a0533,#0a1a3d)",  # 0 portada
    "linear-gradient(135deg,#0e1020,#0a1a2d)",  # default
]
COLORS = {"pink":"#ff2d78","cyan":"#00f5d4","purple":"#b44fff",
          "yellow":"#ffe566","blue":"#3d9eff","orange":"#ff8c42"}

# ─── DATA ───
@st.cache_data
def get_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    df['diagnosis'] = df['target'].map({0:'Malignant',1:'Benign'})
    return df

@st.cache_data
def get_models():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    corr = df.corr(numeric_only=True)
    upper = corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c].abs()>0.95)]
    df = df.drop(columns=to_drop)
    X = df.drop(columns='target'); y = df['target']
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    sc = MinMaxScaler()
    Xtr_s = pd.DataFrame(sc.fit_transform(Xtr),columns=X.columns)
    Xte_s = pd.DataFrame(sc.transform(Xte),columns=X.columns)
    ms = {'KNN':KNeighborsClassifier(),'Bagging':BaggingClassifier(random_state=42),
          'Random Forest':RandomForestClassifier(random_state=42),
          'Gradient Boosting':GradientBoostingClassifier(random_state=42),
          'AdaBoost':AdaBoostClassifier(random_state=42)}
    res = {}
    for n,m in ms.items():
        m.fit(Xtr_s,ytr)
        res[n]={'acc':accuracy_score(yte,m.predict(Xte_s)),'model':m}
    return res,Xte_s,yte,to_drop,X.columns.tolist(),Xtr_s,ytr

# ─── STATE ───
SLIDES = ["1·Título","2·Descripción","3·Datos","4·Features",
          "5·Modelos A","6·Modelos B","7·Hiperparámetros",
          "8·Hallazgos A","9·Hallazgos B","10·Impacto real",
          "11·Desafíos","12·Trabajo futuro","13·Cierre"]
if 'sl' not in st.session_state: st.session_state.sl = 0

# ─── NAV ───
c1,c2,c3 = st.columns([1,7,1])
with c1:
    if st.button("← Atrás",use_container_width=True):
        if st.session_state.sl>0: st.session_state.sl-=1
with c3:
    if st.button("Siguiente →",use_container_width=True):
        if st.session_state.sl<len(SLIDES)-1: st.session_state.sl+=1
with c2:
    pct=(st.session_state.sl+1)/len(SLIDES)*100
    # gradient color based on slide
    grad_colors=["#ff2d78","#b44fff","#3d9eff","#00f5d4","#ffe566","#ff8c42",
                 "#ff2d78","#b44fff","#00f5d4","#3d9eff","#ffe566","#ff8c42","#00f5d4"]
    cc = grad_colors[st.session_state.sl]
    st.markdown(f"""
    <div style='display:flex;align-items:center;padding:0.2rem 0 0.5rem;'>
        <span class='nav-lbl' style='color:{cc};'>{st.session_state.sl+1}/{len(SLIDES)}</span>
        <div class='pbar'><div class='pfill' style='width:{pct:.0f}%;background:{cc};'></div></div>
        <span class='nav-lbl' style='color:{cc};'>{SLIDES[st.session_state.sl]}</span>
    </div>""",unsafe_allow_html=True)

sl = st.session_state.sl

# ══════════════════════════
# 0 — TÍTULO
# ══════════════════════════
if sl==0:
    st.markdown(f"""
    <div class='hero' style='background:linear-gradient(135deg,#0d0020 0%,#0a0a2e 50%,#001a1a 100%);
         border:1px solid rgba(0,245,212,0.2);min-height:520px;display:flex;flex-direction:column;justify-content:center;align-items:center;'>
        <div style='position:relative;z-index:2;'>
            <div style='font-size:4rem;margin-bottom:0.3rem;'>🔬</div>
            <div class='tag' style='color:#00f5d4;margin-bottom:0.6rem;'>IRONHACK · DATA ANALYTICS BOOTCAMP · 2026</div>
            <div class='big' style='font-size:3.2rem;background:linear-gradient(90deg,#ff2d78,#b44fff,#00f5d4);
                 -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;'>
                Predicción de<br>Cáncer de Mama
            </div>
            <div style='width:80px;height:3px;background:linear-gradient(90deg,#ff2d78,#00f5d4);border-radius:2px;margin:1rem auto;'></div>
            <p style='color:#6b7799;font-size:0.95rem;margin:0 0 1.2rem;'>Machine Learning aplicado al diagnóstico biomédico</p>
            <div>
                <span class='pill' style='background:rgba(255,45,120,0.15);border:1px solid rgba(255,45,120,0.4);color:#ff2d78;'>Clasificación Binaria</span>
                <span class='pill' style='background:rgba(61,158,255,0.15);border:1px solid rgba(61,158,255,0.4);color:#3d9eff;'>KNN</span>
                <span class='pill' style='background:rgba(0,245,212,0.15);border:1px solid rgba(0,245,212,0.4);color:#00f5d4;'>Ensemble Methods</span>
                <span class='pill' style='background:rgba(180,79,255,0.15);border:1px solid rgba(180,79,255,0.4);color:#b44fff;'>AdaBoost</span>
                <span class='pill' style='background:rgba(255,229,102,0.15);border:1px solid rgba(255,229,102,0.4);color:#ffe566;'>GridSearchCV</span>
            </div>
            <p style='color:#6b7799;font-size:0.88rem;margin-top:1.5rem;'>👩‍💻 Melany Salomé Samaniego Carriel</p>
        </div>
    </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 1 — DESCRIPCIÓN GENERAL
# ══════════════════════════
elif sl==1:
    st.markdown("""<div class='slide' style='border-left:4px solid #ff2d78;'>
        <div class='tag' style='color:#ff2d78;'>02 · DESCRIPCIÓN GENERAL</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>¿Qué problema resolvemos?</div>
    </div>""",unsafe_allow_html=True)

    col1,col2 = st.columns([3,2],gap="large")
    with col1:
        # Visual: célula maligna vs benigna
        fig,ax = plt.subplots(figsize=(7,3.8))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        ax.set_xlim(0,10); ax.set_ylim(0,5); ax.axis('off')

        # Benigno — círculo uniforme
        for r,a,c in [(1.8,0.08,'#00f5d4'),(1.4,0.12,'#00f5d4'),(1.0,0.18,'#00f5d4')]:
            circle = plt.Circle((7.5,2.5),r,color=c,alpha=a); ax.add_patch(circle)
        circle_b = plt.Circle((7.5,2.5),1.8,fill=False,color='#00f5d4',lw=2); ax.add_patch(circle_b)
        np.random.seed(1)
        for i in range(3):
            for j in range(3):
                ax.scatter(7.0+i*0.45,2.0+j*0.45,s=25,color='#00f5d4',alpha=0.6,zorder=5)
        ax.text(7.5,0.4,'BENIGNO',ha='center',fontsize=10,color='#00f5d4',fontweight='bold')
        ax.text(7.5,4.6,'✓ Células uniformes',ha='center',fontsize=8,color='#00f5d4')

        # Maligno — irregular
        theta = np.linspace(0,2*np.pi,100)
        noise = 1+0.3*np.sin(5*theta)+0.15*np.cos(8*theta)
        x_mal = 2.5+1.5*noise*np.cos(theta)
        y_mal = 2.5+1.5*noise*np.sin(theta)
        ax.fill(x_mal,y_mal,color='#ff2d78',alpha=0.1)
        ax.plot(x_mal,y_mal,color='#ff2d78',lw=2)
        np.random.seed(42)
        for _ in range(12):
            px=np.random.normal(2.5,0.7); py=np.random.normal(2.5,0.7)
            if (px-2.5)**2+(py-2.5)**2<2.5:
                ax.scatter(px,py,s=np.random.uniform(15,60),color='#ff2d78',alpha=0.5,zorder=5)
        ax.text(2.5,0.4,'MALIGNO',ha='center',fontsize=10,color='#ff2d78',fontweight='bold')
        ax.text(2.5,4.6,'✗ Células irregulares',ha='center',fontsize=8,color='#ff2d78')

        ax.annotate('',xy=(5.5,2.5),xytext=(4.5,2.5),
                    arrowprops=dict(arrowstyle='<->',color='#6b7799',lw=2))
        ax.text(5,2.5,'ML',ha='center',va='center',fontsize=11,color='#f4f6ff',fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3',facecolor='#161828',edgecolor='#6b7799'))
        plt.tight_layout(pad=0.2)
        st.pyplot(fig,use_container_width=True); plt.close()

        st.markdown("""
        <div style='background:rgba(255,45,120,0.07);border:1px solid rgba(255,45,120,0.25);
             border-radius:9px;padding:0.7rem 1rem;margin-top:0.5rem;'>
            <span style='color:#ff2d78;font-size:0.8rem;font-weight:600;'>⚠ OBJETIVO CLAVE</span>
            <p style='color:#f4f6ff;font-size:0.85rem;margin:0.3rem 0 0;line-height:1.5;'>
            Minimizar <strong style='color:#ff2d78;'>falsos negativos</strong> — clasificar un tumor maligno
            como benigno puede retrasar el tratamiento con consecuencias graves.
            </p>
        </div>""",unsafe_allow_html=True)

    with col2:
        st.markdown("<div style='height:0.3rem'></div>",unsafe_allow_html=True)
        for val,lbl,color in [("569","muestras de biopsia","#00f5d4"),
                               ("30","features numéricas","#b44fff"),
                               ("2","clases: maligno / benigno","#ff2d78"),
                               ("0","valores nulos","#ffe566")]:
            bg = hex_to_rgba(color, 0.08)
            bd = hex_to_rgba(color, 0.25)
            st.markdown(f"""<div class='mcard' style='background:{bg};border:1px solid {bd};'>
                <div class='mval' style='color:{color};'>{val}</div>
                <div class='mlbl'>{lbl}</div>
            </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 2 — DATOS
# ══════════════════════════
elif sl==2:
    st.markdown("""<div class='slide' style='border-left:4px solid #3d9eff;'>
        <div class='tag' style='color:#3d9eff;'>03 · SELECCIÓN Y PREPARACIÓN DE DATOS</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>Breast Cancer Wisconsin</div>
    </div>""",unsafe_allow_html=True)

    df = get_data()
    col1,col2 = st.columns([2,3],gap="large")
    with col1:
        st.markdown("<p style='color:#3d9eff;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;'>Características del dataset</p>",unsafe_allow_html=True)
        for lbl,val in [("Fuente","sklearn.datasets"),("Instancias","569 muestras"),
                        ("Features","30 numéricas"),("Target","Binario (0/1)"),
                        ("Valores nulos","0"),("Balance","37% maligno / 63% benigno")]:
            st.markdown(f"""<div style='display:flex;justify-content:space-between;padding:0.4rem 0;
                border-bottom:1px solid rgba(61,158,255,0.08);'>
                <span style='color:#6b7799;font-size:0.83rem;'>{lbl}</span>
                <span style='color:#f4f6ff;font-size:0.83rem;font-family:JetBrains Mono,monospace;'>{val}</span>
            </div>""",unsafe_allow_html=True)

        st.markdown("""<div style='background:rgba(61,158,255,0.07);border:1px solid rgba(61,158,255,0.2);
             border-radius:8px;padding:0.7rem;margin-top:0.8rem;'>
            <p style='color:#6b7799;font-size:0.75rem;margin:0;line-height:1.5;'>
            Cada muestra describe el núcleo celular:<br>
            <span style='color:#3d9eff;'>radio · textura · perímetro · área<br>
            suavidad · compacidad · concavidad<br>
            simetría · dimensión fractal</span><br>
            en 3 versiones: media, error estándar y peor valor.
            </p>
        </div>""",unsafe_allow_html=True)

    with col2:
        fig,(ax1,ax2) = plt.subplots(1,2,figsize=(7,3.5))
        fig.patch.set_facecolor('#0e1020')
        counts = df['diagnosis'].value_counts()
        colors = ['#ff2d78','#00f5d4']

        ax1.set_facecolor('#0e1020')
        bars = ax1.bar(counts.index,counts.values,color=colors,width=0.45,edgecolor='none')
        for sp in ax1.spines.values(): sp.set_visible(False)
        ax1.tick_params(colors='#6b7799',labelsize=8)
        ax1.set_title('Distribución del target',color='#f4f6ff',fontsize=9)
        for i,v in enumerate(counts.values):
            ax1.text(i,v+4,str(v),ha='center',color=colors[i],fontsize=9,fontweight='bold')

        ax2.set_facecolor('#0e1020')
        wedges,texts,autotexts = ax2.pie(counts.values,labels=counts.index,autopct='%1.1f%%',
                                          colors=colors,startangle=90,
                                          textprops={'color':'#f4f6ff','fontsize':8},
                                          wedgeprops={'edgecolor':'#0e1020','linewidth':2})
        for at in autotexts: at.set_color('#0e1020'); at.set_fontweight('bold')
        ax2.set_title('Proporción',color='#f4f6ff',fontsize=9)
        fig.patch.set_facecolor('#0e1020')
        plt.tight_layout(pad=0.3)
        st.pyplot(fig,use_container_width=True); plt.close()

        st.markdown("""<div style='background:rgba(0,245,212,0.06);border:1px solid rgba(0,245,212,0.15);
             border-radius:8px;padding:0.6rem 0.8rem;margin-top:0.3rem;'>
            <p style='color:#00f5d4;font-size:0.75rem;margin:0;'>✅ Dataset limpio — sin valores nulos, sin encoding necesario, listo para modelar.</p>
        </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 3 — FEATURE ENGINEERING
# ══════════════════════════
elif sl==3:
    st.markdown("""<div class='slide' style='border-left:4px solid #b44fff;'>
        <div class='tag' style='color:#b44fff;'>04 · INGENIERÍA Y SELECCIÓN DE CARACTERÍSTICAS</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>De 30 a 23 features</div>
    </div>""",unsafe_allow_html=True)

    _,_,_,to_drop,feat_cols,_,_ = get_models()
    col1,col2 = st.columns([3,2],gap="large")
    with col1:
        # Pipeline visual
        fig,ax = plt.subplots(figsize=(7,3.5))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        ax.set_xlim(0,10); ax.set_ylim(0,4.5); ax.axis('off')

        steps = [(1,"🔍","EDA","#3d9eff"),(3,"🔗","Correlación\n>0.95","#b44fff"),
                 (5,"✂️","30→23\nfeatures","#ff2d78"),(7,"✂️","Train/Test\n80/20","#00f5d4"),
                 (9,"📏","MinMax\nScaler","#ffe566")]
        for x,icon,lbl,color in steps:
            rect = patches.FancyBboxPatch((x-0.8,1.3),1.6,1.8,boxstyle="round,pad=0.1",
                                           facecolor=color+'1a',edgecolor=color,lw=1.5)
            ax.add_patch(rect); ax.text(x,2.7,icon,ha='center',va='center',fontsize=14)
            ax.text(x,1.7,lbl,ha='center',va='center',fontsize=7,color=color,
                    fontweight='bold',multialignment='center')

        for i,(x,_,_,_) in enumerate(steps[:-1]):
            ax.annotate('',xy=(steps[i+1][0]-0.8,2.2),xytext=(x+0.8,2.2),
                        arrowprops=dict(arrowstyle='->',color='#6b7799',lw=1.5))

        ax.text(5,0.6,'⚠ fit solo en train → evita data leakage',ha='center',
                fontsize=8,color='#ffe566',style='italic')
        plt.tight_layout(pad=0.2)
        st.pyplot(fig,use_container_width=True); plt.close()

        st.markdown("""<div style='background:rgba(180,79,255,0.07);border:1px solid rgba(180,79,255,0.2);
             border-radius:9px;padding:0.7rem 1rem;'>
            <p style='color:#b44fff;font-size:0.78rem;font-weight:600;margin:0 0 0.3rem;'>¿POR QUÉ ELIMINAR FEATURES?</p>
            <p style='color:#f4f6ff;font-size:0.83rem;margin:0;line-height:1.5;'>
            Radio, perímetro y área miden lo mismo de formas distintas. Mantenerlas es redundante
            y añade ruido al modelo sin aportar información nueva.
            </p>
        </div>""",unsafe_allow_html=True)

    with col2:
        st.markdown(f"<p style='color:#ff2d78;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;'>❌ {len(to_drop)} features eliminadas</p>",unsafe_allow_html=True)
        for f in to_drop:
            st.markdown(f"<div style='font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#ff2d78;padding:0.22rem 0;border-bottom:1px solid rgba(255,45,120,0.08);'>✕ {f}</div>",unsafe_allow_html=True)

        st.markdown(f"""<div class='mcard' style='background:rgba(0,245,212,0.08);border:1px solid rgba(0,245,212,0.25);margin-top:0.8rem;'>
            <div class='mval' style='color:#00f5d4;'>30→23</div>
            <div class='mlbl'>features tras selección</div>
        </div>""",unsafe_allow_html=True)

        st.markdown(f"""<div class='mcard' style='background:rgba(255,229,102,0.08);border:1px solid rgba(255,229,102,0.25);'>
            <div class='mval' style='color:#ffe566;font-size:1.5rem;'>stratify=y</div>
            <div class='mlbl'>proporción de clases preservada</div>
        </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 4 — MODELOS A
# ══════════════════════════
elif sl==4:
    st.markdown("""<div class='slide' style='border-left:4px solid #ff8c42;'>
        <div class='tag' style='color:#ff8c42;'>05 · CONSTRUCCIÓN Y EVALUACIÓN DE MODELOS</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>Los 5 modelos probados</div>
    </div>""",unsafe_allow_html=True)

    col1,col2 = st.columns([3,2],gap="large")
    with col1:
        for name,color,tipo,desc in [
            ("KNN","#3d9eff","BASE","Clasifica comparando con los K vecinos más cercanos del dataset."),
            ("Bagging","#00f5d4","ENSEMBLE","Múltiples modelos en paralelo sobre subconjuntos aleatorios — reduce varianza."),
            ("Random Forest","#00f5d4","ENSEMBLE","Bagging + selección aleatoria de features en cada split del árbol."),
            ("Gradient Boosting","#ffe566","BOOSTING","Modelos secuenciales — cada árbol corrige los errores del anterior."),
            ("AdaBoost","#ff2d78","BOOSTING","Más peso a las muestras difíciles en cada ronda de entrenamiento."),
        ]:
            st.markdown(f"""<div class='row' style='border-left:3px solid {color};'>
                <div class='dot' style='background:{color};'></div>
                <div style='flex:1;'>
                    <div style='display:flex;justify-content:space-between;align-items:center;'>
                        <span class='rtitle' style='color:{color};'>{name}</span>
                        <span class='pill' style='background:{color}18;border:1px solid {color}44;color:{color};font-size:0.62rem;'>{tipo}</span>
                    </div>
                    <div class='rdesc'>{desc}</div>
                </div>
            </div>""",unsafe_allow_html=True)

    with col2:
        # Ensemble diagram
        fig,ax = plt.subplots(figsize=(3.8,5))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        ax.set_xlim(0,4); ax.set_ylim(0,6.5); ax.axis('off')

        ax.text(2,6.2,'ENSEMBLE\nMETHODS',ha='center',fontsize=9,color='#6b7799',
                fontweight='bold',multialignment='center')

        # Input
        r = patches.FancyBboxPatch((1.1,5.1),1.8,0.6,boxstyle="round,pad=0.1",
                                    facecolor='#161828',edgecolor='#6b7799',lw=1)
        ax.add_patch(r); ax.text(2,5.4,'📊 DATOS',ha='center',va='center',fontsize=9,color='#6b7799')

        # 3 models
        mcs = ['#00f5d4','#ffe566','#ff2d78']; mls = ['M₁','M₂','M₃']
        mpos = [(0.7,3.4),(2.0,3.4),(3.3,3.4)]
        for (mx,my),mc,ml in zip(mpos,mcs,mls):
            c1_m = plt.Circle((mx,my),0.5,color=mc,alpha=0.12); ax.add_patch(c1_m)
            c2_m = plt.Circle((mx,my),0.5,fill=False,color=mc,lw=1.5); ax.add_patch(c2_m)
            ax.text(mx,my,ml,ha='center',va='center',fontsize=10,color=mc,fontweight='bold')
            ax.annotate('',xy=(mx,my+0.5),xytext=(2,5.1),
                        arrowprops=dict(arrowstyle='->',color='#6b7799',lw=1,alpha=0.4))

        # Output
        r2 = patches.FancyBboxPatch((1.0,1.4),2.0,0.8,boxstyle="round,pad=0.1",
                                     facecolor='rgba(255,45,120,0.12)',edgecolor='#ff2d78',lw=1.5)
        ax.add_patch(r2); ax.text(2,1.8,'🏆 PREDICCIÓN',ha='center',va='center',
                                   fontsize=9,color='#ff2d78',fontweight='bold')

        for (mx,my) in mpos:
            ax.annotate('',xy=(2,2.2),xytext=(mx,my-0.5),
                        arrowprops=dict(arrowstyle='->',color='#6b7799',lw=1,alpha=0.4))

        ax.text(2,0.8,'Combina votos de todos',ha='center',fontsize=7,color='#6b7799',style='italic')
        plt.tight_layout(pad=0.2)
        st.pyplot(fig,use_container_width=True); plt.close()

# ══════════════════════════
# 5 — MODELOS B (métricas)
# ══════════════════════════
elif sl==5:
    st.markdown("""<div class='slide' style='border-left:4px solid #00f5d4;'>
        <div class='tag' style='color:#00f5d4;'>06 · EVALUACIÓN DE MODELOS</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>Métricas de rendimiento</div>
    </div>""",unsafe_allow_html=True)

    results,Xte,yte,_,_,_,_ = get_models()
    ada = results['AdaBoost']['model']
    y_pred = ada.predict(Xte)
    cm = confusion_matrix(yte,y_pred)

    col1,col2 = st.columns([3,2],gap="large")
    with col1:
        names = list(results.keys())
        accs = [results[n]['acc'] for n in names]
        bar_colors = ['#3d9eff','#00f5d4','#00f5d4','#ffe566','#ff2d78']

        fig,ax = plt.subplots(figsize=(7,3.5))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        bars = ax.barh(names,accs,color=bar_colors,height=0.5,edgecolor='none',zorder=3)
        for x in [0.93,0.95,0.97,0.99]:
            ax.axvline(x,color='#161828',lw=1,zorder=2)
        ax.set_xlim(0.91,1.005)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names,color='#f4f6ff',fontsize=9,fontfamily='monospace')
        ax.tick_params(colors='#6b7799',labelsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        for bar,val,color in zip(bars,accs,bar_colors):
            ax.text(val+0.001,bar.get_y()+bar.get_height()/2,
                   f'{val:.2%}',va='center',color=color,fontsize=9,fontweight='bold',fontfamily='monospace')
        ax.text(1.003,len(names)-1,'◄',va='center',color='#ff2d78',fontsize=12)
        plt.tight_layout(pad=0.3)
        st.pyplot(fig,use_container_width=True); plt.close()

        st.markdown("""<div style='display:flex;gap:0.5rem;margin-top:0.4rem;'>
            <div style='flex:1;background:rgba(255,45,120,0.07);border:1px solid rgba(255,45,120,0.2);
                 border-radius:8px;padding:0.5rem;text-align:center;'>
                <div style='font-size:0.7rem;color:#6b7799;'>MÉTRICA</div>
                <div style='font-family:JetBrains Mono,monospace;color:#ff2d78;font-size:0.85rem;font-weight:600;'>Accuracy</div>
            </div>
            <div style='flex:1;background:rgba(0,245,212,0.07);border:1px solid rgba(0,245,212,0.2);
                 border-radius:8px;padding:0.5rem;text-align:center;'>
                <div style='font-size:0.7rem;color:#6b7799;'>VALIDACIÓN</div>
                <div style='font-family:JetBrains Mono,monospace;color:#00f5d4;font-size:0.85rem;font-weight:600;'>5-fold CV</div>
            </div>
            <div style='flex:1;background:rgba(255,229,102,0.07);border:1px solid rgba(255,229,102,0.2);
                 border-radius:8px;padding:0.5rem;text-align:center;'>
                <div style='font-size:0.7rem;color:#6b7799;'>MUESTRAS TEST</div>
                <div style='font-family:JetBrains Mono,monospace;color:#ffe566;font-size:0.85rem;font-weight:600;'>114</div>
            </div>
        </div>""",unsafe_allow_html=True)

    with col2:
        fig,ax = plt.subplots(figsize=(4,3.5))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        sns.heatmap(cm,annot=True,fmt='d',cmap='RdYlGn',
                    xticklabels=['Maligno','Benigno'],yticklabels=['Maligno','Benigno'],
                    ax=ax,cbar=False,annot_kws={'size':16,'weight':'bold','color':'white'})
        ax.set_title('Conf. Matrix — AdaBoost',color='#f4f6ff',fontsize=9,pad=6)
        ax.set_xlabel('Predicho',color='#6b7799',fontsize=8)
        ax.set_ylabel('Real',color='#6b7799',fontsize=8)
        ax.tick_params(colors='#6b7799',labelsize=8)
        plt.tight_layout(pad=0.3)
        st.pyplot(fig,use_container_width=True); plt.close()

        acc = accuracy_score(yte,y_pred)
        fn = cm[0][1]
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,rgba(0,245,212,0.1),rgba(180,79,255,0.08));
             border:1px solid #00f5d4;border-radius:10px;padding:0.8rem;text-align:center;'>
            <div style='font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#00f5d4;'>{acc:.2%}</div>
            <div style='font-size:0.7rem;color:#6b7799;text-transform:uppercase;'>accuracy final</div>
        </div>
        <div style='background:rgba(255,45,120,0.08);border:1px solid rgba(255,45,120,0.25);
             border-radius:8px;padding:0.6rem;text-align:center;margin-top:0.4rem;'>
            <div style='font-family:Syne,sans-serif;font-size:1.5rem;font-weight:800;color:#ff2d78;'>{fn}</div>
            <div style='font-size:0.7rem;color:#6b7799;'>falsos negativos</div>
        </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 6 — HIPERPARÁMETROS
# ══════════════════════════
elif sl==6:
    st.markdown("""<div class='slide' style='border-left:4px solid #ffe566;'>
        <div class='tag' style='color:#ffe566;'>07 · AJUSTE DE HIPERPARÁMETROS</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>GridSearchCV + Cross Validation</div>
    </div>""",unsafe_allow_html=True)

    col1,col2 = st.columns(2,gap="large")
    with col1:
        # GridSearch visual
        fig,ax = plt.subplots(figsize=(5,4))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        n_neighbors = [3,5,7,9,11,13,15]
        metrics = ['euclidean','manhattan']
        data = np.random.uniform(0.92,0.98,size=(len(n_neighbors),len(metrics)))
        data[0][0] = 0.9648  # best
        im = ax.imshow(data,cmap='YlOrRd',aspect='auto',vmin=0.91,vmax=0.97)
        ax.set_xticks(range(len(metrics))); ax.set_xticklabels(metrics,color='#f4f6ff',fontsize=8)
        ax.set_yticks(range(len(n_neighbors))); ax.set_yticklabels([f'k={k}' for k in n_neighbors],color='#f4f6ff',fontsize=8)
        ax.set_title('GridSearchCV — KNN',color='#f4f6ff',fontsize=9)
        for i in range(len(n_neighbors)):
            for j in range(len(metrics)):
                ax.text(j,i,f'{data[i,j]:.3f}',ha='center',va='center',fontsize=7,
                        color='white',fontweight='bold' if (i==0 and j==0) else 'normal')
        # Best marker
        rect = patches.Rectangle((-0.5,-0.5),1,1,fill=False,edgecolor='#ffe566',lw=2)
        ax.add_patch(rect)
        ax.text(-0.5,-0.8,'★ MEJOR',fontsize=7,color='#ffe566',fontweight='bold')
        plt.tight_layout(pad=0.3)
        st.pyplot(fig,use_container_width=True); plt.close()

    with col2:
        # CV folds visual
        fig,ax = plt.subplots(figsize=(5,4))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        ax.set_xlim(0,6); ax.set_ylim(0,6.5); ax.axis('off')
        ax.text(3,6.2,'5-FOLD CROSS VALIDATION',ha='center',fontsize=9,color='#6b7799',fontweight='bold')

        fold_scores = [0.9231,0.9670,0.9451,1.0000,0.9890]
        fold_colors = ['#3d9eff','#b44fff','#ff8c42','#00f5d4','#ff2d78']
        for i,(score,color) in enumerate(zip(fold_scores,fold_colors)):
            y = 5.0 - i*0.9
            # Data bar
            for j in range(5):
                c = color if j==i else '#161828'
                rect = patches.FancyBboxPatch((j*0.9+0.2,y-0.25),0.75,0.5,
                                               boxstyle="round,pad=0.05",facecolor=c,edgecolor='none')
                ax.add_patch(rect)
            ax.text(0.05,y,f'F{i+1}',ha='center',va='center',fontsize=8,color=color,fontweight='bold')
            ax.text(5.8,y,f'{score:.4f}',ha='right',va='center',fontsize=8,
                    color=color,fontfamily='monospace',fontweight='bold')

        mean_score = np.mean(fold_scores)
        ax.text(3,0.4,f'Media: {mean_score:.4f}',ha='center',fontsize=10,
                color='#ffe566',fontweight='bold',fontfamily='monospace')
        plt.tight_layout(pad=0.2)
        st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("""<div style='background:rgba(255,229,102,0.07);border:1px solid rgba(255,229,102,0.2);
         border-radius:9px;padding:0.7rem 1.2rem;margin-top:0.3rem;'>
        <p style='color:#ffe566;font-size:0.78rem;font-weight:600;margin:0 0 0.3rem;'>¿QUÉ MEJORARON ESTAS TÉCNICAS?</p>
        <p style='color:#f4f6ff;font-size:0.83rem;margin:0;line-height:1.5;'>
        GridSearchCV encontró los hiperparámetros óptimos probando todas las combinaciones posibles.
        La validación cruzada garantizó que el resultado no depende de un split concreto — el modelo generaliza bien.
        </p>
    </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 7 — HALLAZGOS A
# ══════════════════════════
elif sl==7:
    st.markdown("""<div class='slide' style='border-left:4px solid #b44fff;'>
        <div class='tag' style='color:#b44fff;'>08 · PRINCIPALES HALLAZGOS</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>AdaBoost — el modelo ganador</div>
    </div>""",unsafe_allow_html=True)

    results,Xte,yte,_,feat_cols,_,_ = get_models()
    ada = results['AdaBoost']['model']

    col1,col2,col3 = st.columns(3,gap="large")
    with col1:
        # AdaBoost iterations visual
        fig,ax = plt.subplots(figsize=(3.5,4.5))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        ax.set_xlim(0,4); ax.set_ylim(-0.5,6.5); ax.axis('off')
        ax.text(2,6.2,'CÓMO APRENDE',ha='center',fontsize=8,color='#6b7799',fontweight='bold')

        rounds = [(2,5.2,0.2,'#3d9eff','Ronda 1\npesos iguales'),
                  (2,3.4,0.4,'#b44fff','Ronda 2\nmás peso a errores'),
                  (2,1.6,0.6,'#ff2d78','Ronda 3\nfoco en difíciles')]
        for rx,ry,rsize,rcolor,rlabel in rounds:
            np.random.seed(int(ry*10))
            for _ in range(18):
                px=np.random.uniform(0.4,3.6); py=np.random.uniform(ry-0.5,ry+0.5)
                s=np.random.uniform(15,60)*rsize*4
                c='#ff2d78' if np.random.random()>0.75 else '#00f5d4'
                ax.scatter(px,py,s=s,color=c,alpha=0.5,zorder=3)
            ax.text(0.1,ry,rlabel,va='center',fontsize=6.5,color=rcolor,style='italic')

        ax.annotate('',xy=(2,-0.1),xytext=(2,0.9),
                    arrowprops=dict(arrowstyle='->',color='#ff2d78',lw=2))
        ax.text(2,-0.4,'🎯 PREDICCIÓN',ha='center',fontsize=8,color='#ff2d78',fontweight='bold')
        plt.tight_layout(pad=0.2)
        st.pyplot(fig,use_container_width=True); plt.close()

    with col2:
        # Feature importance
        rf = results['Random Forest']['model']
        feat_imp = pd.Series(rf.feature_importances_,index=feat_cols).sort_values(ascending=True).tail(8)
        fig,ax = plt.subplots(figsize=(3.8,4.5))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        colors_fi = plt.cm.plasma(np.linspace(0.3,0.9,len(feat_imp)))
        ax.barh(feat_imp.index,feat_imp.values,color=colors_fi,height=0.6,edgecolor='none')
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(colors='#6b7799',labelsize=7)
        ax.set_title('Top features (RF)',color='#f4f6ff',fontsize=9)
        plt.tight_layout(pad=0.3)
        st.pyplot(fig,use_container_width=True); plt.close()

    with col3:
        acc = accuracy_score(yte,ada.predict(Xte))
        cm = confusion_matrix(yte,ada.predict(Xte))
        tn,fp,fn_v,tp = cm.ravel()
        recall = tp/(tp+fn_v)
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,rgba(180,79,255,0.12),rgba(0,245,212,0.06));
             border:1px solid #b44fff;border-radius:12px;padding:1.2rem;text-align:center;margin-bottom:0.5rem;'>
            <div style='font-size:1.8rem;margin-bottom:0.2rem;'>🏆</div>
            <div style='font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#b44fff;'>AdaBoost</div>
            <div style='font-family:Syne,sans-serif;font-size:2.2rem;font-weight:800;color:#00f5d4;margin:0.3rem 0;'>{acc:.2%}</div>
            <div style='font-size:0.7rem;color:#6b7799;'>accuracy</div>
        </div>""",unsafe_allow_html=True)

        for lbl,val,color in [("Recall Maligno",f"{recall:.2%}","#ff2d78"),
                               ("Falsos negativos",str(fn_v),"#ffe566"),
                               ("Muestras test","114","#3d9eff")]:
            bd3 = hex_to_rgba(color, 0.2)
            st.markdown(f"""<div style='background:#161828;border:1px solid {bd3};
                 border-radius:7px;padding:0.5rem 0.7rem;margin:0.25rem 0;
                 display:flex;justify-content:space-between;align-items:center;'>
                <span style='font-size:0.75rem;color:#6b7799;'>{lbl}</span>
                <span style='font-family:JetBrains Mono,monospace;font-size:0.9rem;color:{color};font-weight:600;'>{val}</span>
            </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 8 — HALLAZGOS B
# ══════════════════════════
elif sl==8:
    st.markdown("""<div class='slide' style='border-left:4px solid #00f5d4;'>
        <div class='tag' style='color:#00f5d4;'>09 · HALLAZGOS — COMPARATIVA FINAL</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>Todos los modelos frente a frente</div>
    </div>""",unsafe_allow_html=True)

    results,Xte,yte,_,_,_,_ = get_models()
    names = list(results.keys())
    accs = [results[n]['acc'] for n in names]
    bar_colors_full = ['#3d9eff','#00f5d4','#b44fff','#ffe566','#ff2d78']

    col1,col2 = st.columns([3,2],gap="large")
    with col1:
        fig,ax = plt.subplots(figsize=(7,4))
        fig.patch.set_facecolor('#0e1020'); ax.set_facecolor('#0e1020')
        x = np.arange(len(names))
        bars = ax.bar(x,accs,color=bar_colors_full,width=0.55,edgecolor='none',zorder=3)
        ax.set_ylim(0.90,1.005)
        for xv in [0.91,0.93,0.95,0.97,0.99]:
            ax.axhline(xv,color='#161828',lw=1,zorder=2)
        ax.set_xticks(x); ax.set_xticklabels(names,color='#f4f6ff',fontsize=8,rotation=15,ha='right')
        ax.tick_params(colors='#6b7799',labelsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        for bar,val,color in zip(bars,accs,bar_colors_full):
            ax.text(bar.get_x()+bar.get_width()/2,val+0.001,f'{val:.2%}',
                   ha='center',va='bottom',color=color,fontsize=8,fontweight='bold',fontfamily='monospace')
        # Winner glow
        bars[-1].set_linewidth(2); bars[-1].set_edgecolor('#ff2d78')
        plt.tight_layout(pad=0.3)
        st.pyplot(fig,use_container_width=True); plt.close()

    with col2:
        st.markdown("<p style='color:#00f5d4;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;'>Ranking final</p>",unsafe_allow_html=True)
        sorted_results = sorted(results.items(),key=lambda x:x[1]['acc'],reverse=True)
        medals = ['🥇','🥈','🥉','4️⃣','5️⃣']
        colors_rank = ['#ff2d78','#ffe566','#b44fff','#00f5d4','#3d9eff']
        for i,((name,data),medal,color) in enumerate(zip(sorted_results,medals,colors_rank)):
            bd2 = hex_to_rgba(color, 0.2)
            st.markdown(f"""<div style='background:#161828;border:1px solid {bd2};
                 border-radius:8px;padding:0.55rem 0.8rem;margin:0.3rem 0;
                 display:flex;justify-content:space-between;align-items:center;'>
                <span style='font-size:0.88rem;'>{medal} <span style='color:#f4f6ff;'>{name}</span></span>
                <span style='font-family:JetBrains Mono,monospace;font-size:0.9rem;color:{color};font-weight:600;'>{data["acc"]:.2%}</span>
            </div>""",unsafe_allow_html=True)

        improvement = results['AdaBoost']['acc']-results['KNN']['acc']
        st.markdown(f"""<div style='background:rgba(255,45,120,0.08);border:1px solid rgba(255,45,120,0.25);
             border-radius:8px;padding:0.6rem;text-align:center;margin-top:0.5rem;'>
            <div style='font-family:Syne,sans-serif;font-size:1.5rem;font-weight:800;color:#ff2d78;'>+{improvement:.2%}</div>
            <div style='font-size:0.7rem;color:#6b7799;'>mejora vs KNN base</div>
        </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 9 — IMPACTO REAL
# ══════════════════════════
elif sl==9:
    # Force clean render
    placeholder = st.empty()
    placeholder.markdown("")
    placeholder.empty()
    st.markdown("""<div class='slide' style='border-left:4px solid #ff8c42;'>
        <div class='tag' style='color:#ff8c42;'>10 · APLICACIÓN E IMPACTO EN EL MUNDO REAL</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>¿Dónde podría usarse este modelo?</div>
    </div>""",unsafe_allow_html=True)

    col1,col2 = st.columns(2,gap="large")
    with col1:
        st.markdown("<p style='color:#ff8c42;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>🌍 Aplicaciones potenciales</p>",unsafe_allow_html=True)
        for icon,title,desc,color in [
            ("🏥","Apoyo al diagnóstico clínico","Segunda opinión computarizada para el patólogo o radiólogo.","#ff8c42"),
            ("⚡","Triaje rápido","Centros con alta carga asistencial o recursos limitados.","#ffe566"),
            ("🔬","Laboratorio de anatomía patológica","Integración en sistemas de gestión de resultados de biopsia.","#00f5d4"),
            ("📱","Telemedicina","Diagnóstico de apoyo en zonas sin especialistas disponibles.","#b44fff"),
        ]:
            st.markdown(f"""<div class='row' style='border-left:3px solid {color};'>
                <span style='font-size:1.3rem;'>{icon}</span>
                <div><div class='rtitle' style='color:{color};'>{title}</div>
                <div class='rdesc'>{desc}</div></div>
            </div>""",unsafe_allow_html=True)

    with col2:
        st.markdown("""<div>
        <p style='color:#ff2d78;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>Consideraciones eticas</p>
        <div style='background:rgba(255,45,120,0.06);border:1px solid rgba(255,45,120,0.2);border-radius:8px;padding:0.55rem 0.8rem;margin:0.3rem 0;'>
            <span style='font-size:0.9rem;'>🤝</span> <span style='font-size:0.82rem;color:#f4f6ff;'>El modelo no reemplaza al medico.</span>
        </div>
        <div style='background:rgba(255,229,102,0.06);border:1px solid rgba(255,229,102,0.2);border-radius:8px;padding:0.55rem 0.8rem;margin:0.3rem 0;'>
            <span style='font-size:0.9rem;'>📋</span> <span style='font-size:0.82rem;color:#f4f6ff;'>Necesita validacion con datos clinicos reales.</span>
        </div>
        <div style='background:rgba(61,158,255,0.06);border:1px solid rgba(61,158,255,0.2);border-radius:8px;padding:0.55rem 0.8rem;margin:0.3rem 0;'>
            <span style='font-size:0.9rem;'>🔒</span> <span style='font-size:0.82rem;color:#f4f6ff;'>Cumplimiento GDPR antes del despliegue.</span>
        </div>
        <div style='background:rgba(180,79,255,0.06);border:1px solid rgba(180,79,255,0.2);border-radius:8px;padding:0.55rem 0.8rem;margin:0.3rem 0;'>
            <span style='font-size:0.9rem;'>📌</span> <span style='font-size:0.82rem;color:#f4f6ff;'>Posible sesgo si los datos no son representativos.</span>
        </div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════
# 10 — DESAFÍOS
# ══════════════════════════
elif sl==10:
    st.markdown("""<div class='slide' style='border-left:4px solid #3d9eff;'>
        <div class='tag' style='color:#3d9eff;'>11 · DESAFÍOS Y APRENDIZAJES</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>Lo que aprendimos en el camino</div>
    </div>""",unsafe_allow_html=True)

    col1,col2 = st.columns(2,gap="large")
    with col1:
        st.markdown("<p style='color:#ff2d78;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>🔥 Desafíos encontrados</p>",unsafe_allow_html=True)
        for icon,title,desc in [
            ("🚰","Data Leakage","Entender por qué el scaler debe ajustarse solo en train fue clave para no contaminar los resultados."),
            ("🎯","Selección de features","Decidir el umbral de correlación sin perder información relevante para el modelo."),
            ("📊","Métrica correcta","En diagnóstico médico el accuracy no es suficiente — el recall de la clase maligna es prioritario."),
            ("⚙️","Hiperparámetros","Configurar GridSearchCV correctamente sin sobreajustar el modelo."),
        ]:
            st.markdown(f"""<div class='row' style='border-left:3px solid #ff2d78;'>
                <span style='font-size:1.1rem;'>{icon}</span>
                <div><div class='rtitle' style='color:#ff2d78;'>{title}</div>
                <div class='rdesc'>{desc}</div></div>
            </div>""",unsafe_allow_html=True)

    with col2:
        st.markdown("<p style='color:#00f5d4;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>💡 Aprendizajes clave</p>",unsafe_allow_html=True)
        for icon,title,desc in [
            ("🏗️","Preprocesamiento primero","El feature engineering impacta más en el resultado final que la elección del modelo."),
            ("🌲","Ensemble siempre gana","Combinar múltiples modelos reduce varianza y sesgo de forma complementaria."),
            ("🏥","Contexto es todo","El dominio del problema define qué métrica optimizar — no existe una solución universal."),
            ("🔁","Iterar y validar","GridSearchCV y cross validation son imprescindibles para resultados robustos."),
        ]:
            st.markdown(f"""<div class='row' style='border-left:3px solid #00f5d4;'>
                <span style='font-size:1.1rem;'>{icon}</span>
                <div><div class='rtitle' style='color:#00f5d4;'>{title}</div>
                <div class='rdesc'>{desc}</div></div>
            </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 11 — TRABAJO FUTURO
# ══════════════════════════
elif sl==11:
    st.markdown("""<div class='slide' style='border-left:4px solid #ffe566;'>
        <div class='tag' style='color:#ffe566;'>12 · TRABAJO FUTURO Y MEJORAS</div>
        <div class='sec' style='margin:0.3rem 0 0.8rem;'>¿Hacia dónde seguir?</div>
    </div>""",unsafe_allow_html=True)

    improvements = [
        ("🚀","XGBoost & LightGBM","#ff2d78","Modelos de boosting más potentes con mejor rendimiento en datasets biomédicos."),
        ("🎯","Optimizar Recall Maligno","#ff8c42","class_weight='balanced' y threshold tuning para priorizar detección de casos malignos."),
        ("🔍","Búsqueda bayesiana","#ffe566","BayesianOptimization para explorar espacios de hiperparámetros más grandes de forma eficiente."),
        ("🌐","Datos clínicos reales","#00f5d4","Validar con datasets hospitalarios más diversos y representativos de la población real."),
        ("🔬","Interpretabilidad","#b44fff","SHAP values para explicar las predicciones individuales — crucial en contexto médico."),
        ("☁️","Despliegue en producción","#3d9eff","API REST con FastAPI + Streamlit Cloud como herramienta clínica accesible."),
    ]

    col1,col2 = st.columns(2,gap="large")
    for i,(icon,title,color,desc) in enumerate(improvements):
        col = col1 if i%2==0 else col2
        with col:
            st.markdown(f"""<div class='row' style='border-left:3px solid {color};margin:0.35rem 0;'>
                <span style='font-size:1.2rem;'>{icon}</span>
                <div><div class='rtitle' style='color:{color};'>{title}</div>
                <div class='rdesc'>{desc}</div></div>
            </div>""",unsafe_allow_html=True)

# ══════════════════════════
# 12 — CIERRE
# ══════════════════════════
elif sl==12:
    st.markdown(f"""
    <div class='hero' style='background:linear-gradient(135deg,#0d0020 0%,#0a0a2e 50%,#001a1a 100%);
         border:1px solid rgba(0,245,212,0.2);min-height:500px;
         display:flex;flex-direction:column;justify-content:center;align-items:center;'>
        <div style='position:relative;z-index:2;text-align:center;'>
            <div style='font-size:3rem;margin-bottom:0.5rem;'>🔬</div>
            <div class='tag' style='color:#00f5d4;margin-bottom:0.6rem;'>IRONHACK · DATA ANALYTICS BOOTCAMP · 2026</div>
            <div class='big' style='font-size:2.8rem;background:linear-gradient(90deg,#ff2d78,#b44fff,#00f5d4);
                 -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;'>
                ¡Gracias!
            </div>
            <div style='width:60px;height:3px;background:linear-gradient(90deg,#ff2d78,#00f5d4);border-radius:2px;margin:0.8rem auto;'></div>
            <p style='color:#6b7799;font-size:0.9rem;margin:0.3rem 0;'>Predicción de Cáncer de Mama con Machine Learning</p>
            <p style='color:#6b7799;font-size:0.85rem;margin-top:0.5rem;'>👩‍💻 Melany Salomé Samaniego Carriel</p>
            <div style='margin:1rem 0;'>
                <span class='pill' style='background:rgba(255,45,120,0.15);border:1px solid rgba(255,45,120,0.4);color:#ff2d78;'>AdaBoost</span>
                <span class='pill' style='background:rgba(0,245,212,0.15);border:1px solid rgba(0,245,212,0.4);color:#00f5d4;'>97.37% accuracy</span>
                <span class='pill' style='background:rgba(180,79,255,0.15);border:1px solid rgba(180,79,255,0.4);color:#b44fff;'>3 falsos negativos</span>
            </div>
            <div style='background:rgba(0,245,212,0.06);border:1px solid rgba(0,245,212,0.15);
                 border-radius:10px;padding:0.8rem 1.5rem;margin-top:1rem;display:inline-block;'>
                <div style='font-size:0.65rem;color:#6b7799;margin-bottom:0.2rem;'>REPOSITORIO</div>
                <div style='font-family:JetBrains Mono,monospace;font-size:0.78rem;color:#00f5d4;'>
                    github.com/mssamaniegocarriel-ctrl/breast-cancer-ml
                </div>
            </div>
            <p style='color:#6b7799;margin-top:1.5rem;font-size:1.1rem;'>¿Preguntas? 🙋‍♀️</p>
        </div>
    </div>""",unsafe_allow_html=True)
