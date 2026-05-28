#  Predicción de Cáncer de Mama con Machine Learning

**Proyecto Semana ML — Ironhack Data Analytics Bootcamp**  
**Autora:** Melany Salomé Samaniego Carriel  

---

## Descripción del proyecto

Este proyecto aplica técnicas de **Machine Learning supervisado** para predecir si un tumor de mama es **maligno o benigno** a partir de medidas computarizadas de imágenes de biopsias.

El dataset utilizado es el **Breast Cancer Wisconsin** (incluido en sklearn), ampliamente usado en investigación biomédica. Contiene 569 muestras con 30 features numéricas extraídas del núcleo celular de cada biopsia.

El objetivo es construir y optimizar un modelo de clasificación que minimice los **falsos negativos** (tumores malignos clasificados como benignos), ya que en un contexto clínico real este tipo de error tiene consecuencias graves para el paciente.

---

## Estructura del repositorio

```
breast-cancer-ml/
├── data/
│   ├── breast_cancer_clean.csv     # Dataset limpio (Notebook 1)
│   ├── X_train.csv                 # Features de entrenamiento normalizadas
│   ├── X_test.csv                  # Features de prueba normalizadas
│   ├── y_train.csv                 # Target de entrenamiento
│   ├── y_test.csv                  # Target de prueba
│   └── best_model_adaboost.pkl     # Modelo final guardado con joblib
├── notebooks/
│   ├── notebook_1_data_preparation.ipynb       # Carga y exploración de datos
│   ├── notebook_2_feature_engineering.ipynb    # Feature engineering y normalización
│   ├── notebook_3_knn_gridsearch.ipynb         # KNN base + GridSearchCV + Cross Validation
│   └── notebook_4_ensemble_final.ipynb         # Ensemble models + Tuning + Modelo final
└── README.md
```

---

## Dataset

| Característica | Valor |
|----------------|-------|
| Fuente | `sklearn.datasets.load_breast_cancer` |
| Muestras | 569 |
| Features | 30 numéricas |
| Target | Binario: 0 = Maligno / 1 = Benigno |
| Balance | 37% maligno / 63% benigno |
| Valores nulos | 0 |

Las features describen propiedades del núcleo celular: radio, textura, perímetro, área, suavidad, compacidad, concavidad, simetría y dimensión fractal — cada una en tres versiones: media, error estándar y peor valor.

---

## Técnicas aplicadas

### Preparación de datos
- Análisis exploratorio (EDA): distribución del target, estadísticas descriptivas, boxplots por diagnóstico
- Matriz de correlación para identificar features redundantes
- Eliminación de features con correlación > 0.95 (30 → 23 features)
- Train/Test Split 80/20 con `stratify=y` para preservar la proporción de clases
- Normalización con `MinMaxScaler` — ajustado solo en train para evitar **data leakage**

### Modelos evaluados
- **KNN** (K-Nearest Neighbors) — modelo base
- **Bagging** — reduce varianza combinando múltiples estimadores
- **Random Forest** — ensemble de árboles con selección aleatoria de features
- **Gradient Boosting** — modelos secuenciales que corrigen errores progresivamente
- **AdaBoost** — boosting adaptativo que pondera las muestras difíciles

### Optimización
- **GridSearchCV** con 5-fold Cross Validation para KNN y AdaBoost
- **Cross Validation** independiente para validar la generalización del modelo

### Persistencia
- Modelo final guardado con **joblib** para aplicación a datos nuevos

---

## Resultados

| Modelo | Accuracy |
|--------|----------|
| KNN Base | 95.61% |
| Bagging | 94.74% |
| Random Forest | 96.49% |
| Gradient Boosting | 95.61% |
| **AdaBoost ✅** | **97.37%** |

### ¿Por qué AdaBoost es el mejor modelo?

**AdaBoost (Adaptive Boosting)** obtiene el mejor rendimiento en este dataset por varias razones:

1. **Enfoque en casos difíciles**: en cada iteración asigna más peso a las muestras mal clasificadas, forzando al modelo siguiente a mejorar en los casos más ambiguos — especialmente relevante en diagnóstico médico donde los casos límite son los más críticos.

2. **Alto recall en clase Maligno**: minimiza los falsos negativos (tumores malignos clasificados como benignos), que tienen consecuencias graves para el paciente.

3. **Adaptación al dataset**: el Breast Cancer Wisconsin es un dataset limpio, bien balanceado y con features bien separadas tras el preprocesamiento — condiciones ideales para que AdaBoost funcione de forma óptima.

4. **Complementariedad con la normalización**: al trabajar con datos escalados a [0,1], las distancias entre muestras están bien definidas, lo que facilita que AdaBoost identifique correctamente los casos difíciles.

---

## Cómo ejecutar el proyecto

### Requisitos
```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib
```

### Orden de ejecución
```
1. notebook_1_data_preparation.ipynb
2. notebook_2_feature_engineering.ipynb
3. notebook_3_knn_gridsearch.ipynb
4. notebook_4_ensemble_final.ipynb
```

> **Nota:** los notebooks deben ejecutarse desde la carpeta `notebooks/` con la carpeta `data/` en el mismo nivel (`../data/`).

---

## Tecnologías utilizadas

| Librería | Uso |
|----------|-----|
| `pandas` | Manipulación de datos |
| `numpy` | Operaciones numéricas |
| `scikit-learn` | Modelos ML, preprocesamiento, evaluación |
| `matplotlib` / `seaborn` | Visualización |
| `joblib` | Persistencia del modelo |

---

## Contexto académico

Este proyecto forma parte del **bootcamp de Data Analytics de Ironhack** y aplica los contenidos de la semana de Machine Learning:
- Aprendizaje supervisado (clasificación)
- Feature Engineering
- KNN, modelos ensemble
- GridSearchCV y Cross Validation
- Hyperparameter tuning
