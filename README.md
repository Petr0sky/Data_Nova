# 🌌 Sistema Inteligente de Detección de Exoplanetas

Sistema completo para detección y clasificación de exoplanetas con énfasis en análisis de datos (Kepler/TESS) y una interfaz web interactiva para exploración, evaluación y predicción.

## 🚀 Características Principales

- Preprocesamiento inteligente: limpieza, codificación, normalización y balanceo de datos
- Múltiples algoritmos ML: Random Forest, XGBoost, LightGBM y PyTorch (red simple)
- Interfaz web con Streamlit: Dashboard y utilidades pandas‑style
- Evaluación: métricas, matriz de confusión y reportes
- Predicción: manual, por fila y por archivo CSV (selección/ carga)
- Guardado de modelos y reutilización en la interfaz

## 📁 Estructura del Proyecto

```
Nasa_IA/
├── data/
│   ├── custom_exoplanet_candidates_dataset.csv
│   ├── kepler_candidates_filtered.csv
│   ├── kepler_koi_data.csv
│   ├── kepler_stellar_data.csv
│   ├── planetary_systems_data.csv
│   ├── processed_kepler_candidates_filtered.csv
│   ├── processed_kepler_koi_data.csv
│   └── tess_toi_data.csv
├── models/
│   ├── pytorch_model_*.pth
│   └── pytorch_model_*_info.pkl
├── src/
│   ├── classifier.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── preprocess.py
│   ├── pytorch_trainer.py
│   ├── train.py
│   ├── ui_app.py
│   └── visualizations.py
├── main.py
├── requirements.txt
└── README.md
```

## 🛠️ Instalación

### Prerrequisitos

- Python 3.10 o superior
- pip (gestor de paquetes de Python)
- Git (opcional)

### Pasos de Instalación

1. Clonar o descargar el proyecto
   ```bash
   git clone <repository-url>
   cd Nasa_IA
   ```

2. Crear entorno virtual (recomendado)
   ```bash
   python -m venv venv
   
   # En Windows
   venv\Scripts\activate
   
   # En Linux/Mac
   source venv/bin/activate
   ```

3. Instalar dependencias
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Uso Rápido

### Ejecutar Pipeline Completo

```bash
python main.py --pipeline
```

Este comando ejecuta automáticamente:
1. Preprocesamiento de datos locales (carpeta `data/`)
2. Entrenamiento de modelos
3. Evaluación y guardado de resultados

Notas:
- Si un dataset no tiene columna objetivo identificada (por ejemplo algunos TOI), el pipeline lo omitirá.
- Asegúrate de tener archivos `processed_*.csv` para una alineación consistente de características.

### Lanzar Interfaz Web

```bash
streamlit run src/ui_app.py
```

También puedes usar (si está disponible):
```bash
python main.py --web
```

## 📊 Interfaz Web

La interfaz web incluye las siguientes secciones:

### 📊 Dashboard
- Estadísticas generales y métricas de modelos
- Resumen de datasets disponibles
- Sección "Información Importante en Tablas" con pestañas:
  - Vista Rápida: primeras 50 filas estilo pandas
  - Valores Faltantes: conteo y porcentajes por columna
  - Tipos: tipo de datos por columna
  - Frecuencias: top categorías para columnas categóricas
  - Correlaciones: top correlaciones entre columnas numéricas

### 📥 Datos
- Carga de datasets locales (Kepler/TESS)
- Subida de datasets personalizados
- Vista previa y verificación de columnas

### 🔧 Preprocesamiento
- Análisis exploratorio de datos
- Limpieza y normalización automática
- Balanceo de clases

### 🤖 Entrenamiento
- Configuración de parámetros
- Entrenamiento de múltiples modelos
- Guardado automático de modelos

### 📈 Evaluación
- Métricas detalladas (Accuracy, Precision, Recall, F1)
- Matriz de confusión
- Curvas ROC/PR (cuando aplica)

### 🔮 Predicciones
- Entrada manual de parámetros
- Predicción individual con alineación automática de características
- Predicciones por lotes desde CSV con dos modos:
  - Seleccionar archivo existente del proyecto (`data/`)
  - Subir un archivo CSV personalizado
- Previsualización de datos, ejecución y descarga de resultados (`predicciones.csv`)

Recomendación: usar datasets preprocesados (`processed_*.csv`) para asegurar la consistencia de columnas y evitar errores de escalado.

## 🔬 Algoritmos Implementados

### Machine Learning Tradicional
- Random Forest
- XGBoost
- LightGBM

### PyTorch
- Red neuronal densa simple con `StandardScaler` y early stopping

## 📈 Métricas de Evaluación

- Accuracy, Precision, Recall, F1-Score
- Matriz de Confusión
- ROC-AUC (cuando aplica)

## 🌐 Fuentes de Datos

Actualmente se trabaja principalmente con archivos locales en `data/` (Kepler/TESS procesados). La integración directa a la API de NASA puede habilitarse según necesidades futuras.

Sugerencia: mantener versiones `processed_*.csv` para consistencia durante entrenamiento y predicción.

## 🔧 Configuración Avanzada

Edita `src/train.py` para:
- Ajustar hiperparámetros
- Agregar/alternar algoritmos
- Modificar arquitectura de la red PyTorch

Modifica `src/preprocess.py` para:
- Cambiar estrategias de limpieza y codificación
- Agregar nuevas características
- Modificar técnicas de balanceo

Ajusta `src/evaluate.py` para:
- Agregar nuevas métricas
- Modificar visualizaciones
- Personalizar reportes

## 📚 Fundamentos Científicos

- Técnicas de fotometría de tránsito y análisis de curvas de luz
- Validación estadística de candidatos
- Uso de aprendizaje automático supervisado para clasificación

## 🐛 Solución de Problemas

### Error de Dependencias
```bash
# Reinstalar dependencias
pip install --upgrade -r requirements.txt

# Verificar versión de Python
python --version
```

### ValueError por desalineación de características (PyTorch)
- Causa: columnas en predicción/evaluación no coinciden con las vistas en entrenamiento.
- Solución: se implementó alineación automática de características en `src/pytorch_trainer.py` para sincronizar columnas con el `StandardScaler`.
- Recomendación: usar datasets `processed_*.csv` y evitar eliminar columnas requeridas.

### Dataset faltante o sin columna objetivo
- Si `kepler_confirmed_data.csv` no existe o un dataset no tiene columna objetivo identificable, el pipeline lo omitirá.
- Revisa nombres de columnas objetivo en tus CSV o actualiza `src/preprocess.py` para definirlas.

## 🆕 Actualizaciones Recientes
- Sección "Información Importante en Tablas" en Dashboard con pestañas: Vista Rápida, Valores Faltantes, Tipos, Frecuencias y Correlaciones.
- Predicciones por archivo: seleccionar CSV del proyecto o subir uno nuevo desde la interfaz.
- Alineación robusta de características para evaluación y predicción en PyTorch, evitando errores de nombres/orden de columnas.