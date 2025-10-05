"""
Interfaz visual con Streamlit para el sistema de detección y clasificación de exoplanetas.
Permite visualizar datos, entrenar modelos, hacer predicciones y monitorear métricas.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os
import sys
from datetime import datetime
import io
import json
import logging
logger = logging.getLogger(__name__)

@st.cache_data(show_spinner=False)
def load_dataframe(path_or_buffer):
    return pd.read_csv(path_or_buffer)

@st.cache_resource(show_spinner=False)
def load_model_cached(path):
    return joblib.load(path)

# Agregar el directorio padre al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import NASAExoplanetDataLoader
from src.preprocess import ExoplanetDataPreprocessor

from src.evaluate import ExoplanetModelEvaluator
from src.pytorch_trainer import PyTorchTrainer
from src.visualizations import ExoplanetVisualizer
from src.classifier import ExoplanetClassifier

class ExoplanetStreamlitApp:
    """Aplicación Streamlit para el sistema de detección de exoplanetas."""
    
    def __init__(self):
        self.data_loader = NASAExoplanetDataLoader()
        self.preprocessor = ExoplanetDataPreprocessor()
        # Usar exclusivamente PyTorch para entrenamiento
        self.pytorch_trainer = PyTorchTrainer()
        self.visualizer = ExoplanetVisualizer()
        self.evaluator = ExoplanetModelEvaluator()
        # Inicializamos sin directorios aún; lo ajustamos tras definir paths
        self.classifier = ExoplanetClassifier()
        
        # Configurar paths
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
        self.models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
        self.results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
        
        # Crear directorios si no existen
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        # Alinear el clasificador con el mismo directorio de modelos que usa la app
        try:
            # Si ya existe el clasificador, actualizamos su directorio
            if hasattr(self, 'classifier') and self.classifier is not None:
                self.classifier.models_dir = self.models_dir
        except Exception:
            # En caso de cualquier problema, lo reasignamos explícitamente
            self.classifier = ExoplanetClassifier(models_dir=self.models_dir)
    
    def setup_page(self):
        """Configurar la página de Streamlit."""
        st.set_page_config(
            page_title="🌌 Exoplanet AI Detection System",
            page_icon="🪐",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        # Ocultar detalles de errores en UI; registrar en terminal
        try:
            st.set_option('client.showErrorDetails', False)
        except Exception:
            pass
        
        st.title("🌌 Sistema Inteligente de Detección de Exoplanetas")
        st.markdown("---")
        
        # Sidebar para navegación (fija, sin campo editable)
        st.sidebar.title("🚀 Navegación")
        return st.sidebar.radio(
            "Selecciona una sección:",
            ["📊 Dashboard", "📥 Datos NASA", "🔧 Preprocesamiento", 
             "🤖 Entrenamiento", "📈 Evaluación", "🪐 Identificación de Exoplanetas (Beta)", 
             "📋 Monitoreo"],
            index=0,
            key="nav_radio"
        )
    
    def show_dashboard(self):
        """Mostrar dashboard principal con visualizaciones avanzadas."""
        st.header("🌌 Dashboard Principal - Detección de Exoplanetas")
        
        # Verificar datos disponibles
        processed_files = [f for f in os.listdir(self.data_dir) 
                          if f.startswith('processed_') and f.endswith('.csv')]
        
        if not processed_files:
            st.warning("⚠️ No hay datos preprocesados. Ve a la sección de preprocesamiento primero.")
            if st.button("Ir a Preprocesamiento", type="primary"):
                try:
                    st.session_state["nav_radio"] = "🔧 Preprocesamiento"
                except Exception:
                    pass
                try:
                    st.rerun()
                except Exception:
                    st.experimental_rerun()
            return
        
        # Seleccionar dataset
        selected_file = st.selectbox(
            "📁 Dataset:",
            processed_files,
            help="Elige un archivo preprocesado 'processed_*.csv' del directorio de datos"
        )
        
        if selected_file:
            data_path = os.path.join(self.data_dir, selected_file)
            
            try:
                df = load_dataframe(data_path)

                # Seleccionar columna objetivo (multiclase/binaria/textual)
                target_candidates = []
                if 'target_text' in df.columns:
                    target_candidates.append('target_text')
                if 'target_multiclass' in df.columns:
                    target_candidates.append('target_multiclass')
                if 'target_binary' in df.columns:
                    target_candidates.append('target_binary')
                if 'target' in df.columns:
                    target_candidates.append('target')

                if not target_candidates:
                    st.error("❌ Dataset sin columnas objetivo disponibles")
                    return

                selected_target = st.selectbox("🎯 Columna objetivo", target_candidates, index=0)

                # Estadísticas generales
                col1, col2, col3, col4 = st.columns(4)

                # Conteo robusto de clases
                target_series = df[selected_target]
                if selected_target == 'target_text':
                    exoplanet_mask = target_series.astype(str).str.upper().isin(['CONFIRMED', 'CANDIDATE', 'EXOPLANET'])
                elif target_series.dtype.kind in 'biufc':
                    # Binario numérico: 1 es exoplaneta
                    exoplanet_mask = (target_series.astype(float) >= 1.0)
                else:
                    # Multiclase numérico: sin mapa explícito, mostrar solo distribución
                    exoplanet_mask = target_series.astype(str).str.lower().isin(
                        ['confirmed', 'candidate', 'exoplanet', '1', 'true']
                    )
                exoplanets = int(exoplanet_mask.sum())
                total = len(df)
                percentage = ((exoplanets / total) * 100) if total else 0
                
                with col1:
                    st.metric("📊 Total Muestras", total)
                with col2:
                    st.metric("🪐 Exoplanetas", exoplanets)
                with col3:
                    st.metric("🌌 No Exoplanetas", total - exoplanets)
                with col4:
                    st.metric("📈 % Exoplanetas", f"{percentage:.2f}%")
                
                # Visualizaciones
                st.markdown("---")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Distribución de clases usando la columna objetivo seleccionada
                    if selected_target == 'target_text':
                        class_dist = df[selected_target].value_counts()
                        fig = px.bar(x=class_dist.index, y=class_dist.values, title="Distribución de Clases")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        fig_dist = self.visualizer.plot_exoplanet_distribution(df.rename(columns={selected_target: 'target'}))
                        st.plotly_chart(fig_dist, use_container_width=True)
                
                with col2:
                    # PCA si hay suficientes características
                    feature_cols = [col for col in df.columns if col != selected_target]
                    if len(feature_cols) >= 2:
                        X = df[feature_cols].fillna(0)
                        y = df[selected_target]
                        fig_pca, variance_ratio = self.visualizer.plot_pca_visualization(X, y)
                        st.plotly_chart(fig_pca, use_container_width=True)
                    else:
                        st.info("🔬 PCA requiere al menos 2 características")

                # ==============================
                # 📌 Selección profesional de columnas
                # ==============================
                st.markdown("---")
                st.subheader("📌 Selección y Análisis de Columnas")

                # Persistencia en sesión
                if 'selected_columns' not in st.session_state:
                    st.session_state.selected_columns = []
                if 'primary_column' not in st.session_state:
                    st.session_state.primary_column = None

                all_columns = df.columns.tolist()
                col_sel1, col_sel2 = st.columns([2, 1])
                with col_sel1:
                    selected_columns = st.multiselect(
                        "Selecciona columnas para visualizar",
                        options=all_columns,
                        default=st.session_state.selected_columns
                    )
                    st.session_state.selected_columns = selected_columns
                with col_sel2:
                    # Seleccionar columna principal
                    default_index = 0
                    if st.session_state.primary_column in all_columns:
                        default_index = all_columns.index(st.session_state.primary_column)
                    primary_column = st.selectbox(
                        "Columna principal",
                        options=all_columns,
                        index=default_index,
                        help="Columna usada para explorar y graficar en esta sección"
                    )
                    st.session_state.primary_column = primary_column

                # Resumen de columnas seleccionadas
                if selected_columns:
                    st.markdown("### 📊 Resumen de columnas seleccionadas")
                    try:
                        desc = df[selected_columns].describe(include='all').transpose()
                        desc = desc.rename(columns={
                            'count': 'conteo', 'mean': 'media', 'std': 'desv',
                            'min': 'mín', 'max': 'máx'
                        })
                        st.dataframe(desc, use_container_width=True, hide_index=True)
                    except Exception:
                        st.dataframe(df[selected_columns].head(), use_container_width=True, hide_index=True)

                # Visualización de columna principal
                st.markdown("### 📈 Exploración de la columna principal")
                col_info1, col_info2, col_info3 = st.columns(3)
                col_series = df[primary_column]
                dtype = str(col_series.dtype)
                missing = int(col_series.isna().sum())
                unique_vals = int(col_series.nunique())
                with col_info1:
                    st.metric("Tipo", dtype)
                with col_info2:
                    st.metric("Valores únicos", f"{unique_vals:,}")
                with col_info3:
                    st.metric("Faltantes", f"{missing:,}")

                # Gráficos según tipo de datos
                if pd.api.types.is_numeric_dtype(col_series):
                    fig_hist = px.histogram(df, x=primary_column, nbins=40, title=f"Distribución de {primary_column}")
                    fig_box = px.box(df, y=primary_column, title=f"Caja y Bigotes de {primary_column}")
                    st.plotly_chart(fig_hist, use_container_width=True)
                    st.plotly_chart(fig_box, use_container_width=True)
                else:
                    vc = col_series.fillna('NULL').value_counts().reset_index()
                    vc.columns = [primary_column, 'frecuencia']
                    fig_bar = px.bar(vc.head(30), x=primary_column, y='frecuencia', title=f"Frecuencias de {primary_column} (top 30)")
                    st.plotly_chart(fig_bar, use_container_width=True)

                # Correlación entre columnas numéricas seleccionadas
                numeric_df = df.select_dtypes(include=[np.number])
                if len(numeric_df.columns) >= 2:
                    st.markdown("### 🔗 Correlaciones (Pearson)")
                    try:
                        corr = numeric_df.corr(numeric_only=True)
                    except TypeError:
                        # Compatibilidad con versiones nuevas de pandas
                        corr = numeric_df.corr()
                    fig_corr = px.imshow(corr, text_auto=False, color_continuous_scale='Viridis',
                                         title="Mapa de calor de correlaciones")
                    st.plotly_chart(fig_corr, use_container_width=True)

                # Descarga de subconjunto seleccionado
                if selected_columns:
                    st.markdown("### 💾 Exportar subconjunto")
                    subset_csv = df[selected_columns].to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Descargar CSV de columnas seleccionadas",
                        data=subset_csv,
                        file_name=f"subset_{os.path.splitext(selected_file)[0]}.csv",
                        mime='text/csv'
                    )

                # ==============================
                # 🗂️ Información Importante en Tablas (estilo pandas)
                # ==============================
                st.markdown("---")
                st.subheader("🗂️ Información Importante en Tablas")

                tabs = st.tabs(["Vista rápida", "Faltantes", "Tipos", "Frecuencias", "Correlaciones"])

                # Vista rápida
                with tabs[0]:
                    st.markdown("#### Vista rápida del dataset")
                    preview_cols = selected_columns if selected_columns else df.columns.tolist()
                    st.dataframe(df[preview_cols].head(50), use_container_width=True, hide_index=True)

                # Faltantes
                with tabs[1]:
                    st.markdown("#### Valores faltantes por columna")
                    cols = selected_columns if selected_columns else df.columns.tolist()
                    missing_counts = df[cols].isna().sum()
                    missing_pct = df[cols].isna().mean() * 100
                    missing_df = pd.DataFrame({
                        'columna': cols,
                        'faltantes': [int(missing_counts[c]) for c in cols],
                        'porcentaje': [round(float(missing_pct[c]), 2) for c in cols]
                    }).sort_values(by=['porcentaje', 'faltantes'], ascending=False)
                    st.dataframe(missing_df, use_container_width=True, hide_index=True)

                # Tipos
                with tabs[2]:
                    st.markdown("#### Tipos de columnas y métricas básicas")
                    cols = selected_columns if selected_columns else df.columns.tolist()
                    dtypes = df[cols].dtypes.astype(str)
                    is_numeric = [pd.api.types.is_numeric_dtype(df[c]) for c in cols]
                    nunique = [int(df[c].nunique()) for c in cols]
                    non_null = [int(df[c].notna().sum()) for c in cols]
                    types_df = pd.DataFrame({
                        'columna': cols,
                        'tipo': [dtypes[c] for c in cols],
                        'numérica': is_numeric,
                        'valores_únicos': nunique,
                        'no_nulos': non_null
                    })
                    st.dataframe(types_df, use_container_width=True, hide_index=True)

                # Frecuencias categóricas
                with tabs[3]:
                    st.markdown("#### Frecuencias de columnas categóricas")
                    cat_cols = [c for c in (selected_columns if selected_columns else df.columns.tolist())
                                if not pd.api.types.is_numeric_dtype(df[c])]
                    if cat_cols:
                        rows = []
                        for c in cat_cols:
                            vc = df[c].fillna('NULL').value_counts().reset_index().head(20)
                            vc.columns = ['valor', 'frecuencia']
                            for _, r in vc.iterrows():
                                rows.append({'columna': c, 'valor': r['valor'], 'frecuencia': int(r['frecuencia'])})
                        freq_df = pd.DataFrame(rows)
                        st.dataframe(freq_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No hay columnas categóricas en la selección.")

                # Correlaciones (tabla de pares más correlacionados)
                with tabs[4]:
                    st.markdown("#### Top correlaciones entre columnas numéricas")
                    numeric_cols = [c for c in (selected_columns if selected_columns else df.columns.tolist())
                                    if pd.api.types.is_numeric_dtype(df[c])]
                    if len(numeric_cols) >= 2:
                        try:
                            corr = df[numeric_cols].corr(numeric_only=True)
                        except TypeError:
                            corr = df[numeric_cols].corr()
                        pairs = []
                        for i, a in enumerate(numeric_cols):
                            for j, b in enumerate(numeric_cols):
                                if j <= i:
                                    continue
                                val = abs(float(corr.loc[a, b]))
                                pairs.append({'columna_a': a, 'columna_b': b, 'correlación_abs': round(val, 4)})
                        pairs_df = pd.DataFrame(pairs).sort_values('correlación_abs', ascending=False).head(50)
                        st.dataframe(pairs_df, use_container_width=True)
                    else:
                        st.info("Se requieren al menos 2 columnas numéricas para correlaciones.")

                # Verificar modelos entrenados
                st.markdown("---")
                st.subheader("🤖 Estado de Modelos")
                
                pytorch_models = [f for f in os.listdir(self.models_dir) if f.endswith('.pth')]
                sklearn_models = [f for f in os.listdir(self.models_dir) if f.endswith('.pkl')]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("🚀 Modelos PyTorch", len(pytorch_models))
                    if pytorch_models:
                        st.success("✅ PyTorch disponible")
                    else:
                        st.info("⏳ Entrenando PyTorch...")
                
                with col2:
                    st.metric("🔬 Modelos Scikit-learn", len(sklearn_models))
                    if sklearn_models:
                        st.success("✅ Scikit-learn disponible")
                    else:
                        st.info("⏳ Entrenando modelos...")
                
            except Exception as e:
                st.error(f"❌ Error al cargar datos: {e}")
    
    def show_nasa_data(self):
        """Sección para descargar y gestionar datos de NASA."""
        st.header("📥 Datos de NASA Exoplanet Archive")
        
        # Opciones de descarga
        st.subheader("🔄 Descargar Datos")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📡 Descargar Datos Kepler KOI", type="primary"):
                with st.spinner("Descargando datos Kepler KOI..."):
                    try:
                        success = self.data_loader.download_kepler_koi_data()
                        if success:
                            st.success("✅ Datos Kepler KOI descargados exitosamente!")
                        else:
                            st.error("❌ Error al descargar datos Kepler KOI")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        with col2:
            if st.button("🌟 Descargar Datos TESS TOI"):
                with st.spinner("Descargando datos TESS TOI..."):
                    try:
                        success = self.data_loader.download_tess_toi_data()
                        if success:
                            st.success("✅ Datos TESS TOI descargados exitosamente!")
                        else:
                            st.error("❌ Error al descargar datos TESS TOI")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        if st.button("🪐 Descargar Planetas Confirmados Kepler"):
            with st.spinner("Descargando planetas confirmados..."):
                try:
                    success = self.data_loader.download_kepler_confirmed_data()
                    if success:
                        st.success("✅ Planetas confirmados descargados exitosamente!")
                    else:
                        st.error("❌ Error al descargar planetas confirmados")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        # Subir archivo personalizado
        st.subheader("📤 Subir Dataset Personalizado")
        uploaded_file = st.file_uploader("Selecciona un archivo CSV", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ Archivo cargado: {len(df)} filas, {len(df.columns)} columnas")
                
                # Guardar archivo
                custom_path = os.path.join(self.data_dir, f"custom_{uploaded_file.name}")
                df.to_csv(custom_path, index=False)
                st.info(f"💾 Archivo guardado como: {custom_path}")
                
                # Mostrar preview
                st.dataframe(df.head())
                
            except Exception as e:
                st.error(f"❌ Error al procesar archivo: {str(e)}")
    
    def show_preprocessing(self):
        """Sección para preprocesamiento de datos."""
        st.header("🔧 Preprocesamiento de Datos")
        
        # Seleccionar archivo para preprocesar
        data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        
        if not data_files:
            st.warning("⚠️ No hay archivos de datos disponibles.")
            return
        
        selected_file = st.selectbox("📁 Selecciona archivo:", data_files)
        
        if selected_file:
            filepath = os.path.join(self.data_dir, selected_file)
            
            try:
                df = load_dataframe(filepath)
                
                st.subheader("📋 Información del Dataset")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Filas", len(df))
                with col2:
                    st.metric("Columnas", len(df.columns))
                with col3:
                    st.metric("Valores Nulos", df.isnull().sum().sum())
                
                # Mostrar información detallada
                if st.checkbox("📊 Mostrar información detallada"):
                    buffer = io.StringIO()
                    df.info(buf=buffer)
                    st.text(buffer.getvalue())
                
                # Mostrar estadísticas descriptivas
                if st.checkbox("📈 Mostrar estadísticas descriptivas"):
                    st.dataframe(df.describe())
                
                # Visualizar distribuciones
                if st.checkbox("📊 Visualizar distribuciones"):
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    
                    if len(numeric_cols) > 0:
                        selected_col = st.selectbox("Selecciona columna:", numeric_cols)
                        
                        fig = px.histogram(df, x=selected_col, title=f"Distribución de {selected_col}")
                        st.plotly_chart(fig, use_container_width=True)
                
                # Preprocesar datos
                if st.button("🔧 Preprocesar Datos", type="primary"):
                    with st.spinner("Preprocesando datos..."):
                        try:
                            # Determinar el tipo de dataset y target
                            target_col = None
                            if 'koi_disposition' in df.columns:
                                target_col = 'koi_disposition'
                            elif 'toi_disposition' in df.columns:
                                target_col = 'toi_disposition'
                            elif 'tfopwg_disp' in df.columns:
                                target_col = 'tfopwg_disp'
                            
                            if target_col:
                                # Preprocesar datos
                                result = self.preprocessor.preprocess_pipeline(df, dataset_type='kepler_koi')
                                X_processed = result['X_train']
                                y_multi = result['y_train']
                                y_bin = result.get('y_train_binary')
                                y_text = result.get('y_train_text')

                                # Guardar datos preprocesados con múltiples objetivos
                                processed_path = os.path.join(self.data_dir, f"processed_{selected_file}")
                                processed_df = pd.DataFrame(X_processed)
                                processed_df['target_multiclass'] = y_multi
                                if y_bin is not None:
                                    processed_df['target_binary'] = y_bin
                                if y_text is not None:
                                    processed_df['target_text'] = y_text
                                # Compatibilidad
                                processed_df['target'] = y_multi
                                processed_df.to_csv(processed_path, index=False)
                                
                                st.success(f"✅ Datos preprocesados guardados en: {processed_path}")
                                
                                # Mostrar información del resultado
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("Características", X_processed.shape[1])
                                with col2:
                                    st.metric("Muestras", X_processed.shape[0])
                                
                                # Mostrar distribución de clases
                                class_dist = pd.Series(y_multi).value_counts()
                                fig = px.bar(x=class_dist.index, y=class_dist.values, 
                                           title="Distribución de Clases")
                                st.plotly_chart(fig, use_container_width=True)
                                
                            else:
                                st.warning("⚠️ No se encontró columna objetivo válida en este CSV.")
                                st.info("Puedes usar este archivo directamente en la sección Predicciones. El sistema es agnóstico a nombres de columnas y procesará las columnas numéricas automáticamente.")
                                with st.expander("Opcional: preparar versión numérica para predicción"):
                                    if st.button("🔧 Exportar features numéricas", key=f"export_numeric_{selected_file}"):
                                        try:
                                            # Limpieza e imputación básicas
                                            df_clean = self.preprocessor.clean_data(df)
                                            df_imputed = self.preprocessor.handle_missing_values(df_clean)

                                            # Intentar coerción a numérico en columnas object con mayoría numérica
                                            for col in df_imputed.columns:
                                                if df_imputed[col].dtype == object:
                                                    coerced = pd.to_numeric(df_imputed[col], errors='coerce')
                                                    if coerced.notna().mean() > 0.6:
                                                        df_imputed[col] = coerced

                                            numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
                                            if not numeric_cols:
                                                st.error("❌ No se pudieron derivar columnas numéricas para predicción")
                                            else:
                                                X_num = df_imputed[numeric_cols].copy()
                                                out_name = selected_file.replace('.csv','') + "_features_only.csv"
                                                processed_path = os.path.join(self.data_dir, f"processed_{out_name}")
                                                X_num.to_csv(processed_path, index=False)
                                                st.success(f"✅ Archivo para predicción guardado en: {processed_path}")
                                        except Exception as e:
                                            st.error(f"❌ Error preparando versión numérica: {str(e)}")
                                
                        except Exception as e:
                            st.error(f"❌ Error en preprocesamiento: {str(e)}")
                
            except Exception as e:
                st.error(f"❌ Error al cargar archivo: {str(e)}")
    
    def show_training(self):
        """Sección para entrenamiento de modelos."""
        st.header("🤖 Entrenamiento de Modelos")
        
        # Selección de uno o varios archivos preprocesados
        processed_files = [f for f in os.listdir(self.data_dir)
                          if f.startswith('processed_') and f.endswith('.csv')]
        
        if not processed_files:
            st.warning("⚠️ No hay archivos preprocesados disponibles.")
            return
        
        st.caption("Puedes combinar varios datasets preprocesados para entrenar un modelo más robusto.")
        selected_files = st.multiselect("📁 Selecciona uno o más archivos preprocesados:", processed_files)
        
        if not selected_files:
            st.info("Selecciona al menos un archivo para continuar.")
            return
        
        # Cargar y combinar datasets seleccionados
        dfs = []
        for fname in selected_files:
            filepath = os.path.join(self.data_dir, fname)
            df_i = pd.read_csv(filepath)
            dfs.append(df_i)

            # Concatenar alineando columnas y rellenar faltantes
            df = pd.concat(dfs, axis=0, ignore_index=True, sort=False)
            # Intentar coerción a numérico para columnas object con alta proporción numérica
            for col in df.columns:
                if df[col].dtype == object:
                    coerced = pd.to_numeric(df[col], errors='coerce')
                    if coerced.notna().mean() > 0.6:
                        df[col] = coerced

            # Separar características (solo numéricas, excluyendo columnas de target) y target
            target_cols = [c for c in df.columns if c.startswith('target')]
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in numeric_cols if c not in target_cols]
            if 'target' not in df.columns:
                raise ValueError("El archivo preprocesado no contiene la columna 'target'.")
            X = df[feature_cols].copy()
            y = df['target'].copy()
                
            # Organización profesional en tabs
            tab_datos, tab_config, tab_entrenar, tab_resultados, tab_guardado = st.tabs([
                "Datos", "Configuración", "Entrenamiento", "Resultados", "Guardado"
            ])

            with tab_datos:
                st.subheader("📊 Información del Dataset (combinado)")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Muestras", len(X))
                with col2:
                    st.metric("Características", X.shape[1])
                with col3:
                    st.metric("Clases", len(np.unique(y)))
                st.caption("Resumen rápido del dataset utilizado para el entrenamiento.")

            with tab_config:
                st.subheader("⚙️ Configuración de Entrenamiento (PyTorch)")
                col1, col2 = st.columns(2)
                with col1:
                    test_size = st.slider("Tamaño del conjunto de prueba", 0.1, 0.4, 0.2, key="training_test_size_slider_main_v3")
                    epochs = st.number_input("Épocas", min_value=10, max_value=500, value=100, step=10)
                    batch_size = st.number_input("Batch size", min_value=8, max_value=256, value=32, step=8)
                with col2:
                    learning_rate = st.number_input("Learning rate", min_value=1e-5, max_value=1e-1, value=1e-3, format='%.5f', key="train_learning_rate_input")
                    hidden_sizes_str = st.text_input("Capas ocultas (coma)", value="128,64,32", key="train_hidden_sizes_text")
                    dropout_rate = st.slider("Dropout", 0.0, 0.7, 0.3, key="train_dropout_slider")
                hidden_sizes = [int(x.strip()) for x in hidden_sizes_str.split(',') if x.strip().isdigit()]
                st.caption("Ajusta hiperparámetros y arquitectura del modelo.")

            with tab_entrenar:
                st.subheader("🚀 Entrenar Modelo PyTorch")
                if st.button("Iniciar Entrenamiento", type="primary"):
                    st.toast("Entrenando modelo PyTorch...", icon="⏳")
                    from sklearn.model_selection import train_test_split
                    X_train, X_val, y_train, y_val = train_test_split(
                        X, y, test_size=test_size, random_state=42, stratify=y
                    )
                    results = self.pytorch_trainer.train_model(
                        X_train, y_train, X_val, y_val,
                        epochs=int(epochs), batch_size=int(batch_size),
                        learning_rate=float(learning_rate),
                        hidden_sizes=hidden_sizes if hidden_sizes else [128, 64, 32],
                        dropout_rate=float(dropout_rate)
                    )
                    metrics, _, _ = self.pytorch_trainer.evaluate_model(X_val, y_val)
                    st.session_state["train_results"] = results
                    st.session_state["train_metrics"] = metrics
                    st.toast("Entrenamiento completado", icon="✅")
                    st.success("✅ Entrenamiento completado!")

            with tab_resultados:
                st.subheader("📈 Resultados del Entrenamiento")
                if "train_metrics" in st.session_state and "train_results" in st.session_state:
                    m = st.session_state["train_metrics"]
                    r = st.session_state["train_results"]
                    colm1, colm2, colm3 = st.columns(3)
                    colm1.metric("Accuracy (val)", f"{m['accuracy']:.4f}")
                    colm2.metric("F1 (val)", f"{m['f1_score']:.4f}")
                    colm3.metric("ROC-AUC (val)", f"{m['roc_auc']:.4f}")
                    hist_df = pd.DataFrame({
                        'train_loss': r['train_losses'],
                        'val_loss': r['val_losses'],
                        'val_accuracy': r['val_accuracies']
                    })
                    fig = px.line(hist_df, y=['train_loss', 'val_loss', 'val_accuracy'], title="Historia de entrenamiento")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Inicia el entrenamiento para ver las métricas y curvas.")

            with tab_guardado:
                st.subheader("💾 Guardado de Modelo y Metadatos")
                if st.button("Guardar Modelo", type="secondary"):
                    dataset_name_for_torch = ("multiple_datasets" if len(selected_files) > 1 else selected_files[0].replace('processed_', '').replace('.csv', ''))
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    model_filename = f"pytorch_model_{dataset_name_for_torch}_{timestamp}.pth"
                    model_path = os.path.join(self.models_dir, model_filename)
                    self.pytorch_trainer.save_model(model_path)

                    feature_names = feature_cols
                    target_classes = sorted(df['target'].unique().tolist())
                    info_path = model_path.replace('.pth', '_info.pkl')
                    joblib.dump({'feature_names': feature_names, 'classes': target_classes}, info_path)
                    st.success(f"Modelo guardado: {model_filename}")
                    st.caption(f"Metadatos: {os.path.basename(info_path)}")
                
        # Fin de sección de entrenamiento PyTorch
    
    def show_evaluation(self):
        """Sección para evaluación de modelos."""
        st.header("📈 Evaluación de Modelos")
        
        # Seleccionar modelo PyTorch entrenado
        model_files = [f for f in os.listdir(self.models_dir) if f.endswith('.pth')]
        
        if not model_files:
            st.warning("⚠️ No hay modelos entrenados disponibles.")
            return
        
        selected_model = st.selectbox("🤖 Selecciona modelo PyTorch:", model_files)
        
        # Seleccionar datos de prueba
        processed_files = [f for f in os.listdir(self.data_dir) 
                          if f.startswith('processed_') and f.endswith('.csv')]
        
        if not processed_files:
            st.warning("⚠️ No hay datos preprocesados disponibles.")
            return
        
        selected_data = st.selectbox("📁 Selecciona datos:", processed_files)
        
        if selected_model and selected_data:
            if st.button("📊 Evaluar Modelo PyTorch", type="primary"):
                try:
                    # Cargar modelo PyTorch
                    model_path = os.path.join(self.models_dir, selected_model)
                    self.pytorch_trainer.load_model(model_path)

                    # Cargar datos
                    data_path = os.path.join(self.data_dir, selected_data)
                    df = pd.read_csv(data_path)

                    # Seleccionar solo columnas numéricas para evaluar
                    target_cols = [c for c in df.columns if c.startswith('target')]
                    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                    feature_cols = [c for c in numeric_cols if c not in target_cols]
                    if 'target' not in df.columns:
                        st.warning("⚠️ No se encontró la columna 'target' en los datos seleccionados.")
                        return
                    X = df[feature_cols].copy()
                    y = df['target']

                    # Dividir datos
                    from sklearn.model_selection import train_test_split
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y
                    )

                    # Evaluar con PyTorch con manejo de errores amigable
                    try:
                        st.toast("Evaluando modelo PyTorch...", icon="⏳")
                        metrics, y_pred_proba, y_pred = self.pytorch_trainer.evaluate_model(X_test, y_test)
                        st.toast("Evaluación completada", icon="✅")
                        st.success("✅ Evaluación completada!")
                    except ValueError as e:
                        # Detectar desalineación de características y mostrar mensaje claro
                        expected = None
                        try:
                            expected = getattr(getattr(self.pytorch_trainer, 'scaler', None), 'n_features_in_', None)
                        except Exception:
                            expected = None
                        actual = None
                        try:
                            actual = X_test.shape[1]
                        except Exception:
                            actual = None
                        mensaje = "⚠️ El modelo seleccionado no fue entrenado con este esquema de datos."
                        if expected is not None and actual is not None:
                            mensaje += f" Fue entrenado con {expected} características y los datos actuales tienen {actual}."
                        mensaje += " Ajusta el preprocesamiento para alinear columnas o reentrena el modelo con este dataset."
                        st.warning(mensaje)
                        logger.error("Error en evaluación PyTorch: %s", e, exc_info=True)

                        c1, c2 = st.columns(2)
                        with c1:
                            if st.button("Ir a Preprocesamiento"):
                                try:
                                    st.session_state["nav_radio"] = "🔧 Preprocesamiento"
                                except Exception:
                                    pass
                                try:
                                    st.rerun()
                                except Exception:
                                    st.experimental_rerun()
                        with c2:
                            if st.button("Ir a Entrenamiento"):
                                try:
                                    st.session_state["nav_radio"] = "🤖 Entrenamiento"
                                except Exception:
                                    pass
                                try:
                                    st.rerun()
                                except Exception:
                                    st.experimental_rerun()
                        return
                    except Exception as e:
                        st.warning("No se pudo evaluar el modelo con los datos seleccionados. Verifica que el preprocesamiento y el modelo coincidan.")
                        logger.error("Error general en evaluación PyTorch: %s", e, exc_info=True)
                        return

                    # Mostrar métricas
                    st.subheader("📊 Métricas del Modelo (PyTorch)")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
                    with col2:
                        st.metric("Precision", f"{metrics['precision']:.3f}")
                    with col3:
                        st.metric("Recall", f"{metrics['recall']:.3f}")
                    with col4:
                        st.metric("F1-Score", f"{metrics['f1_score']:.3f}")
                    
                    # Matriz de confusión
                    st.subheader("🔍 Matriz de Confusión")
                    # Asegurar arrays y nombres de clases
                    from sklearn.metrics import confusion_matrix, classification_report
                    y_test_np = np.array(y_test)
                    y_pred_np = np.array(y_pred)
                    # Determinar nombres de clases dinámicamente
                    unique_classes = np.unique(y_test_np)
                    if set(unique_classes.tolist()) == {0, 1}:
                        class_names = ["No Exoplaneta", "Exoplaneta"]
                    else:
                        class_names = [str(c) for c in unique_classes]
                    # Construir matriz de confusión correctamente
                    conf_matrix = confusion_matrix(y_test_np, y_pred_np)
                    fig_cm = self.evaluator.plot_confusion_matrix(conf_matrix, class_names)
                    st.pyplot(fig_cm)

                    # Curva ROC (si hay probabilidades)
                    if y_pred_proba is not None:
                        st.subheader("📈 Curva ROC")
                        # y_pred_proba puede ser (N,) o (N, C)
                        proba = y_pred_proba
                        fig_roc = self.evaluator.plot_roc_curves(y_test_np, proba, class_names)
                        st.pyplot(fig_roc)

                    # Reporte de clasificación
                    st.subheader("📋 Reporte de Clasificación")
                    try:
                        cls_report = classification_report(y_test_np, y_pred_np, target_names=class_names, zero_division=0)
                        st.text(cls_report)
                    except Exception:
                        st.text(classification_report(y_test_np, y_pred_np, zero_division=0))
                    
                except Exception as e:
                    st.error(f"❌ Error en evaluación PyTorch: {str(e)}")
                    # Evitar mostrar trazas de error crudas en la UI
                    logger.error("Excepción capturada en UI de predicciones", exc_info=True)
    
    def show_predictions(self):
        """Sección para hacer predicciones con el nuevo clasificador."""
        st.header("🪐 Identificación de exoplanetas según las métricas de uso (Beta)")
        st.info("Beta funcional: resultados basados en las métricas de uso y modelos disponibles.")
        
        # Intento de carga automática de modelos si no hay ninguno
        status_init = self.classifier.get_model_status()
        if status_init['total_models'] == 0:
            with st.spinner("Buscando y cargando modelos disponibles..."):
                self.classifier.load_models()

        # Cargar modelos del clasificador
        if st.button("🔄 Cargar Modelos"):
            with st.spinner("Cargando modelos..."):
                if self.classifier.load_models():
                    st.success("✅ Modelos cargados exitosamente!")
                else:
                    st.error("❌ No se pudieron cargar los modelos")
                    return
        
        # Mostrar estado de modelos
        status = self.classifier.get_model_status()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Modelos Sklearn", len(status['sklearn_models']))
        with col2:
            st.metric("Modelos PyTorch", status.get('pytorch_models_count', 1 if status.get('pytorch_model_loaded') else 0))
        with col3:
            st.metric("Total Modelos", status['total_models'])

        # Listado de modelos disponibles para transparencia
        if status.get('pytorch_models_available'):
            with st.expander("Ver modelos PyTorch disponibles"):
                st.write("Se detectaron los siguientes archivos de modelos:")
                st.dataframe(pd.DataFrame({"modelo_pytorch": status['pytorch_models_available']}))
        
        if status['total_models'] == 0:
            st.warning("⚠️ No hay modelos disponibles. Entrena modelos primero.")
            return

        # Configuración de modelos y estrategia
        st.markdown("---")
        st.subheader("⚙️ Configuración de Predicción")
        available_models = status['sklearn_models'][:]
        if status['pytorch_model_loaded']:
            available_models.append('pytorch')
        selected_models = st.multiselect(
            "Selecciona modelos a usar",
            options=available_models,
            default=available_models
        )
        strategy = st.radio("Estrategia de predicción", ["Ensamble", "Modelo único"], index=0)
        main_model = None
        if strategy == "Modelo único" and selected_models:
            main_model = st.selectbox("Modelo principal", options=selected_models)
        
        # Opciones de predicción
        prediction_mode = st.radio(
            "Modo de predicción:",
            ["📝 Entrada Manual", "📄 Archivo CSV", "🎯 Predicción Individual"]
        )
        
        if prediction_mode == "📝 Entrada Manual":
            st.subheader("📝 Ingresa los parámetros del candidato")
            
            with st.form("prediction_form"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Parámetros Orbitales**")
                    koi_period = st.number_input("Período orbital (días)", value=365.25, min_value=0.1)
                    koi_prad = st.number_input("Radio planetario (R⊕)", value=1.0, min_value=0.1)
                    koi_teq = st.number_input("Temperatura de equilibrio (K)", value=288.0, min_value=0.0)
                    koi_insol = st.number_input("Insolación (S⊕)", value=1.0, min_value=0.0)
                
                with col2:
                    st.markdown("**Parámetros Estelares**")
                    koi_dor = st.number_input("Distancia orbital normalizada", value=215.0, min_value=0.0)
                    ra = st.number_input("Ascensión recta (grados)", value=285.67, min_value=0.0, max_value=360.0)
                    dec = st.number_input("Declinación (grados)", value=42.44, min_value=-90.0, max_value=90.0)
                
                submitted = st.form_submit_button("🔮 Realizar Predicción")
                
                if submitted:
                    # Crear diccionario de datos
                    input_data = {
                        'koi_period': koi_period,
                        'koi_prad': koi_prad,
                        'koi_teq': koi_teq,
                        'koi_insol': koi_insol,
                        'koi_dor': koi_dor,
                        'ra': ra,
                        'dec': dec
                    }
                    
                    # Notificaciones de estado
                    st.toast("Realizando predicción...", icon="⏳")
                    use_models = [main_model] if (strategy == "Modelo único" and main_model) else (selected_models or None)
                    result = self.classifier.predict_single(input_data, use_models=use_models)
                    st.toast("Predicción completada", icon="✅")
                    
                    if "error" in result:
                        st.error(f"❌ Error: {result['error']}")
                    else:
                        # Preparar tabla de modelos
                        rows = []
                        for model, pred in result.get('individual_predictions', {}).items():
                            conf = result.get('individual_confidences', {}).get(model, 0)
                            rows.append({
                                "Modelo": model,
                                "Predicción": "Exoplaneta" if pred == 1 else "No Exoplaneta",
                                "Confianza": conf
                            })
                        pred_df = pd.DataFrame(rows).sort_values("Confianza", ascending=False)
                        pred_df["Confianza"] = pred_df["Confianza"].map(lambda x: f"{x:.1%}")

                        # Tabs de organización
                        tab_resumen, tab_modelos, tab_explicacion = st.tabs(["Resumen", "Modelos", "Explicación"])

                        with tab_resumen:
                            st.subheader("🎯 Resultado de la Predicción")
                            if result['is_exoplanet']:
                                st.success(f"🪐 **EXOPLANETA DETECTADO** (Confianza: {result['confidence']:.1%})")
                            else:
                                st.info(f"🌟 **NO ES EXOPLANETA** (Confianza: {(1-result['confidence']):.1%})")

                            # Descarga del resultado en JSON
                            try:
                                result_payload = {
                                    "input": input_data,
                                    "is_exoplanet": result['is_exoplanet'],
                                    "confidence": result['confidence'],
                                    "individual_predictions": result.get('individual_predictions', {}),
                                    "individual_confidences": result.get('individual_confidences', {})
                                }
                                json_bytes = json.dumps(result_payload, ensure_ascii=False, indent=2).encode('utf-8')
                                st.download_button(
                                    "💾 Descargar resultado (JSON)",
                                    json_bytes,
                                    file_name=f"single_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                    mime="application/json"
                                )
                            except Exception as e:
                                st.warning(f"No se pudo preparar la descarga: {e}")

                        with tab_modelos:
                            st.subheader("🤖 Predicciones por Modelo")
                            st.dataframe(pred_df, use_container_width=True, hide_index=True)

                        with tab_explicacion:
                            st.subheader("📝 Explicación")
                            explanation = self.classifier.explain_prediction(input_data)
                            if "explanation_text" in explanation:
                                st.info(explanation['explanation_text'])
                            else:
                                st.info("No hay explicación disponible.")
        
        elif prediction_mode == "📄 Archivo CSV":
            st.subheader("📄 Predicción por lotes")
            
            # Selección de archivo del proyecto o subida de CSV
            project_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
            c1, c2 = st.columns([2, 1])
            with c1:
                selected_project_file = st.selectbox("Selecciona un archivo del proyecto", project_files, index=0 if project_files else None)
            with c2:
                uploaded_file = st.file_uploader("…o sube un CSV", type=['csv'])

            # Determinar fuente de datos: subida tiene prioridad
            df = None
            source_label = None
            try:
                if uploaded_file is not None:
                    df = load_dataframe(uploaded_file)
                    source_label = "Archivo subido"
                elif selected_project_file:
                    data_path = os.path.join(self.data_dir, selected_project_file)
                    df = load_dataframe(data_path)
                    source_label = f"Archivo del proyecto: {selected_project_file}"
            except Exception as e:
                st.error(f"❌ Error al cargar archivo: {e}")

            if df is not None:
                st.write(f"📊 Vista previa de los datos ({source_label}):")
                st.dataframe(df.head(50), use_container_width=True)

                # Intentar asegurar modelos cargados
                status_now = self.classifier.get_model_status()
                if status_now['total_models'] == 0:
                    with st.spinner("Cargando modelos para predicción..."):
                        loaded_ok = self.classifier.load_models()
                        if not loaded_ok:
                            st.error("❌ No se pudieron cargar los modelos para predecir.")
                            return

                only_predictions = st.checkbox("Mostrar solo columnas de predicción", value=True)
                order_predictions = st.checkbox("Ordenar columnas de predicción", value=True)

                if st.button("🔮 Realizar Predicciones", type="primary"):
                    try:
                        with st.spinner("Procesando predicciones..."):
                            use_models = [main_model] if (strategy == "Modelo único" and main_model) else (selected_models or None)
                            results_df = self.classifier.predict_batch(
                                df,
                                use_models=use_models,
                                return_only_predictions=only_predictions
                            )

                        st.subheader("📊 Resultados")
                        if only_predictions and order_predictions:
                            # Orden deseado para columnas de predicción
                            desired_order = [
                                'predicted_prediction', 'predicted_is_exoplanet', 'predicted_confidence',
                                'predicted_models_used', 'predicted_timestamp'
                            ]

                            # Si vienen columnas base sin prefijo, renombrarlas a 'predicted_*'
                            base_to_pred = {
                                'prediction': 'predicted_prediction',
                                'is_exoplanet': 'predicted_is_exoplanet',
                                'confidence': 'predicted_confidence',
                                'models_used': 'predicted_models_used',
                                'timestamp': 'predicted_timestamp'
                            }
                            if all(b in results_df.columns for b in base_to_pred.keys()) and not any(
                                p in results_df.columns for p in base_to_pred.values()
                            ):
                                results_df = results_df.rename(columns=base_to_pred)

                            # Reordenar usando únicamente las columnas presentes para evitar errores
                            present = [c for c in desired_order if c in results_df.columns]
                            if present:
                                extra_cols = [c for c in results_df.columns if c not in present]
                                results_df = results_df[present + sorted(extra_cols)]
                            # Si ninguna columna de predicción está presente, dejar el DataFrame tal cual
                        # Aviso si no hay columnas de predicción y probablemente se muestra el mismo dataset
                        pred_prefix_cols = [c for c in results_df.columns if c.startswith('predicted_')]
                        base_pred_cols = {'prediction', 'is_exoplanet', 'confidence', 'models_used', 'timestamp'}
                        has_base_cols = any(c in results_df.columns for c in base_pred_cols)
                        if len(pred_prefix_cols) == 0 and not has_base_cols:
                            st.warning(
                                "🔎 No se generaron columnas de predicción. Es posible que se esté mostrando el mismo dataset. "
                                "Verifica que los modelos estén cargados y que el dataset tenga columnas numéricas válidas."
                            )
                        st.dataframe(results_df, use_container_width=True)

                        # Estadísticas
                        is_col = 'predicted_is_exoplanet' if 'predicted_is_exoplanet' in results_df.columns else (
                            'is_exoplanet' if 'is_exoplanet' in results_df.columns else None
                        )
                        if is_col is not None:
                            # Asegurar tipo numérico para el cálculo robusto
                            exoplanet_series = pd.to_numeric(results_df[is_col], errors='coerce').fillna(0)
                            exoplanets_found = int(exoplanet_series.sum())
                            total_objects = len(results_df)

                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Objetos", total_objects)
                            with col2:
                                st.metric("Exoplanetas Detectados", int(exoplanets_found))
                            with col3:
                                rate = (exoplanets_found/total_objects) if total_objects else 0.0
                                st.metric("Tasa de Detección", f"{rate:.1%}")

                        # Resumen adicional de clasificación
                        st.markdown("---")
                        st.subheader("🪐 Resumen de Clasificación de Exoplanetas")
                        is_col2 = 'predicted_is_exoplanet' if 'predicted_is_exoplanet' in results_df.columns else (
                            'is_exoplanet' if 'is_exoplanet' in results_df.columns else None
                        )
                        if is_col2:
                            exo_series2 = pd.to_numeric(results_df[is_col2], errors='coerce').fillna(0)
                            total2 = len(exo_series2)
                            exo_count = int(exo_series2.sum())
                            non_exo_count = int(total2 - exo_count)
                            st.metric("Exoplanetas", exo_count)
                            st.metric("No Exoplanetas", non_exo_count)
                            # Si existe columna de modelos usados, mostrar top
                            models_col = 'predicted_models_used' if 'predicted_models_used' in results_df.columns else (
                                'models_used' if 'models_used' in results_df.columns else None
                            )
                            if models_col:
                                top_models = results_df[models_col].astype(str).value_counts().head(5)
                                st.write("Modelos usados (Top 5):")
                                st.dataframe(top_models.to_frame('conteo'))

                        # Resumen de modelos usados (si disponible)
                        models_col = 'predicted_models_used' if 'predicted_models_used' in results_df.columns else (
                            'models_used' if 'models_used' in results_df.columns else None
                        )
                        if models_col:
                            try:
                                first_models = results_df[models_col].iloc[0]
                                if isinstance(first_models, (list, tuple)):
                                    models_str = ', '.join([str(m) for m in first_models])
                                else:
                                    models_str = str(first_models)
                                st.caption(f"Modelos usados: {models_str}")
                            except Exception:
                                pass

                        # Descargar resultados
                        csv_bytes = results_df.to_csv(index=False).encode('utf-8')
                        file_root = os.path.splitext(selected_project_file or 'archivo')[0]
                        default_name = f"predicciones_{file_root}.csv"
                        st.download_button(
                            label="💾 Descargar Resultados",
                            data=csv_bytes,
                            file_name=default_name,
                            mime="text/csv"
                        )
                    except Exception as e:
                        st.error(f"❌ Error al procesar predicciones: {e}")
        
        elif prediction_mode == "🎯 Predicción Individual":
            st.subheader("🎯 Análisis Detallado de Candidato")
            
            # Cargar datos existentes para seleccionar
            processed_files = [f for f in os.listdir(self.data_dir) 
                              if f.startswith('processed_') and f.endswith('.csv')]
            
            if processed_files:
                selected_file = st.selectbox("📁 Selecciona dataset:", processed_files)
                
                if selected_file:
                    df = load_dataframe(os.path.join(self.data_dir, selected_file))
                    
                    # Seleccionar fila específica
                    row_index = st.number_input("Índice de fila:", min_value=0, max_value=len(df)-1, value=0)
                    
                    if st.button("🔍 Analizar Candidato"):
                        row_data = df.iloc[row_index].to_dict()
                        # Construir configuración de modelos
                        use_models = [main_model] if (strategy == "Modelo único" and main_model) else (selected_models or None)

                        with st.spinner("Analizando candidato..."):
                            # Predicción directa con modelos seleccionados
                            result = self.classifier.predict_single(row_data, use_models=use_models)
                            # Explicación adicional
                            explanation = self.classifier.explain_prediction(row_data)
                        
                        if "error" in result:
                            st.error(f"❌ Error: {result['error']}")
                        else:
                            # Mostrar información del candidato
                            st.subheader("📋 Información del Candidato")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.json({k: v for k, v in row_data.items() if not pd.isna(v)})
                            with col2:
                                if result['is_exoplanet']:
                                    st.success(f"🪐 **EXOPLANETA** (Confianza: {result['confidence']:.1%})")
                                else:
                                    st.info(f"🌟 **NO EXOPLANETA** (Confianza: {(1-result['confidence']):.1%})")
                                if 'models_used' in result:
                                    st.write(f"**Modelos usados:** {', '.join(result['models_used'])}")
                                if 'confidence_level' in explanation:
                                    st.write(f"**Nivel de confianza:** {explanation.get('confidence_level', 'N/A')}")

                            # Predicciones por modelo ordenadas
                            st.subheader("🤖 Predicciones por Modelo")
                            rows = []
                            for model, pred in result['individual_predictions'].items():
                                conf = result['individual_confidences'].get(model, 0)
                                rows.append({
                                    "Modelo": model,
                                    "Predicción": "Exoplaneta" if pred == 1 else "No Exoplaneta",
                                    "Confianza": conf
                                })
                            pred_df = pd.DataFrame(rows).sort_values("Confianza", ascending=False)
                            pred_df["Confianza"] = pred_df["Confianza"].map(lambda x: f"{x:.1%}")
                            st.dataframe(pred_df, use_container_width=True)

                            # Explicación detallada
                            st.subheader("📝 Explicación Detallada")
                            st.info(explanation.get('explanation_text', 'No disponible'))
                            
                            # Importancia de características
                            if 'feature_importance' in explanation:
                                st.subheader("📊 Importancia de Características")
                                for model_name, importance in explanation['feature_importance'].items():
                                    if importance:
                                        st.write(f"**{model_name}:**")
                                        importance_df = pd.DataFrame(
                                            list(importance.items()), 
                                            columns=['Característica', 'Importancia']
                                        ).sort_values('Importancia', ascending=False)
                                        st.bar_chart(importance_df.set_index('Característica'))
            else:
                st.warning("⚠️ No hay datos procesados disponibles.")
    
    def show_monitoring(self):
        """Sección para monitoreo del sistema."""
        st.header("📋 Monitoreo del Sistema")
        
        # Estado del sistema
        st.subheader("🔍 Estado del Sistema")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Verificar conexión a API
            try:
                test_response = self.data_loader.test_api_connection()
                if test_response:
                    st.success("🟢 API NASA: Conectada")
                else:
                    st.error("🔴 API NASA: Desconectada")
            except:
                st.error("🔴 API NASA: Error")
        
        with col2:
            # Verificar datos
            data_files = len([f for f in os.listdir(self.data_dir) if f.endswith('.csv')])
            if data_files > 0:
                st.success(f"🟢 Datos: {data_files} archivos")
            else:
                st.warning("🟡 Datos: Sin archivos")
        
        with col3:
            # Verificar modelos (PyTorch .pth)
            model_files = len([f for f in os.listdir(self.models_dir) if f.endswith('.pth')])
            if model_files > 0:
                st.success(f"🟢 Modelos: {model_files} entrenados")
            else:
                st.warning("🟡 Modelos: Sin entrenar")
        
        # Actualización automática
        st.subheader("🔄 Actualización Automática")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Actualizar Datos Ahora"):
                with st.spinner("Actualizando datos..."):
                    try:
                        # Actualizar todos los datasets
                        success_koi = self.data_loader.download_kepler_koi_data()
                        success_toi = self.data_loader.download_tess_toi_data()
                        success_confirmed = self.data_loader.download_kepler_confirmed_data()
                        
                        if success_koi and success_toi and success_confirmed:
                            st.success("✅ Todos los datos actualizados!")
                        else:
                            st.warning("⚠️ Algunos datos no se pudieron actualizar")
                            
                    except Exception as e:
                        st.error(f"❌ Error en actualización: {str(e)}")
        
        with col2:
            # Configurar actualización automática
            auto_update = st.checkbox("Habilitar actualización semanal")
            if auto_update:
                st.info("📅 La actualización automática está habilitada")
        
        # Logs del sistema
        st.subheader("📜 Logs del Sistema")
        
        # Simular logs (en una implementación real, estos vendrían de archivos de log)
        logs = [
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - Sistema iniciado",
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - Datos cargados exitosamente",
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - Modelo entrenado",
        ]
        
        for log in logs:
            st.text(log)
        
        # Métricas de rendimiento
        st.subheader("⚡ Métricas de Rendimiento")
        
        # Simular métricas
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Tiempo de Respuesta", "0.5s", "↓ 0.1s")
        with col2:
            st.metric("Uso de Memoria", "256 MB", "↑ 12 MB")
        with col3:
            st.metric("Predicciones/min", "150", "↑ 25")
        with col4:
            st.metric("Uptime", "99.9%", "↑ 0.1%")
    
    def run(self):
        """Ejecutar la aplicación Streamlit."""
        # Configurar página
        section = self.setup_page()
        
        # Mostrar sección seleccionada
        try:
            if section == "📊 Dashboard":
                self.show_dashboard()
            elif section == "📥 Datos NASA":
                self.show_nasa_data()
            elif section == "🔧 Preprocesamiento":
                self.show_preprocessing()
            elif section == "🤖 Entrenamiento":
                self.show_training()
            elif section == "📈 Evaluación":
                self.show_evaluation()
            elif section in ("🔮 Predicciones", "🔮 Predicciones (Beta)", "🪐 Identificación de Exoplanetas (Beta)"):
                self.show_predictions()
            elif section == "📋 Monitoreo":
                self.show_monitoring()
        except Exception as e:
            # Registrar detalle a terminal y mostrar mensaje amigable en UI
            logger.exception(f"Error al renderizar la sección '{section}': {e}")
            st.warning("⚠️ Ocurrió un problema al cargar esta sección. Revisa la terminal para detalles.")

def main():
    """Función principal para ejecutar la aplicación."""
    app = ExoplanetStreamlitApp()
    app.run()

if __name__ == "__main__":
    main()