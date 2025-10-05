import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

class ExoplanetVisualizer:
    """Clase para crear visualizaciones de exoplanetas"""
    
    def __init__(self):
        self.colors = {
            'exoplanet': '#FF6B6B',      # Rojo para exoplanetas
            'non_exoplanet': '#4ECDC4',  # Verde azulado para no exoplanetas
            'background': '#2E3440',     # Fondo oscuro
            'text': '#ECEFF4'            # Texto claro
        }
    
    def plot_exoplanet_distribution(self, df, target_col='target'):
        """Gráfico de distribución de exoplanetas vs no exoplanetas (robusto y estilizado)"""
        
        series = df[target_col]
        # Máscara robusta para clase positiva
        if series.dtype.kind in 'biufc':
            mask_pos = (series.astype(float) >= 0.5)
        else:
            mask_pos = series.astype(str).str.lower().isin(['confirmed', 'candidate', 'exoplanet', '1', 'true'])
        pos = int(mask_pos.sum())
        neg = int(len(series) - pos)
        labels = ['No Exoplaneta', 'Exoplaneta']
        values = [neg, pos]
        
        # Crear gráfico de dona con anotación central
        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=0.5,
            marker=dict(colors=[self.colors['non_exoplanet'], self.colors['exoplanet']]),
            textinfo='label+percent+value',
            textfont_size=14,
            sort=False
        )])
        
        fig.update_layout(
            title={
                'text': '🌍 Distribución de Candidatos a Exoplanetas',
                'x': 0.5,
                'font': {'size': 20, 'color': self.colors['text']}
            },
            annotations=[dict(text=f"Total: {len(series)}", x=0.5, y=0.5, font_size=14, showarrow=False, font_color=self.colors['text'])],
            paper_bgcolor=self.colors['background'],
            plot_bgcolor=self.colors['background'],
            font={'color': self.colors['text']},
            height=500
        )
        
        return fig
    
    def plot_feature_importance(self, feature_names, importances, top_n=15):
        """Gráfico de importancia de características"""
        
        # Ordenar por importancia
        indices = np.argsort(importances)[::-1][:top_n]
        sorted_features = [feature_names[i] for i in indices]
        sorted_importances = [importances[i] for i in indices]
        
        # Crear gráfico de barras horizontal
        fig = go.Figure(data=[go.Bar(
            x=sorted_importances,
            y=sorted_features,
            orientation='h',
            marker_color=self.colors['exoplanet'],
            text=[f'{imp:.3f}' for imp in sorted_importances],
            textposition='auto'
        )])
        
        fig.update_layout(
            title={
                'text': '📊 Importancia de Características para Detección',
                'x': 0.5,
                'font': {'size': 18, 'color': self.colors['text']}
            },
            xaxis_title='Importancia',
            yaxis_title='Características',
            paper_bgcolor=self.colors['background'],
            plot_bgcolor=self.colors['background'],
            font={'color': self.colors['text']},
            height=600,
            margin={'l': 200}
        )
        
        return fig
    
    def plot_pca_visualization(self, X, y, n_components=2):
        """Visualización PCA de los datos"""
        
        # Aplicar PCA
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X)
        
        # Crear DataFrame para plotly
        df_pca = pd.DataFrame({
            'PC1': X_pca[:, 0],
            'PC2': X_pca[:, 1],
            'Clase': ['Exoplaneta' if label == 1 else 'No Exoplaneta' for label in y]
        })
        
        # Crear scatter plot
        fig = px.scatter(
            df_pca, x='PC1', y='PC2', color='Clase',
            color_discrete_map={
                'Exoplaneta': self.colors['exoplanet'],
                'No Exoplaneta': self.colors['non_exoplanet']
            },
            title='🔬 Análisis de Componentes Principales (PCA)',
            labels={'PC1': f'PC1 ({pca.explained_variance_ratio_[0]:.1%} varianza)',
                   'PC2': f'PC2 ({pca.explained_variance_ratio_[1]:.1%} varianza)'}
        )
        
        fig.update_layout(
            paper_bgcolor=self.colors['background'],
            plot_bgcolor=self.colors['background'],
            font={'color': self.colors['text']},
            title={'x': 0.5, 'font': {'size': 18}},
            height=600
        )
        
        return fig, pca.explained_variance_ratio_
    
    def plot_model_comparison(self, model_results):
        """Comparación de rendimiento de modelos"""
        
        models = []
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for model_name, results in model_results.items():
            if 'metrics' in results:
                metrics = results['metrics']
                models.append(model_name.replace('_', ' ').title())
                accuracies.append(metrics.get('accuracy', 0))
                precisions.append(metrics.get('precision', 0))
                recalls.append(metrics.get('recall', 0))
                f1_scores.append(metrics.get('f1_score', 0))
        
        # Crear gráfico de barras agrupadas
        fig = go.Figure()
        
        fig.add_trace(go.Bar(name='Accuracy', x=models, y=accuracies, marker_color='#FF9999'))
        fig.add_trace(go.Bar(name='Precision', x=models, y=precisions, marker_color='#66B2FF'))
        fig.add_trace(go.Bar(name='Recall', x=models, y=recalls, marker_color='#99FF99'))
        fig.add_trace(go.Bar(name='F1-Score', x=models, y=f1_scores, marker_color='#FFB366'))
        
        fig.update_layout(
            title={
                'text': '🏆 Comparación de Rendimiento de Modelos',
                'x': 0.5,
                'font': {'size': 18, 'color': self.colors['text']}
            },
            xaxis_title='Modelos',
            yaxis_title='Puntuación',
            barmode='group',
            paper_bgcolor=self.colors['background'],
            plot_bgcolor=self.colors['background'],
            font={'color': self.colors['text']},
            height=500,
            yaxis={'range': [0, 1]}
        )
        
        return fig
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Matriz de confusión"""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['No Exoplaneta', 'Exoplaneta'],
            y=['No Exoplaneta', 'Exoplaneta'],
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={'size': 16},
            showscale=True
        ))
        
        fig.update_layout(
            title={
                'text': f'🎯 Matriz de Confusión - {model_name}',
                'x': 0.5,
                'font': {'size': 18, 'color': self.colors['text']}
            },
            xaxis_title='Predicción',
            yaxis_title='Valor Real',
            paper_bgcolor=self.colors['background'],
            plot_bgcolor=self.colors['background'],
            font={'color': self.colors['text']},
            height=500
        )
        
        return fig
    
    def plot_learning_curves(self, training_history, model_name):
        """Curvas de aprendizaje para modelos de deep learning"""
        
        if 'train_losses' not in training_history:
            return None
        
        epochs = list(range(1, len(training_history['train_losses']) + 1))
        
        # Crear subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Pérdida durante Entrenamiento', 'Accuracy de Validación'),
            specs=[[{'secondary_y': False}, {'secondary_y': False}]]
        )
        
        # Gráfico de pérdida
        fig.add_trace(
            go.Scatter(x=epochs, y=training_history['train_losses'], 
                      name='Entrenamiento', line=dict(color=self.colors['exoplanet'])),
            row=1, col=1
        )
        
        if 'val_losses' in training_history:
            fig.add_trace(
                go.Scatter(x=epochs, y=training_history['val_losses'], 
                          name='Validación', line=dict(color=self.colors['non_exoplanet'])),
                row=1, col=1
            )
        
        # Gráfico de accuracy
        if 'val_accuracies' in training_history:
            fig.add_trace(
                go.Scatter(x=epochs, y=training_history['val_accuracies'], 
                          name='Accuracy Val.', line=dict(color='#FFB366')),
                row=1, col=2
            )
        
        fig.update_layout(
            title={
                'text': f'📈 Curvas de Aprendizaje - {model_name}',
                'x': 0.5,
                'font': {'size': 18, 'color': self.colors['text']}
            },
            paper_bgcolor=self.colors['background'],
            plot_bgcolor=self.colors['background'],
            font={'color': self.colors['text']},
            height=500
        )
        
        fig.update_xaxes(title_text='Épocas', row=1, col=1)
        fig.update_xaxes(title_text='Épocas', row=1, col=2)
        fig.update_yaxes(title_text='Pérdida', row=1, col=1)
        fig.update_yaxes(title_text='Accuracy', row=1, col=2)
        
        return fig
    
    def plot_prediction_confidence(self, predictions_proba, y_true):
        """Distribución de confianza en las predicciones"""
        
        df_conf = pd.DataFrame({
            'Confianza': predictions_proba,
            'Clase Real': ['Exoplaneta' if y == 1 else 'No Exoplaneta' for y in y_true]
        })
        
        fig = px.histogram(
            df_conf, x='Confianza', color='Clase Real',
            nbins=50, opacity=0.7,
            color_discrete_map={
                'Exoplaneta': self.colors['exoplanet'],
                'No Exoplaneta': self.colors['non_exoplanet']
            },
            title='🎲 Distribución de Confianza en Predicciones'
        )
        
        fig.update_layout(
            paper_bgcolor=self.colors['background'],
            plot_bgcolor=self.colors['background'],
            font={'color': self.colors['text']},
            title={'x': 0.5, 'font': {'size': 18}},
            height=500,
            xaxis_title='Confianza de Predicción',
            yaxis_title='Frecuencia'
        )
        
        return fig
    
    def create_summary_metrics_card(self, metrics):
        """Crear tarjetas de resumen de métricas"""
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="🎯 Accuracy",
                value=f"{metrics.get('accuracy', 0):.3f}",
                delta=f"{(metrics.get('accuracy', 0) - 0.5):.3f}"
            )
        
        with col2:
            st.metric(
                label="🔍 Precision",
                value=f"{metrics.get('precision', 0):.3f}",
                delta=f"{(metrics.get('precision', 0) - 0.5):.3f}"
            )
        
        with col3:
            st.metric(
                label="📊 Recall",
                value=f"{metrics.get('recall', 0):.3f}",
                delta=f"{(metrics.get('recall', 0) - 0.5):.3f}"
            )
        
        with col4:
            st.metric(
                label="⚖️ F1-Score",
                value=f"{metrics.get('f1_score', 0):.3f}",
                delta=f"{(metrics.get('f1_score', 0) - 0.5):.3f}"
            )

def create_exoplanet_dashboard(data_path, model_results=None):
    """Crear dashboard completo de exoplanetas"""
    
    st.set_page_config(
        page_title="🌌 Detección de Exoplanetas",
        page_icon="🪐",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # CSS personalizado
    st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }
    .stMetric {
        background-color: #262730;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #464853;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("🌌 Sistema de Detección de Exoplanetas")
    st.markdown("---")
    
    # Cargar datos
    try:
        df = pd.read_csv(data_path)
        visualizer = ExoplanetVisualizer()
        
        # Sidebar con información
        st.sidebar.header("📊 Información del Dataset")
        st.sidebar.metric("Total de Muestras", len(df))
        
        if 'target' in df.columns:
            exoplanets = df['target'].sum()
            non_exoplanets = len(df) - exoplanets
            st.sidebar.metric("Exoplanetas Confirmados", exoplanets)
            st.sidebar.metric("No Exoplanetas", non_exoplanets)
        
        # Tabs principales
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Análisis Exploratorio", "🤖 Modelos ML", "🔬 Análisis Avanzado", "🎯 Predicciones"])
        
        with tab1:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                if 'target' in df.columns:
                    fig_dist = visualizer.plot_exoplanet_distribution(df)
                    st.plotly_chart(fig_dist, use_container_width=True)
            
            with col2:
                st.subheader("📋 Estadísticas del Dataset")
                st.dataframe(df.describe(), use_container_width=True)
        
        with tab2:
            if model_results:
                st.subheader("🏆 Rendimiento de Modelos")
                
                # Métricas de resumen
                if 'pytorch' in model_results:
                    st.subheader("🚀 Modelo PyTorch")
                    pytorch_metrics = model_results['pytorch']['metrics']
                    visualizer.create_summary_metrics_card(pytorch_metrics)
                    
                    # Curvas de aprendizaje
                    if 'training_history' in model_results['pytorch']:
                        fig_learning = visualizer.plot_learning_curves(
                            model_results['pytorch']['training_history'], 
                            'PyTorch Neural Network'
                        )
                        if fig_learning:
                            st.plotly_chart(fig_learning, use_container_width=True)
                
                # Comparación de modelos
                fig_comparison = visualizer.plot_model_comparison(model_results)
                st.plotly_chart(fig_comparison, use_container_width=True)
            else:
                st.info("🔄 Los modelos aún se están entrenando. Actualiza la página cuando termine el entrenamiento.")
        
        with tab3:
            if 'target' in df.columns:
                st.subheader("🔬 Análisis de Componentes Principales")
                
                # Preparar datos para PCA
                feature_cols = [col for col in df.columns if col != 'target']
                X = df[feature_cols].fillna(0)
                y = df['target']
                
                # PCA
                fig_pca, variance_ratio = visualizer.plot_pca_visualization(X, y)
                st.plotly_chart(fig_pca, use_container_width=True)
                
                st.info(f"Los primeros 2 componentes explican {sum(variance_ratio):.1%} de la varianza total.")
        
        with tab4:
            st.subheader("🎯 Realizar Predicciones")
            st.info("Esta sección se activará cuando los modelos terminen de entrenarse.")
            
            # Aquí se puede agregar funcionalidad para hacer predicciones en tiempo real
    
    except Exception as e:
        st.error(f"Error al cargar los datos: {e}")
        st.info("Asegúrate de que el archivo de datos existe y está en el formato correcto.")

if __name__ == "__main__":
    # Ejemplo de uso
    data_path = "../data/processed_kepler_koi_data.csv"
    create_exoplanet_dashboard(data_path)