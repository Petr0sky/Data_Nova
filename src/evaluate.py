"""
Módulo de evaluación y métricas para modelos de detección de exoplanetas.
Incluye métricas detalladas, visualizaciones y análisis de rendimiento.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_curve, auc, precision_recall_curve,
    average_precision_score, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import logging
from typing import Dict, List, Tuple, Any, Optional
import os
import warnings

warnings.filterwarnings('ignore')

# Configuración de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuración de matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ExoplanetModelEvaluator:
    """
    Clase para evaluar modelos de detección de exoplanetas.
    """
    
    def __init__(self, output_dir: str = None):
        """
        Inicializa el evaluador de modelos.
        
        Args:
            output_dir (str): Directorio para guardar visualizaciones
        """
        if output_dir is None:
            self.output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
        else:
            self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.evaluation_results = {}
    
    def calculate_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               average: str = 'weighted') -> Dict[str, float]:
        """
        Calcula métricas básicas de clasificación.
        
        Args:
            y_true (np.ndarray): Etiquetas verdaderas
            y_pred (np.ndarray): Predicciones
            average (str): Tipo de promedio para métricas multiclase
            
        Returns:
            Dict[str, float]: Diccionario con métricas básicas
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
        }
        
        return metrics
    
    def calculate_multiclass_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   y_pred_proba: np.ndarray = None,
                                   class_names: List[str] = None) -> Dict[str, Any]:
        """
        Calcula métricas detalladas para clasificación multiclase.
        
        Args:
            y_true (np.ndarray): Etiquetas verdaderas
            y_pred (np.ndarray): Predicciones
            y_pred_proba (np.ndarray): Probabilidades de predicción
            class_names (List[str]): Nombres de las clases
            
        Returns:
            Dict[str, Any]: Métricas detalladas
        """
        # Métricas básicas
        basic_metrics = self.calculate_basic_metrics(y_true, y_pred)
        
        # Reporte de clasificación
        class_report = classification_report(
            y_true, y_pred, 
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )
        
        # Matriz de confusión
        conf_matrix = confusion_matrix(y_true, y_pred)
        
        results = {
            'basic_metrics': basic_metrics,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'class_names': class_names or [f'Class_{i}' for i in range(len(np.unique(y_true)))]
        }
        
        # Métricas ROC-AUC si hay probabilidades
        if y_pred_proba is not None:
            try:
                n_classes = len(np.unique(y_true))
                if n_classes == 2:
                    # Clasificación binaria
                    if y_pred_proba.ndim > 1:
                        y_pred_proba_binary = y_pred_proba[:, 1]
                    else:
                        y_pred_proba_binary = y_pred_proba
                    
                    roc_auc = roc_auc_score(y_true, y_pred_proba_binary)
                    results['roc_auc'] = roc_auc
                else:
                    # Clasificación multiclase
                    y_true_binarized = label_binarize(y_true, classes=range(n_classes))
                    roc_auc = roc_auc_score(y_true_binarized, y_pred_proba, multi_class='ovr', average='weighted')
                    results['roc_auc'] = roc_auc
            except Exception as e:
                logger.warning(f"No se pudo calcular ROC-AUC: {e}")
                results['roc_auc'] = None
        
        return results
    
    def plot_confusion_matrix(self, conf_matrix: np.ndarray, class_names: List[str],
                            title: str = "Matriz de Confusión", save_path: str = None) -> plt.Figure:
        """
        Visualiza la matriz de confusión.
        
        Args:
            conf_matrix (np.ndarray): Matriz de confusión
            class_names (List[str]): Nombres de las clases
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
            
        Returns:
            plt.Figure: Figura de matplotlib
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Normalizar matriz de confusión
        conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
        
        # Crear heatmap
        sns.heatmap(conf_matrix_norm, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=ax)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Predicción', fontsize=12)
        ax.set_ylabel('Valor Real', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Matriz de confusión guardada en: {save_path}")
        
        return fig
    
    def plot_roc_curves(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                       class_names: List[str], title: str = "Curvas ROC",
                       save_path: str = None) -> plt.Figure:
        """
        Visualiza las curvas ROC para clasificación multiclase.
        
        Args:
            y_true (np.ndarray): Etiquetas verdaderas
            y_pred_proba (np.ndarray): Probabilidades de predicción
            class_names (List[str]): Nombres de las clases
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
            
        Returns:
            plt.Figure: Figura de matplotlib
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        n_classes = len(class_names)
        
        if n_classes == 2:
            # Clasificación binaria
            if y_pred_proba.ndim > 1:
                y_pred_proba_binary = y_pred_proba[:, 1]
            else:
                y_pred_proba_binary = y_pred_proba
            
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba_binary)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        else:
            # Clasificación multiclase
            y_true_binarized = label_binarize(y_true, classes=range(n_classes))
            
            # Calcular ROC para cada clase
            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            
            for i in range(n_classes):
                fpr[i], tpr[i], _ = roc_curve(y_true_binarized[:, i], y_pred_proba[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
                ax.plot(fpr[i], tpr[i], linewidth=2,
                       label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
            
            # ROC promedio
            all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(n_classes):
                mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
            mean_tpr /= n_classes
            
            mean_auc = auc(all_fpr, mean_tpr)
            ax.plot(all_fpr, mean_tpr, 'k--', linewidth=2,
                   label=f'Promedio (AUC = {mean_auc:.2f})')
        
        # Línea diagonal
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Tasa de Falsos Positivos', fontsize=12)
        ax.set_ylabel('Tasa de Verdaderos Positivos', fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Curvas ROC guardadas en: {save_path}")
        
        return fig
    
    def plot_precision_recall_curves(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                                    class_names: List[str], title: str = "Curvas Precisión-Recall",
                                    save_path: str = None) -> plt.Figure:
        """
        Visualiza las curvas Precisión-Recall.
        
        Args:
            y_true (np.ndarray): Etiquetas verdaderas
            y_pred_proba (np.ndarray): Probabilidades de predicción
            class_names (List[str]): Nombres de las clases
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
            
        Returns:
            plt.Figure: Figura de matplotlib
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        n_classes = len(class_names)
        
        if n_classes == 2:
            # Clasificación binaria
            if y_pred_proba.ndim > 1:
                y_pred_proba_binary = y_pred_proba[:, 1]
            else:
                y_pred_proba_binary = y_pred_proba
            
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba_binary)
            avg_precision = average_precision_score(y_true, y_pred_proba_binary)
            
            ax.plot(recall, precision, linewidth=2, 
                   label=f'PR curve (AP = {avg_precision:.2f})')
        else:
            # Clasificación multiclase
            y_true_binarized = label_binarize(y_true, classes=range(n_classes))
            
            for i in range(n_classes):
                precision, recall, _ = precision_recall_curve(y_true_binarized[:, i], y_pred_proba[:, i])
                avg_precision = average_precision_score(y_true_binarized[:, i], y_pred_proba[:, i])
                
                ax.plot(recall, precision, linewidth=2,
                       label=f'{class_names[i]} (AP = {avg_precision:.2f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precisión', fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Curvas Precisión-Recall guardadas en: {save_path}")
        
        return fig
    
    def plot_model_comparison(self, results_dict: Dict[str, Dict], 
                            metric: str = 'f1_score',
                            title: str = "Comparación de Modelos",
                            save_path: str = None) -> plt.Figure:
        """
        Visualiza la comparación entre modelos.
        
        Args:
            results_dict (Dict[str, Dict]): Resultados de múltiples modelos
            metric (str): Métrica a comparar
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
            
        Returns:
            plt.Figure: Figura de matplotlib
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        models = []
        train_scores = []
        val_scores = []
        
        for model_name, results in results_dict.items():
            if 'basic_metrics' in results:
                models.append(model_name)
                train_scores.append(results['basic_metrics'].get(f'train_{metric}', 0))
                val_scores.append(results['basic_metrics'].get(f'val_{metric}', 0))
        
        x = np.arange(len(models))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, train_scores, width, label='Entrenamiento', alpha=0.8)
        bars2 = ax.bar(x + width/2, val_scores, width, label='Validación', alpha=0.8)
        
        ax.set_xlabel('Modelos', fontsize=12)
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Añadir valores en las barras
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=10)
        
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Comparación de modelos guardada en: {save_path}")
        
        return fig
    
    def evaluate_model(self, model_name: str, y_true: np.ndarray, y_pred: np.ndarray,
                      y_pred_proba: np.ndarray = None, class_names: List[str] = None,
                      create_plots: bool = True) -> Dict[str, Any]:
        """
        Evaluación completa de un modelo.
        
        Args:
            model_name (str): Nombre del modelo
            y_true (np.ndarray): Etiquetas verdaderas
            y_pred (np.ndarray): Predicciones
            y_pred_proba (np.ndarray): Probabilidades de predicción
            class_names (List[str]): Nombres de las clases
            create_plots (bool): Si crear visualizaciones
            
        Returns:
            Dict[str, Any]: Resultados completos de evaluación
        """
        logger.info(f"Evaluando modelo: {model_name}")
        
        # Calcular métricas
        results = self.calculate_multiclass_metrics(y_true, y_pred, y_pred_proba, class_names)
        
        if create_plots:
            # Crear visualizaciones
            plots_dir = os.path.join(self.output_dir, model_name)
            os.makedirs(plots_dir, exist_ok=True)
            
            # Matriz de confusión
            conf_matrix_path = os.path.join(plots_dir, f"{model_name}_confusion_matrix.png")
            self.plot_confusion_matrix(
                results['confusion_matrix'], 
                results['class_names'],
                title=f"Matriz de Confusión - {model_name}",
                save_path=conf_matrix_path
            )
            plt.close()
            
            # Curvas ROC y Precisión-Recall si hay probabilidades
            if y_pred_proba is not None:
                try:
                    roc_path = os.path.join(plots_dir, f"{model_name}_roc_curves.png")
                    self.plot_roc_curves(
                        y_true, y_pred_proba, results['class_names'],
                        title=f"Curvas ROC - {model_name}",
                        save_path=roc_path
                    )
                    plt.close()
                    
                    pr_path = os.path.join(plots_dir, f"{model_name}_pr_curves.png")
                    self.plot_precision_recall_curves(
                        y_true, y_pred_proba, results['class_names'],
                        title=f"Curvas Precisión-Recall - {model_name}",
                        save_path=pr_path
                    )
                    plt.close()
                except Exception as e:
                    logger.warning(f"Error creando curvas para {model_name}: {e}")
        
        # Guardar resultados
        self.evaluation_results[model_name] = results
        
        logger.info(f"Evaluación de {model_name} completada")
        return results
    
    def generate_evaluation_report(self, model_results: Dict[str, Dict]) -> str:
        """
        Genera un reporte textual de evaluación.
        
        Args:
            model_results (Dict[str, Dict]): Resultados de múltiples modelos
            
        Returns:
            str: Reporte de evaluación
        """
        report = "=" * 80 + "\n"
        report += "REPORTE DE EVALUACIÓN DE MODELOS DE DETECCIÓN DE EXOPLANETAS\n"
        report += "=" * 80 + "\n\n"
        
        for model_name, results in model_results.items():
            report += f"MODELO: {model_name.upper()}\n"
            report += "-" * 50 + "\n"
            
            if 'basic_metrics' in results:
                metrics = results['basic_metrics']
                report += f"Accuracy:  {metrics['accuracy']:.4f}\n"
                report += f"Precision: {metrics['precision']:.4f}\n"
                report += f"Recall:    {metrics['recall']:.4f}\n"
                report += f"F1-Score:  {metrics['f1_score']:.4f}\n"
            
            if 'roc_auc' in results and results['roc_auc'] is not None:
                report += f"ROC-AUC:   {results['roc_auc']:.4f}\n"
            
            if 'classification_report' in results:
                report += "\nReporte por clase:\n"
                class_report = results['classification_report']
                for class_name in results['class_names']:
                    if class_name in class_report:
                        class_metrics = class_report[class_name]
                        report += f"  {class_name}:\n"
                        report += f"    Precision: {class_metrics['precision']:.4f}\n"
                        report += f"    Recall:    {class_metrics['recall']:.4f}\n"
                        report += f"    F1-Score:  {class_metrics['f1-score']:.4f}\n"
            
            report += "\n" + "=" * 50 + "\n\n"
        
        return report
    
    def save_evaluation_report(self, model_results: Dict[str, Dict], 
                             filename: str = "evaluation_report.txt") -> str:
        """
        Guarda el reporte de evaluación en un archivo.
        
        Args:
            model_results (Dict[str, Dict]): Resultados de múltiples modelos
            filename (str): Nombre del archivo
            
        Returns:
            str: Ruta del archivo guardado
        """
        report = self.generate_evaluation_report(model_results)
        
        report_path = os.path.join(self.output_dir, filename)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"Reporte de evaluación guardado en: {report_path}")
        return report_path

def main():
    """
    Función principal para probar el módulo de evaluación.
    """
    # Crear datos sintéticos para prueba
    np.random.seed(42)
    n_samples = 1000
    n_classes = 3
    
    y_true = np.random.choice(range(n_classes), n_samples)
    y_pred = np.random.choice(range(n_classes), n_samples)
    y_pred_proba = np.random.dirichlet(np.ones(n_classes), n_samples)
    
    class_names = ['CONFIRMED', 'CANDIDATE', 'FALSE_POSITIVE']
    
    # Crear evaluador
    evaluator = ExoplanetModelEvaluator()
    
    # Evaluar modelo
    results = evaluator.evaluate_model(
        'test_model', y_true, y_pred, y_pred_proba, class_names
    )
    
    print("=== RESULTADOS DE EVALUACIÓN ===")
    print(f"Accuracy: {results['basic_metrics']['accuracy']:.4f}")
    print(f"F1-Score: {results['basic_metrics']['f1_score']:.4f}")
    if results['roc_auc']:
        print(f"ROC-AUC: {results['roc_auc']:.4f}")

if __name__ == "__main__":
    main()