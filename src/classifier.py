#!/usr/bin/env python3
"""
Sistema de Clasificación de Exoplanetas
=======================================

Este módulo implementa un sistema completo de clasificación para nuevos datos
de exoplanetas, incluyendo predicción en tiempo real y análisis de confianza.
"""

import os
import numpy as np
import pandas as pd
import joblib
import torch
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime

# Configurar logging
logger = logging.getLogger(__name__)

class ExoplanetClassifier:
    """
    Sistema de clasificación para nuevos datos de exoplanetas.
    
    Permite cargar modelos entrenados y realizar predicciones en tiempo real
    con análisis de confianza y explicabilidad.
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Inicializar el clasificador.
        
        Args:
            models_dir: Directorio donde están guardados los modelos
        """
        self.models_dir = models_dir
        self.sklearn_models = {}
        self.pytorch_model = None
        self.feature_names = None
        self.scaler = None
        self.pytorch_scaler = None
        self.label_encoder = None
        # Listado de modelos disponibles (sin necesidad de cargarlos todos)
        self.available_pytorch_models = []
        
        # Crear directorio si no existe
        os.makedirs(models_dir, exist_ok=True)
        
        logger.info("Clasificador de exoplanetas inicializado")
    
    def load_models(self) -> bool:
        """
        Cargar todos los modelos disponibles.
        
        Returns:
            bool: True si se cargaron modelos exitosamente
        """
        try:
            models_loaded = 0
            
            # Buscar modelos de scikit-learn
            for filename in os.listdir(self.models_dir):
                if filename.endswith('.pkl') and not filename.startswith('pytorch'):
                    model_path = os.path.join(self.models_dir, filename)
                    try:
                        model = joblib.load(model_path)
                        model_name = filename.replace('.pkl', '').split('_')[0]
                        self.sklearn_models[model_name] = model
                        models_loaded += 1
                        logger.info(f"Modelo cargado: {model_name}")
                    except Exception as e:
                        logger.warning(f"Error cargando {filename}: {e}")
            
            # Buscar modelos PyTorch disponibles
            pytorch_files = [f for f in os.listdir(self.models_dir) if f.startswith('pytorch') and f.endswith('.pth')]
            # Guardar listado completo para el estado/visualización
            self.available_pytorch_models = sorted(pytorch_files)
            if pytorch_files:
                try:
                    from src.pytorch_trainer import ExoplanetNet, PyTorchTrainer
                    
                    # Cargar el modelo más reciente
                    latest_pytorch = max(pytorch_files, key=lambda x: os.path.getctime(os.path.join(self.models_dir, x)))
                    pytorch_path = os.path.join(self.models_dir, latest_pytorch)
                    
                    # Crear trainer para cargar el modelo
                    trainer = PyTorchTrainer()
                    self.pytorch_model = trainer.load_model(pytorch_path)
                    # Conservar el scaler del checkpoint para predicciones posteriores
                    self.pytorch_scaler = getattr(trainer, 'scaler', None)
                    models_loaded += 1
                    logger.info(f"Modelo PyTorch cargado: {latest_pytorch}")
                    
                except Exception as e:
                    logger.warning(f"Error cargando modelo PyTorch: {e}")
            
            # Cargar preprocessor si existe
            try:
                from src.preprocess import ExoplanetDataPreprocessor
                self.preprocessor = ExoplanetDataPreprocessor()
                logger.info("Preprocessor cargado")
            except Exception as e:
                logger.warning(f"Error cargando preprocessor: {e}")

            # Intentar cargar metadatos de features si existen
            try:
                info_files = [f for f in os.listdir(self.models_dir) if f.endswith('_info.pkl')]
                if info_files:
                    # Cargar el más reciente
                    latest_info = max(info_files, key=lambda x: os.path.getctime(os.path.join(self.models_dir, x)))
                    info_path = os.path.join(self.models_dir, latest_info)
                    info_data = joblib.load(info_path)
                    self.feature_names = info_data.get('feature_names')
                    logger.info(f"Feature names cargadas desde {latest_info}: {len(self.feature_names) if self.feature_names else 0}")
            except Exception as e:
                logger.warning(f"No se pudieron cargar metadatos de features: {e}")
            
            logger.info(f"Total de modelos cargados: {models_loaded}")
            return models_loaded > 0
            
        except Exception as e:
            logger.error(f"Error cargando modelos: {e}")
            return False
    
    def preprocess_new_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocesar nuevos datos para clasificación.
        
        Args:
            data: DataFrame con nuevos datos
            
        Returns:
            DataFrame preprocesado
        """
        try:
            # Preprocesamiento agnóstico a nombres de columnas
            processed_data = data.copy()

            # Seleccionar columnas numéricas presentes
            numeric_columns = processed_data.select_dtypes(include=[np.number]).columns.tolist()
            if not numeric_columns:
                # Si no hay columnas numéricas, intentar convertir valores
                for col in processed_data.columns:
                    processed_data[col] = pd.to_numeric(processed_data[col], errors='coerce')
                numeric_columns = processed_data.select_dtypes(include=[np.number]).columns.tolist()

            processed_data = processed_data[numeric_columns]

            # Rellenar valores faltantes con mediana por columna
            processed_data = processed_data.fillna(processed_data.median())

            # Alinear a feature_names si están disponibles
            if self.feature_names:
                # Crear DataFrame alineado con todas las features esperadas
                aligned = pd.DataFrame(columns=self.feature_names)
                for col in self.feature_names:
                    if col in processed_data.columns:
                        aligned[col] = processed_data[col]
                    else:
                        # Rellenar faltantes con 0 si no existe la columna
                        aligned[col] = 0.0
                processed_data = aligned

            return processed_data
                
        except Exception as e:
            logger.error(f"Error en preprocesamiento: {e}")
            return data
    
    def predict_single(self, data: Dict[str, Any], use_models: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Realizar predicción para un solo objeto.
        
        Args:
            data: Diccionario con características del objeto
            use_models: Lista de nombres de modelos a usar (p.ej. ['random_forest','pytorch']).
                        Si es None, usa todos los modelos disponibles.
            
        Returns:
            Diccionario con predicciones y confianza
        """
        try:
            # Convertir a DataFrame
            df = pd.DataFrame([data])
            
            # Preprocesar de forma flexible
            processed_df = self.preprocess_new_data(df)
            
            if processed_df.empty:
                return {"error": "No se pudieron procesar los datos"}
            
            # Realizar predicciones con todos los modelos
            predictions = {}
            confidences = {}
            
            # Definir subconjunto de modelos a usar
            selected_sklearn = self.sklearn_models
            if use_models is not None:
                selected_sklearn = {name: model for name, model in self.sklearn_models.items() if name in use_models}

            # Predicciones con modelos sklearn
            for model_name, model in selected_sklearn.items():
                try:
                    X = processed_df.values.reshape(1, -1)
                    # Ajustar tamaño de features si es necesario
                    n = getattr(model, 'n_features_in_', None)
                    if n is not None:
                        if X.shape[1] < n:
                            # Padding con ceros
                            pad_width = n - X.shape[1]
                            X = np.pad(X, ((0, 0), (0, pad_width)), mode='constant')
                        elif X.shape[1] > n:
                            # Truncar columnas extra
                            X = X[:, :n]

                    pred = model.predict(X)[0]
                    prob = model.predict_proba(X)[0] if hasattr(model, 'predict_proba') else None
                    
                    predictions[model_name] = int(pred)
                    if prob is not None:
                        confidences[model_name] = float(max(prob))
                    
                except Exception as e:
                    logger.warning(f"Error en predicción con {model_name}: {e}")
            
            # Predicción con PyTorch
            pytorch_selected = (use_models is None) or ('pytorch' in (use_models or []))
            if self.pytorch_model is not None and pytorch_selected:
                try:
                    from src.pytorch_trainer import PyTorchTrainer
                    trainer = PyTorchTrainer()
                    trainer.model = self.pytorch_model
                    # Usar el scaler cargado desde el checkpoint
                    if self.pytorch_scaler is not None:
                        trainer.scaler = self.pytorch_scaler
                    X = processed_df.values.reshape(1, -1)
                    pred, confidence = trainer.predict_single(X[0])
                    predictions['pytorch'] = int(pred)
                    confidences['pytorch'] = float(confidence)
                    
                except Exception as e:
                    logger.warning(f"Error en predicción PyTorch: {e}")
            
            # Calcular predicción de ensemble
            if predictions:
                pred_values = list(predictions.values())
                ensemble_pred = int(np.round(np.mean(pred_values)))
                ensemble_confidence = np.mean(list(confidences.values())) if confidences else 0.5
                
                result = {
                    "prediction": ensemble_pred,
                    "confidence": ensemble_confidence,
                    "is_exoplanet": ensemble_pred == 1,
                    "individual_predictions": predictions,
                    "individual_confidences": confidences,
                    "models_used": list(predictions.keys()),
                    "timestamp": datetime.now().isoformat()
                }
                
                return result
            else:
                return {"error": "No hay modelos disponibles para predicción"}
                
        except Exception as e:
            logger.error(f"Error en predicción: {e}")
            return {"error": str(e)}
    
    def predict_batch(self, data: pd.DataFrame, use_models: Optional[List[str]] = None, return_only_predictions: bool = False) -> pd.DataFrame:
        """
        Realizar predicciones para múltiples objetos.
        
        Args:
            data: DataFrame con múltiples objetos
            use_models: Lista de modelos a usar para la predicción.
            return_only_predictions: Si True, devuelve solo las columnas de predicción.
            
        Returns:
            DataFrame con predicciones añadidas
        """
        try:
            # Preprocesar datos de forma flexible y agnóstica
            processed_data = self.preprocess_new_data(data)
            
            if processed_data.empty:
                logger.error("No se pudieron procesar los datos")
                return data
            
            results = []
            
            # Procesar cada fila
            for idx, row in processed_data.iterrows():
                row_dict = row.to_dict()
                prediction = self.predict_single(row_dict, use_models=use_models)
                results.append(prediction)
            
            # Crear DataFrame de resultados
            results_df = pd.DataFrame(results)
            
            if return_only_predictions:
                # Ordenar columnas de salida para mayor claridad
                ordered_cols = [
                    'prediction', 'is_exoplanet', 'confidence', 'models_used', 'timestamp'
                ]
                # Incluir cualquier otra columna adicional ordenada alfabéticamente
                extra_cols = [c for c in results_df.columns if c not in ordered_cols + ['individual_predictions', 'individual_confidences']]
                final_df = results_df[ordered_cols + sorted(extra_cols)]
                # Prefijar nombres
                final_df = final_df.rename(columns={
                    'prediction': 'predicted_prediction',
                    'is_exoplanet': 'predicted_is_exoplanet',
                    'confidence': 'predicted_confidence',
                    'models_used': 'predicted_models_used',
                    'timestamp': 'predicted_timestamp'
                })
                return final_df
            else:
                # Combinar con datos originales y añadir prefijos
                final_df = data.copy()
                for col in results_df.columns:
                    if col not in ['individual_predictions', 'individual_confidences']:
                        final_df[f'predicted_{col}'] = results_df[col]
                # Reordenar: primero columnas originales clave si existen, luego predicciones
                pred_cols = [c for c in final_df.columns if c.startswith('predicted_')]
                orig_cols = [c for c in final_df.columns if not c.startswith('predicted_')]
                final_df = final_df[orig_cols + sorted(pred_cols)]
                return final_df
            
        except Exception as e:
            logger.error(f"Error en predicción batch: {e}")
            return data
    
    def get_feature_importance(self, model_name: str = None) -> Dict[str, float]:
        """
        Obtener importancia de características.
        
        Args:
            model_name: Nombre del modelo específico (opcional)
            
        Returns:
            Diccionario con importancia de características
        """
        try:
            importances = {}
            
            if model_name and model_name in self.sklearn_models:
                model = self.sklearn_models[model_name]
                if hasattr(model, 'feature_importances_'):
                    feature_names = [f'feature_{i}' for i in range(len(model.feature_importances_))]
                    importances[model_name] = dict(zip(feature_names, model.feature_importances_))
            else:
                # Obtener importancia de todos los modelos
                for name, model in self.sklearn_models.items():
                    if hasattr(model, 'feature_importances_'):
                        feature_names = [f'feature_{i}' for i in range(len(model.feature_importances_))]
                        importances[name] = dict(zip(feature_names, model.feature_importances_))
            
            return importances
            
        except Exception as e:
            logger.error(f"Error obteniendo importancia: {e}")
            return {}
    
    def explain_prediction(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Explicar una predicción específica.
        
        Args:
            data: Datos del objeto a explicar
            
        Returns:
            Explicación detallada de la predicción
        """
        try:
            # Realizar predicción
            prediction = self.predict_single(data)
            
            if "error" in prediction:
                return prediction
            
            # Obtener importancia de características
            feature_importance = self.get_feature_importance()
            
            # Crear explicación
            explanation = {
                "prediction_summary": prediction,
                "feature_importance": feature_importance,
                "explanation_text": self._generate_explanation_text(prediction, data),
                "confidence_level": self._get_confidence_level(prediction.get("confidence", 0))
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error explicando predicción: {e}")
            return {"error": str(e)}
    
    def _generate_explanation_text(self, prediction: Dict, data: Dict) -> str:
        """Generar texto explicativo de la predicción."""
        try:
            confidence = prediction.get("confidence", 0)
            is_exoplanet = prediction.get("is_exoplanet", False)
            
            if is_exoplanet:
                base_text = f"El objeto tiene una probabilidad del {confidence:.1%} de ser un exoplaneta."
            else:
                base_text = f"El objeto tiene una probabilidad del {(1-confidence):.1%} de NO ser un exoplaneta."
            
            confidence_level = self._get_confidence_level(confidence)
            confidence_text = f" La confianza de esta predicción es {confidence_level.lower()}."
            
            return base_text + confidence_text
            
        except Exception:
            return "No se pudo generar explicación detallada."
    
    def _get_confidence_level(self, confidence: float) -> str:
        """Obtener nivel de confianza textual."""
        if confidence >= 0.9:
            return "MUY ALTA"
        elif confidence >= 0.8:
            return "ALTA"
        elif confidence >= 0.7:
            return "MODERADA"
        elif confidence >= 0.6:
            return "BAJA"
        else:
            return "MUY BAJA"
    
    def get_model_status(self) -> Dict[str, Any]:
        """
        Obtener estado de los modelos cargados.
        
        Returns:
            Diccionario con información de estado
        """
        pytorch_count = len(self.available_pytorch_models)
        return {
            "sklearn_models": list(self.sklearn_models.keys()),
            "pytorch_model_loaded": self.pytorch_model is not None,
            "pytorch_models_available": self.available_pytorch_models,
            "pytorch_models_count": pytorch_count,
            "total_models": len(self.sklearn_models) + pytorch_count,
            "preprocessor_loaded": hasattr(self, 'preprocessor'),
            "models_directory": self.models_dir
        }


def main():
    """Función principal para pruebas."""
    # Crear clasificador
    classifier = ExoplanetClassifier()
    
    # Cargar modelos
    if classifier.load_models():
        print("✅ Modelos cargados exitosamente")
        
        # Mostrar estado
        status = classifier.get_model_status()
        print(f"📊 Estado: {status}")
        
        # Ejemplo de predicción
        sample_data = {
            'koi_period': 365.25,
            'koi_prad': 1.0,
            'koi_teq': 288,
            'koi_insol': 1.0,
            'koi_dor': 215,
            'ra': 285.67,
            'dec': 42.44
        }
        
        print("\n🔮 Realizando predicción de ejemplo...")
        result = classifier.predict_single(sample_data)
        print(f"Resultado: {result}")
        
        # Explicación
        explanation = classifier.explain_prediction(sample_data)
        print(f"\n📝 Explicación: {explanation.get('explanation_text', 'N/A')}")
        
    else:
        print("❌ No se pudieron cargar los modelos")


if __name__ == "__main__":
    main()