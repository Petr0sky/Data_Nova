"""
Módulo de entrenamiento de modelos de machine learning para detección de exoplanetas.
Incluye Random Forest, XGBoost, LightGBM y redes neuronales.
"""

import pandas as pd
import numpy as np
import joblib
import os
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

# Modelos de Machine Learning
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score
import xgboost as xgb
import lightgbm as lgb

# Deep Learning
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logging.warning("TensorFlow no disponible. Los modelos de deep learning no estarán disponibles.")

# Configuración de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ExoplanetModelTrainer:
    """
    Clase para entrenar y comparar múltiples modelos de machine learning.
    """
    
    def __init__(self, models_dir: str = None):
        """
        Inicializa el entrenador de modelos.
        
        Args:
            models_dir (str): Directorio para guardar modelos entrenados
        """
        if models_dir is None:
            self.models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        else:
            self.models_dir = models_dir
        
        os.makedirs(self.models_dir, exist_ok=True)
        
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_score = 0
        
        # Configuraciones de modelos
        self.model_configs = {
            'random_forest': {
                'model': RandomForestClassifier,
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'random_state': [42]
                },
                'default_params': {
                    'n_estimators': 200,
                    'max_depth': 20,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2,
                    'random_state': 42,
                    'n_jobs': -1
                }
            },
            'xgboost': {
                'model': xgb.XGBClassifier,
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 6, 10],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0],
                    'random_state': [42]
                },
                'default_params': {
                    'n_estimators': 200,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.9,
                    'random_state': 42,
                    'eval_metric': 'mlogloss',
                    'use_label_encoder': False
                }
            },
            'lightgbm': {
                'model': lgb.LGBMClassifier,
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 6, 10],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'num_leaves': [31, 50, 100],
                    'random_state': [42]
                },
                'default_params': {
                    'n_estimators': 200,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'num_leaves': 50,
                    'random_state': 42,
                    'verbose': -1
                }
            }
        }
    
    def create_neural_network(self, input_dim: int, num_classes: int) -> Optional[tf.keras.Model]:
        """
        Crea una red neuronal para clasificación.
        
        Args:
            input_dim (int): Dimensión de entrada
            num_classes (int): Número de clases
            
        Returns:
            tf.keras.Model: Modelo de red neuronal o None si TensorFlow no está disponible
        """
        if not TENSORFLOW_AVAILABLE:
            logger.warning("TensorFlow no disponible, saltando red neuronal")
            return None
        
        model = Sequential([
            Dense(256, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            
            Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
        ])
        
        optimizer = Adam(learning_rate=0.001)
        loss = 'sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
        
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy']
        )
        
        return model
    
    def train_traditional_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                              X_val: pd.DataFrame, y_val: pd.Series, 
                              use_grid_search: bool = False) -> Dict[str, Any]:
        """
        Entrena un modelo tradicional de ML.
        
        Args:
            model_name (str): Nombre del modelo
            X_train, y_train: Datos de entrenamiento
            X_val, y_val: Datos de validación
            use_grid_search (bool): Si usar búsqueda de hiperparámetros
            
        Returns:
            Dict: Resultados del entrenamiento
        """
        logger.info(f"Entrenando modelo: {model_name}")
        
        if model_name not in self.model_configs:
            raise ValueError(f"Modelo {model_name} no soportado")
        
        config = self.model_configs[model_name]
        
        if use_grid_search:
            logger.info("Realizando búsqueda de hiperparámetros...")
            model = GridSearchCV(
                config['model'](),
                config['params'],
                cv=3,
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=1
            )
            model.fit(X_train, y_train)
            best_model = model.best_estimator_
            logger.info(f"Mejores parámetros: {model.best_params_}")
        else:
            best_model = config['model'](**config['default_params'])
            best_model.fit(X_train, y_train)
        
        # Predicciones
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        
        # Métricas
        train_accuracy = accuracy_score(y_train, y_train_pred)
        val_accuracy = accuracy_score(y_val, y_val_pred)
        train_f1 = f1_score(y_train, y_train_pred, average='weighted')
        val_f1 = f1_score(y_val, y_val_pred, average='weighted')
        
        # Cross-validation
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='f1_weighted')
        
        results = {
            'model': best_model,
            'model_name': model_name,
            'train_accuracy': train_accuracy,
            'val_accuracy': val_accuracy,
            'train_f1': train_f1,
            'val_f1': val_f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions_train': y_train_pred,
            'predictions_val': y_val_pred
        }
        
        logger.info(f"{model_name} - Val Accuracy: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")
        
        return results
    
    def train_neural_network(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: pd.DataFrame, y_val: pd.Series,
                           epochs: int = 100, batch_size: int = 32) -> Optional[Dict[str, Any]]:
        """
        Entrena una red neuronal.
        
        Args:
            X_train, y_train: Datos de entrenamiento
            X_val, y_val: Datos de validación
            epochs (int): Número de épocas
            batch_size (int): Tamaño del batch
            
        Returns:
            Dict: Resultados del entrenamiento o None si no está disponible
        """
        if not TENSORFLOW_AVAILABLE:
            return None
        
        logger.info("Entrenando red neuronal...")
        
        num_classes = len(np.unique(y_train))
        input_dim = X_train.shape[1]
        
        model = self.create_neural_network(input_dim, num_classes)
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=10,
            min_lr=0.0001
        )
        
        # Entrenamiento
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        # Predicciones
        y_train_pred_proba = model.predict(X_train)
        y_val_pred_proba = model.predict(X_val)
        
        y_train_pred = np.argmax(y_train_pred_proba, axis=1) if num_classes > 2 else (y_train_pred_proba > 0.5).astype(int).flatten()
        y_val_pred = np.argmax(y_val_pred_proba, axis=1) if num_classes > 2 else (y_val_pred_proba > 0.5).astype(int).flatten()
        
        # Métricas
        train_accuracy = accuracy_score(y_train, y_train_pred)
        val_accuracy = accuracy_score(y_val, y_val_pred)
        train_f1 = f1_score(y_train, y_train_pred, average='weighted')
        val_f1 = f1_score(y_val, y_val_pred, average='weighted')
        
        results = {
            'model': model,
            'model_name': 'neural_network',
            'train_accuracy': train_accuracy,
            'val_accuracy': val_accuracy,
            'train_f1': train_f1,
            'val_f1': val_f1,
            'history': history.history,
            'predictions_train': y_train_pred,
            'predictions_val': y_val_pred
        }
        
        logger.info(f"Neural Network - Val Accuracy: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")
        
        return results
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame, y_val: pd.Series,
                        use_grid_search: bool = False) -> Dict[str, Dict[str, Any]]:
        """
        Entrena todos los modelos disponibles.
        
        Args:
            X_train, y_train: Datos de entrenamiento
            X_val, y_val: Datos de validación
            use_grid_search (bool): Si usar búsqueda de hiperparámetros
            
        Returns:
            Dict: Resultados de todos los modelos
        """
        logger.info("Iniciando entrenamiento de todos los modelos...")
        
        all_results = {}
        
        # Entrenar modelos tradicionales
        for model_name in self.model_configs.keys():
            try:
                results = self.train_traditional_model(
                    model_name, X_train, y_train, X_val, y_val, use_grid_search
                )
                all_results[model_name] = results
                self.models[model_name] = results['model']
            except Exception as e:
                logger.error(f"Error entrenando {model_name}: {e}")
        
        # Entrenar red neuronal
        if TENSORFLOW_AVAILABLE:
            try:
                nn_results = self.train_neural_network(X_train, y_train, X_val, y_val)
                if nn_results:
                    all_results['neural_network'] = nn_results
                    self.models['neural_network'] = nn_results['model']
            except Exception as e:
                logger.error(f"Error entrenando red neuronal: {e}")
        
        self.results = all_results
        
        # Encontrar el mejor modelo
        self.find_best_model()
        
        logger.info("Entrenamiento de todos los modelos completado")
        return all_results
    
    def find_best_model(self) -> str:
        """
        Encuentra el mejor modelo basado en F1-score de validación.
        
        Returns:
            str: Nombre del mejor modelo
        """
        if not self.results:
            logger.warning("No hay resultados disponibles")
            return None
        
        best_model_name = None
        best_f1 = 0
        
        for model_name, results in self.results.items():
            val_f1 = results['val_f1']
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_model_name = model_name
        
        self.best_model = best_model_name
        self.best_score = best_f1
        
        logger.info(f"Mejor modelo: {best_model_name} (F1: {best_f1:.4f})")
        return best_model_name
    
    def save_model(self, model_name: str, additional_info: Dict = None) -> str:
        """
        Guarda un modelo entrenado.
        
        Args:
            model_name (str): Nombre del modelo a guardar
            additional_info (Dict): Información adicional a guardar
            
        Returns:
            str: Ruta del archivo guardado
        """
        if model_name not in self.models:
            raise ValueError(f"Modelo {model_name} no encontrado")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if model_name == 'neural_network' and TENSORFLOW_AVAILABLE:
            # Guardar modelo de TensorFlow
            model_path = os.path.join(self.models_dir, f"{model_name}_{timestamp}.h5")
            self.models[model_name].save(model_path)
        else:
            # Guardar modelo tradicional con joblib
            model_path = os.path.join(self.models_dir, f"{model_name}_{timestamp}.pkl")
            joblib.dump(self.models[model_name], model_path)
        
        # Guardar información adicional
        if additional_info:
            info_path = os.path.join(self.models_dir, f"{model_name}_{timestamp}_info.pkl")
            joblib.dump(additional_info, info_path)
        
        logger.info(f"Modelo {model_name} guardado en: {model_path}")
        return model_path
    
    def save_all_models(self, feature_names: List[str], target_classes: List[str]) -> Dict[str, str]:
        """
        Guarda todos los modelos entrenados.
        
        Args:
            feature_names (List[str]): Nombres de las características
            target_classes (List[str]): Clases objetivo
            
        Returns:
            Dict[str, str]: Rutas de los modelos guardados
        """
        saved_paths = {}
        
        additional_info = {
            'feature_names': feature_names,
            'target_classes': target_classes,
            'training_timestamp': datetime.now().isoformat(),
            'results': self.results
        }
        
        for model_name in self.models.keys():
            try:
                path = self.save_model(model_name, additional_info)
                saved_paths[model_name] = path
            except Exception as e:
                logger.error(f"Error guardando {model_name}: {e}")
        
        return saved_paths
    
    def load_model(self, model_path: str, model_type: str = 'traditional'):
        """
        Carga un modelo guardado.
        
        Args:
            model_path (str): Ruta del modelo
            model_type (str): Tipo de modelo ('traditional' o 'neural_network')
            
        Returns:
            Modelo cargado
        """
        if model_type == 'neural_network' and TENSORFLOW_AVAILABLE:
            return tf.keras.models.load_model(model_path)
        else:
            return joblib.load(model_path)
    
    def get_model_comparison(self) -> pd.DataFrame:
        """
        Obtiene una comparación de todos los modelos entrenados.
        
        Returns:
            pd.DataFrame: Tabla comparativa de modelos
        """
        if not self.results:
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Train_Accuracy': results['train_accuracy'],
                'Val_Accuracy': results['val_accuracy'],
                'Train_F1': results['train_f1'],
                'Val_F1': results['val_f1'],
                'CV_Mean': results.get('cv_mean', 'N/A'),
                'CV_Std': results.get('cv_std', 'N/A')
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('Val_F1', ascending=False)
        
        return df_comparison
    
    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """
        Realiza predicciones con un modelo específico.
        
        Args:
            model_name (str): Nombre del modelo
            X (pd.DataFrame): Datos para predicción
            
        Returns:
            np.ndarray: Predicciones
        """
        if model_name not in self.models:
            raise ValueError(f"Modelo {model_name} no encontrado")
        
        model = self.models[model_name]
        
        if model_name == 'neural_network' and TENSORFLOW_AVAILABLE:
            predictions_proba = model.predict(X)
            num_classes = predictions_proba.shape[1]
            if num_classes > 2:
                return np.argmax(predictions_proba, axis=1)
            else:
                return (predictions_proba > 0.5).astype(int).flatten()
        else:
            return model.predict(X)

def main():
    """
    Función principal para probar el módulo de entrenamiento.
    """
    # Crear datos sintéticos para prueba
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    
    X = pd.DataFrame(np.random.randn(n_samples, n_features), 
                     columns=[f'feature_{i}' for i in range(n_features)])
    y = pd.Series(np.random.choice([0, 1, 2], n_samples, p=[0.4, 0.4, 0.2]))
    
    # Dividir datos
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Entrenar modelos
    trainer = ExoplanetModelTrainer()
    results = trainer.train_all_models(X_train, y_train, X_val, y_val)
    
    # Mostrar comparación
    comparison = trainer.get_model_comparison()
    print("=== COMPARACIÓN DE MODELOS ===")
    print(comparison)
    
    print(f"\nMejor modelo: {trainer.best_model} (F1: {trainer.best_score:.4f})")

if __name__ == "__main__":
    main()