"""
Módulo de preprocesamiento y limpieza de datos para el sistema de detección de exoplanetas.
Incluye funciones para limpieza, normalización, balanceo y preparación de datos.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import logging
from typing import Tuple, Dict, List, Optional
import warnings

warnings.filterwarnings('ignore')

# Configuración de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ExoplanetDataPreprocessor:
    """
    Clase para el preprocesamiento de datos de exoplanetas.
    """
    
    def __init__(self):
        """
        Inicializa el preprocesador con configuraciones por defecto.
        """
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_columns = []
        self.target_column = None
        self.categorical_columns = []
        self.numerical_columns = []
        
        # Mapeo de columnas importantes para cada dataset
        self.column_mappings = {
            'kepler_koi': {
                'target': 'koi_disposition',
                'features': [
                    'koi_period', 'koi_prad', 'koi_teq', 'koi_insol', 'koi_duration',
                    'koi_depth', 'koi_impact', 'koi_model_snr', 'koi_steff', 'koi_slogg',
                    'koi_srad', 'koi_kepmag'
                ],
                'categorical': ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']
            }
        }
    
    def identify_columns(self, df: pd.DataFrame, dataset_type: str = 'kepler_koi') -> Dict[str, List[str]]:
        """
        Identifica automáticamente las columnas de características y objetivo.
        
        Args:
            df (pd.DataFrame): DataFrame a analizar
            dataset_type (str): Tipo de dataset
            
        Returns:
            Dict: Diccionario con columnas identificadas
        """
        if dataset_type in self.column_mappings:
            mapping = self.column_mappings[dataset_type]
            
            # Filtrar columnas que existen en el DataFrame
            available_features = [col for col in mapping['features'] if col in df.columns]
            available_categorical = [col for col in mapping.get('categorical', []) if col in df.columns]
            
            return {
                'target': mapping['target'] if mapping['target'] in df.columns else None,
                'numerical': available_features,
                'categorical': available_categorical
            }
        else:
            # Identificación automática
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            
            # Buscar columna objetivo común
            target_candidates = ['disposition', 'koi_disposition', 'toi_disposition', 'k2_disposition']
            target_col = None
            for candidate in target_candidates:
                if candidate in df.columns:
                    target_col = candidate
                    break
            
            if target_col and target_col in categorical_cols:
                categorical_cols.remove(target_col)
            
            return {
                'target': target_col,
                'numerical': numerical_cols,
                'categorical': categorical_cols
            }
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Limpia los datos eliminando filas y columnas problemáticas.
        
        Args:
            df (pd.DataFrame): DataFrame a limpiar
            
        Returns:
            pd.DataFrame: DataFrame limpio
        """
        logger.info(f"Iniciando limpieza de datos. Shape inicial: {df.shape}")
        
        # Crear copia para no modificar el original
        df_clean = df.copy()
        
        # Eliminar columnas con más del 80% de valores faltantes
        missing_threshold = 0.8
        missing_ratio = df_clean.isnull().sum() / len(df_clean)
        cols_to_drop = missing_ratio[missing_ratio > missing_threshold].index.tolist()
        
        if cols_to_drop:
            logger.info(f"Eliminando columnas con >80% valores faltantes: {cols_to_drop}")
            df_clean = df_clean.drop(columns=cols_to_drop)
        
        # Eliminar filas completamente vacías
        df_clean = df_clean.dropna(how='all')
        
        # Eliminar duplicados
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        duplicates_removed = initial_rows - len(df_clean)
        
        if duplicates_removed > 0:
            logger.info(f"Eliminados {duplicates_removed} duplicados")
        
        # Convertir columnas numéricas que están como string
        for col in df_clean.columns:
            if df_clean[col].dtype == 'object':
                # Intentar convertir a numérico
                numeric_series = pd.to_numeric(df_clean[col], errors='coerce')
                if not numeric_series.isnull().all():
                    df_clean[col] = numeric_series
        
        logger.info(f"Limpieza completada. Shape final: {df_clean.shape}")
        return df_clean
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
        """
        Maneja valores faltantes en el dataset.
        
        Args:
            df (pd.DataFrame): DataFrame con valores faltantes
            strategy (str): Estrategia de imputación ('median', 'mean', 'mode')
            
        Returns:
            pd.DataFrame: DataFrame con valores imputados
        """
        logger.info("Manejando valores faltantes...")
        
        df_imputed = df.copy()
        
        # Separar columnas numéricas y categóricas
        numerical_cols = df_imputed.select_dtypes(include=[np.number]).columns
        categorical_cols = df_imputed.select_dtypes(include=['object', 'category']).columns
        
        # Imputar valores numéricos
        if len(numerical_cols) > 0:
            if strategy == 'median':
                imputer_num = SimpleImputer(strategy='median')
            elif strategy == 'mean':
                imputer_num = SimpleImputer(strategy='mean')
            else:
                imputer_num = SimpleImputer(strategy='constant', fill_value=0)
            
            df_imputed[numerical_cols] = imputer_num.fit_transform(df_imputed[numerical_cols])
        
        # Imputar valores categóricos
        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            df_imputed[categorical_cols] = imputer_cat.fit_transform(df_imputed[categorical_cols])
        
        logger.info("Valores faltantes manejados exitosamente")
        return df_imputed
    
    def encode_categorical_variables(self, df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
        """
        Codifica variables categóricas usando One-Hot Encoding.
        
        Args:
            df (pd.DataFrame): DataFrame con variables categóricas
            categorical_cols (List[str]): Lista de columnas categóricas
            
        Returns:
            pd.DataFrame: DataFrame con variables codificadas
        """
        if not categorical_cols:
            return df
        
        logger.info(f"Codificando variables categóricas: {categorical_cols}")
        
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                # One-hot encoding
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded = df_encoded.drop(columns=[col])
        
        logger.info("Variables categóricas codificadas exitosamente")
        return df_encoded
    
    def normalize_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Normaliza las características usando StandardScaler.
        
        Args:
            X_train (pd.DataFrame): Datos de entrenamiento
            X_test (pd.DataFrame, optional): Datos de prueba
            
        Returns:
            Tuple: DataFrames normalizados (train, test)
        """
        logger.info("Normalizando características...")
        
        # Ajustar el scaler solo con datos de entrenamiento
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        X_test_scaled = None
        if X_test is not None:
            X_test_scaled = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
        
        logger.info("Normalización completada")
        return X_train_scaled, X_test_scaled
    
    def balance_dataset(self, X: pd.DataFrame, y: pd.Series, method: str = 'smote') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Balancea el dataset usando técnicas de over/under sampling.
        
        Args:
            X (pd.DataFrame): Características
            y (pd.Series): Variable objetivo
            method (str): Método de balanceo ('smote', 'undersample', 'combined')
            
        Returns:
            Tuple: Datos balanceados (X, y)
        """
        logger.info(f"Balanceando dataset usando método: {method}")
        logger.info(f"Distribución original: {y.value_counts().to_dict()}")
        
        if method == 'smote':
            sampler = SMOTE(random_state=42)
        elif method == 'undersample':
            sampler = RandomUnderSampler(random_state=42)
        elif method == 'combined':
            # Combinar over y under sampling
            over = SMOTE(sampling_strategy=0.5, random_state=42)
            under = RandomUnderSampler(sampling_strategy=0.8, random_state=42)
            sampler = ImbPipeline([('over', over), ('under', under)])
        else:
            logger.warning(f"Método {method} no reconocido, usando SMOTE")
            sampler = SMOTE(random_state=42)
        
        try:
            X_balanced, y_balanced = sampler.fit_resample(X, y)
            
            # Convertir de vuelta a DataFrame/Series
            X_balanced = pd.DataFrame(X_balanced, columns=X.columns)
            y_balanced = pd.Series(y_balanced, name=y.name)
            
            logger.info(f"Distribución balanceada: {y_balanced.value_counts().to_dict()}")
            return X_balanced, y_balanced
            
        except Exception as e:
            logger.error(f"Error en el balanceo: {e}")
            logger.info("Retornando datos originales")
            return X, y
    
    def prepare_target_variable(self, df: pd.DataFrame, target_col: str) -> Tuple[pd.Series, pd.Series]:
        """
        Prepara variables objetivo en modo multiclase y binario.
        
        Args:
            df (pd.DataFrame): DataFrame con la variable objetivo
            target_col (str): Nombre de la columna objetivo
            
        Returns:
            Tuple[pd.Series, pd.Series]: (y_multiclase_codificada, y_binaria_0_1)
        """
        logger.info(f"Preparando variable objetivo: {target_col}")
        
        if target_col not in df.columns:
            raise ValueError(f"Columna objetivo '{target_col}' no encontrada")
        
        y = df[target_col].copy()
        
        # Mapear valores comunes a categorías estándar
        disposition_mapping = {
            'CONFIRMED': 'CONFIRMED',
            'CANDIDATE': 'CANDIDATE', 
            'FALSE POSITIVE': 'FALSE_POSITIVE',
            'FALSE_POSITIVE': 'FALSE_POSITIVE',
            'NOT DISPOSITIONED': 'CANDIDATE',
            'DISPOSITIONED': 'CANDIDATE'
        }
        
        # Aplicar mapeo si es necesario
        y = y.map(disposition_mapping).fillna(y)
        
        # Codificar etiquetas (multiclase)
        y_encoded = self.label_encoder.fit_transform(y)
        y_multi = pd.Series(y_encoded, index=y.index, name=f"{target_col}_multiclass")
        
        # Generar binario explícito: CONFIRMED y CANDIDATE como 1, FALSE_POSITIVE como 0
        y_bin = y.replace({'CONFIRMED': 1, 'CANDIDATE': 1, 'FALSE_POSITIVE': 0})
        y_bin = y_bin.astype(int)
        y_bin = pd.Series(y_bin.values, index=y.index, name=f"{target_col}_binary")
        
        logger.info(f"Clases encontradas: {list(self.label_encoder.classes_)}")
        logger.info(f"Distribución multiclass: {pd.Series(y_encoded).value_counts().to_dict()}")
        logger.info(f"Distribución binaria: {y_bin.value_counts().to_dict()}")
        
        return y_multi, y_bin
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, 
                   test_size: float = 0.2, val_size: float = 0.2, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Divide los datos en conjuntos de entrenamiento, validación y prueba.
        
        Args:
            X (pd.DataFrame): Características
            y (pd.Series): Variable objetivo
            test_size (float): Proporción para conjunto de prueba
            val_size (float): Proporción para conjunto de validación
            random_state (int): Semilla aleatoria
            
        Returns:
            Tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("Dividiendo datos en conjuntos de entrenamiento, validación y prueba")
        
        # Primera división: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Segunda división: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
        )
        
        logger.info(f"Tamaños de conjuntos - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def preprocess_pipeline(self, df: pd.DataFrame, dataset_type: str = 'kepler_koi', 
                           balance_method: str = 'smote') -> Dict:
        """
        Pipeline completo de preprocesamiento.
        
        Args:
            df (pd.DataFrame): DataFrame a procesar
            dataset_type (str): Tipo de dataset
            balance_method (str): Método de balanceo
            
        Returns:
            Dict: Diccionario con datos procesados y metadatos
        """
        logger.info("Iniciando pipeline de preprocesamiento completo")
        
        # 1. Identificar columnas
        columns_info = self.identify_columns(df, dataset_type)
        
        if not columns_info['target']:
            raise ValueError("No se pudo identificar la columna objetivo")
        
        # 2. Limpiar datos
        df_clean = self.clean_data(df)
        
        # 3. Manejar valores faltantes
        df_imputed = self.handle_missing_values(df_clean)
        
        # 4. Preparar variables objetivo (multiclase y binaria)
        y_multi, y_bin = self.prepare_target_variable(df_imputed, columns_info['target'])
        
        # 5. Preparar características
        feature_cols = columns_info['numerical'] + columns_info['categorical']
        X = df_imputed[feature_cols].copy()
        
        # 6. Codificar variables categóricas
        X_encoded = self.encode_categorical_variables(X, columns_info['categorical'])
        
        # 7. Dividir datos manteniendo correspondencia de ambas etiquetas
        logger.info("Dividiendo datos para multiclase y binario")
        # Primera división: train+val vs test
        X_temp, X_test, y_multi_temp, y_multi_test, y_bin_temp, y_bin_test = train_test_split(
            X_encoded, y_multi, y_bin, test_size=0.2, random_state=42, stratify=y_multi
        )
        # Segunda división: train vs val
        val_size_adjusted = 0.2 / (1 - 0.2)
        X_train, X_val, y_multi_train, y_multi_val, y_bin_train, y_bin_val = train_test_split(
            X_temp, y_multi_temp, y_bin_temp, test_size=val_size_adjusted, random_state=42, stratify=y_multi_temp
        )
        
        # 8. Normalizar características
        X_train_scaled, X_val_scaled = self.normalize_features(X_train, X_val)
        # Usar el mismo scaler para transformar el conjunto de prueba
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        # 9. Balancear datos de entrenamiento
        X_train_balanced, y_train_multi_balanced = self.balance_dataset(X_train_scaled, y_multi_train, balance_method)
        # Alinear binario derivándolo de la etiqueta multiclase balanceada
        classes = list(self.label_encoder.classes_)
        bin_map = {i: (1 if classes[i] in ['CONFIRMED', 'CANDIDATE'] else 0) for i in range(len(classes))}
        y_train_bin_aligned = y_train_multi_balanced.map(bin_map)
        
        result = {
            'X_train': X_train_balanced,
            'X_val': X_val_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train_multi_balanced,
            'y_val': y_multi_val,
            'y_test': y_multi_test,
            'y_train_binary': y_train_bin_aligned,
            'y_val_binary': y_bin_val,
            'y_test_binary': y_bin_test,
            'y_train_text': pd.Series(self.label_encoder.inverse_transform(y_train_multi_balanced.values), index=y_train_multi_balanced.index, name='target_text'),
            'feature_names': list(X_encoded.columns),
            'target_classes': list(self.label_encoder.classes_),
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'original_shape': df.shape,
            'final_shape': X_train_balanced.shape
        }
        
        logger.info("Pipeline de preprocesamiento completado exitosamente")
        return result

def main():
    """
    Función principal para probar el módulo de preprocesamiento.
    """
    # Ejemplo de uso con datos sintéticos
    np.random.seed(42)
    
    # Crear datos de ejemplo
    n_samples = 1000
    data = {
        'koi_period': np.random.lognormal(2, 1, n_samples),
        'koi_prad': np.random.lognormal(0, 0.5, n_samples),
        'koi_teq': np.random.normal(1000, 300, n_samples),
        'koi_insol': np.random.lognormal(0, 1, n_samples),
        'koi_disposition': np.random.choice(['CONFIRMED', 'CANDIDATE', 'FALSE POSITIVE'], n_samples, p=[0.3, 0.5, 0.2])
    }
    
    # Introducir algunos valores faltantes
    for col in ['koi_period', 'koi_prad']:
        mask = np.random.random(n_samples) < 0.1
        data[col] = np.where(mask, np.nan, data[col])
    
    df_example = pd.DataFrame(data)
    
    # Probar el preprocesador
    preprocessor = ExoplanetDataPreprocessor()
    result = preprocessor.preprocess_pipeline(df_example)
    
    print("=== RESULTADOS DEL PREPROCESAMIENTO ===")
    print(f"Shape original: {result['original_shape']}")
    print(f"Shape final: {result['final_shape']}")
    print(f"Características: {len(result['feature_names'])}")
    print(f"Clases objetivo: {result['target_classes']}")
    print(f"Distribución entrenamiento: {result['y_train'].value_counts().to_dict()}")

if __name__ == "__main__":
    main()