"""
Módulo para la conexión y descarga de datos del NASA Exoplanet Archive.
Utiliza la API TAP moderna (2025) con astroquery para descargar datos de Kepler, TESS y sistemas planetarios.
"""

import pandas as pd
import os
import logging
from datetime import datetime
from typing import Dict, List, Optional
import time
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

# Configuración de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NASAExoplanetDataLoader:
    """
    Clase para manejar la descarga y actualización de datos del NASA Exoplanet Archive
    usando la API TAP moderna (2025) con astroquery.
    """
    
    def __init__(self):
        """
        Inicializa el cargador de datos con configuraciones para la API TAP moderna.
        """
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
        self.logger = logging.getLogger(__name__)
        
        # Crear directorio de datos si no existe
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Configuración de datasets usando la API TAP moderna
        self.datasets = {
            "kepler_koi": {
                "table": "koi",
                "description": "Kepler Objects of Interest (KOI) - DR25",
                "filename": "kepler_koi_data.csv",
                "columns": [
                    "kepid", "kepler_name", "koi_period", "koi_depth", "koi_prad", 
                    "koi_dor", "koi_model_snr", "koi_disposition", "koi_fpflag_co",
                    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_ec"
                ]
            },
            "planetary_systems": {
                "table": "pscomppars",
                "description": "Planetary Systems Composite Parameters",
                "filename": "planetary_systems_data.csv",
                "columns": [
                    "pl_name", "pl_orbper", "pl_rade", "pl_masse", "st_teff",
                    "st_rad", "st_mass", "pl_eqt", "pl_insol"
                ]
            },
            "kepler_stellar": {
                "table": "q1_q17_dr25_stellar",
                "description": "Kepler Stellar Properties DR25",
                "filename": "kepler_stellar_data.csv",
                "columns": [
                    "kepid", "kic_kepmag", "kic_teff", "kic_logg", "kic_feh",
                    "kic_radius", "kic_mass"
                ]
            },
            # TOI: TESS Objects of Interest (usamos consulta sin columnas específicas para máxima compatibilidad)
            "tess_toi": {
                "table": "toi",
                "description": "TESS Objects of Interest (TOI)",
                "filename": "tess_toi_data.csv",
                "columns": [
                    # Columnas comunes; si alguna no existe, la descarga básica sin columnas cubrirá el caso
                    "toi", "tfopwg_disp", "period", "planet_radius", "stellar_teff"
                ]
            }
        }
    
    def download_data(self, dataset_name: str, max_rows: int = None) -> pd.DataFrame:
        """
        Descarga datos usando la API TAP moderna con astroquery.
        
        Args:
            dataset_name: Nombre del dataset ('kepler_koi', 'planetary_systems', 'kepler_stellar')
            max_rows: Número máximo de filas a descargar (None para todas)
            
        Returns:
            DataFrame con los datos descargados
        """
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset '{dataset_name}' no disponible. Datasets disponibles: {list(self.datasets.keys())}")
        
        dataset_config = self.datasets[dataset_name]
        
        try:
            self.logger.info(f"Descargando {dataset_config['description']} usando API TAP...")
            
            # Construir la consulta ADQL
            columns = ", ".join(dataset_config["columns"])
            table = dataset_config["table"]
            
            # Construir la consulta con límite si se especifica
            if max_rows:
                query = f"SELECT TOP {max_rows} {columns} FROM {table}"
            else:
                query = f"SELECT {columns} FROM {table}"
            
            self.logger.info(f"Ejecutando consulta: {query}")
            
            # Realizar la consulta usando astroquery
            result = NasaExoplanetArchive.query_criteria(
                table=table,
                select=columns
            )
            
            # Convertir a DataFrame de pandas
            df = result.to_pandas()
            
            self.logger.info(f"Descarga exitosa: {len(df)} registros obtenidos para {dataset_name}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error al descargar {dataset_name}: {str(e)}")
            # Intentar descarga básica sin columnas específicas
            try:
                self.logger.info(f"Intentando descarga básica para {dataset_name}...")
                result = NasaExoplanetArchive.query_criteria(table=table)
                df = result.to_pandas()
                self.logger.info(f"Descarga básica exitosa: {len(df)} registros")
                return df
            except Exception as e2:
                self.logger.error(f"Error en descarga básica: {str(e2)}")
                raise e2
    
    def download_kepler_koi_filtered(self, disposition: str = None, min_period: float = None, 
                                   max_radius: float = None) -> pd.DataFrame:
        """
        Descarga datos de KOI con filtros específicos para ML.
        
        Args:
            disposition: Filtro por disposición ('CANDIDATE', 'FALSE POSITIVE', 'CONFIRMED')
            min_period: Período mínimo en días
            max_radius: Radio máximo en radios terrestres
            
        Returns:
            DataFrame filtrado
        """
        try:
            self.logger.info("Descargando datos KOI con filtros para ML...")
            
            # Construir condiciones WHERE
            conditions = []
            if disposition:
                conditions.append(f"koi_disposition = '{disposition}'")
            if min_period:
                conditions.append(f"koi_period > {min_period}")
            if max_radius:
                conditions.append(f"koi_prad < {max_radius}")
            
            where_clause = " AND ".join(conditions) if conditions else None
            
            # Realizar consulta con filtros
            result = NasaExoplanetArchive.query_criteria(
                table="koi",
                where=where_clause
            )
            
            df = result.to_pandas()
            self.logger.info(f"Descarga filtrada exitosa: {len(df)} registros")
            return df
        
        except Exception as e:
            self.logger.error(f"Error en descarga filtrada: {str(e)}")
            raise

    def download_kepler_koi_data(self, max_rows: int = None) -> bool:
        """Descarga y guarda el dataset Kepler KOI completo o truncado."""
        try:
            df = self.download_data("kepler_koi", max_rows=max_rows)
            return self.save_data(df, self.datasets["kepler_koi"]["filename"])
        except Exception as e:
            self.logger.error(f"Error al descargar Kepler KOI: {str(e)}")
            return False

    def download_tess_toi_data(self, max_rows: int = None) -> bool:
        """Descarga y guarda el dataset TESS TOI.
        Usa descarga básica sin selección de columnas para robustez.
        """
        try:
            table = self.datasets["tess_toi"]["table"]
            filename = self.datasets["tess_toi"]["filename"]
            # Intento con columnas definidas
            try:
                columns = ", ".join(self.datasets["tess_toi"]["columns"])
                if max_rows:
                    _ = NasaExoplanetArchive.query_criteria(table=table, select=columns)
                else:
                    _ = NasaExoplanetArchive.query_criteria(table=table, select=columns)
                df = _.to_pandas()
            except Exception:
                # Fallback a descarga completa de la tabla
                result = NasaExoplanetArchive.query_criteria(table=table)
                df = result.to_pandas()
            if max_rows:
                df = df.head(max_rows)
            return self.save_data(df, filename)
        except Exception as e:
            self.logger.error(f"Error al descargar TESS TOI: {str(e)}")
            return False

    def download_kepler_confirmed_data(self, max_rows: int = None) -> bool:
        """Descarga y guarda planetas confirmados de Kepler desde la tabla KOI (disposición CONFIRMED)."""
        try:
            result = NasaExoplanetArchive.query_criteria(table="koi", where="koi_disposition = 'CONFIRMED'")
            df = result.to_pandas()
            if max_rows:
                df = df.head(max_rows)
            return self.save_data(df, "kepler_confirmed_data.csv")
        except Exception as e:
            self.logger.error(f"Error al descargar confirmados Kepler: {str(e)}")
            return False
    
    def save_data(self, df: pd.DataFrame, filename: str) -> bool:
        """
        Guarda un DataFrame en formato CSV.
        
        Args:
            df: DataFrame a guardar
            filename: Nombre del archivo
            
        Returns:
            True si se guardó exitosamente
        """
        try:
            filepath = os.path.join(self.data_dir, filename)
            df.to_csv(filepath, index=False)
            self.logger.info(f"Datos guardados en: {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Error al guardar {filename}: {str(e)}")
            return False
    
    def load_local_data(self, filename: str) -> Optional[pd.DataFrame]:
        """
        Carga datos desde un archivo CSV local.
        
        Args:
            filename: Nombre del archivo
            
        Returns:
            DataFrame o None si no existe
        """
        try:
            filepath = os.path.join(self.data_dir, filename)
            if os.path.exists(filepath):
                df = pd.read_csv(filepath)
                self.logger.info(f"Datos cargados desde: {filepath} ({len(df)} registros)")
                return df
            else:
                self.logger.warning(f"Archivo no encontrado: {filepath}")
                return None
        except Exception as e:
            self.logger.error(f"Error al cargar {filename}: {str(e)}")
            return None
    
    def get_dataset_info(self) -> Dict:
        """
        Obtiene información sobre los datasets disponibles.
        
        Returns:
            Diccionario con información de datasets
        """
        info = {}
        for name, config in self.datasets.items():
            info[name] = {
                "description": config["description"],
                "table": config["table"],
                "filename": config["filename"],
                "columns_count": len(config["columns"])
            }
        return info
    
    def download_all_datasets(self, max_rows_per_dataset: int = 1000) -> Dict[str, bool]:
        """
        Descarga todos los datasets disponibles.
        
        Args:
            max_rows_per_dataset: Máximo de filas por dataset
            
        Returns:
            Diccionario con el estado de cada descarga
        """
        results = {}
        
        for dataset_name in self.datasets.keys():
            try:
                self.logger.info(f"Descargando dataset: {dataset_name}")
                df = self.download_data(dataset_name, max_rows=max_rows_per_dataset)
                
                if not df.empty:
                    filename = self.datasets[dataset_name]["filename"]
                    success = self.save_data(df, filename)
                    results[dataset_name] = success
                else:
                    results[dataset_name] = False
                    
            except Exception as e:
                self.logger.error(f"Error descargando {dataset_name}: {str(e)}")
                results[dataset_name] = False
                
        return results

    def test_api_connection(self) -> bool:
        """Verifica la conexión a la API del NASA Exoplanet Archive.
        Realiza una consulta mínima y retorna True/False sin lanzar excepciones.
        """
        try:
            # Consulta mínima para comprobar disponibilidad
            result = NasaExoplanetArchive.query_criteria(table="koi", select="kepid")
            # Algunas implementaciones devuelven Table; usamos su longitud de filas
            if result is None:
                return False
            try:
                # Si tiene método to_pandas
                df = result.to_pandas()
                return len(df) > 0
            except Exception:
                # Fallback a len directo
                return len(result) > 0
        except Exception as e:
            self.logger.error(f"Fallo comprobando API NASA: {str(e)}")
            return False