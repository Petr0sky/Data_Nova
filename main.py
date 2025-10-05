#!/usr/bin/env python3
"""
Sistema Inteligente de Detección y Clasificación de Exoplanetas
==============================================================

Este es el archivo principal del sistema de IA para la detección automática
de exoplanetas usando datos públicos de la NASA Exoplanet Archive.

El sistema incluye:
- Conexión automática a la API de NASA
- Descarga y actualización de datos (Kepler, TESS, K2)
- Preprocesamiento y limpieza de datos
- Entrenamiento de múltiples modelos ML/DL
- Evaluación y comparación de modelos
- Interfaz visual interactiva con Streamlit
- Sistema de monitoreo y actualización automática

Autor: Sistema de IA para Detección de Exoplanetas
Fecha: 2024
Versión: 1.0
"""

import os
import sys
import argparse
import logging
from datetime import datetime
import subprocess

# Configurar logging
# Asegurar UTF-8 en consola para evitar errores de codificación con emojis
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('exoplanet_system.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Agregar el directorio src al path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.data_loader import NASAExoplanetDataLoader
    from src.preprocess import ExoplanetDataPreprocessor
    from src.evaluate import ExoplanetModelEvaluator
    from src.pytorch_trainer import PyTorchTrainer
    from src.ui_app import ExoplanetStreamlitApp
except ImportError as e:
    logger.error(f"Error al importar módulos: {e}")
    logger.error("Asegúrate de que todos los archivos estén en el directorio src/")
    sys.exit(1)

class ExoplanetAISystem:
    """
    Sistema principal de IA para detección de exoplanetas.
    
    Coordina todos los módulos del sistema y proporciona una interfaz
    unificada para ejecutar diferentes operaciones.
    """
    
    def __init__(self):
        """Inicializar el sistema."""
        self.logger = logger  # Agregar logger como atributo de la clase
        self.data_loader = NASAExoplanetDataLoader()
        self.preprocessor = ExoplanetDataPreprocessor()
        self.pytorch_trainer = PyTorchTrainer()
        self.evaluator = ExoplanetModelEvaluator()
        
        # Configurar directorios
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, 'data')
        self.models_dir = os.path.join(self.base_dir, 'models')
        
        # Crear directorios si no existen
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        
        logger.info("Sistema de IA para Exoplanetas inicializado")
    
    def download_all_data(self):
        """
        Descargar todos los datasets disponibles de NASA usando la API TAP moderna.
        
        Returns:
            bool: True si todas las descargas fueron exitosas
        """
        logger.info("🚀 Iniciando descarga de datos del NASA Exoplanet Archive (API TAP 2025)...")
        
        try:
            # Mostrar información de datasets disponibles
            logger.info("📋 Datasets disponibles:")
            dataset_info = self.data_loader.get_dataset_info()
            for name, info in dataset_info.items():
                logger.info(f"  • {name}: {info['description']} (tabla: {info['table']})")
            
            # Descargar todos los datasets con límite para prueba
            logger.info("📡 Descargando datasets (máximo 1000 registros por dataset)...")
            results = self.data_loader.download_all_datasets(max_rows_per_dataset=1000)
            
            # Mostrar resultados
            successful_downloads = sum(results.values())
            total_downloads = len(results)
            
            logger.info("📊 Resultados de descarga:")
            for dataset, success in results.items():
                status = "✅ Exitoso" if success else "❌ Falló"
                logger.info(f"  • {dataset}: {status}")
            
            logger.info(f"📈 Resumen: {successful_downloads}/{total_downloads} descargas exitosas")
            
            # Mostrar ejemplo de descarga filtrada para ML
            if results.get("kepler_koi", False):
                try:
                    logger.info("🤖 Ejemplo de descarga filtrada para ML:")
                    logger.info("   Descargando candidatos de Kepler con período > 300 días y radio < 2 R⊕...")
                    
                    filtered_df = self.data_loader.download_kepler_koi_filtered(
                        disposition="CANDIDATE",
                        min_period=300,
                        max_radius=2
                    )
                    
                    if not filtered_df.empty:
                        logger.info(f"   ✅ {len(filtered_df)} candidatos filtrados obtenidos")
                        # Guardar datos filtrados
                        self.data_loader.save_data(filtered_df, "kepler_candidates_filtered.csv")
                    else:
                        logger.info("   ⚠️  No se encontraron candidatos con esos filtros")
                        
                except Exception as e:
                    logger.info(f"   ❌ Error en descarga filtrada: {str(e)}")
            
            return successful_downloads == total_downloads
            
        except Exception as e:
            logger.error(f"Error durante la descarga: {e}")
            return False
    
    def preprocess_all_data(self):
        """
        Preprocesar todos los datasets disponibles.
        
        Returns:
            list: Lista de archivos preprocesados exitosamente
        """
        logger.info("Iniciando preprocesamiento de datos...")
        
        processed_files = []
        data_files = [
            ('kepler_koi_data.csv', 'koi_disposition'),
            ('tess_toi_data.csv', 'tfopwg_disp'),
            ('kepler_confirmed_data.csv', None)  # Los confirmados no necesitan target
        ]
        
        for filename, target_col in data_files:
            filepath = os.path.join(self.data_dir, filename)
            
            if not os.path.exists(filepath):
                logger.warning(f"Archivo no encontrado: {filename}")
                continue
            
            try:
                logger.info(f"Preprocesando {filename}...")
                
                import pandas as pd
                df = pd.read_csv(filepath)
                
                if target_col and target_col in df.columns:
                    # Preprocesar datos
                    result = self.preprocessor.preprocess_pipeline(df, dataset_type='kepler_koi')
                    X_processed = result['X_train']
                    y_processed = result['y_train']
                    
                    # Guardar datos preprocesados
                    processed_filename = f"processed_{filename}"
                    processed_path = os.path.join(self.data_dir, processed_filename)
                    
                    processed_df = pd.DataFrame(X_processed)
                    processed_df['target'] = y_processed
                    processed_df.to_csv(processed_path, index=False)
                    
                    processed_files.append(processed_filename)
                    logger.info(f"✅ {filename} preprocesado exitosamente")
                    
                else:
                    logger.info(f"⏭️ Saltando {filename} (sin columna objetivo válida)")
                    
            except Exception as e:
                logger.error(f"❌ Error al preprocesar {filename}: {e}")
        
        logger.info(f"Preprocesamiento completado: {len(processed_files)} archivos procesados")
        return processed_files
    
    def train_all_models(self, processed_files=None):
        """
        Entrenar modelos usando exclusivamente PyTorch en todos los datasets preprocesados.
        
        Args:
            processed_files (list): Lista de archivos preprocesados. Si es None, busca automáticamente.
            
        Returns:
            dict: Resultados del entrenamiento por archivo
        """
        logger.info("Iniciando entrenamiento de modelos (PyTorch)...")
        
        if processed_files is None:
            processed_files = [f for f in os.listdir(self.data_dir) 
                             if f.startswith('processed_') and f.endswith('.csv')]
        
        if not processed_files:
            logger.error("No hay archivos preprocesados disponibles")
            return {}
        
        all_results = {}
        
        for filename in processed_files:
            filepath = os.path.join(self.data_dir, filename)
            
            try:
                logger.info(f"Entrenando modelos con {filename}...")
                
                import pandas as pd
                df = pd.read_csv(filepath)
                
                # Separar características y target
                X = df.drop('target', axis=1)
                y = df['target']
                
                # Dividir en entrenamiento y validación
                from sklearn.model_selection import train_test_split
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
                
                # Entrenar modelo PyTorch
                self.logger.info("🚀 Iniciando entrenamiento con PyTorch...")
                pytorch_results = self.pytorch_trainer.train_model(
                    X_train, y_train, X_val, y_val,
                    epochs=100,
                    batch_size=32,
                    learning_rate=0.001
                )
                
                # Guardar modelo PyTorch
                dataset_name_for_torch = filename.replace('processed_', '').replace('.csv', '')
                torch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                pytorch_model_path = os.path.join(
                    self.models_dir, f'pytorch_model_{dataset_name_for_torch}_{torch_timestamp}.pth'
                )
                self.pytorch_trainer.save_model(pytorch_model_path)
                
                # Evaluar modelo PyTorch
                pytorch_metrics, pytorch_proba, pytorch_pred = self.pytorch_trainer.evaluate_model(X_val, y_val)
                
                self.logger.info(f"✅ Modelo PyTorch entrenado - Accuracy: {pytorch_metrics['accuracy']:.4f}")
                
                # Combinar resultados
                all_results[filename] = {
                    'pytorch': {
                        'model': 'pytorch',
                        'metrics': pytorch_metrics,
                        'training_history': pytorch_results,
                        'model_path': pytorch_model_path
                    }
                }
                
            except Exception as e:
                self.logger.error(f"Error al entrenar con {filename}: {e}")
        
        logger.info(f"Entrenamiento completado para {len(all_results)} datasets")
        return all_results
    
    def run_full_pipeline(self):
        """
        Ejecutar el pipeline completo: descarga, preprocesamiento y entrenamiento.
        
        Returns:
            bool: True si el pipeline se ejecutó exitosamente
        """
        logger.info("🚀 Iniciando pipeline completo del sistema...")
        
        try:
            # Paso 1: Descargar datos
            logger.info("📥 Paso 1: Descargando datos...")
            if not self.download_all_data():
                logger.error("Error en la descarga de datos")
                return False
            
            # Paso 2: Preprocesar datos
            logger.info("🔧 Paso 2: Preprocesando datos...")
            processed_files = self.preprocess_all_data()
            if not processed_files:
                logger.error("Error en el preprocesamiento")
                return False
            
            # Paso 3: Entrenar modelos
            logger.info("🤖 Paso 3: Entrenando modelos...")
            results = self.train_all_models(processed_files)
            if not results:
                logger.error("Error en el entrenamiento")
                return False
            
            logger.info("✅ Pipeline completo ejecutado exitosamente!")
            logger.info("🌐 Puedes ejecutar la interfaz web con: streamlit run src/ui_app.py")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error en el pipeline: {e}")
            return False
    
    def launch_web_interface(self):
        """
        Lanzar la interfaz web de Streamlit.
        """
        logger.info("🌐 Lanzando interfaz web...")
        
        try:
            ui_path = os.path.join(self.base_dir, 'src', 'ui_app.py')
            
            if not os.path.exists(ui_path):
                logger.error(f"Archivo de interfaz no encontrado: {ui_path}")
                return False
            
            # Ejecutar Streamlit
            cmd = [sys.executable, '-m', 'streamlit', 'run', ui_path]
            logger.info(f"Ejecutando: {' '.join(cmd)}")
            
            subprocess.run(cmd)
            
        except Exception as e:
            logger.error(f"Error al lanzar interfaz web: {e}")
            return False
    
    def show_system_status(self):
        """Mostrar el estado actual del sistema."""
        logger.info("📊 Estado del Sistema de IA para Exoplanetas")
        logger.info("=" * 50)
        
        # Verificar datos
        data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        logger.info(f"📁 Archivos de datos: {len(data_files)}")
        for f in data_files:
            logger.info(f"   - {f}")
        
        # Verificar modelos
        pytorch_models = [f for f in os.listdir(self.models_dir) if f.endswith('.pth')]
        logger.info(f"🤖 Modelos PyTorch entrenados: {len(pytorch_models)}")
        for f in pytorch_models[:5]:  # Mostrar solo los primeros 5
            logger.info(f"   - {f}")
        if len(pytorch_models) > 5:
            logger.info(f"   ... y {len(pytorch_models) - 5} más")
        
        # Verificar conexión API
        try:
            if self.data_loader.test_api_connection():
                logger.info("🟢 Conexión API NASA: OK")
            else:
                logger.info("🔴 Conexión API NASA: Error")
        except:
            logger.info("🔴 Conexión API NASA: No disponible")
        
        logger.info("=" * 50)

def main():
    """Función principal del sistema."""
    parser = argparse.ArgumentParser(
        description="Sistema Inteligente de Detección de Exoplanetas",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python main.py --download          # Solo descargar datos
  python main.py --preprocess        # Solo preprocesar datos
  python main.py --train             # Solo entrenar modelos
  python main.py --pipeline          # Ejecutar pipeline completo
  python main.py --web               # Lanzar interfaz web
  python main.py --status            # Mostrar estado del sistema
        """
    )
    
    parser.add_argument('--download', action='store_true',
                       help='Descargar datos de NASA')
    parser.add_argument('--preprocess', action='store_true',
                       help='Preprocesar datos existentes')
    parser.add_argument('--train', action='store_true',
                       help='Entrenar modelos ML')
    parser.add_argument('--pipeline', action='store_true',
                       help='Ejecutar pipeline completo')
    parser.add_argument('--web', action='store_true',
                       help='Lanzar interfaz web Streamlit')
    parser.add_argument('--status', action='store_true',
                       help='Mostrar estado del sistema')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Modo verbose')
    
    args = parser.parse_args()
    
    # Configurar nivel de logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Crear instancia del sistema
    system = ExoplanetAISystem()
    
    # Ejecutar acción solicitada
    if args.status:
        system.show_system_status()
    elif args.download:
        system.download_all_data()
    elif args.preprocess:
        system.preprocess_all_data()
    elif args.train:
        system.train_all_models()
    elif args.pipeline:
        system.run_full_pipeline()
    elif args.web:
        system.launch_web_interface()
    else:
        # Si no se especifica ninguna acción, mostrar ayuda y ejecutar pipeline
        parser.print_help()
        print("\n" + "="*60)
        print("🚀 Ejecutando pipeline completo por defecto...")
        print("="*60)
        
        if system.run_full_pipeline():
            print("\n" + "="*60)
            print("✅ Sistema listo!")
            print("🌐 Para usar la interfaz web, ejecuta:")
            print("   python main.py --web")
            print("📊 Para ver el estado del sistema:")
            print("   python main.py --status")
            print("="*60)

if __name__ == "__main__":
    main()