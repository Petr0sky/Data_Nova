import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import logging
import os
from datetime import datetime

class ExoplanetNet(nn.Module):
    """Red neuronal para clasificación de exoplanetas (soporta binario y multiclase)"""
    
    def __init__(self, input_size, hidden_sizes=[128, 64, 32], dropout_rate=0.3, num_classes=2):
        super(ExoplanetNet, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Capas ocultas
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Capa de salida (logits)
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
        self.num_classes = num_classes
    
    def forward(self, x):
        # Devuelve logits; Softmax se aplica en evaluación/predicción
        return self.network(x)

class PyTorchTrainer:
    """Entrenador de modelos PyTorch para detección de exoplanetas"""
    
    def __init__(self, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = StandardScaler()
        self.model = None
        self.logger = logging.getLogger(__name__)
        
        print(f"Usando dispositivo: {self.device}")

    def _align_to_scaler_features(self, X):
        """Alinea las características de X a las esperadas por el scaler.

        - Para DataFrame: reindexa columnas usando feature_names_in_, rellenando faltantes con 0 y
          descartando columnas no vistas en el ajuste.
        - Para arrays: ajusta el número de columnas a n_features_in_ mediante recorte o padding con 0.
        """
        n_expected = getattr(self.scaler, 'n_features_in_', None)
        names = getattr(self.scaler, 'feature_names_in_', None)

        # DataFrame: reindex usando nombres de columnas usados en fit y coercionar a numérico
        if isinstance(X, pd.DataFrame):
            if names is not None:
                X_aligned = X.reindex(columns=list(names), fill_value=0)
            else:
                X_aligned = X.copy()
            # Coercionar a numérico y rellenar NaN
            X_coerced = X_aligned.apply(pd.to_numeric, errors='coerce')
            return X_coerced.fillna(0)

        # Array: asegurar forma correcta
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if n_expected is not None:
            if arr.shape[1] < n_expected:
                pad = np.zeros((arr.shape[0], n_expected - arr.shape[1]), dtype=arr.dtype)
                arr = np.concatenate([arr, pad], axis=1)
            elif arr.shape[1] > n_expected:
                arr = arr[:, :n_expected]
        # Rellenar NaN
        arr = np.nan_to_num(arr, nan=0.0)
        return arr
    
    def prepare_data(self, X_train, y_train, X_val, y_val, batch_size=32):
        """Prepara datos; asegura solo características numéricas y retorna loaders."""
        
        # Asegurar que solo se usen columnas numéricas y alinear columnas entre train/val
        if isinstance(X_train, pd.DataFrame):
            X_train_coerced = X_train.apply(pd.to_numeric, errors='coerce')
            X_train_num = X_train_coerced.select_dtypes(include=[np.number]).fillna(0)
        else:
            X_train_num = np.asarray(X_train, dtype=np.float32)
        
        if isinstance(X_val, pd.DataFrame):
            X_val_coerced = X_val.apply(pd.to_numeric, errors='coerce')
            X_val_num = X_val_coerced.select_dtypes(include=[np.number]).fillna(0)
        else:
            X_val_num = np.asarray(X_val, dtype=np.float32)
        
        # Alinear columnas de validación con entrenamiento si son DataFrames
        if isinstance(X_train_num, pd.DataFrame) and isinstance(X_val_num, pd.DataFrame):
            X_val_num = X_val_num.reindex(columns=X_train_num.columns, fill_value=0)
            X_train_scaled = self.scaler.fit_transform(X_train_num.values)
            X_val_scaled = self.scaler.transform(X_val_num.values)
        else:
            X_train_scaled = self.scaler.fit_transform(X_train_num)
            X_val_scaled = self.scaler.transform(X_val_num)
        
        # Asegurar que y_train/y_val sean arreglos numpy 1D
        def to_numpy_1d(y):
            if isinstance(y, (pd.Series, pd.DataFrame)):
                arr = y.values
            else:
                arr = np.asarray(y)
            if arr.ndim > 1:
                arr = np.squeeze(arr)
            return arr.astype(np.int64)

        y_train_arr = to_numpy_1d(y_train)
        y_val_arr = to_numpy_1d(y_val)
        num_classes = int(len(np.unique(y_train_arr)))

        # Convertir a tensores
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_tensor = torch.LongTensor(y_train_arr).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val_scaled).to(self.device)
        y_val_tensor = torch.LongTensor(y_val_arr).to(self.device)
        
        # Crear datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        # Crear dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, X_train_scaled.shape[1], num_classes
    
    def train_model(self, X_train, y_train, X_val, y_val, 
                   epochs=100, batch_size=32, learning_rate=0.001,
                   hidden_sizes=[128, 64, 32], dropout_rate=0.3):
        """Entrena el modelo PyTorch (binario o multiclase)"""
        
        # Preparar datos
        train_loader, val_loader, input_size, num_classes = self.prepare_data(
            X_train, y_train, X_val, y_val, batch_size
        )
        
        # Crear modelo
        self.model = ExoplanetNet(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            dropout_rate=dropout_rate,
            num_classes=num_classes
        ).to(self.device)
        
        # Definir función de pérdida y optimizador (CrossEntropy para logits)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        
        # Listas para almacenar métricas
        train_losses = []
        val_losses = []
        val_accuracies = []
        
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0
        early_stopping_patience = 20
        
        print(f"Iniciando entrenamiento por {epochs} épocas...")
        
        for epoch in range(epochs):
            # Entrenamiento
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Validación
            self.model.eval()
            val_loss = 0.0
            val_predictions = []
            val_targets = []
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    logits_np = outputs.cpu().numpy()
                    val_predictions.extend(np.argmax(logits_np, axis=1))
                    val_targets.extend(batch_y.cpu().numpy())
            
            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            
            # Calcular accuracy
            val_accuracy = accuracy_score(val_targets, np.array(val_predictions))
            val_accuracies.append(val_accuracy)
            
            # Actualizar scheduler
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Imprimir progreso cada 10 épocas
            if (epoch + 1) % 10 == 0:
                print(f"Época {epoch+1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val Acc: {val_accuracy:.4f}")
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping en época {epoch+1}")
                break
        
        # Cargar el mejor modelo
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'best_val_loss': best_val_loss,
            'final_val_accuracy': val_accuracies[-1] if val_accuracies else 0,
            'num_classes': num_classes
        }
    
    def evaluate_model(self, X_test, y_test):
        """Evalúa el modelo entrenado (binario o multiclase)"""
        if self.model is None:
            raise ValueError("El modelo no ha sido entrenado")
        
        # Preparar datos de prueba
        X_test_aligned = self._align_to_scaler_features(X_test)
        X_test_scaled = self.scaler.transform(X_test_aligned)
        X_test_tensor = torch.FloatTensor(X_test_scaled).to(self.device)
        
        # Predicciones
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_test_tensor).cpu().numpy()

        # Convertir y_test a 1D int
        def to_numpy_1d(y):
            if isinstance(y, (pd.Series, pd.DataFrame)):
                arr = y.values
            else:
                arr = np.asarray(y)
            if arr.ndim > 1:
                arr = np.squeeze(arr)
            return arr.astype(np.int64)

        y_test_arr = to_numpy_1d(y_test)

        # Probabilidades y predicciones
        if logits.ndim == 1:
            # Seguridad: convertir a (N,2) si fuera binario anterior
            logits = np.stack([1-logits, logits], axis=1)
        from scipy.special import softmax
        proba = softmax(logits, axis=1)
        preds = np.argmax(logits, axis=1)

        # Métricas
        n_classes = proba.shape[1]
        if n_classes == 2:
            try:
                roc = roc_auc_score(y_test_arr, proba[:, 1])
            except Exception:
                roc = float('nan')
            precision = precision_score(y_test_arr, preds, zero_division=0)
            recall = recall_score(y_test_arr, preds, zero_division=0)
            f1 = f1_score(y_test_arr, preds, zero_division=0)
        else:
            try:
                from sklearn.preprocessing import label_binarize
                y_true_bin = label_binarize(y_test_arr, classes=list(range(n_classes)))
                roc = roc_auc_score(y_true_bin, proba, multi_class='ovr', average='weighted')
            except Exception:
                roc = float('nan')
            precision = precision_score(y_test_arr, preds, average='weighted', zero_division=0)
            recall = recall_score(y_test_arr, preds, average='weighted', zero_division=0)
            f1 = f1_score(y_test_arr, preds, average='weighted', zero_division=0)

        metrics = {
            'accuracy': accuracy_score(y_test_arr, preds),
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc
        }

        return metrics, proba, preds
    
    def predict(self, X):
        """Realiza predicciones con el modelo entrenado (clase por argmax)"""
        if self.model is None:
            raise ValueError("El modelo no ha sido entrenado")
        
        X_aligned = self._align_to_scaler_features(X)
        X_scaled = self.scaler.transform(X_aligned)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_tensor).cpu().numpy()
        return np.argmax(logits, axis=1)

    def predict_single(self, x_row):
        """Predicción para una sola muestra, devuelve (clase, confianza)."""
        if self.model is None:
            raise ValueError("El modelo no ha sido entrenado")
        x_arr = np.asarray(x_row, dtype=np.float32).reshape(1, -1)
        x_aligned = self._align_to_scaler_features(x_arr)
        X_scaled = self.scaler.transform(x_aligned)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_tensor).cpu().numpy()
        from scipy.special import softmax
        proba = softmax(logits, axis=1)
        pred_class = int(np.argmax(proba, axis=1)[0])
        confidence = float(np.max(proba))
        return pred_class, confidence
    
    def save_model(self, filepath):
        """Guarda el modelo entrenado"""
        if self.model is None:
            raise ValueError("El modelo no ha sido entrenado")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler,
            'model_architecture': {
                'input_size': self.model.network[0].in_features,
                'hidden_sizes': [layer.out_features for layer in self.model.network 
                               if isinstance(layer, nn.Linear)][:-1],
                'dropout_rate': 0.3,  # Valor por defecto
                'num_classes': getattr(self.model, 'num_classes', 2)
            }
        }, filepath)
        
        print(f"Modelo guardado en: {filepath}")
    
    def load_model(self, filepath):
        """Carga un modelo previamente entrenado"""
        # En PyTorch 2.6, torch.load usa weights_only=True por defecto.
        # Nuestros checkpoints incluyen objetos como sklearn StandardScaler.
        # Primero usamos el context manager safe_globals para permitir StandardScaler.
        # Si aún falla, hacemos fallback explícito a weights_only=False (archivo de confianza).
        try:
            try:
                from torch.serialization import safe_globals
                from sklearn.preprocessing._data import StandardScaler as _SkStandardScaler
                with safe_globals([_SkStandardScaler]):
                    checkpoint = torch.load(filepath, map_location=self.device)
            except Exception:
                # Si el context manager no está disponible, intentamos carga directa
                checkpoint = torch.load(filepath, map_location=self.device)
        except Exception:
            # Fallback: permitir unpickling completo para nuestros propios checkpoints
            checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        # Recrear modelo
        arch = checkpoint['model_architecture']
        self.model = ExoplanetNet(
            input_size=arch['input_size'],
            hidden_sizes=arch['hidden_sizes'],
            dropout_rate=arch['dropout_rate'],
            num_classes=arch.get('num_classes', 2)
        ).to(self.device)
        
        # Cargar pesos y scaler
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint['scaler']
        
        print(f"Modelo cargado desde: {filepath}")
        return self.model

def main():
    """Función principal para pruebas"""
    # Crear datos sintéticos para prueba
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    X = np.random.randn(n_samples, n_features)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    # Convertir a DataFrame
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    y_df = pd.Series(y, name='target')
    
    # Dividir datos
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_df, test_size=0.2, random_state=42, stratify=y_df
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Entrenar modelo
    trainer = PyTorchTrainer()
    results = trainer.train_model(X_train, y_train, X_val, y_val, epochs=50)
    
    # Evaluar modelo
    metrics, _, _ = trainer.evaluate_model(X_test, y_test)
    
    print("\nResultados del entrenamiento:")
    print(f"Mejor pérdida de validación: {results['best_val_loss']:.4f}")
    print(f"Accuracy final de validación: {results['final_val_accuracy']:.4f}")
    
    print("\nMétricas en conjunto de prueba:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

if __name__ == "__main__":
    main()