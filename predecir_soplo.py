"""
predecir_soplo.py

Script de INFERENCIA: Carga los modelos ya entrenados y predice si un audio
nuevo tiene soplo cardíaco. No necesita re-entrenar (toma segundos, no horas).

Si el audio es Sano (Absent), se muestra un mensaje de "No se detectó anomalía".
Si se detecta un Soplo (Present), el script localiza los picos de energía (los momentos
donde se escucha el soplo con más intensidad) y muestra un zoom en el espectrograma
de esa región específica del soplo.
"""

# ==============================================================================
# 0. CONFIGURACIÓN DEL ENTORNO (COLAB VS LOCAL)
# ==============================================================================

import os
import sys

# Detectar si estamos en Kaggle, Colab o Local
if os.path.exists('/kaggle') or 'KAGGLE_KERNEL_RUN_TYPE' in os.environ:
    print("Ejecutando en Kaggle Notebook.")
    PROJECT_DIR = '/kaggle/working'
    os.chdir(PROJECT_DIR)
elif 'google.colab' in sys.modules or os.path.exists('/content'):
    print("Ejecutando en Google Colab. Montando Drive...")
    from google.colab import drive
    drive.mount('/content/drive')
    import subprocess
    subprocess.check_call(['pip', 'install', '-q', 'librosa'])
    PROJECT_DIR = '/content/drive/MyDrive/Proyecto IA'
    os.chdir(PROJECT_DIR)
else:
    print("Ejecutando de forma LOCAL (Windows/Linux/Mac).")
    # En local usa la carpeta actual de trabajo
    PROJECT_DIR = os.getcwd()




# ==============================================================================
# 1. IMPORTS
# ==============================================================================

import numpy as np
import librosa
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt

# ==============================================================================
# 2. CONFIGURACIÓN
# ==============================================================================

IMG_SIZE = 128
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048
CLASS_NAMES = ['Absent', 'Present', 'Unknown']
N_FOLDS = 5

# Buscar la ruta de los modelos de forma inteligente
RESULTS_DIR = 'results'

# Si estamos en Kaggle, los modelos suelen estar en /kaggle/input (como dataset o salida vinculada)
if os.path.exists('/kaggle'):
    import glob
    model_paths = glob.glob('/kaggle/input/**/*.keras', recursive=True)
    if model_paths:
        RESULTS_DIR = os.path.dirname(model_paths[0])
        print(f"Kaggle: Modelos detectados automáticamente en: {RESULTS_DIR}")
    else:
        # Si no están en input, buscar en working
        if os.path.exists('/kaggle/working/results'):
            RESULTS_DIR = '/kaggle/working/results'
            print("Kaggle: Usando modelos en /kaggle/working/results")
elif os.path.exists('/content'):
    # En colab, buscar en el drive
    if os.path.exists('/content/drive/MyDrive/Proyecto IA/results'):
        RESULTS_DIR = '/content/drive/MyDrive/Proyecto IA/results'
        print("Colab: Usando modelos en Drive.")

# ==============================================================================
# 3. FUNCIONES
# ==============================================================================

@keras.utils.register_keras_serializable()
def sparse_categorical_focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    y_true_one_hot = tf.one_hot(tf.cast(tf.reshape(y_true, [-1]), tf.int32), depth=tf.shape(y_pred)[-1])
    epsilon = K.epsilon()
    y_pred = K.clip(y_pred, epsilon, 1. - epsilon)
    cross_entropy = -y_true_one_hot * K.log(y_pred)
    loss_weight = alpha * K.pow(1 - y_pred, gamma)
    focal_loss = loss_weight * cross_entropy
    return K.sum(focal_loss, axis=-1)


def cargar_modelos():
    """Carga los modelos entrenados en results/."""
    modelos = []
    for fold in range(1, N_FOLDS + 1):
        model_path = os.path.join(RESULTS_DIR, f'crnn_model_fold_{fold}.keras')
        if os.path.exists(model_path):
            modelo = keras.models.load_model(
                model_path,
                custom_objects={'sparse_categorical_focal_loss': sparse_categorical_focal_loss}
            )
            modelos.append(modelo)
            print(f"  ✓ Modelo fold {fold} cargado")
        else:
            print(f"  ✗ Modelo fold {fold} NO encontrado en {model_path}")

    if not modelos:
        single_path = os.path.join(RESULTS_DIR, 'crnn_model.keras')
        if os.path.exists(single_path):
            modelo = keras.models.load_model(
                single_path,
                custom_objects={'sparse_categorical_focal_loss': sparse_categorical_focal_loss}
            )
            modelos.append(modelo)
            print(f"  ✓ Modelo único cargado")

    if not modelos:
        raise FileNotFoundError("No hay modelos guardados. Entrena primero con main_colab.py.")
    return modelos


def audio_a_espectrograma(audio_path):
    """Convierte audio a espectrograma mel."""
    signal, sr = librosa.load(audio_path, sr=None)
    mel_spec = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    img = cv2.resize(log_mel_spec, (IMG_SIZE, IMG_SIZE))
    return img[np.newaxis, ..., np.newaxis], signal, sr


def detectar_pico_soplo(signal, sr, window_sec=0.6):
    """Detecta el segmento de mayor energía (pico del soplo/latido)."""
    # 1. Envolvente de amplitud absoluta
    envelope = np.abs(signal)
    
    # 2. Suavizar la envolvente usando media móvil (filtro de energía)
    window_len = int(sr * 0.15)  # Ventana de 150ms
    energy = np.convolve(envelope, np.ones(window_len)/window_len, mode='same')
    
    # 3. Encontrar el índice del pico de mayor energía
    max_idx = np.argmax(energy)
    
    # 4. Extraer ventana alrededor del pico
    half_window = int(sr * (window_sec / 2))
    start = max(0, max_idx - half_window)
    end = min(len(signal), max_idx + half_window)
    
    return signal[start:end], start / sr, end / sr


def predecir_audio(audio_path, modelos=None):
    """
    Predice y grafica los resultados del audio clínico.
    """
    print(f"\n============================================================")
    print(f"  ANALIZANDO REGISTRO CARDÍACO: {os.path.basename(audio_path)}")
    print(f"============================================================")

    if modelos is None:
        modelos = cargar_modelos()

    # Procesamiento del Audio
    espectrograma, signal, sr = audio_a_espectrograma(audio_path)
    duracion = len(signal) / sr

    # Ensemble de Predicciones
    predicciones = [model.predict(espectrograma, verbose=0)[0] for model in modelos]
    probabilidades = np.mean(predicciones, axis=0)
    clase_idx = np.argmax(probabilidades)
    clase_nombre = CLASS_NAMES[clase_idx]
    confianza = probabilidades[clase_idx] * 100

    # 1. CASO: AUSENCIA DE SOPLO (Absent - SANO)
    if clase_nombre == 'Absent':
        print("\n" + "🟢"*15)
        print("  RESULTADO: NO SE DETECTÓ SOPLO CARDÍACO (Paciente Sano)")
        print(f"  Confianza del diagnóstico: {confianza:.2f}%")
        print("  El ritmo cardíaco se muestra regular y sin soplos audibles.")
        print("🟢"*15 + "\n")

        # Gráfica para paciente Sano
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Audio limpio
        axes[0].plot(np.linspace(0, duracion, len(signal)), signal, color='#2ecc71', linewidth=0.5)
        axes[0].set_title('Fonocardiograma (Registro Limpio - Sin Anomalías)', fontsize=12, weight='bold')
        axes[0].set_xlabel('Tiempo (s)')
        axes[0].set_ylabel('Amplitud')
        
        # Espectrograma de control
        img_spec = axes[1].imshow(espectrograma[0, :, :, 0], aspect='auto', origin='lower', cmap='viridis')
        axes[1].set_title('Espectrograma de Control (Frecuencias Normales)', fontsize=12, weight='bold')
        axes[1].set_xlabel('Tiempo (Mel-bins)')
        axes[1].set_ylabel('Frecuencia (Mel)')
        plt.colorbar(img_spec, ax=axes[1], label='Intensidad (dB)')
        
        plt.tight_layout()
        plt.show()

    # 2. CASO: SOPLO DETECTADO (Present)
    elif clase_nombre == 'Present':
        print("\n" + "🔴"*15)
        print("  🚨 ¡ALERTA: SOPLO CARDÍACO DETECTADO! (Present)")
        print(f"  Confianza del diagnóstico: {confianza:.2f}%")
        print("  Se detectaron frecuencias anómalas de flujo turbulento.")
        print("🔴"*15 + "\n")

        # Detectar el pico donde ocurre el soplo con más fuerza
        segmento_soplo, t_start, t_end = detectar_pico_soplo(signal, sr)
        
        # Espectrograma específico del pico del soplo
        mel_pico = librosa.feature.melspectrogram(y=segmento_soplo, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
        log_mel_pico = librosa.power_to_db(mel_pico, ref=np.max)

        # Gráfica de diagnóstico detallada
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Fonocardiograma completo y marcador del pico
        t_vector = np.linspace(0, duracion, len(signal))
        axes[0].plot(t_vector, signal, color='gray', alpha=0.5, linewidth=0.5)
        axes[0].axvspan(t_start, t_end, color='red', alpha=0.3, label='Segmento Turbulento (Soplo)')
        axes[0].set_title('Localización Temporal del Soplo', fontsize=12, weight='bold')
        axes[0].set_xlabel('Tiempo (s)')
        axes[0].set_ylabel('Amplitud')
        axes[0].legend()

        # Zoom al pico (Forma de onda)
        t_zoom = np.linspace(t_start, t_end, len(segmento_soplo))
        axes[1].plot(t_zoom, segmento_soplo, color='#e74c3c', linewidth=0.8)
        axes[1].set_title('Detalle del Pico de Turbulencia', fontsize=12, weight='bold')
        axes[1].set_xlabel('Tiempo (s)')
        axes[1].set_ylabel('Amplitud')

        # Espectrograma del pico (Evidencia visual del soplo)
        img_soplo = axes[2].imshow(log_mel_pico, aspect='auto', origin='lower', cmap='magma')
        axes[2].set_title('Espectrograma del Soplo (Picos Clínicos)', fontsize=12, weight='bold')
        axes[2].set_xlabel('Tiempo (Ventanas)')
        axes[2].set_ylabel('Frecuencia (Mel)')
        plt.colorbar(img_soplo, ax=axes[2], label='Energía (dB)')

        plt.tight_layout()
        plt.show()

    # 3. CASO: DESCONOCIDO/RUIDO (Unknown)
    else:
        print("\n" + "🟡"*15)
        print("  RESULTADO: ESTADO INDETERMINADO / CALIDAD INSUFICIENTE")
        print(f"  Confianza: {confianza:.2f}%")
        print("  El audio contiene mucho ruido o el soplo no es claro.")
        print("🟡"*15 + "\n")

        # Gráfica estándar
        plt.figure(figsize=(10, 4))
        plt.plot(np.linspace(0, duracion, len(signal)), signal, color='#f39c12', linewidth=0.5)
        plt.title('Registro con Calidad Indeterminada')
        plt.xlabel('Tiempo (s)')
        plt.show()

    return {
        'archivo': os.path.basename(audio_path),
        'prediccion': clase_nombre,
        'confianza': confianza,
        'probabilidades': {nombre: float(prob) for nombre, prob in zip(CLASS_NAMES, probabilidades)}
    }

if __name__ == '__main__':
    # Cargar modelos
    modelos_cargados = cargar_modelos()

    # Si se pasa un argumento por línea de comandos, usarlo como ruta del audio
    if len(sys.argv) > 1:
        AUDIO_PRUEBA = sys.argv[1]
    else:
        AUDIO_PRUEBA = "training_data/2530_AV.wav"

    print(f"\n--- Iniciando predicción para: {AUDIO_PRUEBA} ---")
    if os.path.exists(AUDIO_PRUEBA):
        predecir_audio(AUDIO_PRUEBA, modelos=modelos_cargados)
    else:
        print(f"ERROR: No se encontró el archivo de audio en: {AUDIO_PRUEBA}")

