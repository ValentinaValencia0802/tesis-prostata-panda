# Detección de tejido con y sin cáncer en imágenes digitales de biopsias prostáticas con máquinas de aprendizaje profundo

**Autora** · Dahian Valentina Valencia Ramos  
**Director** · Humberto Loaiza Correa, Ph.D.  
**Codirectora** · Sandra Esperanza Nope Rodríguez, Ph.D.  
Trabajo de grado de Ingeniería Electrónica, Universidad del Valle, 2026.

## Archivos

- `analisis_imagenes_prostata.ipynb` implementa la clasificación de WSI benignas (ISUP 0) frente a ISUP 5 con descriptores y LDA, SVM y XGBoost, y con ResNet-18 y EfficientNet-B0.
- `casos_train_test.csv` lista los identificadores de las 192 WSI y su partición (`TRAIN` o `TEST`).

## Análisis adicionales

Responden a la revisión del director y leen las salidas de la ejecución principal.

- `cobertura_comun.py` calcula el MCC a cobertura común (80 % y 90 % de los casos), el AURC y el umbral exploratorio con sensibilidad 1 en validación, a partir de las probabilidades guardadas. Solo usa NumPy.
- `ablacion_macenko.ipynb` repite la sonda lineal sobre ResNet-18 congelada sin normalización de Macenko y la compara con DeLong. Se ejecutó en Kaggle (GPU T4) con scikit-learn 1.6.1, la misma versión del cuaderno principal.

## Datos

PANDA (Prostate cANcer graDe Assessment) proviene del reto de Kaggle `prostate-cancer-grade-assessment`. Las WSI originales se descargan por separado tras aceptar las reglas del reto. Los datos de PANDA tienen licencia CC BY-NC-SA 4.0: los ejemplos de parches que conservan las salidas del cuaderno y las etiquetas de `casos_train_test.csv` se derivan de ellos y mantienen esa licencia. Si los usa, cite a Bulten et al., «Artificial intelligence for diagnosis and Gleason grading of prostate cancer: the PANDA challenge», *Nature Medicine* 28, 154–163 (2022).

## Ejecución en Kaggle

El flujo se ejecutó con PANDA como entrada en Kaggle. La etapa de redes se ejecutó con una GPU T4.

- La configuración está en la primera celda de código (celda 2 contando la introducción). Los valores guardados son `MODO = 'final'`, `MUESTRA = None`, `SEMILLA = 42` y `ESCALA_UM = None`.
- Los interruptores son `EJECUTAR_SELECCION`, `EJECUTAR_EXTRACCION`, `EJECUTAR_DESCRIPTORES`, `EJECUTAR_EMBEDDINGS`, `ENTRENAR_REDES` y `BUSCAR_XGB`. En Kaggle, `MODO` ajusta estos valores.
- `cpu` selecciona WSI, extrae parches y calcula descriptores. `gpu` usa los parches preparados para calcular embeddings y ajustar las redes. `final` reutiliza las salidas de las dos etapas, que se adjuntan como entradas de Kaggle.

## Dependencias

Se usó el entorno de Kaggle. Las salidas guardadas muestran Python 3.13.18, NumPy 2.1.3, scikit-learn 1.6.1, XGBoost 3.4.1, PyTorch 2.11.0 y torchvision 0.26.0.

También se importan pandas, OpenCV (`cv2`), tifffile, Matplotlib, SciPy, scikit-image e IPython. La primera celda instala `imagecodecs` en Kaggle para leer las WSI.

## Licencia y cita

El código se distribuye bajo [licencia MIT](LICENSE); los datos derivados de PANDA, bajo CC BY-NC-SA 4.0. Los metadatos de la cita están en [CITATION.cff](CITATION.cff).

Valencia Ramos, D. V. (2026). *Detección de tejido con y sin cáncer en imágenes digitales de biopsias prostáticas con máquinas de aprendizaje profundo* [Software]. Universidad del Valle. DOI: [10.6084/m9.figshare.35258452](https://doi.org/10.6084/m9.figshare.35258452).
