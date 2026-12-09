# POC APPLE-MOTS con interacción humana

## Objetivo y alcance

Esta prueba de concepto evalúa un flujo local de tracking y segmentación
multiobjeto (MOTS) de manzanas en vídeo con intervención humana. La persona
puede corregir la identidad de un track o añadir una instancia omitida. La
aplicación registra la interacción y aplica la corrección al estado activo del
tracker.

La interfaz web utiliza React y TypeScript. Un backend Python/FastAPI expone
una API REST. YOLO-seg produce detecciones y máscaras de instancia, ByteTrack
asocia detecciones entre frames y SAM 2 refina una instancia seleccionada o
segmenta una instancia omitida a partir de puntos indicados por el usuario. Los
pesos permanecen congelados durante cada sesión interactiva; las correcciones
manuales no constituyen entrenamiento online.

## Límites de datos y evaluación

- Las imágenes y máscaras de instancia APPLE-MOTS se proporcionan localmente;
  no se incluyen en este repositorio.
- El entrenamiento de desarrollo usa secuencias completas
  `train/0001`–`train/0004`.
- La validación usa secuencias completas `train/0000` y `train/0005`.
- La partición `testing` queda fuera del entrenamiento y del ajuste.
- La auditoría encontró una máscara sin imagen correspondiente en
  `testing/0010` (`000096.png`). No se modificaron los datos originales. La
  discrepancia impide una evaluación completa de test hasta que el propietario
  de los datos la resuelva o documente explícitamente.
- Los scripts reportan matching diagnóstico por IoU de máscaras y métricas de
  tracking. No se presentan como evaluador oficial MOTS certificado.

## Experimento de fine-tuning offline

El fine-tuning se ejecutó localmente después de que la validación mostrara que
el detector preentrenado omitía muchas instancias. La conversión a YOLO-seg
generó 925 frames de entrenamiento, 222 de validación y 62.899 instancias; se
omitieron 3 componentes desconectados al conservar el contorno exterior más
grande.

| Parámetro | Valor |
|---|---|
| Checkpoint inicial | Ultralytics `yolo26n-seg.pt` |
| Datos de entrenamiento | APPLE-MOTS `train/0001`–`train/0004` |
| Datos de validación | APPLE-MOTS `train/0000`, `train/0005` |
| Épocas | 30 |
| Tamaño de imagen | 960 |
| Batch | 2 |
| Semilla | 42 |
| PyTorch | 2.11.0+cu128 |
| Dispositivo | NVIDIA RTX 3060 local, CUDA |
| Duración | Aproximadamente 70 minutos |
| Salida del entrenamiento | `.poc/training-runs/` local; no se versiona |

El checkpoint entrenado se excluye deliberadamente. Para repetir el experimento
hacen falta datos APPLE-MOTS obtenidos legalmente, el checkpoint inicial de
Ultralytics y un entorno local compatible de PyTorch/CUDA.

## Resultados de validación

Resultados diagnósticos en las secuencias de desarrollo reservadas para
validación, con IoU de máscara mínimo de 0,5 y umbral de confianza 0,25:

| Tamaño de inferencia | Modelo | Precisión | Recall | F1 diagnóstico |
|---:|---|---:|---:|---:|
| 640 | Preentrenado | 0,500 | aproximadamente 0,0001 | aproximadamente 0,0002 |
| 640 | Ajustado | 0,787 | 0,737 | 0,761 |
| 960 | Preentrenado | 0,741 | 0,013 | 0,026 |
| 960 | Ajustado | 0,811 | 0,822 | 0,817 |

El fine-tuning mejoró sustancialmente la detección en estas secuencias de
validación. A 960, el IDF1 de ByteTrack siguió siendo variable (0,049 en `0000`
y 0,310 en `0005`); mejorar el recall del detector no resuelve por sí solo la
continuidad de identidades. Son resultados diagnósticos del split y protocolo
indicados, no puntuaciones oficiales MOTS ni una garantía de generalización.

## Reproducir el experimento en local

Instala las dependencias del backend y configura `POC_DATASET_ROOT` para que
apunte al dataset APPLE-MOTS local. Después, desde el directorio `backend`,
prepara las etiquetas YOLO-seg y ejecuta el entrenador offline:

```powershell
$env:POC_DATASET_ROOT = 'C:\path\to\APPLE_MOTS'
.\.venv\Scripts\python.exe -m app.prepare_yolo_seg_dataset
.\.venv\Scripts\python.exe -m app.train_yolo_seg `
  --model yolo26n-seg.pt `
  --data ..\.poc\apple-mots-yolo-seg\apple_mots.yaml `
  --project ..\.poc\training-runs `
  --name apple-mots-yolo26n-seg `
  --epochs 30 `
  --imgsz 960 `
  --batch 2 `
  --device 0
```

El dataset, las imágenes y etiquetas generadas, informes, base de auditoría,
salidas de entrenamiento y checkpoints permanecen en local en rutas ignoradas
por Git. Revisa las licencias y condiciones de redistribución del dataset y de
los modelos antes de utilizarlos.

## Diseño de arquitectura relacionado

El [diseño lógico de arquitectura y alternativas](./T3_ARCHITECTURE_DESIGN_DRAFT.md)
describe una arquitectura objetivo más amplia que la POC implementada. En
particular, el procesamiento de stream en vivo, el selector activo de frames,
la cola de revisión, el replay de estado y las extensiones opcionales de
aprendizaje en sesión y propagación son propuestas, no funcionalidades
implementadas ni validadas por esta POC. La POC actual reproduce secuencias
locales, usa YOLO-seg + ByteTrack y ofrece corrección interactiva del estado;
el fine-tuning documentado se hizo offline. Los diagramas UML y BPMN enlazados
desde el diseño son vistas conceptuales y no implican componentes desplegados.
