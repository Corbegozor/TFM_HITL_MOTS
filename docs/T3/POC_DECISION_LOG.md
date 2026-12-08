# Registro de decisiones de la POC

Esta copia registra decisiones técnicas y resultados sin rutas específicas de
una máquina ni enlaces a materiales privados del workspace.

## 2026-12-06

- El fine-tuning es un experimento offline y condicional; los pesos permanecen
  congelados durante las sesiones interactivas.
- Medir por separado el detector/segmentador y la asociación de identidades
  de ByteTrack.
- Dividir los datos por secuencias completas; reservar `testing` para la
  evaluación final, sin usarlo para entrenar ni ajustar umbrales.
- Auditar el emparejamiento de imágenes y máscaras por nombre de frame. Sigue
  sin resolverse la máscara huérfana `testing/0010/000096.png`; no se modificó
  el dataset original.
- El baseline completo de `train` y las comparaciones de inferencia a 640 y
  960 confirmaron muchas omisiones del detector y justificaron el experimento
  de fine-tuning offline.

## 2026-12-07

- Se prepararon etiquetas YOLO-seg con `train/0001`–`0004` para entrenamiento
  y `train/0000,0005` para validación. La conversión generó 925 frames de
  entrenamiento, 222 de validación, 62.899 instancias y omitió 3 componentes
  desconectados.
- Se ajustó Ultralytics `yolo26n-seg.pt` durante 30 épocas, tamaño de imagen
  960, batch 2 y semilla 42, con CUDA en una RTX 3060 local. No se utilizaron
  tokens de Copilot ni un servicio de entrenamiento alojado.
- Con confianza 0,25 y máscara IoU mínimo de 0,5, el detector ajustado obtuvo
  precisión/recall de 0,787/0,737 a 640 y 0,811/0,822 a 960 en validación. El
  baseline preentrenado obtuvo 0,500/aproximadamente 0,0001 y 0,741/0,013.
- El mejor F1 diagnóstico fue 0,761 a 640 y 0,817 a 960. El checkpoint y los
  informes de evaluación sin procesar son artefactos locales, no contenido del
  repositorio.
- La continuidad de identidades de ByteTrack sigue siendo limitada y varía
  entre secuencias de validación. La mejora del detector no demuestra por sí
  sola un tracking MOTS exitoso.

## 2026-12-08

- Las correcciones de identidad pueden recuperar un ID de un track perdido,
  retirando el track anterior. Se rechaza la reutilización si el ID pertenece
  a otro track activo, evitando identidades duplicadas entre tracks actuales.
- La navegación muestra frames procesados en caché al avanzar o retroceder;
  no rebobina el estado del tracker ni permite aplicar feedback a un frame
  histórico.

## Repository hygiene

- No versionar el dataset APPLE-MOTS, las imágenes/etiquetas convertidas,
  checkpoints, bases de datos de auditoría, artefactos de interacción,
  resultados `.poc`, entornos virtuales, cachés ni builds.
- Excluir de la documentación versionada las rutas absolutas y los documentos
  privados del workspace.
- Comprobar las licencias del dataset y los modelos de terceros antes de
  redistribuir datos fuente o pesos.
