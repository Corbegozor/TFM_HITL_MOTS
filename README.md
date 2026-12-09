# APPLE-MOTS HITL POC

Aplicación local para reproducir una secuencia, ejecutar YOLO-seg + ByteTrack,
corregir la identidad de un track y segmentar la instancia revisada con SAM 2.
La interfaz React/TypeScript se comunica con FastAPI mediante REST.
El historial fechado de acciones y decisiones está en
[docs/T3/POC_DECISION_LOG.md](docs/T3/POC_DECISION_LOG.md); la especificación
saneada está en [docs/T3/POC_SPEC.md](docs/T3/POC_SPEC.md); el diseño de
arquitectura objetivo y sus diagramas están en
[docs/T3/T3_ARCHITECTURE_DESIGN_DRAFT.md](docs/T3/T3_ARCHITECTURE_DESIGN_DRAFT.md).

## Requisitos

- Python 3.11 o posterior.
- Node.js compatible con Vite 8.
- GPU NVIDIA recomendada para la inferencia interactiva; se puede seleccionar
  CPU mediante `POC_DEVICE=cpu`.
- El dataset APPLE-MOTS, que no se distribuye con el repositorio. Configura
  `POC_DATASET_ROOT` si no está en la ubicación local predeterminada.

## Backend

Desde PowerShell, en `backend`:

```powershell
py -3.13 -m venv .venv
# En Windows con GPU NVIDIA, instalar primero la build CUDA oficial de PyTorch:
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Si no se dispone de GPU NVIDIA, se puede omitir el paso CUDA y usar PyTorch CPU.
La API muestra en `/api/health` el dispositivo que realmente ha seleccionado.

La API queda disponible en `http://127.0.0.1:8000`; su esquema interactivo está
en `http://127.0.0.1:8000/docs`.

## Frontend

En otra terminal, desde `frontend`:

```powershell
npm.cmd install
npm.cmd run dev
```

Abrir `http://localhost:5173`. Vite reenvía `/api` al backend local.

## Modelos y datos

Por defecto, Ultralytics carga `yolo26n-seg.pt` con ByteTrack y `sam2.1_t.pt`.
Los pesos se descargan desde Ultralytics al primer uso si no existen en su caché.
El backend verifica que el modelo YOLO tenga la clase `apple`; si no, requiere un
checkpoint de segmentación compatible. Los modelos se pueden cambiar mediante:

- `POC_YOLO_MODEL`
- `POC_YOLO_CONFIDENCE` (umbral de confianza entre `0` y `1`, predeterminado `0.25`)
- `POC_SAM2_MODEL`
- `POC_TRACKER_CONFIG`
- `POC_DEVICE` (`auto`, `0` o `cpu`)
- `POC_DATASET_ROOT`

El fine-tuning descrito más abajo se ejecutó localmente con APPLE-MOTS en una
RTX 3060. El checkpoint `best.pt` no está incluido en el repositorio. Para
usar la aplicación recién clonada, deja `POC_YOLO_MODEL` sin definir: Ultralytics
usará `yolo26n-seg.pt` y lo descargará si hace falta (se requiere acceso a
internet la primera vez). El modelo SAM 2 también se descarga en su primer uso
si no está en la caché local.

El siguiente comando es opcional: solo funciona después de reproducir el
entrenamiento indicado abajo o de obtener `best.pt` por separado y colocarlo en
esa ruta. Desde `backend`:

```powershell
$env:POC_YOLO_MODEL = (Resolve-Path '..\.poc\training-runs\apple-mots-yolo26n-seg\weights\best.pt').Path
$env:POC_YOLO_CONFIDENCE = '0.25'
$env:POC_DEVICE = '0'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

El entrenamiento y la inferencia se ejecutan localmente con PyTorch/Ultralytics.
La variable `POC_YOLO_MODEL` permite seleccionar el checkpoint ajustado, volver
al checkpoint base o elegir otro modelo. YOLO-seg detecta y genera máscaras;
ByteTrack asigna y mantiene IDs entre frames. El umbral YOLO y la configuración
de ByteTrack se pueden ajustar por separado y quedan registrados por sesión.

La evaluación en las secuencias de validación confirma que el checkpoint base
omitía la mayoría de las instancias. El checkpoint ajustado mejora la detección:
a resolución 640 y `conf=0.25` alcanza precisión 0.787 y recall 0.737; a 960,
precisión 0.811 y recall 0.822. ByteTrack sigue teniendo IDF1 bajo y variable,
así que el fine-tuning mejora la detección pero no resuelve por sí solo la
continuidad de identidades. Los pesos permanecen congelados durante cada sesión.
Los informes comparativos locales están en
`.poc\finetuned-validation-640-evaluation.json` y
`.poc\finetuned-validation-960-evaluation.json`; no se incluyen en el repositorio.
Por tanto, los resultados de la tabla son el registro del experimento realizado,
no una evaluación que el nuevo clon pueda repetir sin obtener APPLE-MOTS y
ejecutar sus propios comandos de evaluación.

Para una detección existente, la caja YOLO sirve como prompt de SAM 2. En modo
feedback también se puede añadir una manzana omitida: activa **Añadir objeto
omitido**, marca puntos positivos con clic izquierdo y puntos negativos con clic
derecho, revisa los puntos, asigna un ID libre y pulsa **Segmentar y añadir**.
SAM 2 genera la máscara del frame actual y su caja inicializa un track manual.
ByteTrack intentará conservar ese ID si YOLO detecta la instancia en frames
posteriores; no se garantiza continuidad si el detector sigue omitiéndola.
El alta solo se permite sobre el último frame procesado de la sesión.

El ID, los puntos, el frame y la máscara se guardan en la auditoría SQLite y en
los artefactos locales para evaluación o posible entrenamiento offline posterior.
Los pesos no se actualizan ni se entrena el modelo durante la sesión. Las máscaras
SAM 2 no se propagan automáticamente a otros frames.

## Contenido local excluido

El repositorio contiene el código, pruebas, manifiestos y documentación
saneada. El dataset, las imágenes y etiquetas convertidas, los checkpoints
`*.pt`/`*.pth`, los resultados `.poc`, la base de auditoría, secretos, entornos
virtuales, cachés y builds son locales y están excluidos por `.gitignore`.
Obtén los datos y checkpoints según sus respectivas licencias; no se incluyen
ni se redistribuyen aquí.

## Evaluación offline de detección y tracking

Desde `backend`, validar primero el emparejamiento de imágenes y máscaras:

```powershell
.\.venv\Scripts\python.exe -m app.validate_dataset
```

La herramienta comprueba nombres de frames, dimensiones y máscaras `uint16`.
Actualmente identifica una máscara huérfana `instances\0010\000096.png` en
`testing\0010`; no elimina ni modifica datos, y termina con error para que el
desfase no pase inadvertido.

Para medir el baseline sin tocar la partición de test:

```powershell
.\.venv\Scripts\python.exe -m app.evaluate_mots `
  --split train `
  --model yolo26n-seg.pt `
  --confidence-thresholds 0.01,0.025,0.05,0.1,0.15,0.25 `
  --track-confidence 0.05 `
  --imgsz 640 `
  --output ..\.poc\train-baseline-evaluation.json
```

El informe separa métricas del detector (precisión, recall y IoU de máscaras
emparejadas por IoU ≥ 0.5) de la evaluación ByteTrack (recall de objetos por
frame, IDF1, cambios de ID y fragmentaciones). También reporta el área media de
las máscaras de objetos emparejados y omitidos para detectar sesgos por tamaño.
APPLE-MOTS no se ha validado con etiquetas explícitas de oclusión, así que el
informe no atribuye fallos a oclusiones. Incluye perfiles ByteTrack
predeterminado y de umbrales bajos. La selección de umbrales debe hacerse en
secuencias de desarrollo y no en `testing`; `--split testing` requiere
`--final-test` y no debe usarse para ajustar parámetros.
Estas medidas son diagnósticos internos con emparejamiento por IoU de máscara,
no una implementación certificada de las métricas oficiales MOTS.

Para la selección de modelo/configuración, mantener secuencias completas
separadas: `train/0001`–`train/0004` para entrenamiento y `train/0000,0005`
para validación. Reservar `testing` para la evaluación final. Comparar tamaños
de inferencia (por ejemplo, 640 y 960) en validación antes de fine-tuning, ya
que los frutos pequeños pueden perderse al reducir la resolución.

El experimento offline se justificó por las omisiones medidas del detector y se
ejecutó con particiones por secuencias completas. Si se repite, debe compararse
con el mismo protocolo; los pesos permanecen congelados durante las sesiones
interactivas.

El conversor crea un dataset YOLO-seg bajo `.poc`, reutiliza imágenes con
hard links cuando es posible y genera etiquetas desde las máscaras APPLE-MOTS:

```powershell
.\.venv\Scripts\python.exe -m app.prepare_yolo_seg_dataset
```

La separación predeterminada es `train/0001`–`train/0004` para entrenamiento y
`train/0000,0005` para validación; nunca incluye `testing`. El conversor representa
cada ID con su contorno exterior más grande y reporta los componentes
desconectados omitidos. En la conversión usada para el experimento se generaron
62.899 instancias y se omitieron 3 componentes desconectados.

El fine-tuning local se ejecutó con 30 épocas, `imgsz=960`, `batch=2`, semilla 42
y dispositivo CUDA `0`; la RTX 3060 completó el entrenamiento en unos 70 minutos.
La línea de comandos para reproducirlo, si se desea crear otra ejecución, es:

```powershell
.\.venv\Scripts\python.exe -m app.train_yolo_seg `
  --data ..\.poc\apple-mots-yolo-seg\apple_mots.yaml `
  --epochs 30 `
  --imgsz 960 `
  --batch 2
```

El mejor checkpoint está en
`.poc\training-runs\apple-mots-yolo26n-seg\weights\best.pt`. La comparación
con el baseline se hizo en las mismas secuencias de validación, a 640 y 960, con
matching por máscara IoU ≥ 0.5. El F1 diagnóstico agregado máximo fue 0.761 a
640 y 0.817 a 960, ambos a `conf=0.25`. Son medidas diagnósticas, no MOTS
oficiales; `testing` sigue reservado para evaluación final y no se usó para
seleccionar el checkpoint.

## Semántica de la corrección

La identidad corregida se guarda en el objeto `STrack` activo de ByteTrack y
se conserva cuando ByteTrack asocia detecciones posteriores con ese objeto. El
ID técnico `track_id` se mantiene intacto para no interferir con la asociación
interna del tracker; la identidad corregida es la que se publica en la interfaz.
Si el ID elegido pertenece a un track perdido, ese track antiguo se retira y el
track activo recupera la identidad; el mismo ID no se puede asignar mientras
pertenezca a otro track activo. Esto evita publicar dos manzanas activas con una
misma identidad.
Esto no cambia los pesos YOLO ni el algoritmo Kalman/asociación de ByteTrack.
SAM 2 segmenta el frame revisado; no se propaga automáticamente la máscara a
otros frames.

La condición de control desactiva el endpoint de feedback. Para comparar
condiciones se debe iniciar una sesión nueva con la misma secuencia y el mismo
baseline. El audit log se guarda en `.poc\audit.sqlite3`; los modelos y
artefactos no se guardan en el repositorio.
