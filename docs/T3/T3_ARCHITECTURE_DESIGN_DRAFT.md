# T3 — Diseño lógico de arquitectura y alternativas

**Estado:** borrador de diseño actualizado con decisiones de arquitectura objetivo (2026-12-09).
**Base:** propuesta de arquitectura y síntesis de literatura técnica. Las notas internas consultadas no se distribuyen en este repositorio; las referencias públicas se listan al final. Las instrucciones del proyecto fijan el objetivo, pero no constituyen evidencia experimental.
**Tecnología concreta para las extensiones futuras:** no seleccionada.
**Alcance:** diseño; no implementa ni valida un sistema ejecutable.

Las decisiones de este borrador describen la **arquitectura objetivo**. No cambian por sí mismas el alcance ni las decisiones de implementación de la POC.

## 1. Objetivo de diseño

Definir un sistema que procese un video stream de manzanas como frames temporales y produzca máscaras de instancia e identidades de track. El usuario debe poder revisar casos seleccionados, corregirlos y hacer que el feedback válido influya en el tracking de frames posteriores durante la sesión activa. La interfaz y el registro deben permitir observar ese efecto; la mejora de calidad se debe comprobar con una evaluación adecuada.

El contenido del stream puede cambiar entre sesiones y sus frames no deben asumirse idénticos ni llegar siempre con una cadencia fija. El dron es contexto posible de captura, no parte del sistema a diseñar: control, navegación, planificación de vuelo y adquisición quedan fuera de alcance.

## 2. Evidencia local y límites

### Datos disponibles

La estructura de APPLE-MOTS inspeccionada localmente contiene seis secuencias bajo `train/images` y seis bajo `testing/images`, con distinta cantidad de frames (p. ej., 71 en `train/images/0000`, 486 en `train/images/0004` y 322 en `testing/images/0008`). Hay directorios paralelos de `instances` con máscaras de instancia y nombres de frame secuenciales. El dataset no se incluye en el repositorio.

Esto permite diseñar y probar reproducción de secuencias de distinta duración; **no** demuestra que el corpus cubra todos los formatos, tasas de llegada o discontinuidades de un stream de dron. En la estructura de PNG inspeccionada no se identificaron timestamps de captura. El adaptador debe conservar los índices disponibles y el requisito de timestamps externos queda pendiente de confirmar.

Una utilidad exploratoria del dataset compara máscaras de frames adyacentes y resume IDs compartidos, nuevos y desaparecidos; no debe confundirse con un evaluador completo de MOTS. Esa utilidad y el dataset no se incluyen en el repositorio.

### Evidencia que informa alternativas

- MOTS requiere tanto máscaras como identidades temporales. MOTSA/sMOTSA y MOTSP describen dimensiones distintas; MOTSP por sí sola puede ocultar baja cobertura.
- El aprendizaje activo en stream puede decidir sobre cada muestra entrante, pero las decisiones locales requieren calibración y pueden carecer de contexto de conjunto.
- Incertidumbre, diversidad, estrategias híbridas y muestreo aleatorio tienen trade-offs; no se ha demostrado una política como mejor para APPLE-MOTS.
- La propagación interactiva de máscaras en vídeo es una alternativa de corrección, no una solución de identidad MOTS; métricas y tiempos publicados para SAM 2 corresponden a sus protocolos propios.
- El ajuste continuo puede añadir latencia y riesgo de inestabilidad/olvido; la literatura no demuestra el beneficio de actualizar pesos por cada corrección en APPLE-MOTS.
- Asociación por movimiento, apariencia o detecciones de baja confianza son comparadores posibles, no resultados transferibles directamente de benchmarks de personas a manzanas.

## 3. Estructura de la descripción (alineamiento mínimo con ISO/IEC/IEEE 42010:2022)

No se había aplicado 42010 a las iteraciones anteriores. Esta versión incorpora una estructura mínima de descripción de arquitectura: sistema de interés y contexto, interesados y preocupaciones, puntos de vista y vistas, correspondencias entre vistas y rationale de decisiones. Es un **alineamiento de trabajo**, no una declaración de conformidad formal con el estándar completo.

ISO/IEC/IEEE 42010 define requisitos para estructurar y expresar una descripción de arquitectura; no prescribe un proceso de diseño ni impone una notación gráfica. UML 2.x y BPMN 2.0 se eligen aquí como lenguajes/model kinds complementarios para expresar las vistas, no porque 42010 exija esas notaciones.

### Sistema de interés y contexto

**Sistema de interés:** pipeline de software que, en una sesión, recibe frames de un video stream y produce tracking y segmentación de instancias de manzanas; permite seleccionar casos, recibir feedback humano y aplicar feedback validado al tracking durante esa sesión.

**Dentro del límite:** adaptación/identificación del stream, segmentación/detección, asociación temporal, selección de revisión, interacción HITL, validación/enrutamiento del feedback, reparación del estado, actualización aprendida como extensión opcional y observabilidad/evaluación.

**Fuera del límite:** cámara/dron, adquisición y transporte físico del vídeo, control/navegación del dron y mejoras de navegación. La variabilidad de la fuente es una preocupación del sistema receptor; no convierte la fuente en componente interno.

### Interesados y preocupaciones (identificación provisional)

| Interesado/rol | Preocupaciones arquitectónicas |
|---|---|
| Investigador/a y responsable de la evaluación del TFM | Calidad MOTS, validez experimental, reproducibilidad y evidencia trazable. |
| Operador/a que revisa el tracking | Comprender la consulta, corregir con contexto y ver cuándo/ cómo afecta la acción a predicciones posteriores. Este rol puede coincidir con el investigador/a. |
| Implementador/a o mantenedor/a | Interfaces claras, gestión de estado/versiones, comportamiento ante errores y coste de integración. |
| Lector/a o evaluador/a académico/a | Alcance explícito, alternativas comparables, rationale, límites de evidencia y decisiones justificadas. |

Estos roles derivan del propósito del artefacto y deben confirmarse si cambia el uso previsto; no se presupone que sean personas distintas.

### Preocupaciones principales

- **C1 — Límite y variabilidad de entrada:** procesar streams/sesiones distintos sin asumir frames o cadencia fijos; reconocer que no se han especificado todavía todos los formatos de captura.
- **C2 — Calidad MOTS:** mantener distinguibles detección, máscara e identidad.
- **C3 — Feedback en sesión:** interpretar correctamente la acción humana y hacer que una corrección confirmada afecte al tracking posterior.
- **C4 — Mejora verificable:** hacer visible la respuesta del sistema y medir calidad/latencia/esfuerzo con un protocolo válido.
- **C5 — Seguridad del update:** separar reparación del estado de tracking del cambio de parámetros y exponer fallos/regresiones.
- **C6 — Trazabilidad:** conservar la relación entre stream, frame, predicción, acción, estado/modelo y resultado.
- **C7 — Decisiones justificables:** comparar trade-offs sin presentar hipótesis como evidencia de APPLE-MOTS.

### Puntos de vista y vistas de arquitectura

Un **punto de vista** define qué preocupaciones muestra una vista, para quién y con qué convenciones. Cada diagrama o contrato listado es una **vista** de la arquitectura propuesta.

| ID / punto de vista | Interesados y preocupaciones | Model kind / convenciones | Vista incluida |
|---|---|---|---|
| VP-01 Contexto y componentes | Investigador/a, implementador/a; C1, C2, C3, C5, C6. | Diagrama de componentes UML 2.x; límite del sistema, componentes, actores/sistemas externos y flujos de información nombrados. | V-01: límite y estructura B1–B9. |
| VP-02 Proceso operacional por frame | Operador/a, investigador/a; C1, C2, C3, C4, C6. | Proceso BPMN 2.0; eventos, tareas, compuertas XOR/paralelas, carriles y flujos de secuencia. | V-02: consulta en cola; el stream continúa durante la revisión y el feedback inicia un flujo independiente. |
| VP-03 Aplicación del feedback | Operador/a, implementador/a, evaluador/a; C3–C6. | Subproceso BPMN 2.0; validar la referencia mostrada, replay B6, encolado opcional B7 no bloqueante y resultado trazable. | V-03: replay desde el frame origen al último procesado; B7 ejecuta lotes en segundo plano y activa solo para frames futuros. |
| VP-04 Propagación temporal (opcional) | Operador/a, investigador/a; C2, C3, C4, C6. | Proceso BPMN 2.0; candidatos separados de máscara e identidad, aprobación/rechazo humano, trazabilidad. | V-04: cada candidato es de máscara o identidad y requiere aprobación humana independiente. |
| VP-05 Contratos e información | Implementador/a, evaluador/a; C1, C3, C5, C6. | Contratos tabulares y esquemas conceptuales de mensajes/datos; campos temporales, procedencia y versión obligatorios cuando estén disponibles. | V-05: `FrameContext`, `MOTSFrameResult`, `ReviewQuery`, `UserFeedbackEvent`, `ValidatedFeedback`, `FeedbackApplication`. |
| VP-06 Calidad y evaluación | Investigador/a, evaluador/a; C2, C4, C5, C7. | Escenarios de calidad, condiciones de comparación, métricas y plan de POC. | V-06: protocolo de evaluación en la sección 8. |

Las notaciones UML y BPMN normalizan los símbolos de sus diagramas respectivos; no implican que el sistema se haya implementado ni que los algoritmos candidatos hayan sido seleccionados.

### Correspondencias entre vistas

| Bloque | UML V-01 | BPMN V-02/V-03 | Contrato/evaluación |
|---|---|---|---|
| B1 Adaptador de stream | Componente de entrada | Recibir y ordenar frames; almacenarlos durante replay | `FrameContext`; C1 |
| B2a Segmentación/detección | Detection + segmentation | Producir detecciones y máscaras por frame | `SegmentationFrameResult`; C2 |
| B2b Asociación temporal | Track association | Asociar instancias entre frames y conservar IDs/estado | `MOTSFrameResult`; C2/C3 |
| B3 Selector | Tracking-event selector | Detectar eventos sospechosos, seleccionar un tramo corto y encolar revisiones | Una activa y cola acotada; capacidad/política pendientes; C4 |
| B4 Interfaz HITL | Interfaz de revisión | Mostrar el tramo original y recoger confirmación/corrección humana sin detener el stream | `UserFeedbackEvent`; C3/C6 |
| B5 Validador/router | Validador y router | Verificar que la referencia coincide con lo mostrado y validar la operación; pedir aclaración ante conflicto | `ValidatedFeedback`; el avance del estado se reconcilia con replay; C3/C5 |
| B6 Reparación de estado | Track-state repair | Reproducir desde el frame origen hasta el último procesado, recalculando lo afectado | `FeedbackApplication`; no actualiza pesos; C3/C4 |
| B7 Actualizador | Servicio de actualización asíncrona opcional | Encolar ejemplos tipados y procesar lotes en segundo plano; activar versiones validadas para frames futuros | Rutas separadas para segmentador y asociación aprendida; no repite el replay; C5 |
| B8 Propagación | Servicio opcional | Proponer cambios de máscara e identidad por separado; requiere aprobación humana | Candidato versionado y decisión de aceptación; algoritmo/rango pendientes. |
| B9 Registro y evaluación | Event log & evaluation | Registrar acciones, versiones y latencias; evaluar resultados | Métricas/protocolo; la presentación corresponde a B4; C4/C6 |

La correspondencia deja explícito que B7 y B8 son extensiones opcionales de la arquitectura objetivo, no tecnologías seleccionadas ni comportamientos implementados. B8 emite candidatos separados de máscara e identidad; ambos requieren aprobación humana.

### Supuestos, restricciones y justificación inicial

| ID | Tipo | Enunciado | Estado / consecuencia |
|---|---|---|---|
| A1 | Supuesto | APPLE-MOTS se usará como fuente local para diseñar replays de distintas secuencias. | Verificado en estructura local; no representa todos los streams reales. |
| A2 | Restricción | El sistema empieza al recibir el stream; el dron/adquisición quedan fuera de alcance. | Fijado por el usuario. |
| A3 | Restricción | Feedback válido debe aplicarse al tracking durante la sesión activa. | Fijado como comportamiento objetivo; latencia numérica pendiente. |
| A4 | Supuesto | La mejora cuantitativa solo puede afirmarse con GT/evaluación válida o un protocolo explícito equivalente. | Control experimental; directo con los artefactos disponibles, por comprobar. |
| D1 | Decisión de diseño / justificación | Usar UML para estructura y BPMN para flujo operacional. | Las dos vistas responden a preocupaciones distintas; 42010 no impone una notación. |
| D2 | Decisión de diseño / justificación | Separar reparación de estado de actualización de parámetros. | Permite atribuir el efecto y no confundir corrección con aprendizaje; la POC actual implementa feedback en el estado del tracker y el fine-tuning se ejecuta offline. |
| D3 | Decisión de diseño / justificación | Mantener abiertas las tecnologías, umbrales, reglas de puntuación, métodos de propagación y parámetros de actualización. | Se han fijado responsabilidades lógicas, pero falta evidencia específica de APPLE-MOTS para seleccionar implementaciones y valores. |
| D4 | Decisión de diseño / justificación | B2 se divide en segmentación/detección y asociación temporal. | Permite atribuir errores y enrutar supervisión al componente apropiado; son responsabilidades lógicas, no procesos de despliegue. |
| D5 | Decisión de diseño / justificación | B3 prioriza eventos sospechosos de tracking y envía un tramo temporal corto a B4. | La señal exacta y sus umbrales quedan abiertos; un evento sospechoso no demuestra que exista un error. |
| D6 | Decisión de diseño / justificación | La persona confirma la intención; B5 valida que la referencia corresponda a lo mostrado y pide aclaración ante conflicto/ambigüedad. | Evita inferir la intención; distingue una referencia fuente inconsistente del avance normal del estado, que se resuelve con replay. |
| D7 | Decisión de diseño / justificación | Separar reparación inmediata del estado (B6) de aprendizaje de parámetros (B7). | Permite medir el efecto de cada ruta sin llamar “aprendizaje” a una corrección del estado. |
| D8 | Decisión de diseño / justificación | B7 admite rutas separadas para supervisión de máscara/detección y enlaces de identidad; actualización asíncrona por lotes con activación versionada tras validación. | Es una extensión objetivo, no validada para APPLE-MOTS. El modelo de asociación aprendido, cadencia y criterios de aceptación siguen pendientes. |
| D9 | Decisión de diseño / justificación | B8 puede proponer máscara e identidad en frames relacionados, por separado, con aprobación humana obligatoria. | SAM 2 informa propagación de máscaras, no identidad; la propuesta de IDs requiere lógica y evaluación propias. |
| D10 | Decisión de diseño / justificación | B9 se limita a registro y evaluación; B4 presenta la revisión. | Evita duplicar la responsabilidad de presentación/interacción. |
| D11 | Decisión de diseño / justificación | El stream sigue procesándose durante la revisión; se permite una revisión activa y se encolan las demás en una cola limitada. | La capacidad y el comportamiento al llenarse la cola quedan pendientes; la revisión no debe bloquear la entrada del stream. |
| D12 | Decisión de diseño / justificación | El feedback tardío se aplica mediante replay desde su frame origen hasta el último procesado; los frames entrantes se guardan y la asociación se pausa hasta que el replay alcance el presente. | El avance normal del tracker no vuelve inválida la referencia que vio la persona. Las reglas detalladas de replay y capacidad del buffer requieren evaluación. |
| D13 | Decisión de diseño / justificación | La nueva versión B7 afecta solo a frames futuros; no repite el replay ya ejecutado por B6. | Mantiene separados el efecto de reparar el estado y el de activar pesos aprendidos. |

## 4. Vistas gráficas y notación

Los diagramas siguientes materializan los puntos de vista VP-01 a VP-04. Las preguntas y ramas etiquetadas exponen decisiones pendientes; no equivalen a decisiones ya implementadas.

### Vista estructural — UML 2.x

![Diagrama UML 2.x de componentes para video MOTS con feedback HITL](T3_ARCHITECTURE_UML_COMPONENTS.svg)

### Flujo operacional — BPMN 2.0

![Diagrama BPMN 2.0 del proceso por frame, revision HITL y retorno del feedback](T3_PROCESS_BPMN_FEEDBACK.svg)

### Detalle del subproceso de feedback — BPMN 2.0

![Diagrama BPMN 2.0 del enrutamiento del feedback validado](T3_PROCESS_BPMN_FEEDBACK_DETAIL.svg)

### Proceso opcional de propagación — BPMN 2.0

![Diagrama BPMN 2.0 de generación y revisión de candidatos propagados de máscara o identidad](T3_PROCESS_BPMN_PROPAGATION.svg)

### Semántica de la arquitectura

- La revisión humana no detiene la recepción/procesamiento del stream. Se permite una revisión activa y las demás consultas esperan en una cola limitada; la capacidad y el desbordamiento aún deben decidirse.
- La reparación del estado de tracking es la ruta de respuesta en sesión: B6 reproduce desde el frame origen al último procesado. B1 guarda frames nuevos durante ese replay y B2b pausa la asociación hasta ponerse al día; no se cambian pesos.
- B7 es una extensión opcional y separada: la supervisión de máscaras/detecciones se dirige al segmentador; los enlaces de identidad corregidos se dirigen a un componente de asociación aprendido. No toda corrección alimenta ambas rutas.
- B7 encola ejemplos tipados y actualiza por lotes de forma asíncrona; la versión activa sigue prediciendo hasta que el candidato se valida y se activa de forma versionada. La versión nueva solo afecta a frames futuros; no repite el replay B6. Los valores/cadencia no se han elegido.
- B8 es una extensión opcional que propone, por separado, candidatos de máscara y de identidad en otros frames. La persona debe aprobarlos antes de aplicarlos; la propagación de máscara no demuestra identidad correcta.
- B4 presenta la revisión; B9 registra y evalúa, sin duplicar la interfaz.
- El dron no forma parte del límite del sistema: la arquitectura empieza al recibir el stream.

## 5. Especificación de bloques

### B1. Adaptador de stream y contexto temporal

- **Propósito:** convertir la entrada de la sesión en frames que el pipeline pueda procesar y referenciar inequívocamente.
- **Entrada:** frames y metadatos disponibles desde una fuente externa. No se presupone que la fuente sea el dron ni un vídeo repetido entre sesiones.
- **Procesamiento:** abrir/cerrar sesión; asociar `session_id`, secuencia e índice; preservar el orden y timestamps que realmente existan; detectar y registrar gaps/reordenamientos cuando el formato permita detectarlos. Durante B6, seguir recibiendo y almacenar frames nuevos para que B2b los asocie tras el replay.
- **Salida:** `FrameContext` ordenado, aviso/registro de discontinuidad o error explícito de entrada.
- **Estado:** identificadores y contador de frames por sesión; no contiene estado del predictor.
- **Fallos que debe exponer:** frame ilegible, metadatos ausentes, índice repetido, gap o cambio de formato. El comportamiento ante cada caso debe definirse; no inventar timestamps ni silently drop frames.
- **Trade-off:** buffering/reordenamiento puede corregir llegadas fuera de orden, pero añade latencia y memoria; procesamiento inmediato reduce retardo, pero necesita una política explícita para frames tardíos.
- **Base local:** las secuencias APPLE-MOTS tienen duraciones distintas y nombres de frame secuenciales; la estructura inspeccionada no aporta timestamps de captura. No representa todos los streams variables posibles.

### B2a. Segmentación y detección

- **Propósito:** detectar instancias de manzana y producir una máscara por instancia en cada frame.
- **Entrada:** `FrameContext` y versión activa del modelo de segmentación/detección.
- **Salida:** `SegmentationFrameResult`, con frame, máscaras/detecciones, scores documentados si existen y versión usada.
- **Estado:** versión activa del modelo; no mantiene por sí misma la identidad temporal.
- **Fallos que debe exponer:** inferencia fallida, máscara/detección inválida o modelo no disponible.
- **Ruta de aprendizaje opcional:** correcciones etiquetadas de detección/máscara pueden alimentar una actualización del segmentador mediante B7. No se presupone que una corrección de ID deba modificar este modelo.

### B2b. Asociación temporal de tracks

- **Propósito:** enlazar las instancias entre frames y conservar el estado/ID de cada track.
- **Entrada:** `SegmentationFrameResult`, estado de tracking y versión activa de la lógica/modelo de asociación.
- **Salida:** `MOTSFrameResult` con IDs enlazados, estado actualizado y diagnósticos de asociación.
- **Estado:** tracks, historial requerido y revisión/versión de asociación.
- **Fallos que debe exponer:** conflicto de IDs, asociación incoherente, track fragmentado o estado no disponible.
- **Ruta de aprendizaje opcional:** enlaces de identidad corregidos pueden supervisar un componente de asociación aprendido separado. ByteTrack, como asociador de reglas, no aporta por sí solo pesos aprendidos de identidad que B7 pueda actualizar.

La separación B2a/B2b es lógica y permite atribuir fallos y dirigir la supervisión; no exige desplegar los componentes como procesos distintos. Las alternativas conjuntas o modulares revisadas usan datasets y protocolos distintos; no se declara una ganadora para APPLE-MOTS. Máscaras y continuidad de IDs se evalúan por separado.

### B3. Selector de revisión activa

- **Propósito:** priorizar casos en que el seguimiento presenta señales sospechosas y decidir si solicitar revisión.
- **Entrada:** eventos/resultados de asociación temporal, estado de la sesión y presupuesto de revisión.
- **Procesamiento:** identificar señales candidatas, por ejemplo una ruptura de track o un posible cambio de ID. Son indicios para revisar, no prueba de error; no usar ground truth inaccesible para decidir en operación.
- **Salida:** `ReviewQuery` que apunta al evento, objeto/track y un tramo temporal corto alrededor del caso; o una decisión explícita de continuar sin consulta. Se permite una revisión activa y se encolan las siguientes en una cola limitada.
- **Estado:** historial y cola de consultas, revisión activa y versión de la política para evitar repeticiones.
- **Fallos que debe exponer:** señal no disponible, evento sin objetivo temporal claro, consulta repetida, cola llena o presupuesto agotado.
- **Pendiente:** definir señales concretas, ventana del tramo, umbral, capacidad de cola y política al llenarse. Incertidumbre, aleatorio y diversidad siguen siendo comparadores posibles; no se selecciona una fórmula ni se afirma rendimiento en APPLE-MOTS.
- **Trade-off:** los sucesos de tracking son interpretables y relevantes para identidad, pero pueden omitir errores de máscara/detección y producir falsas alarmas. La ventana local añade contexto, pero su tamaño afecta esfuerzo y latencia.

### B4. Interfaz de revisión HITL

- **Propósito:** presentar el tramo temporal seleccionado y recoger la intención/edición humana explícitamente.
- **Entrada:** `ReviewQuery`, predicciones del tramo y contexto de frames vecinos.
- **Procesamiento:** distinguir confirmar, rechazar, corregir máscara/detección, reparar identidad, cancelar o solicitar aclaración; asociar cada acción a las referencias y revisiones que la persona vio.
- **Salida:** evento de feedback con objetivo, operación y resultado de interacción; ningún cambio se considera committed hasta su confirmación.
- **Estado:** consulta activa y borrador de edición; no es la fuente de verdad de GT.
- **Fallos que debe exponer:** referencia del frame mostrado no disponible, edición incompleta, acción cancelada o discrepancia entre el frame mostrado y el objetivo.
- **Alcance de revisión:** mostrar y conservar la referencia del tramo que la persona vio; el stream sigue mientras la consulta espera o se revisa. La longitud exacta queda pendiente. La presentación de resultados vive aquí, no en B9.
- **Alternativas:** edición directa; prompts asistidos; revisión de candidatos propagados. La literatura de SAM 2 informa segmentación de vídeo, no reparación automática de identidad MOTS.

### B5. Intérprete, validador y enrutador de feedback

- **Propósito:** preservar la intención confirmada por la persona y comprobar reglas verificables antes de enrutar el feedback.
- **Entrada:** evento HITL con referencias a sesión, secuencia, frame/tramo, predicción/track y revisiones mostradas.
- **Procesamiento:** validar esquema y confirmación; comprobar que la sesión/frame/predicción referenciados existen y corresponden exactamente a lo que se mostró; verificar que la operación y el payload sean compatibles y que no creen conflicto de IDs. El estado actual puede haber avanzado desde la revisión: ese avance se reconcilia con replay B6 y no invalida por sí solo el feedback. No inferir el significado de una acción ambigua.
- **Salida:** feedback validado y tipado a B6 y, si procede en la arquitectura objetivo, a las rutas independientes de B7/B8; o evento rechazado/pendiente con motivo explícito.
- **Estado:** registro de eventos procesados para evitar aplicar dos veces la misma corrección y para conservar procedencia.
- **Fallos que debe exponer:** referencia fuente inexistente o distinta de la mostrada, conflicto de IDs no resoluble, operación incompatible o payload incompleto.
- **Regla ante conflicto:** pedir aclaración si la intención o la reconciliación no puede determinarse con las referencias verificables. No rechazar una acción solo porque el procesamiento haya avanzado; el replay la reconcilia desde el frame origen.
- **Criterio esencial:** un “reject” no equivale por sí mismo a una máscara/ID corregidos ni a una etiqueta de entrenamiento. No inferir supervisión de una acción ambigua.

### B6. Reparación inmediata del estado del tracking

- **Propósito:** hacer que la corrección confirmada influya en el tracking de frames posteriores de la sesión sin esperar un entrenamiento de parámetros.
- **Entrada:** operación validada, resultados almacenados y estado asociado al frame origen.
- **Procesamiento:** reproducir desde el frame origen hasta el último procesado. Una corrección de ID reutiliza detecciones/máscaras guardadas y recalcula asociación; una corrección de máscara/detección sustituye el dato afectado y recalcula asociación. B1 sigue recibiendo y guardando frames nuevos; B2b pausa la asociación hasta que el replay alcance el presente. Esta ruta no actualiza pesos aprendidos.
- **Salida:** estado reconciliado y acuse que identifica el rango reproducido y el primer frame futuro procesado con el estado corregido.
- **Estado:** historial de cambios, resultados reutilizables, checkpoint del estado activo y frames recibidos durante replay.
- **Fallos que debe exponer:** datos fuente ausentes, conflicto de IDs no reconciliable, replay parcial o imposibilidad de reanudar la asociación; pedir aclaración o exponer el fallo en vez de continuar con estado ambiguo.
- **Validación:** comparar estado-only con el control sin corrección; medir máscara, detección e identidad de frames posteriores. No atribuir esta ruta a una mejora de pesos.

### B7. Actualizador de predictor en sesión

- **Propósito:** extensión opcional para investigar si supervisión validada actualiza modelos aprendidos y mejora predicciones posteriores.
- **Rutas de entrada independientes:** (1) ejemplos de detección/máscara hacia B2a; (2) enlaces de identidad corregidos hacia un componente de asociación aprendido de B2b. Una corrección solo alimenta la ruta para la que proporciona etiquetas pertinentes.
- **Procesamiento:** encolar ejemplos tipados y procesarlos por lotes de forma asíncrona mientras la versión activa sigue prediciendo. Validar el candidato y activar la versión aprobada en un límite seguro entre frames; la versión nueva afecta solo a frames futuros y no relanza el replay B6. Si falla, conservar la versión activa anterior.
- **Salida:** nueva versión por componente con traza de eventos/datos usados, latencia, resultado de validación y frame de activación; o fallo explícito sin sustituir la versión previa.
- **Estado:** versiones, buffer de correcciones, configuración y métricas de regresión.
- **Fallos que debe exponer:** update tardío, inestable, fallido, regresión o falta de muestras válidas. Debe mantenerse un camino identificable a la versión previa si se estudia rollback.
- **Trade-off y pendientes:** el procesamiento asíncrono evita bloquear la ruta B6, pero no hace inmediatos los nuevos pesos y puede competir por GPU. Tamaño de lote, espera máxima, arquitecturas aprendidas, datos elegibles, criterio de validación y política de rollback requieren POC; no hay valores validados para APPLE-MOTS.
- **Límite:** cambiar pesos aprendidos es distinto de reparar el estado o ajustar reglas/configuración del tracker. La literatura advierte riesgos de fine-tuning continuo, pero no valida esta ruta para APPLE-MOTS.

### B8. Propagación temporal (opcional)

- **Propósito:** extensión opcional para generar candidatos temporales tanto de máscara como de identidad, como operaciones independientes.
- **Entrada:** corrección/semilla confirmada, objetivo, frames destino y operación solicitada (`mask` o `identity`).
- **Procesamiento:** producir candidatos de máscara y/o enlaces/IDs por separado, con procedencia hacia la corrección fuente. Los candidatos no se aplican hasta que una persona los revise y apruebe.
- **Salida:** candidatos por frame con tipo de operación, referencias fuente/destino y estado propuesto/aceptado/rechazado.
- **Riesgo principal:** propagar un límite o enlace incorrecto a varios frames. La corrección de una máscara no demuestra la identidad, ni viceversa.
- **Pendiente/evidencia:** SAM 2 aporta evidencia para propagación de máscaras en su propio contexto; no prueba propagación de identidad ni beneficio en APPLE-MOTS. El método para proponer identidades, el rango temporal y las reglas de revisión quedan por diseñar y evaluar.

### B9. Registro de eventos y evaluación

- **Propósito:** conservar una traza reproducible de consultas, correcciones, aprobaciones, aplicaciones, versiones y evaluación.
- **Entrada:** resultados, eventos, candidatos/aprobaciones de propagación, cambios de estado/versiones y GT solo en evaluación offline cuando esté disponible.
- **Salida:** historial de acciones, latencias, fallos y métricas con versión del evaluador/protocolo. La presentación al operador corresponde a B4.
- **Estado:** registro ordenado de eventos y resultados asociado a sesión; procedencia de datos clara.
- **Fallos que debe exponer:** evento faltante, discrepancia de versión, métrica no calculable o evaluación sin GT.
- **Métricas candidatas:** MOTSA/sMOTSA y MOTSP junto a cobertura/recall; identidad separada si evaluador compatible; tiempo/acciones humanas; latencia acción→validación/reparación/primera predicción afectada; coste y regresiones.
- **Límite:** visualizar mejoras aparentes en directo no demuestra mejora cuantitativa sin una referencia/GT y protocolo comparable.

### Contratos entre bloques

| Contrato | Productor → consumidor | Campos mínimos |
|---|---|---|
| `FrameContext` | B1 → B2a | sesión, secuencia, índice, timestamp si existe, dimensiones, referencia al frame, gap/reordenamiento observable. |
| `SegmentationFrameResult` | B2a → B2b/B4/B9 | frame, detecciones/máscaras, scores documentados si existen y versión de segmentador. |
| `MOTSFrameResult` | B2b → B3/B4/B9 | frame, objetos/máscaras/IDs, versión/revisión de asociación y estado de track. |
| `ReviewQuery` | B3 → B4 | evento de tracking, objetivo, frames del segmento, snapshot/revisión mostrada, motivo y versión de política; estado de cola. |
| `UserFeedbackEvent` | B4 → B5 | sesión/secuencia, frames/track objetivo, referencia del resultado mostrado, tipo de acción, cambio antes/después y confirmación/cancelación. |
| `ValidatedFeedback` | B5 → B6/B7/B8/B9 | operación tipada, procedencia, referencia fuente verificada, elegibilidad por ruta y decisión/motivo. |
| `PropagationCandidate` | B8 → B4/B9 | operación `mask` o `identity`, corrección fuente, frame destino, propuesta antes/después y estado de aprobación. |
| `FeedbackApplication` | B6/B7/B8 → B9 | ruta aplicada, rango de replay, frames almacenados durante replay, estado/versión anterior/nueva, primer efecto y resultado/error. |

Estos contratos son lógicos, no una elección de API, base de datos o serialización.

## 6. Contratos de datos y trazabilidad

Los siguientes contratos son un mínimo para comparar arquitecturas; no fijan formato de serialización ni tecnología.

### `FrameContext`

- `session_id`, `sequence_id`
- `frame_index` y timestamp de captura/llegada si están disponibles
- referencia al contenido del frame y sus dimensiones
- indicación de gap/reordenamiento si el adaptador puede detectarlo

No asumir timestamp de captura cuando la fuente solo aporta índice. No inferir que el stream proviene de dron.

### `MOTSFrameResult`

- `session_id`, `sequence_id`, `frame_index`
- objetos con máscara, detección/clase si aplica y `track_id`
- scores/incertidumbre solo si el modelo los provee, con su significado documentado
- versión/revisión de segmentador y de asociación, y estado de tracking asociado

### `UserFeedbackEvent`

- referencia inequívoca a sesión, secuencia, frame/tramo, predicción/track y revisión/versión que la persona vio; conservar el snapshot mostrado aunque el estado actual haya avanzado
- tipo: `confirm`, `reject`, `mask_edit`, `detection_edit`, `identity_edit` u otra acción acordada
- cambio previo/nuevo cuando exista, resultado `committed`, `cancelled` o `needs_clarification`
- tiempo de interacción y operaciones realizadas, sin confundirlos con cómputo

**Regla de referencia propuesta:** B5 comprueba que la sesión, el frame/tramo, la predicción/revisión y el objetivo existan y coincidan con lo que se mostró; además verifica compatibilidad de acción/payload y conflictos de IDs. Que el estado actual haya avanzado desde la revisión no invalida por sí solo el feedback: B6 reconstruye el estado desde el frame origen hasta el último procesado. Si la referencia fuente no existe/no coincide, o no se puede resolver un conflicto de IDs, B5 detiene esa ruta y solicita aclaración. La persona define la intención; las comprobaciones automáticas solo validan referencias y reglas verificables.

Una acción ambigua o cancelada no se aplica como corrección ni como supervisión de entrenamiento. El sistema registra el estado y la razón.

### `FeedbackApplication`

- ruta(s) afectada(s): `tracking_state`, `segmenter_update`, `association_update`, `mask_propagation`, `identity_propagation`
- estado anterior/nuevo, rango replay y frames almacenados durante replay
- para update, versión previa/nueva y frame futuro desde el que queda activa
- momento de recepción, reparación de estado y primera predicción posterior afectada
- resultado de aplicación y cualquier error/regresión detectada

## 7. Alternativas y trade-offs

| Eje | Alternativas candidatas | Ventajas potenciales | Costes/riesgos y evidencia |
|---|---|---|---|
| Responsabilidades de B2 | Mantener predictor conjunto como caja única; separar segmentación/detección y asociación temporal. | La separación facilita atribuir y dirigir correcciones de máscaras e identidad; una caja única reduce detalle visual. | Se elige separación lógica para el UML; no obliga a despliegue separado ni selecciona una tecnología. No hay comparación de ambas arquitecturas en APPLE-MOTS. |
| Asociación de identidad | Movimiento/IoU tipo SORT; apariencia tipo DeepSORT; asociación de baja confianza tipo ByteTrack; alternativa end-to-end MOTR si el alcance lo justifica. | Baselines con complejidad creciente y errores distintos. | Son alternativas a validar en APPLE-MOTS; la elección depende del dataset, la configuración y el protocolo. Los trackers no sustituyen al componente de máscaras ni resuelven por sí solos el feedback humano. |
| Selección B3 | Señales de tracking (p. ej. ruptura de track o posible cambio de ID); incertidumbre; aleatorio/diversidad como comparadores. | Las señales de tracking priorizan problemas de identidad de forma interpretable. | Decisión arquitectónica: B3 usa eventos sospechosos de tracking. Señales exactas/umbrales no elegidos; falsos positivos y errores de máscara/detección siguen siendo riesgos. |
| Unidad consultada | Tramo temporal corto alrededor del evento; frame único; track completo. | El tramo corto da contexto de asociación sin exigir revisar la trayectoria completa. | Decisión arquitectónica: enviar un tramo corto; una revisión activa y cola acotada. Longitud, capacidad y política de desbordamiento siguen pendientes. |
| Edición/propagación | Editar solo el frame; proponer máscaras; proponer enlaces/IDs; revisión manual de cada candidato. | La propagación podría reducir correcciones repetidas y mantener consistencia temporal. | Decisión arquitectónica: B8 puede proponer máscara e identidad como operaciones separadas; requiere aprobación humana. Los métodos y ventana temporal siguen abiertos; la propagación puede amplificar errores. |
| Ruta inmediata | Mostrar edición solamente; aplicar además reparación al estado activo del tracker. | El estado reparado puede beneficiar asociación posterior sin esperar entrenamiento. | No demuestra mejora de pesos ni generalización; medir el efecto en frames siguientes. |
| Actualización B7 | Rutas separadas para segmentador y asociación aprendida; actualización por ejemplo; lotes asíncronos. | Los lotes y el camino asíncrono evitan bloquear B6 mientras se prepara un candidato versionado. | Decisión arquitectónica: lotes asíncronos y validación antes de activar; la nueva versión solo afecta frames futuros y no repite el replay. Arquitecturas entrenables, tamaño de lote, espera máxima, recurso GPU y criterio de regresión requieren evaluación; no hay valores validados para APPLE-MOTS. |
| Registro/presentación | B9 registra/evalúa; B4 presenta la tarea; alternativa de presentación combinada. | Separar B4 y B9 reduce duplicación entre UX y observabilidad. | Decisión arquitectónica: B4 presenta y B9 registra/evalúa; protocolo oficial de métricas sigue pendiente. |

## 8. Escenarios de evaluación de la arquitectura (propuesta)

Estos escenarios ayudan a evaluar las decisiones de la arquitectura objetivo; no cambian por sí solos el alcance de la POC. No se deben comparar números publicados en distintos datasets como si fueran resultados equivalentes.

### Condiciones de comparación

1. **Control MOTS:** predictor sin intervención humana.
2. **Control de corrección:** revisión/corrección en unidad fija o aleatoria, aplicando reparación de estado pero sin update de pesos.
3. **Selector B3:** valorar si los eventos sospechosos de tracking llevan a correcciones útiles; comparar con una política aleatoria a igual presupuesto.
4. **Update B7 opcional:** comparar estado-only con actualizaciones aprendidas por ruta: segmentador con máscaras/detecciones y asociación aprendida con enlaces de identidad. No combinar resultados en una sola condición sin medir cada ruta por separado. La versión activada se mide solo en frames futuros; no se atribuye al replay B6.
5. **Propagación B8 opcional:** medir por separado candidatos de máscara e identidad, siempre con aprobación humana, para no atribuir sus efectos al update del predictor.

Mantener constante el predictor y las secuencias al comparar selección; mantener constante la política de query al comparar rutas de feedback. Usar GT para puntuar, no para dirigir una política que en uso real no tendría acceso a GT. Reservar secuencias de evaluación que no hayan guiado selección/ajuste.

### Métricas candidatas

- **MOTS/calidad:** MOTSA y sMOTSA; MOTSP junto con cobertura/recall o recuentos. Considerar métricas de identidad separadas si el evaluador disponible las implementa y su protocolo se verifica.
- **Efecto temporal:** diferencia pre/post en el frame corregido y en frames posteriores; máscara, detección e identidad reportadas por separado.
- **Esfuerzo humano:** tiempo activo, número/tipo de acciones, correcciones confirmadas/rechazadas y cancelaciones; indicar protocolo.
- **Feedback en sesión:** latencia acción→validación y acción→replay completado; espera de la cola, tamaño del buffer y latencia acción→primera predicción con versión nueva; registrar frames retrasados/omitidos.
- **Coste y regresión:** duración/coste de update, versión y frame de activación, cambios negativos en calidad y comportamiento ante updates fallidos.
- **Presupuesto:** informar calidad frente al número de consultas y frente al tiempo humano real.

Las visualizaciones en vivo permiten observar lo que el sistema predice y cómo responde a correcciones, pero sin GT no prueban una mejora cuantitativa. En una sesión sin anotación, mostrar indicadores/proxies de forma explícita como tales; evaluar calidad con GT disponible en el replay experimental.

## 9. Decisiones y gaps actuales

### Fijado por el objetivo del proyecto

- Entrada conceptual: video stream de frames ordenados; el contenido puede variar entre sesiones.
- El dron es contexto de captura, no componente del alcance.
- El feedback debe discernirse y afectar al tracking de frames posteriores durante la sesión activa.
- El efecto debe ser observable y evaluable.
- B2 se separa lógicamente en segmentación/detección y asociación temporal.
- B3 prioriza eventos sospechosos de tracking, entrega un tramo corto y permite una revisión activa con las demás en una cola limitada.
- El stream continúa durante la revisión humana; el límite y la política de desbordamiento de la cola quedan pendientes.
- La persona confirma la intención; B5 valida que el feedback referencia lo que vio y solicita aclaración ante referencia inconsistente o conflicto no resoluble. El avance normal del stream no lo invalida.
- B6 reproduce desde el frame origen al último procesado; B1 almacena frames nuevos y B2b pausa la asociación hasta completar el replay. La reparación no cambia pesos.
- B7 es una extensión opcional con rutas de aprendizaje separadas para máscaras/detección y asociación de identidad; procesa lotes asíncronos y activa versiones validadas solo para frames futuros, sin repetir el replay.
- B8 es opcional: propone máscaras e identidades por separado y requiere aprobación humana.
- B4 presenta la revisión; B9 registra y evalúa.
- La propuesta recoge literatura técnica pública y observaciones de APPLE-MOTS disponibles durante su elaboración; no es una validación de estas extensiones.

### Sigue abierto y debe investigarse antes de recomendar

- Qué formatos/timestamps/tasas de llegada tienen los streams reales, además del replay APPLE-MOTS.
- Qué señales concretas y umbrales de B3 identifican errores corregibles; qué longitud tiene el tramo temporal; cuál es la capacidad de la cola y qué hacer cuando se llena.
- Qué datos de origen y referencias conserva B4/B5; reglas para resolver conflictos de IDs y política de aclaración cuando faltan datos del replay.
- Qué memoria/capacidad de buffer y latencia requiere B6; cómo tratar fallos parciales y frames fuera de orden durante replay.
- Qué modelo aprendido de asociación se usaría en la ruta ID de B7; qué ejemplos alimentan cada ruta, cuánto esperar para un lote y cómo validar/rollback sin degradar inferencia.
- Qué métodos/ventana temporal producen candidatos de máscara e identidad en B8 y cómo se valida cada tipo por separado.
- Qué evaluador oficial y métricas adicionales están disponibles para las secuencias.
- Qué latencia se puede cumplir y qué límite resultaría aceptable; medir también competencia por GPU durante updates asíncronos.

Se han fijado responsabilidades y rutas lógicas, no modelos, reglas de puntuación, métodos de propagación ni hiperparámetros. B7/B8 son extensiones de la arquitectura objetivo, no una afirmación de que estén implementadas o validadas. El siguiente paso de T3 es detallar contratos/reglas y diseñar POCs que resuelvan los gaps sin mezclar el estado de tracking con el aprendizaje de pesos.

## 10. Referencias

- [MOTS: Multi-Object Tracking and Segmentation](https://arxiv.org/abs/1902.03604) — tarea y métricas de segmentación y tracking.
- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864) — asociación con detecciones de baja confianza.
- [Simple Online and Realtime Tracking (SORT)](https://arxiv.org/abs/1602.00763) — baseline de asociación por movimiento.
- [Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT)](https://arxiv.org/abs/1703.07402) — asociación con apariencia.
- [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714) — segmentación interactiva en imágenes y vídeo.
- [Ultralytics tracking](https://docs.ultralytics.com/modes/track/), [segmentación](https://docs.ultralytics.com/tasks/segment/) y [SAM 2](https://docs.ultralytics.com/models/sam-2/) — documentación de la implementación usada en la POC; no demuestra rendimiento en APPLE-MOTS.
- [ISO/IEC/IEEE 42010:2022 — Architecture description](https://www.iso.org/standard/74393.html) — marco para estructurar la descripción arquitectónica; no es evidencia técnica sobre APPLE-MOTS.
