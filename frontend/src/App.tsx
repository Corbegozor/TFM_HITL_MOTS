import { useEffect, useMemo, useState } from 'react'
import {
  api,
  type FrameResult,
  type PointPrompt,
  type SequenceItem,
  type SessionInfo,
} from './api'
import { FrameViewer } from './components/FrameViewer'
import './App.css'

function App() {
  const [split, setSplit] = useState<'train' | 'testing'>('train')
  const [sequences, setSequences] = useState<SequenceItem[]>([])
  const [sequenceId, setSequenceId] = useState('')
  const [mode, setMode] = useState<'control' | 'feedback'>('feedback')
  const [session, setSession] = useState<SessionInfo | null>(null)
  const [frame, setFrame] = useState<FrameResult | null>(null)
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null)
  const [correctedId, setCorrectedId] = useState('')
  const [isAddingInstance, setIsAddingInstance] = useState(false)
  const [pointPrompts, setPointPrompts] = useState<PointPrompt[]>([])
  const [manualIdentityId, setManualIdentityId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const selectedDetection = useMemo(
    () =>
      frame?.detections.find(
        (detection) => detection.tracker_id === selectedTrackId,
      ) ?? null,
    [frame, selectedTrackId],
  )

  useEffect(() => {
    let active = true
    api
      .sequences(split)
      .then((items) => {
        if (!active) return
        setSequences(items)
        setSequenceId(items[0]?.sequence_id ?? '')
      })
      .catch((cause: unknown) => {
        if (active) setError(messageOf(cause))
      })
    return () => {
      active = false
    }
  }, [split])

  async function startSession() {
    setBusy(true)
    setError('')
    setNotice('')
    setFrame(null)
    setSelectedTrackId(null)
    setCorrectedId('')
    setIsAddingInstance(false)
    setPointPrompts([])
    setManualIdentityId('')
    try {
      const created = await api.createSession({ split, sequence_id: sequenceId, mode })
      setSession(created)
      setNotice(
        `Sesión ${mode === 'control' ? 'de control' : 'con feedback'} iniciada.`,
      )
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setBusy(false)
    }
  }

  async function advanceFrame() {
    if (!session) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const nextFrameIndex = (frame?.frame_index ?? -1) + 1
      const result =
        nextFrameIndex <= session.last_processed_frame
          ? await api.frame(session.session_id, nextFrameIndex)
          : await api.nextFrame(session.session_id)
      setFrame(result)
      setSelectedTrackId(null)
      setCorrectedId('')
      setIsAddingInstance(false)
      setPointPrompts([])
      setManualIdentityId(String(result.next_identity_id))
      setSession((current) =>
        current
          ? {
              ...current,
              last_processed_frame: Math.max(
                current.last_processed_frame,
                result.frame_index,
              ),
            }
          : current,
      )
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setBusy(false)
    }
  }

  async function showPreviousFrame() {
    if (!session || !frame || frame.frame_index === 0) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const previous = await api.frame(
        session.session_id,
        frame.frame_index - 1,
      )
      setFrame(previous)
      setSelectedTrackId(null)
      setCorrectedId('')
      setIsAddingInstance(false)
      setPointPrompts([])
      setManualIdentityId(String(previous.next_identity_id))
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setBusy(false)
    }
  }

  async function applyCorrection() {
    if (!session || !frame || !selectedDetection?.tracker_id) return
    const targetId = Number(correctedId)
    if (!Number.isInteger(targetId) || targetId < 1) {
      setError('Introduce un ID corregido entero y positivo.')
      return
    }

    setBusy(true)
    setError('')
    setNotice('')
    try {
      const result = await api.applyFeedback(session.session_id, {
        frame_index: frame.frame_index,
        tracker_id: selectedDetection.tracker_id,
        corrected_identity_id: targetId,
      })
      setFrame(result.frame)
      setSession((current) =>
        current
          ? { ...current, last_processed_frame: result.frame.frame_index }
          : current,
      )
      setNotice(
        `Corrección aceptada. SAM 2 segmentó el objeto en ${Math.round(
          result.sam2_inference_ms,
        )} ms; el ID corregido se aplicará a los frames siguientes.`,
      )
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setBusy(false)
    }
  }

  function beginManualAddition() {
    if (!frame) return
    setSelectedTrackId(null)
    setCorrectedId('')
    setPointPrompts([])
    setManualIdentityId(String(frame.next_identity_id))
    setIsAddingInstance(true)
    setNotice('')
    setError('')
  }

  function cancelManualAddition() {
    setIsAddingInstance(false)
    setPointPrompts([])
  }

  function removeLastPoint() {
    setPointPrompts((current) => current.slice(0, -1))
  }

  async function addManualInstance() {
    if (!session || !frame) return
    const identityId = Number(manualIdentityId)
    if (!Number.isInteger(identityId) || identityId < 1) {
      setError('Introduce un ID nuevo entero y positivo.')
      return
    }
    if (!pointPrompts.some((point) => point.label === 'positive')) {
      setError('Marca al menos un punto positivo sobre la manzana.')
      return
    }

    setBusy(true)
    setError('')
    setNotice('')
    try {
      const result = await api.addManualInstance(session.session_id, {
        frame_index: frame.frame_index,
        identity_id: identityId,
        points: pointPrompts,
      })
      setFrame(result.frame)
      setSelectedTrackId(null)
      setIsAddingInstance(false)
      setPointPrompts([])
      setManualIdentityId(String(result.frame.next_identity_id))
      setSession((current) =>
        current
          ? {
              ...current,
              last_processed_frame: result.frame.frame_index,
            }
          : current,
      )
      setNotice(
        `Instancia añadida con ID ${result.identity_id}; SAM 2 generó su máscara en ${Math.round(
          result.sam2_inference_ms,
        )} ms. Se intentará conservar ese ID si YOLO la detecta en frames posteriores.`,
      )
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setBusy(false)
    }
  }

  const canStart = sequenceId.length > 0 && !busy
  const canAdvance =
    session !== null &&
    (frame === null
      ? session.last_processed_frame + 1 < session.frame_count
      : frame.frame_index + 1 < session.frame_count) &&
    !busy
  const canSubmitFeedback =
    session !== null &&
    frame !== null &&
    session.mode === 'feedback' &&
    session.last_processed_frame === frame.frame_index

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-mark" aria-hidden="true">
          M
        </div>
        <div>
          <p className="eyebrow">APPLE-MOTS · POC</p>
          <h1>Revisión de tracking</h1>
        </div>
        <div className="topbar-status">
          <span className={`status-dot ${session ? 'is-ready' : ''}`} />
          {session ? 'Sesión activa' : 'Sin sesión'}
        </div>
      </header>

      <section className="setup-card" aria-label="Configuración de sesión">
        <div className="setup-heading">
          <div>
            <p className="eyebrow">REPLAY EXPERIMENTAL</p>
            <h2>Configurar secuencia</h2>
          </div>
          <span className="stack-tag">YOLO-seg + ByteTrack · SAM 2</span>
        </div>

        <div className="setup-controls">
          <label>
            Partición
            <select
              value={split}
              onChange={(event) => {
                setSplit(event.target.value as 'train' | 'testing')
                setSession(null)
                setFrame(null)
                setIsAddingInstance(false)
                setPointPrompts([])
              }}
              disabled={busy}
            >
              <option value="train">Train</option>
              <option value="testing">Testing</option>
            </select>
          </label>

          <label>
            Secuencia
            <select
              value={sequenceId}
              onChange={(event) => {
                setSequenceId(event.target.value)
                setSession(null)
                setFrame(null)
              }}
              disabled={busy || sequences.length === 0}
            >
              {sequences.map((item) => (
                <option key={item.sequence_id} value={item.sequence_id}>
                  {item.sequence_id} · {item.frame_count} frames
                </option>
              ))}
            </select>
          </label>

          <label>
            Condición
            <select
              value={mode}
              onChange={(event) =>
                {
                  setMode(event.target.value as 'control' | 'feedback')
                  setIsAddingInstance(false)
                  setPointPrompts([])
                }
              }
              disabled={busy}
            >
              <option value="feedback">Con feedback</option>
              <option value="control">Control sin feedback</option>
            </select>
          </label>

          <button
            className="button button-primary"
            type="button"
            onClick={startSession}
            disabled={!canStart}
          >
            {busy && !session ? 'Iniciando…' : 'Iniciar sesión'}
          </button>
        </div>
      </section>

      {(error || notice) && (
        <div
          className={`notice ${error ? 'notice-error' : 'notice-success'}`}
          role={error ? 'alert' : 'status'}
        >
          {error || notice}
        </div>
      )}

      <section className="workspace">
        <div className="viewer-card">
          <div className="viewer-toolbar">
            <div>
              <p className="eyebrow">VISTA DEL FRAME</p>
              <h2>
                {frame
                  ? `${frame.sequence_id} / ${String(frame.frame_index).padStart(6, '0')}`
                  : 'Prepara una sesión'}
              </h2>
            </div>
            {frame && (
              <div className="frame-metrics">
                <span>{frame.detections.length} instancias</span>
                <span>{Math.round(frame.inference_ms)} ms inferencia</span>
              </div>
            )}
          </div>

          {frame ? (
            <FrameViewer
              frame={frame}
              selectedTrackId={selectedTrackId}
              onSelectTrack={(trackId) => {
                setSelectedTrackId(trackId)
                const detection = frame.detections.find(
                  (item) => item.tracker_id === trackId,
                )
                setCorrectedId(
                  trackId === null
                    ? ''
                    : String(detection?.display_id ?? trackId),
                )
              }}
              isAddingInstance={isAddingInstance}
              pointPrompts={pointPrompts}
              onAddPoint={(point) =>
                setPointPrompts((current) => [...current, point])
              }
            />
          ) : (
            <div className="empty-viewer">
              <div className="empty-icon" aria-hidden="true">
                ▶
              </div>
              <p>Inicia una sesión y procesa el primer frame.</p>
            </div>
          )}

          <div className="frame-controls">
            <button
              className="button button-secondary"
              type="button"
              onClick={showPreviousFrame}
              disabled={!frame || frame.frame_index === 0 || busy}
            >
              Frame anterior
            </button>
            <span className="frame-position">
              {frame
                ? `${frame.frame_index + 1} / ${session?.frame_count ?? 0}`
                : '—'}
            </span>
            <button
              className="button button-primary"
              type="button"
              onClick={advanceFrame}
              disabled={!canAdvance}
            >
              {busy ? 'Procesando…' : 'Procesar siguiente frame'}
            </button>
          </div>
        </div>

        <aside className="review-card">
          <div className="review-heading">
            <div>
              <p className="eyebrow">INSTANCIAS</p>
              <h2>Predicciones</h2>
            </div>
            <span className="count-badge">{frame?.detections.length ?? 0}</span>
          </div>

          {frame && frame.detections.length > 0 ? (
            <div className="detection-list">
              {frame.detections.map((detection, index) => (
                <button
                  className={`detection-item ${
                    selectedTrackId === detection.tracker_id ? 'is-selected' : ''
                  }`}
                  key={`${detection.tracker_id ?? 'untracked'}-${index}`}
                  type="button"
                  onClick={() =>
                    setSelectedTrackId(detection.tracker_id)
                  }
                  disabled={detection.tracker_id === null}
                >
                  <span className="detection-swatch" />
                  <span className="detection-copy">
                    <strong>
                      ID {detection.display_id ?? '—'}
                      {detection.origin === 'yolo' &&
                        detection.display_id !== detection.tracker_id && (
                        <small> · original {detection.tracker_id}</small>
                        )}
                    </strong>
                    <small>
                      {detection.origin === 'manual'
                        ? 'Alta manual'
                        : `Confianza ${(detection.confidence * 100).toFixed(0)}%`}
                    </small>
                  </span>
                  <span className="detection-chevron">›</span>
                </button>
              ))}
            </div>
          ) : (
            <p className="empty-list">
              {frame
                ? 'No se detectaron manzanas en este frame.'
                : 'Las predicciones aparecerán aquí.'}
            </p>
          )}

          {canSubmitFeedback && selectedDetection && (
            <div className="correction-panel">
              <p className="eyebrow">CORRECCIÓN HUMANA</p>
              <h3>Reasignar identidad</h3>
              <p className="helper-text">
                SAM 2 usará la caja YOLO del track seleccionado para crear una
                máscara en este frame.
              </p>
              <label htmlFor="corrected-id">ID correcto</label>
              <div className="correction-input-row">
                <input
                  id="corrected-id"
                  type="number"
                  min="1"
                  step="1"
                  value={correctedId}
                  onChange={(event) => setCorrectedId(event.target.value)}
                  disabled={busy}
                />
                <button
                  className="button button-primary"
                  type="button"
                  onClick={applyCorrection}
                  disabled={
                    busy ||
                    !correctedId ||
                    Number(correctedId) === selectedDetection.display_id
                  }
                >
                  {busy ? 'Aplicando…' : 'Aplicar'}
                </button>
              </div>
            </div>
          )}

          {canSubmitFeedback && frame && (
            <div className="manual-instance-panel">
              <button
                className="button button-secondary"
                type="button"
                onClick={
                  isAddingInstance
                    ? cancelManualAddition
                    : beginManualAddition
                }
                disabled={busy}
              >
                {isAddingInstance
                  ? 'Cancelar alta manual'
                  : 'Añadir objeto omitido'}
              </button>
              {isAddingInstance && (
                <div className="manual-instance-form">
                  <p className="helper-text">
                    Clic izquierdo: punto sobre la manzana. Clic derecho:
                    punto de fondo. Añade al menos un punto positivo.
                  </p>
                  <div className="point-actions">
                    <span>{pointPrompts.length} puntos</span>
                    <button
                      className="button button-secondary"
                      type="button"
                      onClick={removeLastPoint}
                      disabled={busy || pointPrompts.length === 0}
                    >
                      Deshacer punto
                    </button>
                    <button
                      className="button button-secondary"
                      type="button"
                      onClick={() => setPointPrompts([])}
                      disabled={busy || pointPrompts.length === 0}
                    >
                      Limpiar
                    </button>
                  </div>
                  <label htmlFor="manual-identity-id">ID nuevo</label>
                  <div className="correction-input-row">
                    <input
                      id="manual-identity-id"
                      type="number"
                      min="1"
                      step="1"
                      value={manualIdentityId}
                      onChange={(event) =>
                        setManualIdentityId(event.target.value)
                      }
                      disabled={busy}
                    />
                    <button
                      className="button button-primary"
                      type="button"
                      onClick={addManualInstance}
                      disabled={
                        busy ||
                        !manualIdentityId ||
                        !pointPrompts.some(
                          (point) => point.label === 'positive',
                        )
                      }
                    >
                      {busy ? 'Segmentando…' : 'Segmentar y añadir'}
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {session?.mode === 'control' && (
            <div className="control-note">
              Condición de control: el feedback está desactivado.
            </div>
          )}
          {session?.mode === 'feedback' &&
            frame &&
            session.last_processed_frame !== frame.frame_index && (
              <div className="control-note">
                El feedback solo se puede aplicar al último frame procesado.
              </div>
            )}

          <div className="legend">
            <span><i className="legend-yolo" /> Máscara YOLO</span>
            <span><i className="legend-sam" /> Máscara SAM 2</span>
          </div>
        </aside>
      </section>

      <footer className="footer-note">
        La máscara SAM 2 se limita al frame revisado. Las identidades corregidas
        o añadidas se intentan mantener mediante detecciones futuras; los pesos
        del modelo no cambian.
      </footer>
    </main>
  )
}

function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause)
}

export default App
