import type { MouseEvent } from 'react'
import type { FrameResult, PointPrompt } from '../api'

interface FrameViewerProps {
  frame: FrameResult
  selectedTrackId: number | null
  isAddingInstance: boolean
  pointPrompts: PointPrompt[]
  onSelectTrack: (trackId: number | null) => void
  onAddPoint: (point: PointPrompt) => void
}

const COLORS = ['#d77635', '#3ba68b', '#607dd2', '#b55ca8', '#bd9e31']

export function FrameViewer({
  frame,
  selectedTrackId,
  isAddingInstance,
  pointPrompts,
  onSelectTrack,
  onAddPoint,
}: FrameViewerProps) {
  function addPoint(
    event: MouseEvent<HTMLDivElement>,
    label: PointPrompt['label'],
  ) {
    const bounds = event.currentTarget.getBoundingClientRect()
    const x = Math.floor(
      ((event.clientX - bounds.left) / bounds.width) * frame.width,
    )
    const y = Math.floor(
      ((event.clientY - bounds.top) / bounds.height) * frame.height,
    )
    onAddPoint({
      x: Math.max(0, Math.min(frame.width - 1, x)),
      y: Math.max(0, Math.min(frame.height - 1, y)),
      label,
    })
  }

  return (
    <div
      className={`frame-stage ${isAddingInstance ? 'frame-stage--adding' : ''}`}
      style={{ aspectRatio: `${frame.width} / ${frame.height}` }}
      onClick={
        isAddingInstance
          ? (event) => addPoint(event, 'positive')
          : undefined
      }
      onContextMenu={
        isAddingInstance
          ? (event) => {
              event.preventDefault()
              addPoint(event, 'negative')
            }
          : undefined
      }
    >
      <img
        className="frame-image"
        src={frame.image_url}
        alt={`Frame ${frame.frame_index} de la secuencia ${frame.sequence_id}`}
      />
      <svg
        className="frame-overlay"
        viewBox={`0 0 ${frame.width} ${frame.height}`}
        role="img"
        aria-label="Máscaras y tracks detectados"
      >
        {frame.detections.map((detection, index) => {
          const color = COLORS[index % COLORS.length]
          const [x1, y1, x2, y2] = detection.bbox
          const selected = detection.tracker_id === selectedTrackId
          const mask = detection.mask_overlay_png_base64
          const samMask = detection.sam2_overlay_png_base64
          return (
            <g
              key={`${detection.tracker_id ?? 'untracked'}-${index}`}
              className={detection.tracker_id === null ? '' : 'selectable-track'}
              onClick={() => {
                if (!isAddingInstance) onSelectTrack(detection.tracker_id)
              }}
            >
              {mask && (
                <image
                  href={`data:image/png;base64,${mask}`}
                  x="0"
                  y="0"
                  width={frame.width}
                  height={frame.height}
                  preserveAspectRatio="none"
                />
              )}
              {samMask && (
                <image
                  href={`data:image/png;base64,${samMask}`}
                  x="0"
                  y="0"
                  width={frame.width}
                  height={frame.height}
                  preserveAspectRatio="none"
                />
              )}
              <rect
                x={x1}
                y={y1}
                width={Math.max(0, x2 - x1)}
                height={Math.max(0, y2 - y1)}
                fill="none"
                stroke={selected ? '#f5cb59' : color}
                strokeWidth={selected ? 5 : 3}
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={x1}
                y={Math.max(24, y1 - 8)}
                fill={selected ? '#f5cb59' : '#ffffff'}
                stroke="#1b2b25"
                strokeWidth="5"
                paintOrder="stroke"
                fontSize="30"
                fontWeight="700"
              >
                ID {detection.display_id ?? '—'}
              </text>
            </g>
          )
        })}
        <g className="point-prompts" pointerEvents="none">
          {pointPrompts.map((point, index) => (
            <g key={`${point.x}-${point.y}-${index}`}>
              <circle
                cx={point.x}
                cy={point.y}
                r="12"
                fill={point.label === 'positive' ? '#29a36a' : '#d54b4b'}
                stroke="#ffffff"
                strokeWidth="3"
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={point.x}
                y={point.y + 6}
                fill="#ffffff"
                textAnchor="middle"
                fontSize="18"
                fontWeight="800"
              >
                {point.label === 'positive' ? '+' : '−'}
              </text>
            </g>
          ))}
        </g>
      </svg>
    </div>
  )
}
