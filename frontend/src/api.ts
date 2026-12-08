export interface SequenceItem {
  sequence_id: string
  frame_count: number
}

export interface SessionInfo {
  session_id: string
  split: string
  sequence_id: string
  mode: 'control' | 'feedback'
  frame_count: number
  last_processed_frame: number
}

export interface DetectionResult {
  tracker_id: number | null
  display_id: number | null
  confidence: number
  bbox: number[]
  origin: 'yolo' | 'manual'
  mask_overlay_png_base64: string | null
  sam2_overlay_png_base64: string | null
}

export interface PointPrompt {
  x: number
  y: number
  label: 'positive' | 'negative'
}

export interface FrameResult {
  session_id: string
  split: string
  sequence_id: string
  frame_index: number
  width: number
  height: number
  next_identity_id: number
  image_url: string
  detections: DetectionResult[]
  inference_ms: number
}

export interface FeedbackResult {
  event_id: string
  frame_index: number
  tracker_id: number
  corrected_identity_id: number
  status: 'accepted'
  sam2_inference_ms: number
  frame: FrameResult
}

export interface ManualInstanceResult {
  event_id: string
  frame_index: number
  tracker_id: number
  identity_id: number
  status: 'accepted'
  sam2_inference_ms: number
  frame: FrameResult
}

interface CreateSessionRequest {
  split: 'train' | 'testing'
  sequence_id: string
  mode: 'control' | 'feedback'
}

interface CreateFeedbackRequest {
  frame_index: number
  tracker_id: number
  corrected_identity_id: number
}

interface CreateManualInstanceRequest {
  frame_index: number
  identity_id: number
  points: PointPrompt[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...init?.headers,
    },
  })
  if (!response.ok) {
    let detail = `Request failed (${response.status})`
    try {
      const body = (await response.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      detail = response.statusText || detail
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

export const api = {
  sequences(split: 'train' | 'testing'): Promise<SequenceItem[]> {
    return request(`/sequences?split=${split}`)
  },

  createSession(body: CreateSessionRequest): Promise<SessionInfo> {
    return request('/sessions', {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },

  nextFrame(sessionId: string): Promise<FrameResult> {
    return request(`/sessions/${sessionId}/next`, { method: 'POST' })
  },

  frame(sessionId: string, frameIndex: number): Promise<FrameResult> {
    return request(`/sessions/${sessionId}/frames/${frameIndex}`)
  },

  applyFeedback(
    sessionId: string,
    body: CreateFeedbackRequest,
  ): Promise<FeedbackResult> {
    return request(`/sessions/${sessionId}/feedback`, {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },

  addManualInstance(
    sessionId: string,
    body: CreateManualInstanceRequest,
  ): Promise<ManualInstanceResult> {
    return request(`/sessions/${sessionId}/instances`, {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },
}
