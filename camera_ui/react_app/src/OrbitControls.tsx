import React, { useEffect, useRef, useState } from 'react'
import './OrbitControls.css'
import { apiFetch } from './api'

// Free camera uses Viser's native translation and orbit-origin controls. Capturing
// either mode preserves the current viewport; only pending slider edits are flushed.

interface OrbitStateResponse {
  available: boolean
  az?: number
  el?: number
  dist?: number
  fov?: number
  pan_x?: number
  pan_y?: number
}

interface Props {
  isLoaded: boolean
  currentFrame: number
  scenePath?: string
}

type Field = 'az' | 'el' | 'dist' | 'fov' | 'pan_x' | 'pan_y'

const SLIDERS: { key: Field; label: string; min: number; max: number; step: number }[] = [
  { key: 'az', label: 'Azimuth °', min: -180, max: 180, step: 1 },
  { key: 'el', label: 'Elevation °', min: -89, max: 89, step: 1 },
  { key: 'dist', label: 'Distance ×r', min: 0.1, max: 6.0, step: 0.05 },
  { key: 'fov', label: 'Vertical FOV °', min: 15, max: 110, step: 1 },
  { key: 'pan_x', label: 'Pan X (off look-at)', min: -1, max: 1, step: 0.02 },
  { key: 'pan_y', label: 'Pan Y (off look-at)', min: -1, max: 1, step: 0.02 },
]

const DEFAULTS: Record<Field, number> = { az: 0, el: 0, dist: 2, fov: 50, pan_x: 0, pan_y: 0 }

function valsFrom(d: OrbitStateResponse): Record<Field, number> {
  return {
    az: d.az ?? 0, el: d.el ?? 0, dist: d.dist ?? 2,
    fov: d.fov ?? 50, pan_x: d.pan_x ?? 0, pan_y: d.pan_y ?? 0,
  }
}

function OrbitControls({ isLoaded, currentFrame, scenePath = '' }: Props) {
  const [mode, setMode] = useState<'free' | 'orbit'>(/synthverse/i.test(scenePath) ? 'free' : 'orbit')
  const [available, setAvailable] = useState(false)
  const [vals, setVals] = useState<Record<Field, number>>({ ...DEFAULTS })
  const [collapsed, setCollapsed] = useState(false)
  const [msg, setMsg] = useState('')
  const draggingRef = useRef(false)
  const postTimer = useRef<number | null>(null)
  const pendingPatch = useRef<Partial<Record<Field, number>>>({})
  const postRequest = useRef<Promise<void>>(Promise.resolve())

  const cancelPending = () => {
    if (postTimer.current !== null) window.clearTimeout(postTimer.current)
    postTimer.current = null
    pendingPatch.current = {}
  }

  useEffect(() => () => cancelPending(), [])

  // Poll orbit state; while the user is actively dragging a slider, don't overwrite their value.
  useEffect(() => {
    if (!isLoaded) {
      setAvailable(false)
      return
    }
    let stop = false
    const poll = async () => {
      try {
        const r = await apiFetch('/api/orbit/state')
        if (!r.ok) return
        const d: OrbitStateResponse = await r.json()
        if (stop) return
        setAvailable(!!d.available)
        if (d.available && !draggingRef.current && postTimer.current === null) setVals(valsFrom(d))
      } catch {
        /* ignore transient errors */
      }
    }
    poll()
    const id = window.setInterval(poll, 1500)
    return () => {
      stop = true
      window.clearInterval(id)
    }
  }, [isLoaded])

  const flushPending = () => {
    const patch = pendingPatch.current
    cancelPending()
    if (!Object.keys(patch).length) return postRequest.current
    postRequest.current = postRequest.current.catch(() => {}).then(async () => {
      const r = await apiFetch('/api/orbit/set', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      })
      if (!r.ok) throw new Error('Orbit update failed')
    })
    return postRequest.current
  }

  const pushSet = (patch: Partial<Record<Field, number>>) => {
    if (postTimer.current !== null) window.clearTimeout(postTimer.current)
    pendingPatch.current = { ...pendingPatch.current, ...patch }
    postTimer.current = window.setTimeout(() => {
      flushPending().catch(() => flash('Orbit update failed'))
    }, 40)
  }

  const chooseMode = async (next: 'free' | 'orbit') => {
    cancelPending()
    await postRequest.current.catch(() => {})
    setMode(next)
    if (next === 'free') {
      try {
        const r = await apiFetch('/api/cameras/follow', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ follow: false }),
        })
        if (!r.ok) throw new Error('Follow update failed')
        flash('Free camera · Auto-follow off')
      } catch {
        flash('Please turn off Auto-follow camera in the timeline')
      }
    }
  }

  const onSlider = (key: Field, v: number) => {
    setVals((prev) => ({ ...prev, [key]: v }))
    pushSet({ [key]: v })
  }

  const refetch = async () => {
    try {
      const r = await apiFetch('/api/orbit/state')
      if (!r.ok) return
      const d: OrbitStateResponse = await r.json()
      if (d.available) setVals(valsFrom(d))
    } catch {
      /* ignore */
    }
  }

  const syncFromView = async () => {
    try {
      await apiFetch('/api/orbit/sync', { method: 'POST' })
      await refetch()
      flash('Synced sliders from view')
    } catch {
      flash('Sync failed')
    }
  }

  const resetPan = () => {
    setVals((prev) => ({ ...prev, pan_x: 0, pan_y: 0 }))
    pushSet({ pan_x: 0, pan_y: 0 })
  }

  const captureKeyframe = async () => {
    try {
      // Never reapply stale orbit values after the user moves the viewport.
      if (mode === 'orbit') await flushPending()
      else await postRequest.current.catch(() => {})
      const r = await apiFetch('/api/keyframe/capture', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame: currentFrame }),
      })
      flash(r.ok ? `Captured @ frame ${currentFrame}` : 'Capture failed')
    } catch {
      flash('Capture failed')
    }
  }

  const flash = (m: string) => {
    setMsg(m)
    window.setTimeout(() => setMsg(''), 2500)
  }

  if (!isLoaded) return null

  return (
    <div className={`orbit-panel ${collapsed ? 'collapsed' : ''}`}>
      <div className="orbit-header" onClick={() => setCollapsed((c) => !c)}>
        <span className="orbit-title">Camera controls</span>
        <span className="orbit-toggle">{collapsed ? '▸' : '▾'}</span>
      </div>
      {!collapsed && (
        <div className="orbit-body">
          <div className="orbit-modes" role="group" aria-label="Camera mode">
            <button className="orbit-btn" aria-pressed={mode === 'free'} onClick={() => chooseMode('free')}>Free camera</button>
            <button className="orbit-btn" aria-pressed={mode === 'orbit'} onClick={() => chooseMode('orbit')}>Object orbit</button>
          </div>
          {mode === 'free' && (
            <div className="free-camera-help">
              <p>Click the 3D view first. A/D moves left/right, W/S forward/back, Q/E down/up.</p>
              <p>To change the rotation center, open the Viser menu inside the 3D view, enable <strong>Orbit Origin Tool</strong>, then drag its axes or planes. Drag in the view to orbit the new center.</p>
              <p>Keep <strong>Auto-follow camera</strong> off while placing keyframes. Capture saves your current view.</p>
            </div>
          )}
          {mode === 'orbit' && !available && <div className="orbit-hint">Load a scene to enable orbit controls.</div>}
          {mode === 'orbit' && available && (
            <>
              {SLIDERS.map((s) => (
                <div className="orbit-row" key={s.key}>
                  <label className="orbit-label">
                    {s.label}
                    <span className="orbit-val">{vals[s.key].toFixed(2)}</span>
                  </label>
                  <input
                    type="range"
                    min={s.min}
                    max={s.max}
                    step={s.step}
                    value={vals[s.key]}
                    onPointerDown={() => { draggingRef.current = true }}
                    onPointerUp={() => { draggingRef.current = false }}
                    onChange={(e) => onSlider(s.key, parseFloat(e.target.value))}
                  />
                </div>
              ))}
              <div className="orbit-actions">
                <button className="orbit-btn" onClick={syncFromView} title="Read the current free-fly view back into the sliders">
                  Sync from view
                </button>
                <button className="orbit-btn" onClick={resetPan} title="Re-lock the aim onto the object center">
                  Reset pan
                </button>
              </div>
              <div className="orbit-hint">
                Sliders orbit the fixed object center. Pan X/Y changes the aim. Use Free camera to translate or choose a different rotation center.
              </div>
            </>
          )}
          <button className="orbit-btn primary" onClick={captureKeyframe} title="Save the current viewport as a keyframe at the current frame">
            Capture keyframe
          </button>
          {msg && <div className="orbit-msg">{msg}</div>}
        </div>
      )}
    </div>
  )
}

export default OrbitControls
