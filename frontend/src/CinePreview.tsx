import { useEffect, useRef, useState } from 'react';
import { Play, Pause, X, Film, ExternalLink } from 'lucide-react';
import { frameChanges } from './frameCache';
import type { MedicalViewer } from './viewer';
import type { LayerSettings, Project } from './types';

type Props = { project: Project; slice: number; mainTime: number; image: Float32Array; masks: Uint8Array;
  viewer: MedicalViewer | null; windowRange: [number, number]; layers: LayerSettings; peek: boolean;
  canNavigate: boolean; onNavigate: (time: number) => void; onClose: () => void };
type Entry = { image: Float32Array; masks?: Uint8Array };

export default function CinePreview(props: Props) {
  const [playing, setPlaying] = useState(true), [frame, setFrame] = useState(props.mainTime);
  const [fps, setFps] = useState(10), [showMasks, setShowMasks] = useState(false);
  const [status, setStatus] = useState(''), [paint, setPaint] = useState(0);
  const [offset, setOffset] = useState<[number, number]>([0, 0]);
  const canvas = useRef<HTMLCanvasElement>(null), panel = useRef<HTMLDivElement>(null);
  const rawCanvas = useRef<HTMLCanvasElement | null>(null);
  const entries = useRef(new Map<number, Entry>()), pending = useRef(new Map<string, Promise<Entry>>());
  const latest = useRef(props); latest.current = props;
  const frameRef = useRef(frame); frameRef.current = frame;
  const maskRef = useRef(showMasks); maskRef.current = showMasks;
  const revision = useRef(props.project), generation = useRef(0);
  const abort = useRef(new AbortController());
  const drag = useRef<{ x: number; y: number; offset: [number, number] } | null>(null);
  const seekToken = useRef(0);

  useEffect(() => {
    generation.current++; seekToken.current++; abort.current.abort(); abort.current = new AbortController();
    entries.current.clear(); pending.current.clear();
    frameRef.current = latest.current.mainTime; setFrame(latest.current.mainTime); setStatus('');
  }, [props.slice]);

  useEffect(() => {
    const previous = revision.current, next = props.project;
    if (previous.revision !== next.revision) {
      const changes = frameChanges(previous, next);
      for (const [time, entry] of entries.current) if (!changes.frames || changes.frames.includes(time)) delete entry.masks;
      revision.current = next;
    }
    const size = next.dimensions[0] * next.dimensions[1], start = props.slice * size, volume = size * next.dimensions[2];
    const masks = new Uint8Array(size * 3);
    for (let label = 0; label < 3; label++) masks.set(props.masks.subarray(label * volume + start, label * volume + start + size), label * size);
    entries.current.set(props.mainTime, { image: props.image.slice(start, start + size), masks });
    setPaint(value => value + 1);
  }, [props.project.revision, props.image, props.masks, props.mainTime, props.slice]);

  useEffect(() => {
    if (abort.current.signal.aborted) abort.current = new AbortController();
    return () => { generation.current++; abort.current.abort(); entries.current.clear(); };
  }, []);

  async function load(time: number): Promise<Entry> {
    const p = latest.current, existing = entries.current.get(time);
    const signal = abort.current.signal;
    if (existing && (!maskRef.current || existing.masks)) return existing;
    const key = `${time}:${p.project.revision}:${maskRef.current}`;
    if (pending.current.has(key)) return pending.current.get(key)!;
    const request = (async () => {
      const base = `/api/projects/${p.project.id}`, query = `time=${time}&slice=${p.slice}`;
      const fetchBytes = async (url: string) => {
        const response = await fetch(url, { signal });
        if (!response.ok) throw new Error('Preview could not load this slice.');
        return { response, bytes: await response.arrayBuffer() };
      };
      const image = existing?.image ?? new Float32Array((await fetchBytes(`${base}/volume?${query}`)).bytes);
      let masks = existing?.masks;
      if (maskRef.current && !masks) {
        const result = await fetchBytes(`${base}/masks?${query}`);
        if (Number(result.response.headers.get('X-Project-Revision')) === latest.current.project.revision &&
            p.project.revision === latest.current.project.revision) masks = new Uint8Array(result.bytes);
      }
      const size = p.project.dimensions[0] * p.project.dimensions[1];
      if (image.length !== size || (masks && masks.length !== size * 3)) throw new Error('Preview slice dimensions do not match.');
      const entry = { image, masks };
      if (signal.aborted || p.slice !== latest.current.slice || p.project.id !== latest.current.project.id) throw new DOMException('Preview layer changed.', 'AbortError');
      entries.current.delete(time); entries.current.set(time, entry);
      let bytes = [...entries.current.values()].reduce((sum, e) => sum + e.image.byteLength + (e.masks?.byteLength ?? 0), 0);
      for (const [index, e] of entries.current) {
        if (bytes <= 64 * 1024 * 1024) break;
        if (index === time || index === frameRef.current) continue;
        entries.current.delete(index); bytes -= e.image.byteLength + (e.masks?.byteLength ?? 0);
      }
      return entry;
    })();
    pending.current.set(key, request);
    try { return await request; } finally { pending.current.delete(key); }
  }

  useEffect(() => {
    const token = ++generation.current; let timer: ReturnType<typeof setTimeout>;
    const tick = async (advance: boolean) => {
      const seek = seekToken.current;
      const time = advance ? (frameRef.current + 1) % latest.current.project.shape[0] : frameRef.current;
      const started = performance.now();
      if (!entries.current.has(time)) setStatus('Loading this layer…');
      try {
        await load(time);
        if (generation.current !== token || seek !== seekToken.current) return;
        frameRef.current = time; setFrame(time); setPaint(value => value + 1); setStatus('');
        if (playing) timer = setTimeout(() => void tick(true), Math.max(0, 1000 / fps - (performance.now() - started)));
      } catch (error) {
        if (generation.current === token) { setStatus(String(error)); setPlaying(false); }
      }
    };
    void tick(false);
    return () => { generation.current++; clearTimeout(timer); };
  }, [playing, fps, showMasks, props.project.revision, props.slice]);

  useEffect(() => {
    let raf = 0, last = '';
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const p = latest.current, target = canvas.current, medical = p.viewer;
      const entry = entries.current.get(frameRef.current);
      if (!target || !medical?.ready || !entry) return;
      const [w, h] = p.project.dimensions;
      const origin = medical.indexToCanvas('native', [0, 0, p.slice]);
      const px = medical.indexToCanvas('native', [1, 0, p.slice]), py = medical.indexToCanvas('native', [0, 1, p.slice]);
      let a = px[0] - origin[0], b = px[1] - origin[1], c = py[0] - origin[0], d = py[1] - origin[1];
      const norm = Math.hypot(a, b); if (norm < 1e-8) return;
      a /= norm; b /= norm; c /= norm; d /= norm;
      const rect = target.getBoundingClientRect(), width = Math.round(rect.width * devicePixelRatio), height = Math.round(rect.height * devicePixelRatio);
      if (width < 2 || height < 2) return;
      const key = JSON.stringify([frameRef.current, paint, width, height, [a,b,c,d].map(n => n.toFixed(4)), p.windowRange, p.layers.opacity,
        p.layers.visible, p.layers.outlinesOnly, p.peek, showMasks, !!entry.masks]);
      if (key === last) return; last = key;
      const pixels = new Uint8ClampedArray(w * h * 4), span = Math.max(1e-6, p.windowRange[1] - p.windowRange[0]);
      for (let i = 0; i < w * h; i++) {
        const gray = Math.round(Math.max(0, Math.min(1, (entry.image[i] - p.windowRange[0]) / span)) * 255);
        pixels[i*4] = pixels[i*4+1] = pixels[i*4+2] = gray; pixels[i*4+3] = 255;
      }
      if (showMasks && entry.masks && !p.peek) for (let label = 0; label < 3; label++) {
        if (!p.layers.visible[label + 1]) continue;
        const color = p.project.structures[label].color, alpha = p.layers.opacity, start = label * w * h;
        const rgb = [1, 3, 5].map(n => parseInt(color.slice(n, n + 2), 16));
        for (let i = 0; i < w * h; i++) {
          if (!entry.masks[start + i]) continue;
          if (p.layers.outlinesOnly && i % w > 0 && i % w < w - 1 && i >= w && i < w * (h - 1) &&
              [i-1, i+1, i-w, i+w].every(n => entry.masks![start+n])) continue;
          for (let channel = 0; channel < 3; channel++) pixels[i*4+channel] = Math.round(pixels[i*4+channel] * (1-alpha) + rgb[channel] * alpha);
        }
      }
      const raw = rawCanvas.current ?? (rawCanvas.current = document.createElement('canvas'));
      raw.width = w; raw.height = h; raw.getContext('2d')!.putImageData(new ImageData(pixels, w, h), 0, 0);
      target.width = width; target.height = height;
      const context = target.getContext('2d')!; context.fillStyle = '#050a10'; context.fillRect(0, 0, width, height);
      const scale = .94 * Math.min(width / (Math.abs(a*w) + Math.abs(c*h)), height / (Math.abs(b*w) + Math.abs(d*h)));
      context.setTransform(a*scale, b*scale, c*scale, d*scale, width/2 - (a*w+c*h)*scale/2, height/2 - (b*w+d*h)*scale/2);
      context.imageSmoothingEnabled = true; context.drawImage(raw, 0, 0);
      context.resetTransform();
      const directions = medical.patientDirections('native');
      context.fillStyle = '#dceef8'; context.font = `${13 * devicePixelRatio}px sans-serif`; context.textAlign = 'center';
      context.fillText(directions.top, width/2, 18*devicePixelRatio); context.fillText(directions.bottom, width/2, height-8*devicePixelRatio);
      context.fillText(directions.left, 15*devicePixelRatio, height/2); context.fillText(directions.right, width-15*devicePixelRatio, height/2);
    };
    draw(); return () => cancelAnimationFrame(raf);
  }, [paint, showMasks]);

  async function seek(time: number) {
    setPlaying(false); generation.current++; const token = ++seekToken.current;
    frameRef.current = time; setFrame(time);
    try { await load(time); if (token !== seekToken.current) return; frameRef.current = time; setFrame(time); setPaint(value => value + 1); }
    catch (error) { if (!abort.current.signal.aborted) setStatus(String(error)); }
  }

  return <div ref={panel} className="cine-preview" role="region" aria-label="Independent cine preview" data-testid="cine-preview"
    style={{ transform: `translate(${offset[0]}px, ${offset[1]}px)` }}>
    <div className="cine-preview-title" onPointerDown={event => {
      if ((event.target as Element).closest('button')) return;
      event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, y: event.clientY, offset };
    }} onPointerMove={event => {
      if (!drag.current || !(event.buttons & 1)) return;
      const rect = panel.current!.getBoundingClientRect();
      const dx = event.clientX - drag.current.x, dy = event.clientY - drag.current.y;
      const x = drag.current.offset[0] + dx, y = drag.current.offset[1] + dy;
      setOffset([Math.max(offset[0] + 12 - rect.right, Math.min(offset[0] + window.innerWidth - 40 - rect.left, x)),
        Math.max(offset[1] - rect.top + 8, Math.min(offset[1] + window.innerHeight - 70 - rect.top, y))]);
    }} onPointerUp={() => { drag.current = null; }} onLostPointerCapture={() => { drag.current = null; }}>
      <Film size={16} /><strong>Cine preview</strong><span>Layer {props.slice + 1}</span>
      <button aria-label="Close cine preview" onClick={props.onClose}><X size={18} /></button>
    </div>
    <canvas ref={canvas} aria-label="Current layer cine image" />
    <div className="cine-preview-controls">
      <button aria-label={playing ? 'Pause preview' : 'Play preview'} onClick={() => setPlaying(!playing)}>{playing ? <Pause size={18}/> : <Play size={18}/>}</button>
      <input type="range" aria-label="Preview time frame" min="0" max={props.project.shape[0]-1} value={frame} onChange={event => void seek(Number(event.target.value))}/>
      <span data-testid="preview-frame">{frame+1} / {props.project.shape[0]}</span>
      <select aria-label="Preview speed" value={fps} onChange={event => setFps(Number(event.target.value))}>{[5,10,15,20].map(n => <option key={n} value={n}>{n} fps</option>)}</select>
    </div>
    <div className="cine-preview-options"><label><input type="checkbox" checked={showMasks} onChange={event => setShowMasks(event.target.checked)}/> Show masks</label>
      <button disabled={!props.canNavigate} onClick={() => { setPlaying(false); props.onNavigate(frame); }}><ExternalLink size={14}/> Open this frame</button></div>
    <div className="cine-preview-status" role="status">{status || `Editing frame ${props.mainTime+1} · preview only`}</div>
  </div>;
}
