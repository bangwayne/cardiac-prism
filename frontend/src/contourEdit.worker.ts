import { ContourGesture, type ContourPlane, type ContourSelection, type XY } from './contourEdit';
let gesture: ContourGesture | null = null;
self.onmessage = (event: MessageEvent<{ id: number; plane?: ContourPlane; selection?: ContourSelection;
  radius?: number; delta: XY; smart: boolean }>) => {
  const { id, plane, selection, radius, delta, smart } = event.data;
  try {
    if (plane && selection) gesture = new ContourGesture(plane, selection, radius!);
    if (!gesture) throw new Error('Start a boundary edit first.');
    self.postMessage({ id, preview: gesture.move(delta, smart) });
  } catch (error) { self.postMessage({ id, error: String(error) }); }
};
