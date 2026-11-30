"""Native-plane refinement, exclusive labels and optional LV cavity filling."""
import cv2
import numpy as np
from scipy import ndimage


def local_commit_scope(project, snapshot, primary):
    """Keep undo, provenance and dirty planes limited to actual side effects."""
    t, z, _ = snapshot.scope
    labels = [primary]
    def equal(a, b):
        if a is b:
            return True
        if type(a) is not type(b):
            return False
        return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
    for label, before in snapshot.masks.items():
        if label == primary:
            continue
        old = snapshot.contexts.get((t, z, label), {})
        current = project.contexts.get((t, z, label), old)
        changed = old.keys() != current.keys() or any(not equal(value, current.get(key)) for key, value in old.items())
        if changed or not np.array_equal(before, project.masks[label][t, z]):
            labels.append(label)
    snapshot.scope = (t, z, tuple(labels))
    snapshot.masks = {label: snapshot.masks[label] for label in labels}
    snapshot.contexts = {key: value for key, value in snapshot.contexts.items() if key[2] in labels}
    return labels


def manual_state(project, t, z, label, preserve_link=False):
    from .inference import manual_context
    previous = project.context((t, z, label))
    context = manual_context(project.masks[label][t, z], previous.get('mode'))
    if label == 3:
        context['auto_lv'] = 'linked' if preserve_link and previous.get('auto_lv') == 'linked' else 'manual'
    if label == 2 and 'lv_fill_status' in previous:
        context['lv_fill_status'] = previous['lv_fill_status']
    project.contexts[(t, z, label)] = context


def exclusive_write(project, t, z, label, candidate, claim=None):
    """Assign claimed pixels once; never take a protected organ's pixels."""
    result = np.asarray(candidate, dtype=np.uint8).copy()
    claimed = result.astype(bool) if claim is None else np.asarray(claim, dtype=bool) & result.astype(bool)
    protected = np.zeros(result.shape, bool)
    for other in (1, 2, 3):
        if other != label and project.locks[other]:
            protected |= project.masks[other][t, z].astype(bool)
    # Retain pre-existing pixels outside this operation's claim, including legacy overlaps.
    removed = int(np.count_nonzero(claimed & protected))
    result[claimed & protected] = 0
    claimed &= ~protected
    project.masks[label][t, z] = result
    affected = [label]
    for other in (1, 2, 3):
        if other != label and not project.locks[other]:
            mask = project.masks[other][t, z]
            if np.any(mask[claimed]):
                mask[claimed] = 0
                manual_state(project, t, z, other, preserve_link=label == 2)
                affected.append(other)
    return affected, removed


def lv_candidate(project, t, z):
    myo = project.masks[2][t, z].astype(bool)
    # Eight-connected background exposes diagonal leaks instead of inventing a closed wall.
    holes = ndimage.binary_fill_holes(myo, structure=np.ones((3, 3))) & ~myo
    components, count = ndimage.label(holes, structure=np.ones((3, 3)))
    if count != 1:
        return None, 'multiple_cavities' if count else 'open'
    candidate = components == 1
    if candidate.sum() < 4:
        return None, 'small_cavity'
    if project.locks[3]:
        return None, 'locked'
    # Cavity filling is an auxiliary operation, not permission to replace RV.
    if np.any(candidate & project.masks[1][t, z].astype(bool)):
        return None, 'conflict'
    return candidate.astype(np.uint8), 'ready'


def fill_lv(project, t, z, force=False):
    """Update only linked/empty LV; manual takeover survives saves and undo."""
    context = project.context((t, z, 3))
    if not force and (context.get('auto_lv') == 'manual' or
                      (context.get('auto_lv') != 'linked' and project.masks[3][t, z].any())):
        status = 'manual'
        candidate = None
    else:
        candidate, status = lv_candidate(project, t, z)
    if candidate is not None:
        project.masks[3][t, z] = candidate
        manual_state(project, t, z, 3)
        project.contexts[(t, z, 3)]['auto_lv'] = 'linked'
        status = 'linked'
    project.context((t, z, 2))['lv_fill_status'] = status
    return status


def topology(mask):
    binary = np.asarray(mask, np.uint8)
    foreground = cv2.connectedComponents(binary, connectivity=4)[0] - 1
    background = np.pad(1 - binary, 1, constant_values=1)
    holes = cv2.connectedComponents(background, connectivity=8)[0] - 2
    return foreground, holes


def contour_patch(original, spans, bounds):
    """Apply a bounded native-pixel preview after validating its topology."""
    height, width = original.shape
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('Invalid contour edit bounds.')
    result = original.copy()
    previous = (-1, -1)
    for y, start, end, value in spans:
        if not (y0 <= y < y1 and x0 <= start < end <= x1 and value in (0, 1)):
            raise ValueError('Contour changes must stay inside the preview region.')
        if y < previous[0] or (y == previous[0] and start < previous[1]):
            raise ValueError('Contour spans must be ordered without overlap.')
        previous = (y, end)
        result[y, start:end] = value
    if not np.any(result != original):
        raise ValueError('The contour has not moved to another image pixel.')
    if topology(result) != topology(original):
        raise ValueError('This move would join, split or close a boundary. Use Brush or Lasso for that change.')
    return result
