"""Direct (tar + npz) scene loader for the Rover Camera UI.

Reads source frames and geometry directly from TAR and NPZ using NumPy and PIL.

Expected inputs:

  tar  (images + foreground masks):
      images/0000.jpg ... images/NNNN.jpg
      masks/0000.png  ... masks/NNNN.png      (optional; object foreground)

  npz  (DA3, use_pi3=False -- the default):
      depth       [F, h, w]   float16    per-frame metric/relative depth
      conf        [F, h, w]   float16    confidence (unused here)
      extrinsics  [F, 3, 4]   float16    world-to-camera [R|t]  (OpenCV)
      intrinsics  [F, 3, 3]   float16    pinhole K
      basenames   [F]                    frame names

  npz  (pi3, use_pi3=True):
      camera_poses [F, 4, 4]  camera-to-world  (Pi3 convention)
      depth / conf / intrinsics as above

Design notes
------------
* The exported camera trajectory is the camera **extrinsics**, which are
  resolution-independent. We load every frame and let the UI export ALL frames'
  target cameras; inference accepts 1–49 aligned frames and pads shorter clips.
  Prepare the frame sampling before annotating a clip for inference.
* Images are resized to the depth grid (H, W) purely so the per-pixel point
  cloud (depth + intrinsics) gets a matching color; intrinsics stay at that grid.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

try:
    _LANCZOS = Image.Resampling.LANCZOS
    _NEAREST = Image.Resampling.NEAREST
except AttributeError:  # Pillow < 9.1
    _LANCZOS = Image.LANCZOS
    _NEAREST = Image.NEAREST


def _read_tar_frames(tar_path, subdir, exts, resize_hw=None, mode="RGB"):
    """Read every `subdir/*.{ext}` member from a tar, sorted by name.

    Returns a stacked uint8 array [F, H, W, C] (or [F, H, W] for mode="L"), or
    None when the subdir has no matching members.
    """
    frames = {}
    resample = _NEAREST if mode == "L" else _LANCZOS
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name
            if not name.startswith(subdir + "/"):
                continue
            if not name.lower().endswith(tuple(exts)):
                continue
            handle = tf.extractfile(member)
            if handle is None:
                continue
            img = Image.open(io.BytesIO(handle.read())).convert(mode)
            if resize_hw is not None:
                H, W = resize_hw
                if img.size != (W, H):
                    img = img.resize((W, H), resample)
            frames[name] = np.array(img)
    if not frames:
        return None
    ordered = [frames[k] for k in sorted(frames.keys())]
    return np.stack(ordered, axis=0)


def _extrinsics_to_c2w(npz, use_pi3):
    """Return camera-to-world matrices [F, 4, 4] (float32)."""
    if use_pi3:
        cp = np.asarray(npz["camera_poses"], dtype=np.float32)  # [F, 4, 4] c2w (Pi3)
        if cp.shape[-2:] != (4, 4):
            raise ValueError(f"pi3 camera_poses must be [F,4,4], got {cp.shape}")
        return cp
    ext = np.asarray(npz["extrinsics"], dtype=np.float32)       # [F, 3, 4] w2c (OpenCV)
    F = ext.shape[0]
    w2c = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1))
    w2c[:, :3, :4] = ext
    return np.linalg.inv(w2c)                                   # -> c2w


def load_raw_from_tar_npz(tar_path, npz_path, use_pi3=False):
    """Load a (tar, npz) sample into raw arrays the UI scene builder consumes.

    Returns dict:
        images     [F, H, W, 3] uint8   (resized to depth grid)
        depths     [F, H, W]    float32
        cam_c2w    [F, 4, 4]    float32  camera-to-world (OpenCV)
        intrinsics [F, 4]       float32  [fx, fy, cx, cy] at the depth grid
        masks      [F, H, W]    bool | None   (object foreground, if present)
        fps        float
        height, width  int
        basenames  list[str] | None
    """
    tar_path = str(tar_path)
    npz = np.load(npz_path, allow_pickle=False)

    depths = np.asarray(npz["depth"], dtype=np.float32)         # [F, h, w]
    if depths.ndim != 3:
        raise ValueError(f"npz 'depth' must be [F,h,w], got {depths.shape}")
    _, Hd, Wd = depths.shape

    K = np.asarray(npz["intrinsics"], dtype=np.float32)         # [F, 3, 3]
    if K.shape == (3, 3):
        K = np.repeat(K[None], len(depths), axis=0)
    if K.ndim != 3 or K.shape[1:] != (3, 3):
        raise ValueError(f"intrinsics must be [F,3,3] or [3,3], got {K.shape}")
    if np.all((K[:, 0, 2] > 0) & (K[:, 0, 2] < 1)):
        K = K.copy()
        K[:, 0, :] *= Wd
        K[:, 1, :] *= Hd
    intrinsics4 = np.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], axis=1)  # [F,4]

    cam_c2w = _extrinsics_to_c2w(npz, use_pi3)                  # [F, 4, 4]

    images = _read_tar_frames(tar_path, "images", (".jpg", ".jpeg", ".png"),
                              resize_hw=(Hd, Wd), mode="RGB")
    if images is None:
        raise ValueError(f"no images/ frames found in {tar_path}")

    masks = _read_tar_frames(tar_path, "masks", (".png", ".jpg"),
                             resize_hw=(Hd, Wd), mode="L")
    masks = (masks > 127) if masks is not None else None

    basenames = None
    if "basenames" in npz.files:
        basenames = [str(b) for b in np.asarray(npz["basenames"]).tolist()]

    fps = float(np.asarray(npz["fps"]).reshape(())) if "fps" in npz.files else 12.0
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"invalid npz FPS: {fps}")
    n = images.shape[0]
    counts = [len(depths), len(cam_c2w), len(intrinsics4)]
    if masks is not None:
        counts.append(len(masks))
    if n == 0 or any(count != n for count in counts):
        raise ValueError(f"RGB, depth, cameras and masks must have aligned frame counts: {[n] + counts}")
    out = {
        "images": images[:n],
        "depths": depths[:n],
        "cam_c2w": cam_c2w[:n],
        "intrinsics": intrinsics4[:n],
        "masks": masks[:n] if masks is not None else None,
        "fps": fps,
        "height": int(Hd),
        "width": int(Wd),
        "basenames": basenames[:n] if basenames is not None else None,
    }
    npz.close()
    return out


def _unit(v, fallback=None):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.asarray(fallback, dtype=np.float64) if fallback is not None else v
    return v / n


def estimate_orbit_frame(points0, cam0_pos, world_up, mask0_flat=None, subsample=8):
    """Estimate an object-centric orbit frame from frame-0 geometry.

    Args:
        points0   : [H*W, 3] world points of frame 0 (depth-unprojected).
        cam0_pos  : [3] world position of the frame-0 camera (defines azimuth=0 side).
        world_up  : [3] world up direction (from the cameras' up axes).
        mask0_flat: [H*W] bool object foreground (optional; centers on the object).
        subsample : stride when no mask (speed).

    Returns dict: center[3], radius, up[3], ref[3] (azimuth=0 dir, perp to up),
                  dist0 (frame-0 camera distance to center). All float lists.
    """
    pts = np.asarray(points0, dtype=np.float64)
    if mask0_flat is not None:
        m = np.asarray(mask0_flat).reshape(-1).astype(bool)
        if m.sum() >= 50:
            pts = pts[m]
    if pts.shape[0] > 200000:
        pts = pts[::subsample]
    # robust center/spread
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if pts.shape[0] < 10:
        center = np.asarray(cam0_pos, dtype=np.float64)
        return dict(center=center.tolist(), radius=1.0,
                    up=_unit(world_up, [0, -1, 0]).tolist(),
                    ref=[0.0, 0.0, 1.0], dist0=1.0)
    center = np.median(pts, axis=0)
    radius = float(np.median(np.linalg.norm(pts - center, axis=1)))
    radius = max(radius, 1e-3)

    up = _unit(world_up, [0, -1, 0])
    cam0_pos = np.asarray(cam0_pos, dtype=np.float64)
    ref = cam0_pos - center
    ref = ref - np.dot(ref, up) * up        # perpendicular component (azimuth=0)
    if np.linalg.norm(ref) < 1e-6:           # camera directly above/below center
        # pick any vector perpendicular to up
        seed = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ref = seed - np.dot(seed, up) * up
    ref = _unit(ref)
    dist0 = float(np.linalg.norm(cam0_pos - center))
    dist0 = max(dist0, 1e-3)
    return dict(center=center.tolist(), radius=radius, up=up.tolist(),
                ref=ref.tolist(), dist0=dist0)


def orbit_eye_from_params(center, up, ref, az_deg, el_deg, dist):
    """Camera eye position on an orbit around `center` (looking AT center).

    az_deg : azimuth around `up`, 0 = the `ref` direction (frame-0 side).
    el_deg : elevation toward `up` (positive tilts up).
    dist   : distance from center.
    """
    center = np.asarray(center, dtype=np.float64)
    up = _unit(up, [0, -1, 0])
    ref = _unit(np.asarray(ref, dtype=np.float64) - np.dot(ref, up) * up)
    right = _unit(np.cross(up, ref))
    az = np.radians(az_deg); el = np.radians(el_deg)
    horiz = np.cos(az) * ref + np.sin(az) * right
    direction = _unit(np.cos(el) * horiz + np.sin(el) * up)
    return (center + dist * direction).tolist()


def params_from_eye(center, up, ref, eye):
    """Inverse of orbit_eye_from_params: recover (az_deg, el_deg, dist) from a camera position."""
    center = np.asarray(center, dtype=np.float64)
    up = _unit(up, [0, -1, 0])
    ref = _unit(np.asarray(ref, dtype=np.float64) - np.dot(ref, up) * up)
    right = _unit(np.cross(up, ref))
    v = np.asarray(eye, dtype=np.float64) - center
    dist = float(np.linalg.norm(v))
    if dist < 1e-6:
        return 0.0, 0.0, 0.0
    vh = v - np.dot(v, up) * up
    el = float(np.degrees(np.arctan2(np.dot(v, up), np.linalg.norm(vh))))
    az = float(np.degrees(np.arctan2(np.dot(vh, right), np.dot(vh, ref)))) if np.linalg.norm(vh) > 1e-9 else 0.0
    return az, el, dist


def resolve_tar_npz(input_path):
    """Resolve a user-entered path into (tar_path, npz_path).

    Accepts, in order of preference:
      * a .tar  -> derive the npz (OOD convention: ood_images2 -> ood_cameras2,
                   `.tar` -> `.npz`; else a sibling `*.npz`)
      * a .npz  -> derive the tar (reverse of the above)
      * a directory containing exactly one *.tar and one source *.npz
        (a ``target_camera.npz`` next to them, as in Rover-Eval-data, is ignored)
    """
    p = Path(input_path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"path not found: {p}")

    def _derive(src, frm, to, dst_ext):
        # OOD convention: ood_images2 <-> ood_cameras2, swapping .tar/.npz extension.
        cand = Path(str(src).replace(frm, to)).with_suffix(dst_ext)
        if cand.exists():
            return cand
        # fallback: same-stem sibling next to src
        sib = src.with_suffix(dst_ext)
        if sib.exists():
            return sib
        return cand  # return best guess; caller will error if missing

    if p.is_dir():
        tars = sorted(p.glob("*.tar"))
        npzs = sorted(n for n in p.glob("*.npz") if n.name != "target_camera.npz")
        if len(tars) == 1 and len(npzs) == 1:
            return str(tars[0]), str(npzs[0])
        raise ValueError(
            f"directory {p} must contain exactly one *.tar and one source *.npz "
            f"(found {len(tars)} tar, {len(npzs)} npz)")

    if p.suffix == ".tar":
        npz = _derive(p, "ood_images2", "ood_cameras2", ".npz")
        if not Path(npz).exists():
            raise FileNotFoundError(f"could not find matching npz for {p} (tried {npz})")
        return str(p), str(npz)

    if p.suffix == ".npz":
        tar = _derive(p, "ood_cameras2", "ood_images2", ".tar")
        if not Path(tar).exists():
            raise FileNotFoundError(f"could not find matching tar for {p} (tried {tar})")
        return str(tar), str(p)

    raise ValueError(f"unsupported path '{p}': pass a .tar, a .npz, or a dir with both")
