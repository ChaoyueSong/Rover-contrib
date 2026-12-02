"""Rover Camera UI: view point clouds and export camera trajectories.

Adapted from Vista4D's Camera UI (Apache-2.0).
Modified for Rover's tar/NPZ input, camera controls and keyframe export.
User-facing keyframes are 1-based; array indices are 0-based.
"""

from argparse import ArgumentParser
from pathlib import Path
import os
import threading
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
import viser
import viser.transforms as tf
import uvicorn

from loader import (
    load_raw_from_tar_npz, resolve_tar_npz,
    estimate_orbit_frame, orbit_eye_from_params, params_from_eye,
)

USE_PI3 = False

app = FastAPI(title="Rover Camera UI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

server = None  # Initialized in __main__ after args are parsed

# ============================================================================
# Global State
# ============================================================================

MAX_FRAMES = 500  # Fallback max frames (actual limit comes from loaded data)

# Image resolution (updated dynamically when data loads)
IMAGE_HEIGHT = 720  # Default height, will be updated from loaded depths shape
IMAGE_WIDTH = 1280  # Default width, will be updated from loaded depths shape

# Trajectory visualization settings
trajectory_tension = 0.5  # Curve tightness: 0.0 (loose/curved) to 1.0 (tight/straight)
point_size = 0.003  # Point cloud particle size

# Static background constants (same pipeline as render_single.py)
SKY_DEPTH = 1e3
STATIC_BG_FRAME_STEP = 4       # Use every 4th frame for persistent overlay
STATIC_BG_SPATIAL_FRAC = 0.25  # Keep 25% of static pixels per subsampled frame

# Server-side playback state
playback_thread = None
playback_stop_event = threading.Event()
playback_stop_event.set()  # Initially stopped

# Viser GUI element handles (None until created)
frame_slider = None
follow_camera_checkbox = None
status_text = None
frame_info_text = None
captured_count_text = None

# Object-centric ORBIT controls (slider-based camera placement; coexists with viser's
# native free-fly mouse drag). Handles created in __main__, configured/enabled on load.
orbit_gui = {
    "az": None, "el": None, "dist": None, "fov": None,
    "sync_btn": None, "info": None,
}
# Orbit reference frame for the loaded scene (set on load). _suppress guards against the
# slider on_update callbacks firing while we programmatically set slider values.
# target_offset: optional look-at PAN in the view plane (units of object radius, [right, up]); lets the
# camera frame the object off-center without leaving orbit mode (i.e. look-at is not strictly locked).
orbit_state = {"center": None, "up": None, "ref": None, "radius": 1.0, "dist0": 1.0,
               "target_offset": [0.0, 0.0], "_suppress": False}

scene_data = {
    "loaded": False,
    "point_clouds": None,
    "colors": None,
    "cameras": None,
    "fps": 30.0,
    "num_frames": 0,
    "image_height": 0,
    "image_width": 0,
    "current_frame": 0,
    "playing": False,
    "file_path": None,
    # Source camera overlays
    "show_source_cameras": False,
}

new_camera_trajectory = []
client_follow_mode = {}  # Track which clients have follow mode enabled
new_keyframes = {}  # Track user-defined keyframes: {frame: {position, wxyz, fov, aspect}}
captured_cameras = [None] * MAX_FRAMES  # Array of 500 captured cameras (None if not captured)
viewport_fov_multiplier = 1.0  # Global viewport FOV multiplier for live preview

# Cache for output trajectory (only recompute when keyframes change)
cached_output_trajectory = None
trajectory_needs_update = True

# Handles for scene elements that need show/hide toggling
_source_cameras_frustum_handle = None
_source_cameras_path_handle = None


# ============================================================================
# Data Loading and Processing
# ============================================================================


def load_and_process_tar_npz(tar_path: str, npz_path: str, use_pi3: bool = False):
    """Load all aligned RGB/depth frames and cameras from a tar/NPZ pair."""
    global IMAGE_HEIGHT, IMAGE_WIDTH

    raw = load_raw_from_tar_npz(tar_path, npz_path, use_pi3=use_pi3)
    images = raw["images"]        # [F, H, W, 3] uint8
    depths = raw["depths"]        # [F, H, W]
    cam_c2w = raw["cam_c2w"]      # [F, 4, 4]
    intrinsics = raw["intrinsics"]  # [F, 4] = [fx, fy, cx, cy]
    num_frames = int(images.shape[0])

    IMAGE_HEIGHT = raw["height"]
    IMAGE_WIDTH = raw["width"]

    point_clouds, colors_list, cameras = [], [], []
    for i in range(num_frames):
        print(f"Processing frame {i + 1}/{num_frames}...", end="\r")
        pts, clrs = depth_to_pointcloud(depths[i], images[i], intrinsics[i], cam_c2w[i])
        point_clouds.append(pts)
        colors_list.append(clrs)
        cameras.append(process_camera(cam_c2w[i], intrinsics[i], IMAGE_HEIGHT, IMAGE_WIDTH))
    print(f"\nLoaded {num_frames} frames at {IMAGE_HEIGHT}h x {IMAGE_WIDTH}w (tar/npz)")

    return {
        "point_clouds": point_clouds,
        "colors": colors_list,
        "cameras": cameras,
        "fps": raw["fps"],
        "num_frames": num_frames,
        "image_height": IMAGE_HEIGHT,
        "image_width": IMAGE_WIDTH,
        "show_source_cameras": False,
        # Frame-0 object foreground (if the tar had masks/) — used to center the orbit on
        # the object rather than the whole scene.
        "frame0_mask": (raw["masks"][0] if raw.get("masks") is not None else None),
    }


def depth_to_pointcloud(depth_map, rgb_image, intrinsic, c2w):
    """Convert depth map to 3D point cloud in world coordinates."""
    H, W = depth_map.shape
    fx, fy, cx, cy = intrinsic

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth_map.astype(np.float32)

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    points_cam = np.stack([x, y, z, np.ones_like(z)], axis=-1)  # (H, W, 4)
    points_world = np.einsum('ij,hwj->hwi', c2w, points_cam)
    points_3d = points_world[..., :3]  # (H, W, 3)

    points_flat = points_3d.reshape(-1, 3)
    colors_flat = rgb_image.reshape(-1, 3)

    return points_flat.astype(np.float32), colors_flat.astype(np.uint8)


def process_camera(c2w, intrinsic, height, width):
    """
    Process camera parameters for Viser visualization.

    CRITICAL: This computes FOV from the actual intrinsics to ensure visualization
    matches the camera calibration. However, Viser's camera model has limitations:
    - Uses single FOV (we average fx/fy if they differ)
    - Assumes centered principal point (cx=width/2, cy=height/2)

    For cameras with non-square pixels or off-center principal points, the
    visualization will be approximate. The ORIGINAL intrinsics are always
    preserved and used during export.

    Args:
        c2w: 4x4 camera-to-world transformation matrix
        intrinsic: [fx, fy, cx, cy] camera intrinsics
        height: image height in pixels
        width: image width in pixels

    Returns:
        Dictionary with position, wxyz, fov, aspect, and original intrinsics
    """
    fx, fy, cx, cy = intrinsic

    # Check for non-standard intrinsics
    if abs(fx - fy) > 0.1:
        print(f"[WARN] Non-square pixels detected (fx={fx:.2f}, fy={fy:.2f}); using average focal length")

    if abs(cx - width/2) > 1.0 or abs(cy - height/2) > 1.0:
        print(f"[WARN] Off-center principal point (cx={cx:.2f}, cy={cy:.2f})")
        print(f"   Viser visualization assumes centered principal point")

    # Calculate BOTH vertical and horizontal FOV
    # We need both because:
    # - Camera frustums (visual representation) use horizontal FOV
    # - Viewport camera (when snapping to match intrinsics) uses vertical FOV
    f_avg = (fx + fy) / 2.0

    # Vertical FOV (for viewport camera)
    fov_vertical_rad = 2 * np.arctan(height / (2 * f_avg))
    fov_vertical_deg = np.degrees(fov_vertical_rad)

    # Horizontal FOV (for camera frustum visualization)
    fov_horizontal_rad = 2 * np.arctan(width / (2 * f_avg))
    fov_horizontal_deg = np.degrees(fov_horizontal_rad)

    # Use horizontal FOV for the camera frustum visualization
    fov_deg = fov_horizontal_deg

    aspect = width / height

    # Extract rotation and position
    rotation_matrix = c2w[:3, :3]
    position = c2w[:3, 3]

    # Convert rotation matrix to quaternion (wxyz format)
    wxyz = tf.SO3.from_matrix(rotation_matrix).wxyz

    return {
        "position": position,
        "wxyz": wxyz,
        "fov": fov_deg,  # Horizontal FOV for frustum visualization
        "fov_vertical": fov_vertical_deg,  # Vertical FOV for viewport camera
        "aspect": aspect,
        "fx": float(fx),  # Store original intrinsics
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
    }


# ============================================================================
# Camera Interpolation and Output Trajectory
# ============================================================================

def catmull_rom_segment(p0, p1, p2, p3, t, tension):
    """
    Evaluate Catmull-Rom spline at parameter t in [0, 1].
    Returns position on curve between p1 and p2.

    At t=0: returns p1 (start control point)
    At t=1: returns p2 (end control point)

    Args:
        p0, p1, p2, p3: Control points (4 consecutive points)
        t: Parameter in [0, 1]
        tension: Tension parameter (0.5 = standard Catmull-Rom)
    """
    t2 = t * t
    t3 = t2 * t

    # Catmull-Rom basis matrix coefficients
    # This is the standard centripetal Catmull-Rom formulation
    c0 = -tension * t + 2.0 * tension * t2 - tension * t3
    c1 = 1.0 + (tension - 3.0) * t2 + (2.0 - tension) * t3
    c2 = tension * t + (3.0 - 2.0 * tension) * t2 + (tension - 2.0) * t3
    c3 = -tension * t2 + tension * t3

    return c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3


def compute_output_trajectory():
    """
    Compute the final 500-frame output trajectory using Catmull-Rom spline interpolation.

    Algorithm:
    1. Build control points from keyframes (frame_0, user_keyframes..., frame_499)
    2. For each segment between control points:
       - Sample positions uniformly along Catmull-Rom spline
       - Slerp orientations smoothly
       - Interpolate vertical FOV (optical parameter), recalculate fx/fy
       - Linear interpolate aspect ratio and principal point (cx, cy)
    3. Cache result for performance

    Returns: List of 500 camera dicts with {position, wxyz, fov, aspect, fx, fy, cx, cy}
    """
    global cached_output_trajectory, trajectory_needs_update

    # Return cached trajectory if valid
    if not trajectory_needs_update and cached_output_trajectory is not None:
        return cached_output_trajectory

    if not scene_data["loaded"]:
        return None

    # Check if user has added ANY keyframes
    has_user_keyframes = len(new_keyframes) > 0

    # ═══════════════════════════════════════════════════════════
    # ORIGINAL MODE: No user keyframes
    # ═══════════════════════════════════════════════════════════
    if not has_user_keyframes:
        cached_output_trajectory = list(scene_data["cameras"])
        trajectory_needs_update = False
        return cached_output_trajectory

    # ═══════════════════════════════════════════════════════════
    # CATMULL-ROM MODE: User has keyframes
    # ═══════════════════════════════════════════════════════════
    print(f"Computing trajectory: Catmull-Rom through {len(new_keyframes)} keyframe(s)...")

    # Build list of control points (keyframes)
    control_indices = []
    control_cameras = []

    # Always start with frame 0
    control_indices.append(0)
    control_cameras.append(captured_cameras[0] if captured_cameras[0] is not None else scene_data["cameras"][0])

    # Add user keyframes (excluding endpoints)
    num_frames = scene_data["num_frames"]
    for i in range(1, num_frames - 1):
        if captured_cameras[i] is not None:
            control_indices.append(i)
            control_cameras.append(captured_cameras[i])

    # Always end with last frame
    last_frame_idx = num_frames - 1
    control_indices.append(last_frame_idx)
    control_cameras.append(captured_cameras[last_frame_idx] if captured_cameras[last_frame_idx] is not None else scene_data["cameras"][last_frame_idx])

    # Build output trajectory using Catmull-Rom interpolation
    output_traj = [None] * num_frames

    # Place control points directly
    for i, frame_idx in enumerate(control_indices):
        output_traj[frame_idx] = control_cameras[i]

    # Interpolate between each pair of control points
    for seg_idx in range(len(control_indices) - 1):
        start_frame = control_indices[seg_idx]
        end_frame = control_indices[seg_idx + 1]

        idx_p1 = seg_idx
        idx_p2 = seg_idx + 1
        idx_p0 = max(0, seg_idx - 1)
        idx_p3 = min(len(control_indices) - 1, seg_idx + 2)

        p1_pos = np.array(control_cameras[idx_p1]["position"])
        p2_pos = np.array(control_cameras[idx_p2]["position"])

        # Use phantom (reflected) endpoints instead of clamping p0=p1 or p3=p2.
        # Clamping halves the endpoint velocity, causing ease-in/out on the first
        # and last segments. Reflection maintains constant velocity at endpoints.
        if idx_p0 == idx_p1:
            p0_pos = 2.0 * p1_pos - p2_pos  # Reflect p2 through p1
        else:
            p0_pos = np.array(control_cameras[idx_p0]["position"])

        if idx_p3 == idx_p2:
            p3_pos = 2.0 * p2_pos - p1_pos  # Reflect p1 through p2
        else:
            p3_pos = np.array(control_cameras[idx_p3]["position"])

        p1_wxyz = control_cameras[idx_p1]["wxyz"]
        p2_wxyz = control_cameras[idx_p2]["wxyz"]

        num_interior_frames = end_frame - start_frame - 1

        if num_interior_frames > 0:
            for i in range(1, num_interior_frames + 1):
                frame_idx = start_frame + i
                t = i / (num_interior_frames + 1)

                position = catmull_rom_segment(p0_pos, p1_pos, p2_pos, p3_pos, t, trajectory_tension)

                rot1 = R.from_quat([p1_wxyz[1], p1_wxyz[2], p1_wxyz[3], p1_wxyz[0]])
                rot2 = R.from_quat([p2_wxyz[1], p2_wxyz[2], p2_wxyz[3], p2_wxyz[0]])
                key_rots = R.from_quat([rot1.as_quat(), rot2.as_quat()])
                slerp_interp = Slerp([0, 1], key_rots)
                rot_interp = slerp_interp(t)
                quat_xyzw = rot_interp.as_quat()
                wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

                # Interpolate intrinsics: log-space interpolation of 1/f
                f1_avg = (control_cameras[idx_p1]["fx"] + control_cameras[idx_p1]["fy"]) / 2.0
                f2_avg = (control_cameras[idx_p2]["fx"] + control_cameras[idx_p2]["fy"]) / 2.0
                x_interp = np.exp(np.log(1.0 / f1_avg) * (1 - t) + np.log(1.0 / f2_avg) * t)
                f_avg = 1.0 / x_interp
                fx = fy = f_avg

                fov_vertical_rad = 2 * np.arctan(IMAGE_HEIGHT / (2.0 * f_avg))
                fov_vertical = np.degrees(fov_vertical_rad)
                fov = np.degrees(2 * np.arctan((IMAGE_WIDTH / 2.0) / f_avg))

                aspect = control_cameras[idx_p1]["aspect"] * (1 - t) + control_cameras[idx_p2]["aspect"] * t
                cx = control_cameras[idx_p1]["cx"] * (1 - t) + control_cameras[idx_p2]["cx"] * t
                cy = control_cameras[idx_p1]["cy"] * (1 - t) + control_cameras[idx_p2]["cy"] * t

                output_traj[frame_idx] = {
                    "position": position,
                    "wxyz": wxyz,
                    "fov": fov,
                    "fov_vertical": fov_vertical,
                    "aspect": aspect,
                    "fx": float(fx),
                    "fy": float(fy),
                    "cx": float(cx),
                    "cy": float(cy),
                }

    # Cache the result
    cached_output_trajectory = output_traj
    trajectory_needs_update = False

    return output_traj


def compute_output_trajectory_fsff():
    """
    Compute FSFF (Force Same First Frame) trajectory using Catmull-Rom spline interpolation.

    This is similar to compute_output_trajectory(), but ALWAYS uses the original frame 0
    camera as the first control point, even if the user captured a different pose at frame 0.
    This ensures the exported trajectory starts exactly at the original first frame.

    Algorithm:
    1. Build control points: [ORIGINAL_frame_0, user_keyframes..., frame_499]
    2. Run full Catmull-Rom interpolation with these control points
    3. The spline naturally passes through the original frame 0

    Returns: List of 500 camera dicts with {position, wxyz, fov, aspect, fx, fy, cx, cy}
    """
    if not scene_data["loaded"]:
        return None

    # Check if user has added ANY keyframes (excluding frame 0)
    has_user_keyframes = len(new_keyframes) > 0

    if not has_user_keyframes:
        return list(scene_data["cameras"])

    # Build list of control points (keyframes)
    control_indices = []
    control_cameras = []

    # FSFF: ALWAYS use ORIGINAL frame 0, ignoring any user capture at frame 0
    control_indices.append(0)
    control_cameras.append(scene_data["cameras"][0])  # Force original

    # Add user keyframes (excluding endpoints)
    num_frames = scene_data["num_frames"]
    for i in range(1, num_frames - 1):
        if captured_cameras[i] is not None:
            control_indices.append(i)
            control_cameras.append(captured_cameras[i])

    # Always end with last frame (use captured if available, otherwise original)
    last_frame_idx = num_frames - 1
    control_indices.append(last_frame_idx)
    if captured_cameras[last_frame_idx] is not None:
        control_cameras.append(captured_cameras[last_frame_idx])
    else:
        control_cameras.append(scene_data["cameras"][last_frame_idx])

    # Build output trajectory using Catmull-Rom interpolation
    output_traj = [None] * num_frames

    # Place control points directly
    for i, frame_idx in enumerate(control_indices):
        output_traj[frame_idx] = control_cameras[i]

    # Interpolate between each pair of control points
    for seg_idx in range(len(control_indices) - 1):
        start_frame = control_indices[seg_idx]
        end_frame = control_indices[seg_idx + 1]

        # Get 4 control points for Catmull-Rom (p0, p1, p2, p3)
        idx_p1 = seg_idx
        idx_p2 = seg_idx + 1
        idx_p0 = max(0, seg_idx - 1)
        idx_p3 = min(len(control_indices) - 1, seg_idx + 2)

        p1_pos = np.array(control_cameras[idx_p1]["position"])
        p2_pos = np.array(control_cameras[idx_p2]["position"])

        # Phantom endpoints to avoid ease-in/out (same as compute_output_trajectory)
        if idx_p0 == idx_p1:
            p0_pos = 2.0 * p1_pos - p2_pos
        else:
            p0_pos = np.array(control_cameras[idx_p0]["position"])

        if idx_p3 == idx_p2:
            p3_pos = 2.0 * p2_pos - p1_pos
        else:
            p3_pos = np.array(control_cameras[idx_p3]["position"])

        p1_wxyz = control_cameras[idx_p1]["wxyz"]
        p2_wxyz = control_cameras[idx_p2]["wxyz"]

        num_interior_frames = end_frame - start_frame - 1

        if num_interior_frames > 0:
            for i in range(1, num_interior_frames + 1):
                frame_idx = start_frame + i
                t = i / (num_interior_frames + 1)

                position = catmull_rom_segment(p0_pos, p1_pos, p2_pos, p3_pos, t, trajectory_tension)

                rot1 = R.from_quat([p1_wxyz[1], p1_wxyz[2], p1_wxyz[3], p1_wxyz[0]])
                rot2 = R.from_quat([p2_wxyz[1], p2_wxyz[2], p2_wxyz[3], p2_wxyz[0]])
                key_rots = R.from_quat([rot1.as_quat(), rot2.as_quat()])
                slerp_interp = Slerp([0, 1], key_rots)
                rot_interp = slerp_interp(t)
                quat_xyzw = rot_interp.as_quat()
                wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

                f1_avg = (control_cameras[idx_p1]["fx"] + control_cameras[idx_p1]["fy"]) / 2.0
                f2_avg = (control_cameras[idx_p2]["fx"] + control_cameras[idx_p2]["fy"]) / 2.0
                x_interp = np.exp(np.log(1.0 / f1_avg) * (1 - t) + np.log(1.0 / f2_avg) * t)
                f_avg = 1.0 / x_interp
                fx = fy = f_avg

                fov_vertical = np.degrees(2 * np.arctan(IMAGE_HEIGHT / (2.0 * f_avg)))
                fov = np.degrees(2 * np.arctan((IMAGE_WIDTH / 2.0) / f_avg))

                aspect = control_cameras[idx_p1]["aspect"] * (1 - t) + control_cameras[idx_p2]["aspect"] * t
                cx = control_cameras[idx_p1]["cx"] * (1 - t) + control_cameras[idx_p2]["cx"] * t
                cy = control_cameras[idx_p1]["cy"] * (1 - t) + control_cameras[idx_p2]["cy"] * t

                output_traj[frame_idx] = {
                    "position": position,
                    "wxyz": wxyz,
                    "fov": fov,
                    "fov_vertical": fov_vertical,
                    "aspect": aspect,
                    "fx": float(fx),
                    "fy": float(fy),
                    "cx": float(cx),
                    "cy": float(cy),
                }

    return output_traj


def invalidate_trajectory_cache():
    """Mark trajectory cache as invalid - will recompute on next access."""
    global trajectory_needs_update
    trajectory_needs_update = True


def visualize_output_trajectory():
    """
    Visualize the output trajectory with color-coded segments:
    - Blue: Original trajectory (when NO user keyframes exist)
    - Purple: Segments between original cameras (when user keyframes exist)
    - Green: Segments connecting to/from user-defined cameras
    """
    try:
        server.scene.remove("/target_paths/spline")
    except:
        pass

    output_traj = compute_output_trajectory()
    if output_traj is None or len(output_traj) == 0:
        return

    # Identify which frames are user-defined (captured cameras)
    user_defined_frames = set()
    for frame_ui in new_keyframes.keys():
        user_defined_frames.add(frame_ui - 1)  # Convert to 0-based index


    # Build control points for VISUAL spline: frame_0 + keyframes + frame_48
    # The Catmull-Rom spline will pass through these control points
    control_points = []
    control_point_frames = []

    # Always start with frame 0 (original)
    control_points.append(output_traj[0]["position"])
    control_point_frames.append(0)

    # Add all user-defined keyframes in order (excluding endpoints)
    last_frame_idx = len(output_traj) - 1
    for frame_idx in sorted(user_defined_frames):
        if frame_idx != 0 and frame_idx != last_frame_idx:
            control_points.append(output_traj[frame_idx]["position"])
            control_point_frames.append(frame_idx)

    # Always end with last frame (original)
    if len(control_points) == 1 or control_point_frames[-1] != last_frame_idx:
        control_points.append(output_traj[last_frame_idx]["position"])
        control_point_frames.append(last_frame_idx)

    control_points = np.array(control_points)

    color = (100, 100, 255) if len(user_defined_frames) == 0 else (100, 255, 100)

    # Create high-resolution Catmull-Rom spline through control points
    # High segment count ensures smooth visual representation
    server.scene.add_spline_catmull_rom(
        name="/target_paths/spline",
        positions=control_points,
        color=color,
        line_width=3.0,
        tension=trajectory_tension,
        segments=500,  # High resolution for smooth visualization
    )


# ============================================================================
# Scene Visualization
# ============================================================================

def update_scene(frame_idx: int, update_trajectory_line: bool = False):
    """
    Update the Viser scene for the given frame.

    Args:
        frame_idx: Frame index (0-48)
        update_trajectory_line: If True, also update the purple trajectory line (slow)
                               Only set to True when keyframes change, not on every frame change
    """
    if not scene_data["loaded"]:
        return

    frame_idx = max(0, min(frame_idx, scene_data["num_frames"] - 1))
    scene_data["current_frame"] = frame_idx

    # Update point cloud for current frame
    server.scene.add_point_cloud(
        name="/pointcloud",
        points=scene_data["point_clouds"][frame_idx],
        colors=scene_data["colors"][frame_idx],
        point_size=point_size,
    )

    # Get output trajectory (uses cache, very fast)
    output_traj = compute_output_trajectory()

    if output_traj is not None and len(output_traj) > frame_idx:
        # Show ONLY the output trajectory camera for current frame (purple)
        output_cam = output_traj[frame_idx]

        server.scene.add_camera_frustum(
            name="/target_cameras",
            fov=output_cam["fov"],  # Horizontal FOV for frustum visualization
            aspect=output_cam["aspect"],
            scale=0.15,
            wxyz=output_cam["wxyz"],
            position=output_cam["position"],
            color=(0, 127, 255),
            visible=False,
        )

        # Update source camera frustum if enabled
        if scene_data.get("show_source_cameras", False):
            _show_source_cameras_frustum(frame_idx)

        # Only update trajectory line when explicitly requested (when keyframes change)
        if update_trajectory_line:
            visualize_output_trajectory()


def _show_source_cameras_frustum(frame_idx: int):
    """Show source camera frustum at the given frame (synced per-frame)."""
    global _source_cameras_frustum_handle
    cam = scene_data["cameras"][frame_idx]
    _source_cameras_frustum_handle = server.scene.add_camera_frustum(
        name="/source_cameras/frustum",
        fov=cam["fov"],
        aspect=cam["aspect"],
        scale=0.15,
        wxyz=cam["wxyz"],
        position=cam["position"],
        color=(255, 64, 64),
    )
    _source_cameras_frustum_handle.visible = True


def _show_source_cameras_path():
    """Add a static spline through all source camera positions."""
    global _source_cameras_path_handle
    positions = np.array([c["position"] for c in scene_data["cameras"]])
    _source_cameras_path_handle = server.scene.add_spline_catmull_rom(
        name="/source_cameras/path",
        positions=positions,
        color=(255, 64, 64),
        line_width=2.0,
        tension=0.5,
        segments=200,
    )
    _source_cameras_path_handle.visible = True


def _hide_source_cameras():
    """Hide source camera frustum and path."""
    global _source_cameras_frustum_handle, _source_cameras_path_handle
    if _source_cameras_frustum_handle is not None:
        _source_cameras_frustum_handle.visible = False
    if _source_cameras_path_handle is not None:
        _source_cameras_path_handle.visible = False


@app.get("/api/health")
async def health():
    return {"status": "ok", "viser_port": 8080}


class LoadFolderRequest(BaseModel):
    folder_path: str


@app.post("/api/load-folder")
async def load_folder(request: LoadFolderRequest):
    """Load a matching tar/NPZ pair in a worker thread."""
    if scene_data.get("loading"):
        raise HTTPException(status_code=409, detail="A scene is already loading")
    folder_path = Path(request.folder_path).expanduser().resolve()
    try:
        tar_path, npz_path = resolve_tar_npz(str(folder_path))
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    await factory_reset()
    scene_data["loading"] = True
    scene_data["load_error"] = None

    def load_data():
        global captured_cameras, new_keyframes
        try:
            processed = load_and_process_tar_npz(tar_path, npz_path, use_pi3=USE_PI3)
            scene_data.update(processed)
            scene_data["loaded"] = True
            scene_data["file_path"] = str(folder_path)
            scene_data["tar_path"] = tar_path
            captured_cameras = [None] * scene_data["num_frames"]
            new_keyframes = {}
            invalidate_trajectory_cache()
            if frame_slider is not None:
                frame_slider.max = scene_data["num_frames"]
                frame_slider.value = 1
            update_scene(0, update_trajectory_line=True)
            cam = compute_output_trajectory()[0]
            for client in server.get_clients().values():
                client.camera.wxyz = cam["wxyz"]
                client.camera.position = cam["position"]
                client.camera.fov = np.radians(cam["fov_vertical"])
            _orbit_configure_on_load()
            print("Scene loaded and ready.")
        except Exception as err:
            scene_data["loaded"] = False
            scene_data["load_error"] = str(err)
            print(f"Scene loading failed: {err}")
        finally:
            scene_data["loading"] = False

    threading.Thread(target=load_data, daemon=True).start()
    return {"status": "loading", "message": "Loading scene...", "folder_name": folder_path.name}


@app.get("/api/load-status")
async def get_load_status():
    """Get current loading status and file info."""
    if scene_data.get("load_error"):
        return {"status": "error", "loaded": False, "detail": scene_data["load_error"]}
    if not scene_data["loaded"]:
        return {
            "status": "loading" if scene_data.get("loading") else "not_loaded",
            "loaded": False
        }

    # Get first frame camera data (frame 1, index 0)
    first_cam = scene_data["cameras"][0]

    # Build the extrinsics matrix (4x4 camera-to-world transform)
    rotation_matrix = tf.SO3(first_cam["wxyz"]).as_matrix()
    position = first_cam["position"]
    extrinsics_c2w = np.eye(4)
    extrinsics_c2w[:3, :3] = rotation_matrix
    extrinsics_c2w[:3, 3] = position

    # Get intrinsics [fx, fy, cx, cy]
    intrinsics_frame1 = [
        float(first_cam["fx"]),
        float(first_cam["fy"]),
        float(first_cam["cx"]),
        float(first_cam["cy"])
    ]

    return {
        "status": "loaded",
        "loaded": True,
        "file_path": scene_data.get("file_path", "Unknown"),
        "num_frames": scene_data["num_frames"],
        "fps": scene_data["fps"],
        "parsing_info": {
            "depths_shape": f"({scene_data['num_frames']}, {IMAGE_HEIGHT}, {IMAGE_WIDTH})",
            "video_shape": f"({scene_data['num_frames']}, {IMAGE_HEIGHT}, {IMAGE_WIDTH}, 3)",
            "intrinsics_shape": f"({scene_data['num_frames']}, 4)",
            "cameras_shape": f"({scene_data['num_frames']}, 4, 4)",
            "point_clouds_generated": scene_data["num_frames"],
        },
        "first_frame_camera": {
            "intrinsics": {
                "fx": intrinsics_frame1[0],
                "fy": intrinsics_frame1[1],
                "cx": intrinsics_frame1[2],
                "cy": intrinsics_frame1[3],
                "matrix_3x3": [
                    [intrinsics_frame1[0], 0.0, intrinsics_frame1[2]],
                    [0.0, intrinsics_frame1[1], intrinsics_frame1[3]],
                    [0.0, 0.0, 1.0]
                ]
            },
            "extrinsics_c2w": {
                "matrix_4x4": extrinsics_c2w.tolist(),
                "rotation_3x3": rotation_matrix.tolist(),
                "translation": position.tolist(),
                "quaternion_wxyz": first_cam["wxyz"].tolist()
            },
            "fov_degrees": float(first_cam["fov"]),
            "fov_vertical_degrees": float(first_cam["fov_vertical"]),
            "aspect_ratio": float(first_cam["aspect"])
        }
    }


class KeyframeRequest(BaseModel):
    frame: int
    intrinsics_override: Optional[dict] = None  # Optional {fx, fy, cx, cy}




def select_active_camera_client(clients):
    """Select the viewport that received the most recent camera update."""
    return max(clients, key=lambda client: float(client.camera.update_timestamp))


@app.post("/api/keyframe/capture")
async def capture_keyframe(request: KeyframeRequest):
    """Capture current camera pose as a keyframe at specified frame."""
    if not scene_data["loaded"]:
        raise HTTPException(status_code=400, detail="No scene loaded")

    frame = request.frame
    if frame < 1 or frame > scene_data["num_frames"]:
        raise HTTPException(status_code=400, detail=f"Frame must be between 1 and {scene_data['num_frames']}")

    # Get all connected clients
    clients = server.get_clients()
    if not clients:
        raise HTTPException(status_code=400, detail="No connected clients")

    frame_index = frame - 1  # Convert to internal index

    # Multiple browser tabs can remain connected. Dict insertion order is not a
    # proxy for the viewport the annotator is currently moving.
    client = select_active_camera_client(list(clients.values()))
    camera_state = client.camera

    # Get intrinsics (use override if provided, else current frame)
    original_frame_cam = scene_data["cameras"][frame_index]

    if request.intrinsics_override:
        fx = float(request.intrinsics_override['fx'])
        fy = float(request.intrinsics_override['fy'])
        # ALWAYS use centered principal point for user-defined keyframes
        cx = IMAGE_WIDTH / 2.0  # width / 2
        cy = IMAGE_HEIGHT / 2.0  # height / 2

        # Recalculate FOV from custom fx/fy (matching process_camera calculation)
        f_avg = (fx + fy) / 2.0
        fov_vertical_rad = 2 * np.arctan(IMAGE_HEIGHT / (2 * f_avg))
        fov_vertical_deg = np.degrees(fov_vertical_rad)
        fov_horizontal_rad = 2 * np.arctan(IMAGE_WIDTH / (2 * f_avg))
        fov_deg = np.degrees(fov_horizontal_rad)

    else:
        fx = float(original_frame_cam["fx"])
        fy = float(original_frame_cam["fy"])
        cx = float(original_frame_cam["cx"])
        cy = float(original_frame_cam["cy"])
        fov_deg = float(original_frame_cam["fov"])
        fov_vertical_deg = float(original_frame_cam["fov_vertical"])

    # Create captured pose with BOTH frame_ui and frame_index (matching Viser GUI)
    captured_pose = {
        "frame_ui": frame,  # Store user-facing frame number
        "frame_index": frame_index,  # Store internal index
        "position": camera_state.position.tolist(),
        "wxyz": camera_state.wxyz.tolist(),
        "fov": float(fov_deg),  # Horizontal FOV
        "fov_vertical": float(fov_vertical_deg),  # Vertical FOV
        "aspect": float(original_frame_cam["aspect"]),  # Use current frame's aspect
        "fx": float(fx),  # Preserve exact intrinsics (custom or original)
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
    }

    # Check if this frame already has a captured camera
    was_existing = captured_cameras[frame_index] is not None

    # Store in captured_cameras array (overwrites if exists)
    captured_cameras[frame_index] = {
        "position": np.array(captured_pose["position"]),
        "wxyz": np.array(captured_pose["wxyz"]),
        "fov": captured_pose["fov"],
        "fov_vertical": captured_pose["fov_vertical"],
        "aspect": captured_pose["aspect"],
        "fx": captured_pose["fx"],
        "fy": captured_pose["fy"],
        "cx": captured_pose["cx"],
        "cy": captured_pose["cy"],
    }

    # Also store in keyframes dict for timeline sync (overwrites if exists)
    new_keyframes[frame] = {
        "position": captured_pose["position"],
        "wxyz": captured_pose["wxyz"],
        "fov": captured_pose["fov"],
        "fov_vertical": captured_pose["fov_vertical"],
        "aspect": captured_pose["aspect"],
        "fx": captured_pose["fx"],
        "fy": captured_pose["fy"],
        "cx": captured_pose["cx"],
        "cy": captured_pose["cy"],
    }

    # Add to trajectory list (matching Viser GUI behavior)
    new_camera_trajectory.append(captured_pose)

    print(
        f"Captured keyframe at frame {frame} (total: {len(new_keyframes)}, "
        f"client={client.client_id}, connected_clients={len(clients)})"
    )

    # Invalidate cache and update trajectory line
    invalidate_trajectory_cache()
    update_scene(frame_index, update_trajectory_line=True)

    return {
        "status": "captured",
        "frame": frame,
        "client_id": str(client.client_id),
        "connected_client_count": len(clients),
        "pose": {
            "position": captured_pose["position"],
            "wxyz": captured_pose["wxyz"],
            "fov": captured_pose["fov"],
            "aspect": captured_pose["aspect"]
        }
    }




@app.delete("/api/keyframe/{frame}")
async def delete_keyframe(frame: int):
    """Remove a keyframe at specified frame."""
    if frame in new_keyframes:
        frame_index = frame - 1

        captured_cameras[frame_index] = None
        del new_keyframes[frame]
        invalidate_trajectory_cache()
        update_scene(scene_data["current_frame"], update_trajectory_line=True)
        print(f"Deleted keyframe at frame {frame} (remaining: {len(new_keyframes)})")

        return {"status": "deleted", "frame": frame}
    else:
        raise HTTPException(status_code=404, detail="Keyframe not found")


@app.get("/api/keyframes")
async def get_keyframes():
    """Get all current keyframes."""
    return {
        "keyframes": new_keyframes,
        "count": len(new_keyframes)
    }


@app.post("/api/keyframes/clear")
async def clear_keyframes():
    """Clear all keyframes."""
    global new_keyframes, captured_cameras, client_follow_mode
    new_keyframes = {}
    captured_cameras = [None] * (scene_data["num_frames"] if scene_data["loaded"] else MAX_FRAMES)

    # Reset follow mode for all clients to prevent stuck camera
    # When keyframes are cleared, the trajectory changes, so disable auto-follow
    client_follow_mode = {}

    # Invalidate cache and update trajectory line (will revert to original)
    if scene_data["loaded"]:
        invalidate_trajectory_cache()
        update_scene(scene_data["current_frame"], update_trajectory_line=True)

    return {"status": "cleared"}


@app.get("/api/frame/current")
async def get_current_frame():
    """Get the current frame index."""
    return {
        "frame": scene_data["current_frame"] + 1,  # Convert to user-facing (1-500)
        "loaded": scene_data["loaded"]
    }


@app.post("/api/frame/set")
async def set_current_frame(data: dict):
    """Set the current frame."""
    frame_ui = data.get("frame", 1)
    if frame_ui < 1 or frame_ui > scene_data["num_frames"]:
        raise HTTPException(status_code=400, detail=f"Frame must be between 1 and {scene_data['num_frames']}")

    frame_index = frame_ui - 1
    update_scene(frame_index)

    # Update the frame slider if it exists
    if frame_slider is not None:
        frame_slider.value = frame_ui

    # Update camera for all clients with follow mode enabled (using output trajectory)
    if scene_data["loaded"]:
        output_traj = compute_output_trajectory()
        if output_traj and len(output_traj) > frame_index:
            cam = output_traj[frame_index]
            for client in server.get_clients().values():
                client_id = client.client_id
                if client_follow_mode.get(client_id, False):
                    client.camera.wxyz = cam["wxyz"]
                    client.camera.position = cam["position"]
                    client.camera.fov = np.radians(cam["fov_vertical"])

    return {"status": "updated", "frame": frame_ui}


def _playback_worker(fps: float):
    """Background thread that advances frames for server-side playback.

    Uses pace-adjusted sleep: if a frame update takes longer than the target
    interval, the next frame fires immediately (no sleep) so no frames are
    ever skipped. Playback just slows down gracefully under load.
    """
    interval = 1.0 / fps
    while not playback_stop_event.is_set():
        if not scene_data["loaded"]:
            playback_stop_event.wait(timeout=0.1)
            continue
        t_start = time.time()

        current = scene_data["current_frame"]
        next_frame = (current + 1) % scene_data["num_frames"]
        update_scene(next_frame)
        if frame_slider is not None:
            frame_slider.value = next_frame + 1

        # Apply follow camera for clients in follow mode
        output_traj = compute_output_trajectory()
        if output_traj and len(output_traj) > next_frame:
            cam = output_traj[next_frame]
            for client in server.get_clients().values():
                if client_follow_mode.get(client.client_id, False):
                    client.camera.wxyz = cam["wxyz"]
                    client.camera.position = cam["position"]
                    client.camera.fov = np.radians(cam["fov_vertical"])

        # Sleep only for the remaining time in the interval; if the update
        # took longer than the interval, proceed immediately (no skip)
        elapsed = time.time() - t_start
        remaining = interval - elapsed
        if remaining > 0:
            playback_stop_event.wait(timeout=remaining)


@app.post("/api/playback/start")
async def start_playback(data: dict):
    """Start server-side playback."""
    global playback_thread
    fps = float(data.get("fps", 30))
    fps = max(1.0, min(60.0, fps))

    # Stop existing playback thread
    playback_stop_event.set()
    if playback_thread is not None and playback_thread.is_alive():
        playback_thread.join(timeout=1.0)

    # Start new playback thread
    playback_stop_event.clear()
    playback_thread = threading.Thread(target=_playback_worker, args=(fps,), daemon=True)
    playback_thread.start()

    return {"status": "playing", "fps": fps}


@app.post("/api/playback/stop")
async def stop_playback():
    """Stop server-side playback."""
    playback_stop_event.set()
    return {"status": "stopped"}


@app.post("/api/source-cameras/toggle")
async def toggle_source_cameras(data: dict):
    """Toggle per-frame source camera frustum + path."""
    show = data.get("show", False)
    scene_data["show_source_cameras"] = show
    if show:
        _show_source_cameras_path()
        _show_source_cameras_frustum(scene_data["current_frame"])
    else:
        _hide_source_cameras()
    return {"status": "updated", "show_source_cameras": show}


@app.post("/api/cameras/follow")
async def toggle_follow_camera(data: dict):
    """Toggle follow camera mode for all clients."""
    follow = data.get("follow", False)

    if follow_camera_checkbox is not None:
        follow_camera_checkbox.value = follow

    # Update follow mode for all clients
    for client in server.get_clients().values():
        client_id = client.client_id
        client_follow_mode[client_id] = follow

        if follow and scene_data["loaded"]:
            # Snap to current frame's output trajectory camera
            # Use current frame from scene_data (maintained by React app)
            frame_index = scene_data["current_frame"]
            frame_ui = frame_index + 1
            output_traj = compute_output_trajectory()
            if output_traj and len(output_traj) > frame_index:
                cam = output_traj[frame_index]
                client.camera.wxyz = cam["wxyz"]
                client.camera.position = cam["position"]
                # Use VERTICAL FOV for viewport camera (Viser expects vertical FOV)
                client.camera.fov = np.radians(cam["fov_vertical"])

    return {"status": "updated", "follow": follow}


# ============================================================================
# Object-centric ORBIT camera controls (slider-based; coexists with free-fly)
# ============================================================================

def _orbit_set_client_pivot():
    """Point every client's orbit pivot at the object center + fix up, so viser's NATIVE
    mouse-drag orbits around the object instead of an arbitrary scene point (mode #1)."""
    st = orbit_state
    if st["center"] is None or server is None:
        return
    for client in server.get_clients().values():
        try:
            client.camera.up_direction = tuple(st["up"])
            client.camera.look_at = tuple(st["center"])
        except Exception:
            pass


def _orbit_apply_to_clients():
    """Move every client's viewport camera to the slider-defined orbit pose (mode #2)."""
    st, g = orbit_state, orbit_gui
    if st["center"] is None or server is None or g["az"] is None:
        return
    dist = float(g["dist"].value) * float(st["radius"])      # slider = multiple of object radius
    eye = np.asarray(orbit_eye_from_params(st["center"], st["up"], st["ref"],
                                           float(g["az"].value), float(g["el"].value), dist),
                     dtype=np.float64)
    center = np.asarray(st["center"], dtype=np.float64)
    # Optional look-at PAN: aim at center + offset within the view plane so the object can be framed
    # off-center without leaving orbit mode. offset = target_offset[right, up] in units of radius.
    look_at = center.copy()
    off = st.get("target_offset") or [0.0, 0.0]
    if abs(off[0]) > 1e-9 or abs(off[1]) > 1e-9:
        view_dir = center - eye
        n = float(np.linalg.norm(view_dir))
        if n > 1e-9:
            view_dir = view_dir / n
            right = np.cross(view_dir, np.asarray(st["up"], dtype=np.float64))
            rn = float(np.linalg.norm(right))
            if rn > 1e-9:
                right = right / rn
                true_up = np.cross(right, view_dir)
                look_at = center + (off[0] * right + off[1] * true_up) * float(st["radius"])
    fov_v = float(np.radians(float(g["fov"].value)))
    for client in server.get_clients().values():
        try:
            client.camera.up_direction = tuple(st["up"])
            client.camera.position = tuple(eye.tolist())
            client.camera.look_at = tuple(look_at.tolist())
            client.camera.fov = fov_v
        except Exception:
            pass


def _orbit_on_slider_update(_=None):
    if orbit_state["_suppress"]:
        return
    _orbit_apply_to_clients()


def _orbit_sync_sliders_from_view():
    """Read the active client's current (freely-flown) camera and back-set the sliders, so you can
    rough-frame with the mouse then fine-tune with sliders. Does NOT move the camera."""
    st, g = orbit_state, orbit_gui
    if st["center"] is None or server is None or g["az"] is None:
        return
    clients = list(server.get_clients().values())
    if not clients:
        return
    cam = select_active_camera_client(clients).camera
    az, el, dist = params_from_eye(st["center"], st["up"], st["ref"], cam.position)
    mult = dist / max(float(st["radius"]), 1e-6)
    orbit_state["_suppress"] = True
    try:
        g["az"].value = float(np.clip(az, -180, 180))
        g["el"].value = float(np.clip(el, -89, 89))
        g["dist"].value = float(np.clip(mult, 0.1, 6.0))
        try:
            g["fov"].value = float(np.clip(np.degrees(float(cam.fov)), 15, 110))
        except Exception:
            pass
    finally:
        orbit_state["_suppress"] = False


def _orbit_configure_on_load():
    """Compute the orbit frame for the freshly-loaded scene, set the native pivot, and
    initialize+enable the sliders to frame-0-equivalent values. Called from load_data."""
    g = orbit_state
    cams = scene_data.get("cameras")
    pcs = scene_data.get("point_clouds")
    if not cams or not pcs:
        return
    # World up = mean of the cameras' up axes. For an OpenCV c2w, camera up in world is -R[:,1].
    ups = []
    for c in cams:
        Rm = tf.SO3(c["wxyz"]).as_matrix()
        ups.append(-Rm[:, 1])
    world_up = np.mean(np.stack(ups, 0), axis=0)
    cam0_pos = np.asarray(cams[0]["position"], dtype=np.float64)
    mask0 = scene_data.get("frame0_mask")
    fr = estimate_orbit_frame(pcs[0], cam0_pos, world_up, mask0_flat=mask0)
    g.update(center=np.asarray(fr["center"]), up=np.asarray(fr["up"]),
             ref=np.asarray(fr["ref"]), radius=float(fr["radius"]), dist0=float(fr["dist0"]),
             target_offset=[0.0, 0.0])
    # native pivot -> object (mode #1)
    _orbit_set_client_pivot()
    # initialize sliders so the orbit pose starts ~ at the frame-0 view
    if orbit_gui["az"] is not None:
        az0, el0, _ = params_from_eye(g["center"], g["up"], g["ref"], cam0_pos)
        mult0 = float(np.clip(g["dist0"] / max(g["radius"], 1e-6), 0.1, 6.0))
        fov0 = 50.0
        try:
            fov0 = float(np.clip(cams[0].get("fov_vertical", 50.0), 15, 110))
        except Exception:
            pass
        orbit_state["_suppress"] = True
        try:
            orbit_gui["az"].value = float(np.clip(az0, -180, 180))
            orbit_gui["el"].value = float(np.clip(el0, -89, 89))
            orbit_gui["dist"].value = mult0
            orbit_gui["fov"].value = fov0
            if orbit_gui["info"] is not None:
                orbit_gui["info"].content = (
                    f"**Orbit ready** — center≈({g['center'][0]:.2f},{g['center'][1]:.2f},"
                    f"{g['center'][2]:.2f}), r≈{g['radius']:.2f}. Drag sliders to place the camera "
                    f"around the object; mouse-drag still free-flies (pivots on the object)."
                )
        finally:
            orbit_state["_suppress"] = False


@app.post("/api/cameras/snap")
async def snap_to_camera():
    """Snap all clients to current frame's output trajectory camera."""
    if not scene_data["loaded"]:
        raise HTTPException(status_code=400, detail="No scene loaded")

    # Use current frame from scene_data (maintained by React app)
    frame_index = scene_data["current_frame"]
    frame_ui = frame_index + 1
    output_traj = compute_output_trajectory()

    if output_traj and len(output_traj) > frame_index:
        cam = output_traj[frame_index]

        for client in server.get_clients().values():
            client.camera.wxyz = cam["wxyz"]
            client.camera.position = cam["position"]
            client.camera.fov = np.radians(cam["fov_vertical"])

    return {"status": "snapped", "frame": frame_ui}


class ExportRequest(BaseModel):
    filename: str = "output_camera_trajectory.npz"


@app.post("/api/trajectory/export")
async def export_trajectory(request: ExportRequest = None):
    """Export the interpolated output trajectory."""
    if not scene_data["loaded"]:
        raise HTTPException(status_code=400, detail="No scene loaded")

    # Get filename from request or use default
    filename = Path((request.filename if request else None) or "cameras.npz").name
    if not filename.endswith('.npz'):
        filename += '.npz'
    # Prefix the loaded tar's name so exports from different scenes are identifiable and don't collide
    # (e.g. clamp.tar + "cameras.npz" -> "clamp_cameras.npz"). Falls back to file_path; no-op for legacy.
    import re
    _src = scene_data.get("tar_path") or scene_data.get("file_path")
    _stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(_src).stem) if _src else ""
    if _stem and not filename.startswith(_stem + "_") and not filename.startswith(_stem + "."):
        filename = f"{_stem}_{filename}"

    # Save to the optional dataset-specific directory, or retain the historical
    # camera_ui/exported_cameras default.
    export_dir = Path(
        os.environ.get(
            "CAMERA_UI_EXPORT_DIR",
            Path(__file__).resolve().parent.parent / "exported_cameras",
        )
    )
    export_dir.mkdir(parents=True, exist_ok=True)

    # Compute the full output trajectory
    output_traj = compute_output_trajectory()
    if output_traj is None:
        raise HTTPException(status_code=500, detail="Failed to compute trajectory")

    # Export one camera per source frame.
    cam_c2w_output = []
    intrinsics_output = []

    for i, cam in enumerate(output_traj):
        # Build 4x4 transformation matrix (EXTRINSICS)
        rotation_matrix = tf.SO3(cam["wxyz"]).as_matrix()
        position = cam["position"]

        c2w = np.eye(4)
        c2w[:3, :3] = rotation_matrix
        c2w[:3, 3] = position

        cam_c2w_output.append(c2w)

        # CRITICAL: Use exact intrinsics from the original frame
        # These are the same intrinsics used for visualization
        # Ensures perfect fidelity between what you see and what you export
        fx = cam.get("fx") or scene_data["cameras"][i]["fx"]
        fy = cam.get("fy") or scene_data["cameras"][i]["fy"]
        cx = cam.get("cx") or scene_data["cameras"][i]["cx"]
        cy = cam.get("cy") or scene_data["cameras"][i]["cy"]
        intrinsics_output.append([fx, fy, cx, cy])


    cam_c2w_output = np.array(cam_c2w_output)  # Shape: (num_frames, 4, 4)
    intrinsics_output = np.array(intrinsics_output)  # Shape: (num_frames, 4)

    # Create cam_c2w_fsff (Force Same First Frame)
    output_traj_fsff = compute_output_trajectory_fsff()

    if output_traj_fsff is not None:
        cam_c2w_fsff_list = []
        intrinsics_fsff_list = []

        for i, cam in enumerate(output_traj_fsff):
            # Build 4x4 transformation matrix
            rotation_matrix = tf.SO3(cam["wxyz"]).as_matrix()
            position = cam["position"]

            c2w = np.eye(4)
            c2w[:3, :3] = rotation_matrix
            c2w[:3, 3] = position

            cam_c2w_fsff_list.append(c2w)

            # Use intrinsics from FSFF trajectory
            fx = cam.get("fx") or scene_data["cameras"][i]["fx"]
            fy = cam.get("fy") or scene_data["cameras"][i]["fy"]
            cx = cam.get("cx") or scene_data["cameras"][i]["cx"]
            cy = cam.get("cy") or scene_data["cameras"][i]["cy"]
            intrinsics_fsff_list.append([fx, fy, cx, cy])

        cam_c2w_fsff = np.array(cam_c2w_fsff_list)
        intrinsics_fsff = np.array(intrinsics_fsff_list)

    else:
        print(f"[WARN] FSFF computation failed, using naive frame 0 replacement")
        cam_c2w_fsff = cam_c2w_output.copy()
        original_frame_0_rot = tf.SO3(scene_data["cameras"][0]["wxyz"]).as_matrix()
        original_frame_0_pos = scene_data["cameras"][0]["position"]
        cam_c2w_fsff[0, :3, :3] = original_frame_0_rot
        cam_c2w_fsff[0, :3, 3] = original_frame_0_pos
        intrinsics_fsff = intrinsics_output

    # Preserve the actual captured control points for auditing. Previously the
    # export only stored the interpolated trajectory, so a wrong/stale viewport
    # capture could not be distinguished from an intentional static keyframe.
    keyframe_frames_ui = np.array(sorted(new_keyframes), dtype=np.int32)
    keyframe_c2w = []
    keyframe_intrinsics = []
    for frame_ui in keyframe_frames_ui:
        camera = captured_cameras[int(frame_ui) - 1]
        if camera is None:
            raise HTTPException(
                status_code=500,
                detail=f"Missing captured camera for keyframe {int(frame_ui)}",
            )
        c2w = np.eye(4)
        c2w[:3, :3] = tf.SO3(camera["wxyz"]).as_matrix()
        c2w[:3, 3] = camera["position"]
        keyframe_c2w.append(c2w)
        keyframe_intrinsics.append(
            [camera["fx"], camera["fy"], camera["cx"], camera["cy"]]
        )
    keyframe_c2w = np.asarray(keyframe_c2w, dtype=np.float64).reshape(-1, 4, 4)
    keyframe_intrinsics = np.asarray(keyframe_intrinsics, dtype=np.float64).reshape(-1, 4)

    output_path = export_dir / filename
    np.savez(
        output_path,
        cam_c2w=cam_c2w_output,
        cam_c2w_fsff=cam_c2w_fsff,
        intrinsics=intrinsics_output,
        intrinsics_fsff=intrinsics_fsff,
        keyframe_frames_ui=keyframe_frames_ui,
        keyframe_c2w=keyframe_c2w,
        keyframe_intrinsics=keyframe_intrinsics,
    )
    print(f"Exported cameras: {len(output_traj)} frames → {output_path.absolute()} ({output_path.stat().st_size / 1024:.1f} KB)")

    return {
        "status": "exported",
        "path": str(output_path.absolute()),
        "num_frames": len(output_traj),
        "num_keyframes": len(new_keyframes),
        "shapes": {
            "cam_c2w": list(cam_c2w_output.shape),
            "intrinsics": list(intrinsics_output.shape),
            "keyframe_c2w": list(keyframe_c2w.shape),
        },
        "file_size_kb": round(output_path.stat().st_size / 1024, 2),
        "filename": filename,
    }


# ============================================================================
# Scene controls
# ============================================================================


@app.post("/api/factory-reset")
async def factory_reset():
    """Perform a complete factory reset."""
    global scene_data, new_camera_trajectory, new_keyframes, captured_cameras, client_follow_mode
    global _source_cameras_frustum_handle, _source_cameras_path_handle

    # Stop any running playback
    playback_stop_event.set()
    _source_cameras_frustum_handle = None
    _source_cameras_path_handle = None

    # Clear the entire Viser scene
    server.scene.reset()

    # Reset all data structures
    scene_data = {
        "loaded": False,
        "point_clouds": None,
        "colors": None,
        "cameras": None,
        "fps": 30.0,
        "num_frames": 0,
        "image_height": 0,
        "image_width": 0,
        "current_frame": 0,
        "playing": False,
        "file_path": None,
        "show_source_cameras": False,
    }
    invalidate_trajectory_cache()
    orbit_state["center"] = None
    new_camera_trajectory = []
    new_keyframes = {}
    captured_cameras = [None] * MAX_FRAMES
    client_follow_mode = {}

    # Reset GUI controls
    if frame_slider is not None:
        frame_slider.disabled = True
        frame_slider.value = 1
        frame_slider.max = 500
    if follow_camera_checkbox is not None:
        follow_camera_checkbox.value = False
    if status_text is not None:
        status_text.value = "Factory reset complete - no data loaded"
    if frame_info_text is not None:
        frame_info_text.value = "N/A"
    if captured_count_text is not None:
        captured_count_text.value = "0"

    return {"status": "reset"}


@app.get("/api/controls/state")
async def get_controls_state():
    """Get current state of all controls."""
    # Check if any client has follow mode enabled (since GUI checkbox is commented out)
    follow_camera_active = any(client_follow_mode.values()) if client_follow_mode else False

    return {
        "loaded": scene_data["loaded"],
        "current_frame": scene_data["current_frame"] + 1 if scene_data["loaded"] else 1,
        "num_frames": scene_data["num_frames"],
        "follow_camera": follow_camera_checkbox.value if follow_camera_checkbox else follow_camera_active,
        "captured_count": len(new_keyframes),
        "status": status_text.value if status_text else "No data loaded",
        "trajectory_tension": trajectory_tension,
        "point_size": point_size,
        "show_source_cameras": scene_data.get("show_source_cameras", False),
    }


class OrbitSetRequest(BaseModel):
    az: Optional[float] = None
    el: Optional[float] = None
    dist: Optional[float] = None      # multiple of object radius
    fov: Optional[float] = None       # vertical FOV in degrees
    pan_x: Optional[float] = None     # look-at offset (× radius), view-plane right
    pan_y: Optional[float] = None     # look-at offset (× radius), view-plane up


@app.get("/api/orbit/state")
async def get_orbit_state():
    """Current object-centric orbit pose, so the React panel can mirror the Viser orbit sliders."""
    g, st = orbit_gui, orbit_state
    if st["center"] is None or g["az"] is None:
        return {"available": False}
    off = st.get("target_offset") or [0.0, 0.0]
    c = st["center"]
    return {
        "available": True,
        "az": float(g["az"].value), "el": float(g["el"].value),
        "dist": float(g["dist"].value), "fov": float(g["fov"].value),
        "pan_x": float(off[0]), "pan_y": float(off[1]),
        "center": [float(c[0]), float(c[1]), float(c[2])], "radius": float(st["radius"]),
    }


@app.post("/api/orbit/set")
async def set_orbit_state(req: OrbitSetRequest):
    """Set orbit pose from React. Writes the existing GUI sliders (the source of truth for
    _orbit_apply_to_clients) under _suppress so their on_update doesn't double-fire, then applies once."""
    g, st = orbit_gui, orbit_state
    if st["center"] is None or g["az"] is None:
        return {"status": "unavailable"}
    orbit_state["_suppress"] = True
    try:
        if req.az is not None:
            g["az"].value = float(np.clip(req.az, -180, 180))
        if req.el is not None:
            g["el"].value = float(np.clip(req.el, -89, 89))
        if req.dist is not None:
            g["dist"].value = float(np.clip(req.dist, 0.1, 6.0))
        if req.fov is not None:
            g["fov"].value = float(np.clip(req.fov, 15, 110))
    finally:
        orbit_state["_suppress"] = False
    off = list(st.get("target_offset") or [0.0, 0.0])
    if req.pan_x is not None:
        off[0] = float(np.clip(req.pan_x, -1.0, 1.0))
    if req.pan_y is not None:
        off[1] = float(np.clip(req.pan_y, -1.0, 1.0))
    orbit_state["target_offset"] = off
    _orbit_apply_to_clients()
    return {"status": "ok"}


@app.post("/api/orbit/sync")
async def sync_orbit_from_view():
    """Read the current free-fly viewport back into the orbit sliders (mode #1 -> mode #2 handoff)."""
    if orbit_state["center"] is None or orbit_gui["az"] is None:
        return {"status": "unavailable"}
    _orbit_sync_sliders_from_view()
    return {"status": "ok"}


@app.get("/api/trajectory/tension")
async def get_trajectory_tension():
    """Get current trajectory tension value."""
    return {"tension": trajectory_tension}


@app.post("/api/trajectory/tension")
async def set_trajectory_tension(data: dict):
    """Set trajectory tension and recompute visualization."""
    global trajectory_tension

    tension = data.get("tension", 0.5)
    tension = max(0.0, min(1.0, tension))  # Clamp to [0.0, 1.0]

    trajectory_tension = tension

    if scene_data["loaded"]:
        invalidate_trajectory_cache()
        update_scene(scene_data["current_frame"], update_trajectory_line=True)

    return {"status": "updated", "tension": trajectory_tension}


@app.get("/api/pointcloud/size")
async def get_point_size():
    """Get current point cloud size value."""
    return {"point_size": point_size}


@app.get("/api/viewport/fov")
async def get_viewport_fov():
    """Get current viewport FOV multiplier."""
    return {
        "fov_multiplier": float(viewport_fov_multiplier),
        "base_fov": float(scene_data["cameras"][0]["fov"]) if scene_data["loaded"] else None
    }


@app.post("/api/viewport/fov")
async def set_viewport_fov(data: dict):
    """Set viewport FOV multiplier and update all clients' viewport in real-time."""
    global viewport_fov_multiplier

    fov_multiplier = data.get("fov_multiplier", 1.0)
    fov_multiplier = max(0.1, min(5.0, fov_multiplier))  # Clamp to [0.1, 5.0]

    viewport_fov_multiplier = fov_multiplier

    # Update FOV for all connected clients in real-time
    # Always relative to frame 0 so the multiplier has consistent meaning across frames
    if scene_data["loaded"]:
        frame0_cam = scene_data["cameras"][0]
        frame0_f_avg = (frame0_cam["fx"] + frame0_cam["fy"]) / 2.0
        new_f_avg = frame0_f_avg * fov_multiplier
        new_fov_vertical_rad = 2 * np.arctan((IMAGE_HEIGHT / 2.0) / new_f_avg)

        for client in server.get_clients().values():
            client.camera.fov = new_fov_vertical_rad

    return {
        "status": "updated",
        "fov_multiplier": viewport_fov_multiplier
    }


@app.post("/api/pointcloud/size")
async def set_point_size(data: dict):
    """Set point cloud size and update visualization."""
    global point_size

    size = data.get("point_size", 0.003)
    size = max(0.0, min(0.01, size))

    point_size = size

    if scene_data["loaded"]:
        update_scene(scene_data["current_frame"])

    return {"status": "updated", "point_size": point_size}


def run_fastapi(port: int):
    # Keep periodic status polling out of the console log.
    uvicorn.run(app, host="0.0.0.0", port=port, access_log=False)


# ============================================================================
# Main Application
# ============================================================================

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--viser-port", type=int, default=9997)
    parser.add_argument("--fastapi-port", type=int, default=9998)
    parser.add_argument("--use-pi3", action="store_true",
                        help="npz uses Pi3 'camera_poses' (c2w) instead of DA3 'extrinsics' (w2c). "
                             "The default is DA3.")
    args = parser.parse_args()
    USE_PI3 = args.use_pi3

    # Initialize Viser server with the specified port
    server = viser.ViserServer(port=args.viser_port)
    server.gui.configure_theme(
        control_layout="floating",
        show_logo=False,
        show_share_button=False,
    )

    # Snap any newly-connected client to the working camera at frame 0. The `load_data` thread
    # also snaps all currently-connected clients at load time, but that fires a one-shot: if the
    # browser connects *after* load completes (common — user loads the scene, then opens the tab),
    # that snap misses them and they land in viser's default free-orbit view. This handler
    # closes the gap.
    @server.on_client_connect
    def _snap_new_client_to_working_camera(client: viser.ClientHandle):
        if not scene_data.get("loaded"):
            return
        try:
            output_traj = compute_output_trajectory()
        except Exception:
            return
        if not output_traj:
            return
        cam = output_traj[0]
        client.camera.wxyz = cam["wxyz"]
        client.camera.position = cam["position"]
        client.camera.fov = np.radians(cam["fov_vertical"])
        # Point this client's native drag-pivot at the object center too (mode #1).
        if orbit_state["center"] is not None:
            try:
                client.camera.up_direction = tuple(orbit_state["up"])
                client.camera.look_at = tuple(orbit_state["center"])
            except Exception:
                pass

    # ---- Object-centric ORBIT slider panel (created once; enabled on scene load) ----
    with server.gui.add_folder("Orbit camera (object-centric)", expand_by_default=True):
        orbit_gui["info"] = server.gui.add_markdown(
            "_Load a scene to enable. Drag sliders to orbit the camera around the object; "
            "mouse-drag still free-flies._"
        )
        # Sliders are always enabled (viser slider .disabled has no runtime setter); before a
        # scene loads the callbacks early-return since orbit_state["center"] is None.
        orbit_gui["az"] = server.gui.add_slider(
            "Azimuth (deg)", min=-180, max=180, step=1, initial_value=0,
            hint="Rotate around the object's up axis. 0 = the input (frame-0) side.")
        orbit_gui["el"] = server.gui.add_slider(
            "Elevation (deg)", min=-89, max=89, step=1, initial_value=0,
            hint="Tilt above/below the object's horizontal plane.")
        orbit_gui["dist"] = server.gui.add_slider(
            "Distance (× object radius)", min=0.1, max=6.0, step=0.05, initial_value=2.0,
            hint="Camera distance from the object center, in multiples of its radius.")
        orbit_gui["fov"] = server.gui.add_slider(
            "Vertical FOV (deg)", min=15, max=110, step=1, initial_value=50,
            hint="Vertical field of view (zoom).")
        orbit_gui["sync_btn"] = server.gui.add_button(
            "Sync sliders ↔ current view",
            hint="Read the current (freely-flown) camera back into the sliders, then fine-tune.")

    for _k in ("az", "el", "dist", "fov"):
        orbit_gui[_k].on_update(_orbit_on_slider_update)
    orbit_gui["sync_btn"].on_click(lambda _=None: _orbit_sync_sliders_from_view())

    # Start FastAPI in background
    fastapi_thread = threading.Thread(target=run_fastapi, args=(args.fastapi_port,), daemon=True)
    fastapi_thread.start()

    print("=" * 60)
    print("Rover Camera UI: Viser server")
    print("=" * 60)
    print(f"Viser UI:   http://localhost:{args.viser_port}")
    print(f"FastAPI:    http://localhost:{args.fastapi_port}")
    print("=" * 60)
    print("\nLoad a tar/NPZ scene in the Rover Camera UI.\n")

    # Keep server running
    print("\nServer ready! Press Ctrl+C to stop.\n")

    while True:
        time.sleep(0.1)
