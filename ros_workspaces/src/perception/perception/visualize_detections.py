"""Debug visualizations for tool detections.

- draw_detections(): colored SAM masks, boxes, labels and the estimated tool axes drawn on the
  camera image (published on /tool_detections/image, view with rqt_image_view or RViz).
- make_marker_array(): RViz markers in base_link: a box with the tool's measured size, an arrow
  along its x axis, and a text label (published on /tool_detections/markers).
"""
import cv2
import numpy as np

# BGR for OpenCV
CLASS_COLORS_BGR = {
    'hex_key': (255, 120, 40),         # blue
    'hammer': (60, 60, 255),           # red
    'screwdriver': (80, 220, 80),      # green
    'pliers': (60, 180, 255),          # orange
    'measuring_tape': (200, 80, 200),  # purple
}
DEFAULT_COLOR_BGR = (200, 200, 200)


def color_for(label):
    return CLASS_COLORS_BGR.get(label, DEFAULT_COLOR_BGR)


def draw_detections(image_bgr, detections, K=None, T_base_cam=None, mask_alpha=0.45):
    """Return a copy of the image with masks, boxes, labels and (if K/T given) pose axes."""
    out = image_bgr.copy()
    overlay = out.copy()
    for det in detections:
        if det.mask is not None:
            overlay[det.mask] = color_for(det.label)
    out = cv2.addWeighted(overlay, mask_alpha, out, 1 - mask_alpha, 0)

    thickness = max(2, out.shape[1] // 600)
    font_scale = max(0.6, out.shape[1] / 1600)
    T_cam_base = np.linalg.inv(T_base_cam) if T_base_cam is not None else None

    for det in detections:
        color = color_for(det.label)
        if det.mask is not None:
            contours, _ = cv2.findContours(
                det.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, thickness)

        x1, y1, x2, y2 = [int(v) for v in det.box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        text = f'{det.label} {det.confidence:.2f}'
        if det.pose is not None:
            p = det.pose
            text += f'  L={p.length * 100:.1f}cm yaw={np.degrees(p.yaw):.0f}'
        _label(out, text, (x1, max(y1 - 6, 15)), color, font_scale, thickness)

        if det.pose is not None and K is not None and T_cam_base is not None:
            _draw_axes(out, det.pose, K, T_cam_base, thickness)

    return out


def _label(img, text, org, color, scale, thickness):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x, y - th - base), (x + tw, y + base), color, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness,
                cv2.LINE_AA)


def _draw_axes(img, pose, K, T_cam_base, thickness):
    """Project the tool's x (red) and y (green) axes from base_link back into the image."""
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    origin = np.array([pose.x, pose.y, pose.z])
    half = max(pose.length / 2.0, 0.02)
    x_end = origin + half * np.array([c, s, 0.0])
    y_end = origin + 0.5 * half * np.array([-s, c, 0.0])
    pix = _project(np.stack([origin, x_end, y_end]), K, T_cam_base)
    if pix is None:
        return
    o, px, py = [tuple(int(v) for v in p) for p in pix]
    cv2.arrowedLine(img, o, px, (0, 0, 255), thickness + 1, tipLength=0.15)
    cv2.arrowedLine(img, o, py, (0, 255, 0), thickness + 1, tipLength=0.2)
    cv2.circle(img, o, thickness + 3, (255, 255, 255), -1)


def _project(points_base, K, T_cam_base):
    pts = points_base @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    if np.any(pts[:, 2] <= 0):
        return None
    u = K[0, 0] * pts[:, 0] / pts[:, 2] + K[0, 2]
    v = K[1, 1] * pts[:, 1] / pts[:, 2] + K[1, 2]
    return np.column_stack((u, v))


def make_marker_array(detections, frame_id, stamp, lifetime_sec=2.0):
    """RViz MarkerArray (box + x-axis arrow + text) for each detection that has a pose."""
    from builtin_interfaces.msg import Duration
    from visualization_msgs.msg import Marker, MarkerArray

    markers = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    markers.markers.append(clear)

    lifetime = Duration(sec=int(lifetime_sec), nanosec=int((lifetime_sec % 1) * 1e9))
    marker_id = 0
    for det in detections:
        p = det.pose
        if p is None:
            continue
        b, g, r = [v / 255.0 for v in color_for(det.label)]
        qx, qy, qz, qw = p.quaternion_xyzw

        def base_marker(mtype, ns):
            nonlocal marker_id
            m = Marker()
            m.header.frame_id = frame_id
            m.header.stamp = stamp
            m.ns = ns
            m.id = marker_id
            marker_id += 1
            m.type = mtype
            m.action = Marker.ADD
            m.lifetime = lifetime
            m.pose.position.x, m.pose.position.y, m.pose.position.z = p.x, p.y, p.z
            m.pose.orientation.x, m.pose.orientation.y = qx, qy
            m.pose.orientation.z, m.pose.orientation.w = qz, qw
            m.color.r, m.color.g, m.color.b = r, g, b
            return m

        box = base_marker(Marker.CUBE, 'tool_boxes')
        box.scale.x = max(p.length, 0.005)
        box.scale.y = max(p.width, 0.005)
        box.scale.z = max(p.height, 0.002)
        box.color.a = 0.5
        markers.markers.append(box)

        arrow = base_marker(Marker.ARROW, 'tool_axes')
        arrow.scale.x = max(p.length / 2.0, 0.02)  # arrow length
        arrow.scale.y = 0.004
        arrow.scale.z = 0.004
        arrow.color.a = 1.0
        markers.markers.append(arrow)

        text = base_marker(Marker.TEXT_VIEW_FACING, 'tool_labels')
        text.pose.position.z = p.z + 0.04
        text.pose.orientation.x = text.pose.orientation.y = text.pose.orientation.z = 0.0
        text.pose.orientation.w = 1.0
        text.scale.z = 0.02
        text.color.a = 1.0
        text.text = f'{det.label} {det.confidence:.2f}'
        markers.markers.append(text)

    return markers
