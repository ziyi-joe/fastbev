import numpy as np


def output_yaw_deltas(bbox_pred, yaw_sincos2):
    """Return [N,8,H,W] residuals for retained boxes. Keep original boxes for NMS.

    Channel 9*a+6 holds the legacy residual. The additional output contains
    sin(2*residual), cos(2*residual) pairs, in the same anchor order.
    """
    if bbox_pred.ndim != 4 or bbox_pred.shape[1] != 72:
        raise ValueError('Expected bbox_pred [N,72,H,W]')
    batch, _, height, width = bbox_pred.shape
    if yaw_sincos2.shape != (batch, 16, height, width):
        raise ValueError('Expected yaw_sincos2 [N,16,H,W]')
    if bbox_pred.dtype.kind != 'f' or yaw_sincos2.dtype.kind != 'f':
        raise TypeError('Dequantize bbox_pred and yaw_sincos2 before decoding')
    restored = bbox_pred[:, 6::9].astype(np.float32, copy=True)
    # No last-two-anchor training positives passed 0.4 in the pilot set.
    old = restored[:, :6]
    sine = yaw_sincos2[:, :12:2].astype(np.float32, copy=False)
    cosine = yaw_sincos2[:, 1:12:2].astype(np.float32, copy=False)
    valid = np.isfinite(sine) & np.isfinite(cosine) & (np.hypot(sine, cosine) >= .5)
    angle = .5 * np.arctan2(sine, cosine)
    # Use the equivalent angle nearest the old prediction before direction correction.
    angle += np.pi * np.rint((old - angle) / np.pi)
    # Crossing the direction head's half-turn boundary can reverse the heading.
    # Anchor ordering and offsets follow the 1129 direction targets.
    anchor = np.array([0., 1.57] * 3, dtype=np.float32)[:, None, None]
    old_bin = np.floor((old + anchor - .7854) / np.pi)
    new_bin = np.floor((angle + anchor - .7854) / np.pi)
    np.copyto(old, angle, where=valid & (old_bin == new_bin))
    return restored

