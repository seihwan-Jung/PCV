#============================================================================
# Name        : Pcv3.py
# Author      : Annamalai Lakshmanan
# Version     : 1.0
# Description : Function stubs for the third PCV assignment
#============================================================================

from __future__ import annotations

from enum import Enum, auto
from typing import List, Sequence

import numpy as np
import cv2
from Helper import ProjectionMatrixInterpretation


class GeometryType(Enum):
    GEOM_TYPE_POINT = auto()
    GEOM_TYPE_LINE = auto()


def get_condition_2d(points2d: Sequence[np.ndarray]) -> np.ndarray:
    """Get the conditioning matrix for given 2D homogeneous points."""
    # TO DO !!!
    pts = np.array(points2d)
    xs = pts[:,0]
    ys = pts[:,1]
    tx = np.mean(xs)
    ty = np.mean(ys)
    s_list_x = []
    s_list_y = []

    for i in range(len(pts)):
        dis_x = np.abs(pts[:,0][i]-tx)
        dis_y = np.abs(pts[:,1][i]-ty)
        s_list_x.append(dis_x)
        s_list_y.append(dis_y)

    sx = np.mean(s_list_x)
    sy = np.mean(s_list_y)

    return np.array([[1/sx, 0,  -tx/sx],[0, 1/sy, -ty/sy],[0, 0, 1]])


def get_condition_3d(points3d: Sequence[np.ndarray]) -> np.ndarray:
    """Get the conditioning matrix for given 3D homogeneous points."""
    # TO DO !!!
    pts = np.array(points3d)
    xs = pts[:,0]
    ys = pts[:,1]
    zs = pts[:,2]
    tx = np.mean(xs)
    ty = np.mean(ys)
    tz = np.mean(zs)
    s_list_x = []
    s_list_y = []
    s_list_z = []
        
    for i in range(len(pts)):
        dis_x = np.abs(pts[:,0][i]-tx)
        dis_y = np.abs(pts[:,1][i]-ty)
        dis_z = np.abs(pts[:,2][i]-tz)
        s_list_x.append(dis_x)
        s_list_y.append(dis_y)
        s_list_z.append(dis_z)
    
    sx = np.mean(s_list_x)
    sy = np.mean(s_list_y)
    sz = np.mean(s_list_z)

    return np.array([[1/sx, 0, 0, -tx/sx],
                     [0, 1/sy, 0, -ty/sy],
                     [0, 0, 1/sz, -tz/sz],
                     [0, 0, 0, 1]])


def apply_h_2d(geom_objects: Sequence[np.ndarray], H: np.ndarray, geom_type: GeometryType) -> List[np.ndarray]:
    """Apply a 2D transformation to an array of points or lines."""
    # TO DO !!!
    result = []

    if geom_type == GeometryType.GEOM_TYPE_POINT:
        for p in geom_objects:
            result.append(H @ p)
    elif geom_type == GeometryType.GEOM_TYPE_LINE:
        for l in geom_objects:
            result.append(np.linalg.inv(H).T @ l)

    return result


def apply_h_3d_points(points: Sequence[np.ndarray], H: np.ndarray) -> List[np.ndarray]:
    """Apply a 3D transformation to an array of points."""
    # TO DO !!!
    result = []

    for p in points:
        result.append(H @ p)
    return result


def get_design_matrix_camera(points2d: Sequence[np.ndarray], points3d: Sequence[np.ndarray]) -> np.ndarray:
    """Create the design matrix used for DLT calibration."""
    # TO DO !!!
    N = len(points2d)
    A = []
    a = points2d
    b = points3d
    for i in range(N):
        A_1 = np.hstack([-a[i][2]*b[i], np.zeros(4), a[i][0]*b[i]])
        A_2 = np.hstack([np.zeros(4), -a[i][2]*b[i], a[i][1]*b[i]])
        A.append(np.vstack([A_1, A_2]))
    
    A = np.vstack(A)
    return A
    


def solve_dlt_camera(A: np.ndarray) -> np.ndarray:
    """Solve the homogeneous system using SVD."""
    # TO DO !!!
    U, S, Vt = np.linalg.svd(A)
    h = Vt[-1]
    return h.reshape(3,4)


def decondition_camera(T_2d: np.ndarray, T_3d: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Undo conditioning on the estimated projection matrix."""
    # TO DO !!!
    H = np.linalg.inv(T_2d) @ P @ T_3d

    return H


def calibrate(points2d: Sequence[np.ndarray], points3d: Sequence[np.ndarray]) -> np.ndarray:
    """Estimate the projection matrix from 2D/3D correspondences."""
    # TO DO !!!
    T_2d = get_condition_2d(points2d)
    T_3d = get_condition_3d(points3d)

    c_pts2d = apply_h_2d(points2d, T_2d, GeometryType.GEOM_TYPE_POINT)
    c_pts3d = apply_h_3d_points(points3d, T_3d)

    A = get_design_matrix_camera(c_pts2d, c_pts3d)

    P_ = solve_dlt_camera(A)

    P = decondition_camera(T_2d, T_3d, P_)

    return P


def interprete(P: np.ndarray, info: ProjectionMatrixInterpretation | None = None) -> tuple[np.ndarray, np.ndarray, ProjectionMatrixInterpretation]:
    """Extract internal/external parameters from P."""
    # TO DO !!!
    if info is None:
        info = ProjectionMatrixInterpretation()

    M = P[:, :3].copy()
    p4 = P[:, 3].copy()

    lam = 1 / np.linalg.norm(M[2])
    if np.linalg.det(M) < 0:
        lam = -lam
    M = M * lam
    p4 = p4 * lam

    _, K, R, *_ = cv2.RQDecomp3x3(M)

    for i in range(3):
        if K[i, i] < 0:
            K[:, i] *= -1
            R[i, :] *= -1

    info.principalDistance = float(K[0, 0])
    info.aspectRatio = float(K[1, 1] / K[0, 0])
    info.skew = float(np.degrees(np.arctan2(K[0, 0], -K[0, 1])))
    info.principalPoint = np.array([K[0, 2], K[1, 2]])

    info.omega = float(np.degrees(np.arctan2(-R[2, 1], R[2, 2])))
    info.phi = float(np.degrees(np.arcsin(R[2, 0])))
    info.kappa = float(np.degrees(np.arctan2(-R[1, 0], R[0, 0])))

    info.cameraLocation = -np.linalg.inv(M) @ p4

    return K, R, info


__all__ = [
    "GeometryType",
    "ProjectionMatrixInterpretation",
    "get_condition_2d",
    "get_condition_3d",
    "apply_h_2d",
    "apply_h_3d_points",
    "get_design_matrix_camera",
    "solve_dlt_camera",
    "decondition_camera",
    "calibrate",
    "interprete",
]
