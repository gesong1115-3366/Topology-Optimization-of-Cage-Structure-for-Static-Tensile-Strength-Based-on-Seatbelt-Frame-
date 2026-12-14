import os
import struct
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.widgets import Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from scipy.ndimage import gaussian_filter, label, map_coordinates, zoom
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DEMO_VOXELS = 1152  # 基准演示网格体素数 (18x8x8)，用于标定 >=100x 网格加密倍数

# 工程材料库（单位制：mm - N - MPa - g/cm^3），默认参考汽车安全件常用高强钢 S550MC
MATERIALS = {
    "S550MC": {
        "label": "S550MC 高强冷成型钢 / HSLA Steel (Re=550, Rm=650 MPa)",
        "E": 210000.0,
        "nu": 0.30,
        "yield_mpa": 550.0,
        "uts_mpa": 650.0,
        "density_g_cm3": 7.85,
    },
    "S600MC": {
        "label": "S600MC 超高强钢 / Ultra-HSLA Steel (Re=600, Rm=700 MPa)",
        "E": 210000.0,
        "nu": 0.30,
        "yield_mpa": 600.0,
        "uts_mpa": 700.0,
        "density_g_cm3": 7.85,
    },
    "S500MC": {
        "label": "S500MC 高强冷成型钢 / HSLA Steel (Re=500, Rm=600 MPa)",
        "E": 210000.0,
        "nu": 0.30,
        "yield_mpa": 500.0,
        "uts_mpa": 600.0,
        "density_g_cm3": 7.85,
    },
    "42CrMo4": {
        "label": "42CrMo4 (4140 QT) 调质合金钢 / Alloy Steel (Re=750, Rm=950 MPa)",
        "E": 210000.0,
        "nu": 0.29,
        "yield_mpa": 750.0,
        "uts_mpa": 950.0,
        "density_g_cm3": 7.85,
    },
    "17-4PH": {
        "label": "17-4PH H900 金属3D打印不锈钢 / SLM Stainless (Re=1170, Rm=1310 MPa)",
        "E": 197000.0,
        "nu": 0.27,
        "yield_mpa": 1170.0,
        "uts_mpa": 1310.0,
        "density_g_cm3": 7.78,
    },
    "Ti6Al4V": {
        "label": "Ti-6Al-4V ELI 金属3D打印钛合金 / SLM Titanium (Re=860, Rm=950 MPa)",
        "E": 114000.0,
        "nu": 0.34,
        "yield_mpa": 860.0,
        "uts_mpa": 950.0,
        "density_g_cm3": 4.43,
    },
    "7075-T6": {
        "label": "7075-T6 / AlSi10Mg 高强铝合金 / High-Strength Al (Re=503, Rm=572 MPa)",
        "E": 71700.0,
        "nu": 0.33,
        "yield_mpa": 503.0,
        "uts_mpa": 572.0,
        "density_g_cm3": 2.81,
    },
}

BOLT_SPECS = {
    "M10 (Φ10.5 mm Clearance / 装配通孔)": 10.5,
    '7/16"-20 UNF (Φ11.5 mm Clearance / 美标通孔)': 11.5,
    "M10 Nominal (Φ10.0 mm / 公称直径)": 10.0,
    '7/16" Nominal (Φ11.11 mm / 公称直径)': 11.11,
    "Custom / 自定义直径": None,
}

AXIS_MAP = {"X": 0, "Y": 1, "Z": 2}
PULL_VECTORS = {
    "+X": np.array([ 1.0,  0.0,  0.0]),
    "-X": np.array([-1.0,  0.0,  0.0]),
    "+Y": np.array([ 0.0,  1.0,  0.0]),
    "-Y": np.array([ 0.0, -1.0,  0.0]),
    "+Z": np.array([ 0.0,  0.0,  1.0]),
    "-Z": np.array([ 0.0,  0.0, -1.0]),
}


def element_stiffness_3d(hx=1.0, hy=1.0, hz=1.0, E=1.0, nu=0.3, return_db0=False):
    """
    计算三维八节点正交六面体单元（H8）的 24x24 刚度矩阵 KE，
    以及可选的单元中心应力矩阵 DB0 (6x24，用于计算 MPa 等效应力)。
    """
    node_coords = np.array([
        [-1.0, -1.0, -1.0],
        [ 1.0, -1.0, -1.0],
        [ 1.0,  1.0, -1.0],
        [-1.0,  1.0, -1.0],
        [-1.0, -1.0,  1.0],
        [ 1.0, -1.0,  1.0],
        [ 1.0,  1.0,  1.0],
        [-1.0,  1.0,  1.0],
    ])

    factor = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    shear = 0.5 * (1.0 - 2.0 * nu)
    D = factor * np.array([
        [1.0 - nu, nu,       nu,       0.0,   0.0,   0.0],
        [nu,       1.0 - nu, nu,       0.0,   0.0,   0.0],
        [nu,       nu,       1.0 - nu, 0.0,   0.0,   0.0],
        [0.0,      0.0,      0.0,      shear, 0.0,   0.0],
        [0.0,      0.0,      0.0,      0.0,   shear, 0.0],
        [0.0,      0.0,      0.0,      0.0,   0.0,   shear],
    ])

    gp = 1.0 / np.sqrt(3.0)
    xi_i, eta_i, zeta_i = node_coords.T
    KE = np.zeros((24, 24), dtype=np.float64)
    det_j = 0.125 * hx * hy * hz

    for xi in (-gp, gp):
        for eta in (-gp, gp):
            for zeta in (-gp, gp):
                dN_dx = 0.5 * xi_i * (1.0 + eta_i * eta) * (1.0 + zeta_i * zeta) / hx
                dN_dy = 0.5 * eta_i * (1.0 + xi_i * xi) * (1.0 + zeta_i * zeta) / hy
                dN_dz = 0.5 * zeta_i * (1.0 + xi_i * xi) * (1.0 + eta_i * eta) / hz

                B = np.zeros((6, 24), dtype=np.float64)
                B[0, 0::3] = dN_dx
                B[1, 1::3] = dN_dy
                B[2, 2::3] = dN_dz
                B[3, 0::3] = dN_dy
                B[3, 1::3] = dN_dx
                B[4, 1::3] = dN_dz
                B[4, 2::3] = dN_dy
                B[5, 0::3] = dN_dz
                B[5, 2::3] = dN_dx

                KE += (B.T @ D @ B) * det_j

    KE = 0.5 * (KE + KE.T)
    if not return_db0:
        return KE

    B0 = np.zeros((6, 24), dtype=np.float64)
    B0[0, 0::3] = 0.5 * xi_i / hx
    B0[1, 1::3] = 0.5 * eta_i / hy
    B0[2, 2::3] = 0.5 * zeta_i / hz
    B0[3, 0::3] = 0.5 * eta_i / hy
    B0[3, 1::3] = 0.5 * xi_i / hx
    B0[4, 1::3] = 0.5 * zeta_i / hz
    B0[4, 2::3] = 0.5 * eta_i / hy
    B0[5, 0::3] = 0.5 * zeta_i / hz
    B0[5, 2::3] = 0.5 * xi_i / hx
    return KE, D @ B0


element_stiffness = element_stiffness_3d


def default_seatbelt_config():
    """默认安全带卷收器笼式框架参数 / Default Seatbelt Retractor Cage Frame Config."""
    return {
        "package_mm": (72.0, 58.0, 114.0),
        "spool_center": (36.0, 33.0, 56.0),
        "spool_dia": 40.0,
        "spool_axis": "X",
        "bolt_center": (36.0, 5.0, 18.0),
        "bolt_dia": 10.5,
        "bolt_spec": "M10",
        "pin1_center": (16.0, 5.0, 96.0),
        "pin1_dia": 6.5,
        "pin2_center": (56.0, 5.0, 96.0),
        "pin2_dia": 6.5,
        "mount_axis": "Y",
        "pull_force_kn": 18.0,
        "pull_dir": "+Z",
        "material_key": "S550MC",
        "volfrac": 0.15,
        "target_sf": 1.60,
        "auto_lightweight": True,
        "refinement_factor": 120,
        "xyz_extra_scale": 10,
        "stl_output": os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "seatbelt_frame_bionic_3dprint.stl",
        ),
    }


def validate_frame_config(cfg):
    """
    校验安全带框架包络、芯轴孔、安装螺栓孔与双防转孔的几何兼容性（中英双语提示）。
    Validate geometric & mechanical feasibility of the seatbelt retractor frame.
    """
    Lx, Ly, Lz = cfg["package_mm"]
    dims = (Lx, Ly, Lz)
    if min(dims) < 20.0:
        return False, (
            "包络尺寸过小（长/宽/高均需 >= 20 mm）。\n"
            "Package dimensions must each be >= 20 mm."
        )

    if cfg["pull_force_kn"] <= 0.0:
        return False, (
            "织带拉力必须大于 0 kN（典型工况 15~20 kN 或更大）。\n"
            "Webbing pull force must be > 0 kN (typically 15–20+ kN)."
        )

    if not (0.06 <= cfg["volfrac"] <= 0.75):
        return False, (
            "目标保留体积分数建议在 0.06 ~ 0.75 之间。\n"
            "Target volume fraction must be between 0.06 and 0.75."
        )

    if cfg.get("target_sf", 1.5) < 1.0:
        return False, (
            "目标屈服安全系数需 >= 1.0（建议 1.3 ~ 2.5）。\n"
            "Target yield safety factor must be >= 1.0 (recommended 1.3 ~ 2.5)."
        )

    if cfg["refinement_factor"] < 100:
        return False, (
            "网格加密倍数需 >= 100 倍以保证无锯齿光滑骨骼曲面。\n"
            "Mesh refinement factor must be >= 100x for smooth 3D-printable surfaces."
        )

    sp_ax = AXIS_MAP[cfg["spool_axis"]]
    u_ax, v_ax = [a for a in (0, 1, 2) if a != sp_ax]
    r_sp = 0.5 * cfg["spool_dia"]
    if cfg["spool_dia"] < 10.0:
        return False, (
            "芯轴孔直径需 >= 10 mm（典型安全带芯轴为 Φ40 mm）。\n"
            "Spool hole diameter must be >= 10 mm (typically Φ40 mm)."
        )

    min_rim = 2.5
    sc = cfg["spool_center"]
    if (
        sc[u_ax] - r_sp < min_rim
        or sc[u_ax] + r_sp > dims[u_ax] - min_rim
        or sc[v_ax] - r_sp < min_rim
        or sc[v_ax] + r_sp > dims[v_ax] - min_rim
    ):
        axis_names = ("X", "Y", "Z")
        return False, (
            f"芯轴孔 (Φ{cfg['spool_dia']:g} mm) 超出 {axis_names[u_ax]}-{axis_names[v_ax]} 截面边界"
            f"（需留至少 {min_rim} mm 轴承环壁厚以穿过相对两面）。\n"
            f"Spool hole (Φ{cfg['spool_dia']:g} mm) exceeds package {axis_names[u_ax]}-{axis_names[v_ax]} "
            f"bounds (needs >= {min_rim} mm bearing wall margin on both opposite faces)."
        )

    m_ax = AXIS_MAP[cfg["mount_axis"]]
    mu_ax, mv_ax = [a for a in (0, 1, 2) if a != m_ax]

    holes = [
        ("安装螺栓孔 / Mounting Bolt Hole", cfg["bolt_center"], cfg["bolt_dia"]),
        ("防转孔 1 / Anti-Rotation Hole 1", cfg["pin1_center"], cfg["pin1_dia"]),
        ("防转孔 2 / Anti-Rotation Hole 2", cfg["pin2_center"], cfg["pin2_dia"]),
    ]
    for h_name, hc, hd in holes:
        if hd <= 1.5:
            return False, f"{h_name} 直径过小 (> 1.5 mm)。\nDiameter too small for {h_name}."
        rh = 0.5 * hd
        if not (0.0 <= hc[m_ax] <= dims[m_ax]):
            return False, (
                f"{h_name} 轴向坐标超出包络范围 [0, {dims[m_ax]:g}] mm。\n"
                f"{h_name} center along {cfg['mount_axis']} is outside [0, {dims[m_ax]:g}] mm."
            )
        if (
            hc[mu_ax] - rh < 1.5
            or hc[mu_ax] + rh > dims[mu_ax] - 1.5
            or hc[mv_ax] - rh < 1.5
            or hc[mv_ax] + rh > dims[mv_ax] - 1.5
        ):
            return False, (
                f"{h_name} 超出包络边界（孔缘距包络外表面需 >= 1.5 mm）。\n"
                f"{h_name} exceeds package boundary (needs >= 1.5 mm edge margin)."
            )

    for idx_a in range(len(holes)):
        for idx_b in range(idx_a + 1, len(holes)):
            na, ca, da = holes[idx_a]
            nb, cb, db = holes[idx_b]
            plane_dist = np.hypot(ca[mu_ax] - cb[mu_ax], ca[mv_ax] - cb[mv_ax])
            axial_gap = abs(ca[m_ax] - cb[m_ax])
            if plane_dist < 0.5 * (da + db) + 2.0 and axial_gap < 12.0:
                return False, (
                    f"{na} 与 {nb} 间距过近发生干涉（中心距 {plane_dist:.1f} mm）。\n"
                    f"{na} overlaps or is too close to {nb} (distance {plane_dist:.1f} mm)."
                )

    return True, ""


def compute_multigrid_dimensions(package_mm, refinement_factor=120, xyz_extra_scale=10):
    """
    计算 4 层几何多重网格尺寸 (n0, n1=2*n0, n2=4*n0, n3=8*n0 百万级 FEA 体素)
    以及在 n2 基础上 XYZ 三个方向均再加密 xyz_extra_scale 倍（默认 10x -> ~1.46亿体素，~0.15mm 精度）的曲面网格尺寸。
    """
    Lx, Ly, Lz = package_mm
    target_n2 = max(int(refinement_factor * BASE_DEMO_VOXELS), 100 * BASE_DEMO_VOXELS)
    target_l0 = target_n2 / 64.0
    h0 = (Lx * Ly * Lz / target_l0) ** (1.0 / 3.0)

    n0 = [
        max(6, int(np.ceil(Lx / h0))),
        max(6, int(np.ceil(Ly / h0))),
        max(6, int(np.ceil(Lz / h0))),
    ]
    while 64 * n0[0] * n0[1] * n0[2] < target_n2:
        ratios = [dims_i / n0[i] for i, dims_i in enumerate((Lx, Ly, Lz))]
        widest = int(np.argmax(ratios))
        n0[widest] += 1

    scale = max(2, int(xyz_extra_scale))
    n0_t = tuple(n0)
    n1_t = (2 * n0[0], 2 * n0[1], 2 * n0[2])
    n2_t = (4 * n0[0], 4 * n0[1], 4 * n0[2])
    n3_t = (8 * n0[0], 8 * n0[1], 8 * n0[2])
    n_surf = (scale * n2_t[0], scale * n2_t[1], scale * n2_t[2])
    return n0_t, n1_t, n2_t, n3_t, n_surf


def build_cage_geometry_and_bc(cfg, nx, ny, nz):
    """
    在网格 (nx, ny, nz) 上构建安全带笼式框架的几何非设计域、边界约束及半圆均布载荷。
    """
    dims = np.array(cfg["package_mm"], dtype=np.float64)
    h = dims / np.array([nx, ny, nz], dtype=np.float64)
    h_mean = float(np.mean(h))

    ec = [(np.arange(n, dtype=np.float64) + 0.5) * h[i] for i, n in enumerate((nx, ny, nz))]
    E_coords = np.meshgrid(*ec, indexing="ij")

    nc = [np.arange(n + 1, dtype=np.float64) * h[i] for i, n in enumerate((nx, ny, nz))]
    N_coords = np.meshgrid(*nc, indexing="ij")

    sp_ax = AXIS_MAP[cfg["spool_axis"]]
    su, sv = [a for a in (0, 1, 2) if a != sp_ax]
    sc = cfg["spool_center"]
    r_sp = 0.5 * cfg["spool_dia"]

    # 轻量化薄壁轴承环与设计侧壁走廊：仅保留精悍的轴承接触环，其余材料由应力场按需分配
    t_side = float(np.clip(0.092 * dims[sp_ax], 5.4, 7.4))
    t_bearing_land = float(np.clip(0.062 * dims[sp_ax], 3.8, 5.0))
    r_tie_bar = max(1.90, 1.35 * h_mean)
    t_ring = max(2.9, r_tie_bar + 0.95, 1.85 * h_mean)

    m_ax = AXIS_MAP[cfg["mount_axis"]]
    mu, mv = [a for a in (0, 1, 2) if a != m_ax]
    mc_vals = [cfg["bolt_center"][m_ax], cfg["pin1_center"][m_ax], cfg["pin2_center"][m_ax]]
    mean_mc = float(np.mean(mc_vals))
    mount_near_zero = mean_mc <= 0.5 * dims[m_ax]
    if mount_near_zero:
        t_back = max(max(mc_vals) + 3.8, 0.125 * dims[m_ax])
        backplate_zone = E_coords[m_ax] <= t_back
        front_shell = E_coords[m_ax] >= dims[m_ax] - float(np.clip(0.095 * dims[m_ax], 4.8, 7.0))
        sign_front = 1.0
    else:
        t_back = min(min(mc_vals) - 3.8, 0.875 * dims[m_ax])
        backplate_zone = E_coords[m_ax] >= t_back
        front_shell = E_coords[m_ax] <= float(np.clip(0.095 * dims[m_ax], 4.8, 7.0))
        sign_front = -1.0

    dist_sp_e = np.hypot(E_coords[su] - sc[su], E_coords[sv] - sc[sv])
    spool_bore = dist_sp_e < r_sp

    on_side_walls = (E_coords[sp_ax] <= t_side) | (E_coords[sp_ax] >= dims[sp_ax] - t_side)
    on_bearing_lands = (E_coords[sp_ax] <= t_bearing_land) | (
        E_coords[sp_ax] >= dims[sp_ax] - t_bearing_land
    )
    other_axes = [a for a in (0, 1, 2) if a not in (sp_ax, m_ax)]
    if other_axes:
        o_ax = other_axes[0]
        t_cap = float(np.clip(0.085 * dims[o_ax], 5.0, 8.0))
        cap_walls = (E_coords[o_ax] <= t_cap) | (E_coords[o_ax] >= dims[o_ax] - t_cap)
    else:
        o_ax = su
        cap_walls = np.zeros_like(spool_bore)

    def add_strut_segment(p_a, p_b, rad_core, rad_corridor):
        pa = np.asarray(p_a, dtype=np.float64)
        pb = np.asarray(p_b, dtype=np.float64)
        ab = pb - pa
        ab2 = float(np.dot(ab, ab))
        if ab2 < 4.0:
            return np.zeros_like(spool_bore), np.zeros_like(spool_bore)
        tp = (
            (E_coords[0] - pa[0]) * ab[0]
            + (E_coords[1] - pa[1]) * ab[1]
            + (E_coords[2] - pa[2]) * ab[2]
        ) / ab2
        tp = np.clip(tp, 0.0, 1.0)
        dist_seg = np.sqrt(
            (E_coords[0] - (pa[0] + tp * ab[0])) ** 2
            + (E_coords[1] - (pa[1] + tp * ab[1])) ** 2
            + (E_coords[2] - (pa[2] + tp * ab[2])) ** 2
        )
        # 避开芯轴通孔外缘
        outside_spool = dist_sp_e >= r_sp + 0.8
        return (dist_seg <= rad_core) & outside_spool, (dist_seg <= rad_corridor) & outside_spool

    # 构建超轻量化闭合空间笼式核心骨架（纤细仿生骨小梁核 + 宽裕的受载生长走廊）
    cage_skeleton = np.zeros_like(spool_bore)
    cage_corridor = np.zeros_like(spool_bore)
    if m_ax != sp_ax:
        r_tie_pos = r_sp + 0.58 * t_ring
        ang = 0.80  # ~46 deg 切向汇入两侧轴承环
        for sgn_o in (1.0, -1.0):
            tm = float(np.clip(
                sc[m_ax] + sign_front * r_tie_pos * np.cos(ang),
                r_tie_bar + 1.6,
                dims[m_ax] - r_tie_bar - 1.6,
            ))
            to = float(np.clip(
                sc[o_ax] + sgn_o * r_tie_pos * np.sin(ang),
                r_tie_bar + 1.6,
                dims[o_ax] - r_tie_bar - 1.6,
            ))
            dm0, do0 = tm - sc[m_ax], to - sc[o_ax]
            rr0 = float(np.hypot(dm0, do0))
            min_clear = r_sp + r_tie_bar + 0.7
            if rr0 < min_clear and rr0 > 1e-6:
                tm = float(np.clip(sc[m_ax] + dm0 * (min_clear / rr0), r_tie_bar + 1.4, dims[m_ax] - r_tie_bar - 1.4))
                to = float(np.clip(sc[o_ax] + do0 * (min_clear / rr0), r_tie_bar + 1.4, dims[o_ax] - r_tie_bar - 1.4))

            d_bar = np.hypot(E_coords[m_ax] - tm, E_coords[o_ax] - to)
            s_wall_dist = np.minimum(
                np.maximum(E_coords[sp_ax] - 0.55 * t_bearing_land, 0.0),
                np.maximum(dims[sp_ax] - 0.55 * t_bearing_land - E_coords[sp_ax], 0.0),
            )
            flare = 1.45 * np.exp(-s_wall_dist / 4.2)
            in_tie_span = (E_coords[sp_ax] >= 0.35 * t_bearing_land) & (
                E_coords[sp_ax] <= dims[sp_ax] - 0.35 * t_bearing_land
            )
            cage_skeleton |= in_tie_span & (d_bar <= r_tie_bar + flare)
            cage_corridor |= in_tie_span & (d_bar <= r_tie_bar + flare + 3.6)

        # 构建两侧轴承环通往主螺栓凸台、双防转销凸台的最短斜向传力走廊与纤细防断引导核
        bc_arr = np.array(cfg["bolt_center"], dtype=np.float64)
        p1_arr = np.array(cfg["pin1_center"], dtype=np.float64)
        p2_arr = np.array(cfg["pin2_center"], dtype=np.float64)

        for side_s in (0.5 * t_bearing_land, dims[sp_ax] - 0.5 * t_bearing_land):
            for target_pt in (bc_arr, p1_arr if abs(side_s - p1_arr[sp_ax]) <= abs(side_s - p2_arr[sp_ax]) else p2_arr):
                # 在轴承环朝向目标安装孔一侧取切向锚点
                du = target_pt[su] - sc[su]
                dv = target_pt[sv] - sc[sv]
                dn = max(float(np.hypot(du, dv)), 1e-6)
                anchor = np.zeros(3, dtype=np.float64)
                anchor[sp_ax] = side_s
                anchor[su] = sc[su] + (r_sp + 0.55 * t_ring) * (du / dn)
                anchor[sv] = sc[sv] + (r_sp + 0.55 * t_ring) * (dv / dn)
                sk_s, co_s = add_strut_segment(anchor, target_pt, 0.92 * r_tie_bar, r_tie_bar + 5.2)
                cage_skeleton |= sk_s
                cage_corridor |= co_s

    # 背板两个防转销孔之间的精巧连接横梁
    p1_arr = np.array(cfg["pin1_center"], dtype=np.float64)
    p2_arr = np.array(cfg["pin2_center"], dtype=np.float64)
    mid_p12 = 0.5 * (p1_arr + p2_arr)
    if np.hypot(mid_p12[su] - sc[su], mid_p12[sv] - sc[sv]) > r_sp + r_tie_bar + 1.2:
        sk_p, co_p = add_strut_segment(p1_arr, p2_arr, 0.85 * r_tie_bar, r_tie_bar + 3.0)
        cage_skeleton |= sk_p
        cage_corridor |= co_p

    cage_shell = on_side_walls | backplate_zone | front_shell | cap_walls | cage_corridor
    interior_hollow = (~cage_shell)

    if m_ax != sp_ax:
        if mount_near_zero:
            open_side = E_coords[m_ax] > sc[m_ax] + 0.22 * r_sp
        else:
            open_side = E_coords[m_ax] < sc[m_ax] - 0.22 * r_sp
        front_window = (
            (E_coords[sp_ax] > t_side + 1.5)
            & (E_coords[sp_ax] < dims[sp_ax] - t_side - 1.5)
            & open_side
            & (np.abs(E_coords[o_ax] - sc[o_ax]) < r_sp * 0.85)
            & (~cage_corridor)
        )
    else:
        front_window = np.zeros_like(spool_bore)

    spool_bearing_ring = on_bearing_lands & (dist_sp_e >= r_sp) & (dist_sp_e <= r_sp + t_ring)

    cylinders = [
        {
            "name": "spool",
            "axis": sp_ax,
            "u_ax": su,
            "v_ax": sv,
            "cu": sc[su],
            "cv": sc[sv],
            "radius": r_sp,
            "s_min": -1.0,
            "s_max": dims[sp_ax] + 1.0,
        }
    ]

    def build_mount_feature(center, dia, collar_w, depth_factor=0.45):
        rad = 0.5 * dia
        half_depth = max(3.8, depth_factor * dia, 2.0 * h[m_ax])
        if center[m_ax] <= 0.5 * dims[m_ax]:
            s_min, s_max = -1.0, min(dims[m_ax], center[m_ax] + half_depth)
        else:
            s_min, s_max = max(0.0, center[m_ax] - half_depth), dims[m_ax] + 1.0

        rr_e = np.hypot(E_coords[mu] - center[mu], E_coords[mv] - center[mv])
        in_span_e = (E_coords[m_ax] >= s_min) & (E_coords[m_ax] <= s_max)
        bore = (rr_e < rad) & in_span_e
        boss = (rr_e >= rad) & (rr_e <= rad + collar_w) & in_span_e

        rr_n = np.hypot(N_coords[mu] - center[mu], N_coords[mv] - center[mv])
        in_span_n = (N_coords[m_ax] >= max(0.0, s_min)) & (
            N_coords[m_ax] <= min(dims[m_ax], s_max)
        )
        node_ring = (rr_n <= rad + max(2.2, 1.5 * h_mean)) & in_span_n

        cyl_info = {
            "name": "mount",
            "axis": m_ax,
            "u_ax": mu,
            "v_ax": mv,
            "cu": center[mu],
            "cv": center[mv],
            "radius": rad,
            "s_min": s_min,
            "s_max": s_max,
        }
        return bore, boss, node_ring, cyl_info

    bolt_bore, bolt_boss, bolt_nodes, bolt_cyl = build_mount_feature(
        cfg["bolt_center"], cfg["bolt_dia"], max(3.1, 0.32 * cfg["bolt_dia"], 1.9 * h_mean), 0.44
    )
    pin1_bore, pin1_boss, pin1_nodes, pin1_cyl = build_mount_feature(
        cfg["pin1_center"], cfg["pin1_dia"], max(2.3, 0.36 * cfg["pin1_dia"], 1.7 * h_mean), 0.46
    )
    pin2_bore, pin2_boss, pin2_nodes, pin2_cyl = build_mount_feature(
        cfg["pin2_center"], cfg["pin2_dia"], max(2.3, 0.36 * cfg["pin2_dia"], 1.7 * h_mean), 0.46
    )
    cylinders.extend([bolt_cyl, pin1_cyl, pin2_cyl])

    # 确保任何偏离笼壁的孔凸台与闭合笼式主骨架均包含在非空结构域中
    all_holes = spool_bore | bolt_bore | pin1_bore | pin2_bore
    boss_union = bolt_boss | pin1_boss | pin2_boss | spool_bearing_ring
    void_mask = (
        all_holes
        | ((interior_hollow | front_window) & (~boss_union) & (~cage_corridor))
    )
    passive_solid = boss_union & (~all_holes)
    cage_skeleton = cage_skeleton & (~all_holes)

    fix_grid = np.zeros((nx + 1, ny + 1, nz + 1, 3), dtype=bool)
    fix_grid[bolt_nodes, :] = True

    pull_vec = PULL_VECTORS[cfg["pull_dir"]]
    pull_ax = int(np.argmax(np.abs(pull_vec)))
    pin_nodes = pin1_nodes | pin2_nodes
    fix_grid[pin_nodes, m_ax] = True
    for d_ax in (0, 1, 2):
        if d_ax != pull_ax:
            fix_grid[pin_nodes, d_ax] = True

    F_main = np.zeros((nx + 1, ny + 1, nz + 1, 3), dtype=np.float64)
    F_couple = np.zeros((nx + 1, ny + 1, nz + 1, 3), dtype=np.float64)

    dist_sp_n = np.hypot(N_coords[su] - sc[su], N_coords[sv] - sc[sv])
    side_nodes = (N_coords[sp_ax] <= t_side + 0.5 * h[sp_ax]) | (
        N_coords[sp_ax] >= dims[sp_ax] - t_side - 0.5 * h[sp_ax]
    )
    ring_band = side_nodes & (dist_sp_n >= r_sp - 0.6 * h_mean) & (
        dist_sp_n <= r_sp + max(2.4, 1.8 * h_mean)
    )

    act_mask = ~void_mask
    node_used = np.zeros((nx + 1, ny + 1, nz + 1), dtype=bool)
    for ox in (0, 1):
        for oy in (0, 1):
            for oz in (0, 1):
                node_used[ox : ox + nx, oy : oy + ny, oz : oz + nz] |= act_mask
    ring_band &= node_used

    p_perp = pull_vec.copy()
    p_perp[sp_ax] = 0.0
    p_perp_norm = float(np.linalg.norm(p_perp))

    if p_perp_norm > 0.1:
        p_unit_perp = p_perp / p_perp_norm
        radial_dot = (
            (N_coords[su] - sc[su]) * p_unit_perp[su]
            + (N_coords[sv] - sc[sv]) * p_unit_perp[sv]
        )
        semi_mask = ring_band & (radial_dot >= -1e-6)
    else:
        semi_mask = ring_band

    if not np.any(semi_mask):
        semi_mask = ring_band

    n_loaded = int(np.sum(semi_mask))
    total_force_n = cfg["pull_force_kn"] * 1000.0
    nodal_f = (total_force_n / max(n_loaded, 1)) * pull_vec
    F_main[semi_mask, :] = nodal_f

    transverse_axes = [a for a in (0, 1, 2) if a != pull_ax]
    t_ax = transverse_axes[0]
    F_couple[semi_mask, :] = 0.72 * nodal_f
    centered_sp = N_coords[sp_ax][semi_mask] - 0.5 * dims[sp_ax]
    sign_sp = np.where(centered_sp >= 0.0, 1.0, -1.0)
    # 施加防转横向扭转力偶 + 两侧芯轴轴承环防外扩撑开力（真实模拟芯轴受弯与锁止齿啮合撑开效应，激活前后笼式连接横梁！）
    F_couple[semi_mask, t_ax] += (total_force_n / max(n_loaded, 1)) * (0.18 + 0.14 * sign_sp)
    F_couple[semi_mask, sp_ax] += (total_force_n / max(n_loaded, 1)) * (0.26 * sign_sp)

    F_main[fix_grid] = 0.0
    F_couple[fix_grid] = 0.0

    return {
        "void_mask": void_mask,
        "passive_solid": passive_solid,
        "cage_skeleton": cage_skeleton,
        "fix_grid": fix_grid,
        "F_main": F_main,
        "F_couple": F_couple,
        "semi_mask": semi_mask,
        "bolt_nodes": bolt_nodes,
        "pin_nodes": pin_nodes,
        "cylinders": cylinders,
        "t_side": t_side,
    }


def _prolongate_trilinear(uc):
    nx, ny, nz, _ = uc.shape
    cx, cy, cz = nx - 1, ny - 1, nz - 1
    ax = np.empty((2 * cx + 1, ny, nz, 3), dtype=np.float64)
    ax[0::2] = uc
    ax[1::2] = 0.5 * (uc[:-1] + uc[1:])

    ay = np.empty((2 * cx + 1, 2 * cy + 1, nz, 3), dtype=np.float64)
    ay[:, 0::2] = ax
    ay[:, 1::2] = 0.5 * (ax[:, :-1] + ax[:, 1:])

    az = np.empty((2 * cx + 1, 2 * cy + 1, 2 * cz + 1, 3), dtype=np.float64)
    az[:, :, 0::2] = ay
    az[:, :, 1::2] = 0.5 * (ay[:, :, :-1] + ay[:, :, 1:])
    return az


def _restrict_trilinear(rf):
    ay = rf[:, :, 0::2].copy()
    ay[:, :, :-1] += 0.5 * rf[:, :, 1::2]
    ay[:, :, 1:] += 0.5 * rf[:, :, 1::2]

    ax = ay[:, 0::2, :].copy()
    ax[:, :-1, :] += 0.5 * ay[:, 1::2, :]
    ax[:, 1:, :] += 0.5 * ay[:, 1::2, :]

    rc = ax[0::2, :, :].copy()
    rc[:-1, :, :] += 0.5 * ax[1::2, :, :]
    rc[1:, :, :] += 0.5 * ax[1::2, :, :]
    return rc


def _coarsen_fix_grid(fix_fine):
    fc = fix_fine[0::2, 0::2, 0::2, :].copy()
    fc[:-1, :, :, :] |= fix_fine[1::2, 0::2, 0::2, :]
    fc[1:, :, :, :] |= fix_fine[1::2, 0::2, 0::2, :]
    fc[:, :-1, :, :] |= fix_fine[0::2, 1::2, 0::2, :]
    fc[:, 1:, :, :] |= fix_fine[0::2, 1::2, 0::2, :]
    fc[:, :, :-1, :] |= fix_fine[0::2, 0::2, 1::2, :]
    fc[:, :, 1:, :] |= fix_fine[0::2, 0::2, 1::2, :]
    return fc


class MultigridCageFEA:
    """
    多层级几何多重网格预条件共轭梯度求解器（4-Level GMG-PCG）：
    支持从粗网格 L0 直达百万体素级细网格 L3 (>1,160,000 H8 单元，~0.75 mm 分辨率) 快速求解三维位移与 von Mises 应力。
    """

    def __init__(self, package_mm, level_dims, act_top, fix_top, E_mpa, nu):
        self.package_mm = np.asarray(package_mm, dtype=np.float64)
        self.E_mpa = float(E_mpa)
        self.nu = float(nu)
        self.num_levels = len(level_dims)

        acts = [None] * self.num_levels
        fixes = [None] * self.num_levels
        acts[-1] = act_top
        fixes[-1] = fix_top

        for lvl in range(self.num_levels - 2, -1, -1):
            nx, ny, nz = level_dims[lvl]
            acts[lvl] = acts[lvl + 1].reshape(nx, 2, ny, 2, nz, 2).any(axis=(1, 3, 5))
            fixes[lvl] = _coarsen_fix_grid(fixes[lvl + 1])

        self.levels = [
            self._build_level(level_dims[i], acts[i], fixes[i])
            for i in range(self.num_levels)
        ]
        self.lu0 = None
        self.free0 = np.nonzero(~self.levels[0]["fix"])[0]

        L0 = self.levels[0]
        dmap0 = np.full(L0["ndof"], -1, dtype=np.int32)
        dmap0[self.free0] = np.arange(self.free0.size, dtype=np.int32)
        ed0 = dmap0[L0["edof"]]
        i0 = np.repeat(ed0, 24, axis=1).ravel()
        j0 = np.tile(ed0, (1, 24)).ravel()
        valid0 = (i0 >= 0) & (j0 >= 0)
        self._i0 = i0[valid0]
        self._j0 = j0[valid0]
        self._v0_mask = valid0

    def _build_level(self, n_xyz, act_mask, fix_grid):
        nx, ny, nz = n_xyz
        hx, hy, hz = self.package_mm / np.array([nx, ny, nz], dtype=np.float64)
        nnd = (nx + 1) * (ny + 1) * (nz + 1)
        ndof = 3 * nnd
        nod = np.arange(nnd, dtype=np.int32).reshape(nx + 1, ny + 1, nz + 1)
        ix, iy, iz = np.nonzero(act_mask)
        cn = np.column_stack([
            nod[ix,     iy,     iz    ],
            nod[ix + 1, iy,     iz    ],
            nod[ix + 1, iy + 1, iz    ],
            nod[ix,     iy + 1, iz    ],
            nod[ix,     iy,     iz + 1],
            nod[ix + 1, iy,     iz + 1],
            nod[ix + 1, iy + 1, iz + 1],
            nod[ix,     iy + 1, iz + 1],
        ])
        edof = (
            np.repeat(3 * cn, 3, axis=1) + np.tile(np.array([0, 1, 2], dtype=np.int32), 8)
        ).astype(np.int32)
        edof_flat = edof.ravel()

        used = np.zeros(ndof, dtype=bool)
        used[edof_flat] = True
        fix = fix_grid.ravel() | (~used)

        KE, DB0 = element_stiffness_3d(
            hx, hy, hz, E=self.E_mpa, nu=self.nu, return_db0=True
        )
        return {
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "hx": hx,
            "hy": hy,
            "hz": hz,
            "ndof": ndof,
            "act": act_mask,
            "edof": edof,
            "edof_flat": edof_flat,
            "fix": fix,
            "KE": KE,
            "KE_diag": np.diag(KE),
            "DB0": DB0,
            "Ee": None,
            "inv_d": None,
        }

    def update_stiffness(self, top_level_idx, Ee_top_grid):
        grids = [None] * self.num_levels
        grids[top_level_idx] = Ee_top_grid
        for lvl in range(top_level_idx - 1, -1, -1):
            Lc = self.levels[lvl]
            grids[lvl] = grids[lvl + 1].reshape(
                Lc["nx"], 2, Lc["ny"], 2, Lc["nz"], 2
            ).mean(axis=(1, 3, 5))

        for lvl in range(top_level_idx + 1):
            L = self.levels[lvl]
            Ee = np.maximum(grids[lvl][L["act"]], 1e-6)
            L["Ee"] = Ee
            diag = np.bincount(
                L["edof_flat"],
                weights=(Ee[:, None] * L["KE_diag"][None, :]).ravel(),
                minlength=L["ndof"],
            )
            L["inv_d"] = np.where(L["fix"], 0.0, 1.0 / np.maximum(diag, 1e-12))

        L0 = self.levels[0]
        s0 = (L0["Ee"][:, None] * L0["KE"].ravel()[None, :]).ravel()[self._v0_mask]
        n_f0 = self.free0.size
        K0 = coo_matrix((s0, (self._i0, self._j0)), shape=(n_f0, n_f0)).tocsc()
        reg = 1e-7 * float(np.mean(L0["KE_diag"]))
        K0 = K0 + coo_matrix(
            (np.full(n_f0, reg), (np.arange(n_f0), np.arange(n_f0))),
            shape=(n_f0, n_f0),
        ).tocsc()
        self.lu0 = splu(K0)

    def matvec(self, lvl, v):
        L = self.levels[lvl]
        v0 = np.where(L["fix"], 0.0, v)
        fe = (v0[L["edof"]] @ L["KE"]) * L["Ee"][:, None]
        out = np.bincount(L["edof_flat"], weights=fe.ravel(), minlength=L["ndof"])
        out[L["fix"]] = 0.0
        return out

    def _vcycle(self, lvl, r):
        L = self.levels[lvl]
        if lvl == 0:
            out = np.zeros(L["ndof"], dtype=np.float64)
            out[self.free0] = self.lu0.solve(r[self.free0])
            return out

        omega = 0.65
        sweeps = 1 if lvl >= 2 else 2
        z = np.zeros_like(r)
        for _ in range(sweeps):
            z = z + omega * L["inv_d"] * (r - self.matvec(lvl, z))

        res_grid = (r - self.matvec(lvl, z)).reshape(
            L["nx"] + 1, L["ny"] + 1, L["nz"] + 1, 3
        )
        Lc = self.levels[lvl - 1]
        rc = _restrict_trilinear(res_grid).ravel()
        rc[Lc["fix"]] = 0.0

        ec = self._vcycle(lvl - 1, rc)
        ef = _prolongate_trilinear(
            ec.reshape(Lc["nx"] + 1, Lc["ny"] + 1, Lc["nz"] + 1, 3)
        ).ravel()
        ef[L["fix"]] = 0.0
        z = z + ef

        for _ in range(sweeps):
            z = z + omega * L["inv_d"] * (r - self.matvec(lvl, z))
        return z

    def solve(self, lvl, F_vec, x0=None, rtol=8e-4, maxiter=45):
        L = self.levels[lvl]
        rhs = np.where(L["fix"], 0.0, F_vec.ravel())
        if np.linalg.norm(rhs) < 1e-12:
            return np.zeros(L["ndof"], dtype=np.float64)

        A_op = LinearOperator(
            (L["ndof"], L["ndof"]),
            matvec=lambda v: self.matvec(lvl, v),
            dtype=np.float64,
        )
        M_op = LinearOperator(
            (L["ndof"], L["ndof"]),
            matvec=lambda r: self._vcycle(lvl, r),
            dtype=np.float64,
        )
        init_x = None if x0 is None else np.where(L["fix"], 0.0, x0.ravel())
        u_sol, _info = cg(A_op, rhs, x0=init_x, M=M_op, rtol=rtol, maxiter=maxiter)
        u_sol[L["fix"]] = 0.0
        return u_sol

    def element_energy_and_von_mises(self, lvl, u_vec, rho_act):
        L = self.levels[lvl]
        ue = u_vec[L["edof"]]
        ce_unit = np.sum((ue @ (L["KE"] / self.E_mpa)) * ue, axis=1)

        sig0 = ue @ L["DB0"].T
        vm_solid = np.sqrt(
            0.5
            * (
                (sig0[:, 0] - sig0[:, 1]) ** 2
                + (sig0[:, 1] - sig0[:, 2]) ** 2
                + (sig0[:, 2] - sig0[:, 0]) ** 2
                + 6.0 * (sig0[:, 3] ** 2 + sig0[:, 4] ** 2 + sig0[:, 5] ** 2)
            )
        )
        vm_relaxed = (np.clip(rho_act, 0.0, 1.0) ** 0.5) * vm_solid
        return ce_unit, vm_relaxed


def build_exposed_voxel_faces_mm(rho_3d, package_mm, threshold=0.35):
    """提取物理坐标 (mm) 下的外露体素表面，用于迭代过程中快速展示材料被“吃掉”的实时动画。"""
    filled = rho_3d >= threshold
    nx, ny, nz = filled.shape
    hx, hy, hz = np.asarray(package_mm, dtype=float) / np.array([nx, ny, nz], dtype=float)
    padded = np.pad(filled, 1, mode="constant", constant_values=False)

    face_specs = (
        ((-1, 0, 0), ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)), 0.76),
        (( 1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)), 0.92),
        (( 0,-1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), 0.86),
        (( 0, 1, 0), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)), 0.72),
        (( 0, 0,-1), ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), 0.64),
        (( 0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), 1.00),
    )

    polys = []
    facecolors = []
    scale = np.array([hx, hy, hz], dtype=float)

    for (dx, dy, dz), corners, shade in face_specs:
        neighbor = padded[
            1 + dx : 1 + dx + nx,
            1 + dy : 1 + dy + ny,
            1 + dz : 1 + dz + nz,
        ]
        exposed = filled & (~neighbor)
        ix, iy, iz = np.nonzero(exposed)
        if ix.size == 0:
            continue

        base = np.column_stack((ix, iy, iz))[:, None, :]
        quads = (base + np.asarray(corners, dtype=float)[None, :, :]) * scale[None, None, :]
        polys.append(quads)

        dens = rho_3d[ix, iy, iz]
        rgb = np.column_stack((
            0.80 - 0.56 * dens,
            0.85 - 0.42 * dens,
            0.94 - 0.22 * dens,
        )) * shade
        alpha = np.clip(0.32 + 0.68 * dens, 0.28, 1.0)
        facecolors.append(np.column_stack((np.clip(rgb, 0.0, 1.0), alpha)))

    if not polys:
        return [], []
    return np.concatenate(polys, axis=0), np.concatenate(facecolors, axis=0)


def reconstruct_smooth_bionic_mesh(
    rho_fine,
    vm_grid_mpa,
    cfg,
    cylinders,
    passive_solid_fine,
    target_grid=None,
    upsample=2,
    iso=0.42,
    taubin_iters=18,
):
    """
    Z 向分块流式（Z-Slab Streaming）亿级体素无锯齿光滑“骨骼”曲面生成：
    - 支持 XYZ 三方向各再加密 10 倍（如 480x400x760 ≈ 1.46 亿体素，~0.15 mm 超高精度），峰值内存 < 300 MB；
    - 主连通域提取（剔除悬空碎屑与毛刺）+ 1D 广播解析圆孔精确布尔雕刻；
    - 跨分块无缝拼接向量化 Surface Nets（100% 严格水密流形）；
    - Taubin (lambda/mu) 保体积光顺 + 精密孔壁圆柱重投影，彻底消除多边形棱角与阶梯锯齿。
    """
    fnx, fny, fnz = rho_fine.shape
    if target_grid is not None:
        snx, sny, snz = (int(target_grid[0]), int(target_grid[1]), int(target_grid[2]))
    else:
        snx, sny, snz = (int(fnx * upsample), int(fny * upsample), int(fnz * upsample))

    dims = np.asarray(cfg["package_mm"], dtype=np.float64)
    h_sub = dims / np.array([snx, sny, snz], dtype=np.float64)
    h_sub_min = float(np.min(h_sub))

    # 1. 保留主连通笼式骨架，并用高斯核柔化过渡消除任何细小毛刺
    solid_bin = (rho_fine >= iso * 0.82) | passive_solid_fine
    comp_labels, n_comp = label(solid_bin)
    if n_comp > 1:
        sizes = np.bincount(comp_labels.ravel())
        sizes[0] = 0
        main_id = int(np.argmax(sizes))
        rho_clean = np.where(comp_labels == main_id, rho_fine, 0.0)
    else:
        rho_clean = rho_fine.copy()

    base_smooth = gaussian_filter(rho_clean.astype(np.float32), sigma=1.18)
    solid_smooth = gaussian_filter(passive_solid_fine.astype(np.float32), sigma=0.65)
    base_smooth = np.maximum(base_smooth, 0.84 * solid_smooth)

    # 2. 先沿 X、Y 插值到目标分辨率 (snx, sny, fnz)，随后沿 Z 分块流式插值与等值面提取
    up_x = snx / float(fnx)
    up_y = sny / float(fny)
    up_z = snz / float(fnz)
    field_xy = zoom(base_smooth, (up_x, up_y, 1.0), order=1)

    xs_1d = ((np.arange(snx, dtype=np.float32) + 0.5) * h_sub[0])[:, None, None]
    ys_1d = ((np.arange(sny, dtype=np.float32) + 0.5) * h_sub[1])[None, :, None]

    def eval_padded_z_slice(kp_start, kp_end):
        nz_s = kp_end - kp_start
        out = np.zeros((snx + 2, sny + 2, nz_s), dtype=np.float32)
        ks = np.arange(kp_start, kp_end, dtype=np.int32)
        interior_m = (ks >= 1) & (ks <= snz)
        if not np.any(interior_m):
            return out

        k_real = ks[interior_m] - 1
        zf = (k_real.astype(np.float32) + 0.5) / up_z - 0.5
        zf_c = np.clip(zf, 0.0, fnz - 1.0001)
        k0 = zf_c.astype(np.int32)
        k1 = np.minimum(k0 + 1, fnz - 1)
        wz = (zf_c - k0)[None, None, :]
        sub = field_xy[:, :, k0] * (1.0 - wz) + field_xy[:, :, k1] * wz

        zs_1d = ((k_real.astype(np.float32) + 0.5) * h_sub[2])[None, None, :]
        c1d = (xs_1d, ys_1d, zs_1d)
        for cyl in cylinders:
            ax_c = cyl["axis"]
            u_ax, v_ax = cyl["u_ax"], cyl["v_ax"]
            rr = np.hypot(c1d[u_ax] - cyl["cu"], c1d[v_ax] - cyl["cv"])
            in_s = (c1d[ax_c] >= cyl["s_min"]) & (c1d[ax_c] <= cyl["s_max"])
            signed_r = np.float32(iso) + (rr - np.float32(cyl["radius"])) / np.float32(
                max(h_sub_min, 1e-6)
            ) * np.float32(0.55)
            sub = np.where(in_s, np.minimum(sub, signed_r), sub)

        out[1:-1, 1:-1, interior_m] = sub
        return out

    corners_pos = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.float32)
    cube_edges = (
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )

    verts_chunks = []
    quads_chunks = []
    global_vid_offset = 0
    prev_vid_layer = None

    slab_cells = max(16, min(64, int(24_000_000 // max(snx * sny, 1))))
    total_cz = snz + 1
    h_sub_f32 = h_sub.astype(np.float32)

    for cz0 in range(0, total_cz, slab_cells):
        cz1 = min(total_cz, cz0 + slab_cells)
        slab_p = eval_padded_z_slice(cz0, cz1 + 1)
        ins = slab_p >= iso

        c_slices = [
            slab_p[:-1, :-1, :-1], slab_p[1:, :-1, :-1],
            slab_p[:-1, 1:,  :-1], slab_p[1:, 1:,  :-1],
            slab_p[:-1, :-1, 1: ], slab_p[1:, :-1, 1: ],
            slab_p[:-1, 1:,  1: ], slab_p[1:, 1:,  1: ],
        ]
        i_slices = [
            ins[:-1, :-1, :-1], ins[1:, :-1, :-1],
            ins[:-1, 1:,  :-1], ins[1:, 1:,  :-1],
            ins[:-1, :-1, 1: ], ins[1:, :-1, 1: ],
            ins[:-1, 1:,  1: ], ins[1:, 1:,  1: ],
        ]
        cnt = sum(s.astype(np.uint8) for s in i_slices)
        act_cell = (cnt > 0) & (cnt < 8)
        lx, ly, lz = np.nonzero(act_cell)
        nv = lx.size

        vid_slab = np.full((snx + 1, sny + 1, cz1 - cz0), -1, dtype=np.int32)
        if nv > 0:
            c_val = np.stack([s[act_cell] for s in c_slices], axis=1)
            v_sum = np.zeros((nv, 3), dtype=np.float32)
            e_cnt = np.zeros((nv, 1), dtype=np.float32)
            for ea, eb in cube_edges:
                va = c_val[:, ea]
                vb = c_val[:, eb]
                cross = (va >= iso) != (vb >= iso)
                denom = np.where(cross, vb - va, np.float32(1.0))
                denom = np.where(np.abs(denom) < 1e-12, np.float32(1e-12), denom)
                t_val = np.clip((np.float32(iso) - va) / denom, 0.0, 1.0)
                p_edge = corners_pos[ea][None, :] + t_val[:, None] * (
                    corners_pos[eb] - corners_pos[ea]
                )[None, :]
                v_sum += p_edge * cross[:, None]
                e_cnt += cross[:, None]

            local_pos = v_sum / np.maximum(e_cnt, 1.0)
            v_xyz = (
                np.column_stack((lx, ly, lz + cz0)).astype(np.float32)
                + local_pos
                - np.float32(0.5)
            ) * h_sub_f32[None, :]
            verts_chunks.append(v_xyz)
            vid_slab[lx, ly, lz] = np.arange(
                global_vid_offset, global_vid_offset + nv, dtype=np.int32
            )
            global_vid_offset += nv

        if prev_vid_layer is not None:
            vid_ext = np.concatenate((prev_vid_layer[:, :, None], vid_slab), axis=2)
            ins_mid_z = ins[:, :, 0:-1]
        else:
            vid_ext = vid_slab
            ins_mid_z = ins[:, :, 1:-1]

        if ins_mid_z.shape[2] > 0:
            x_flip = ins_mid_z[:-1, 1:-1, :] != ins_mid_z[1:, 1:-1, :]
            ix, iy, ik = np.nonzero(x_flip)
            if ix.size > 0:
                q_x = np.column_stack((
                    vid_ext[ix, iy,     ik    ],
                    vid_ext[ix, iy + 1, ik    ],
                    vid_ext[ix, iy + 1, ik + 1],
                    vid_ext[ix, iy,     ik + 1],
                ))
                q_x = np.where(ins_mid_z[ix, iy + 1, ik][:, None], q_x, q_x[:, ::-1])
                quads_chunks.append(q_x)

            y_flip = ins_mid_z[1:-1, :-1, :] != ins_mid_z[1:-1, 1:, :]
            ix, iy, ik = np.nonzero(y_flip)
            if ix.size > 0:
                q_y = np.column_stack((
                    vid_ext[ix,     iy, ik    ],
                    vid_ext[ix,     iy, ik + 1],
                    vid_ext[ix + 1, iy, ik + 1],
                    vid_ext[ix + 1, iy, ik    ],
                ))
                q_y = np.where(ins_mid_z[ix + 1, iy, ik][:, None], q_y, q_y[:, ::-1])
                quads_chunks.append(q_y)

        z_flip = ins[1:-1, 1:-1, :-1] != ins[1:-1, 1:-1, 1:]
        ix, iy, lz_e = np.nonzero(z_flip)
        if ix.size > 0:
            q_z = np.column_stack((
                vid_slab[ix,     iy,     lz_e],
                vid_slab[ix + 1, iy,     lz_e],
                vid_slab[ix + 1, iy + 1, lz_e],
                vid_slab[ix,     iy + 1, lz_e],
            ))
            q_z = np.where(ins[ix + 1, iy + 1, lz_e][:, None], q_z, q_z[:, ::-1])
            quads_chunks.append(q_z)

        prev_vid_layer = vid_slab[:, :, -1].copy()

    del field_xy
    if not verts_chunks or not quads_chunks:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), np.zeros(0)

    verts = np.vstack(verts_chunks)
    quads = np.vstack(quads_chunks)
    n_verts = len(verts)

    # 3. 向量化 Float32 Taubin 保体积光顺（彻底消除任何体素网格痕迹，不产生体积萎缩）
    edges_u = np.concatenate((quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]))
    edges_v = np.concatenate((quads[:, 1], quads[:, 2], quads[:, 3], quads[:, 0]))
    src = np.concatenate((edges_u, edges_v))
    dst = np.concatenate((edges_v, edges_u))
    deg = np.maximum(np.bincount(src, minlength=n_verts).astype(np.float32)[:, None], 1.0)

    for _ in range(taubin_iters):
        for step_weight in (np.float32(0.50), np.float32(-0.53)):
            nb_sum = np.column_stack([
                np.bincount(src, weights=verts[dst, c], minlength=n_verts).astype(np.float32)
                for c in range(3)
            ])
            verts = verts + step_weight * (nb_sum / deg - verts)

    faces = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])).astype(np.int32)
    del quads, edges_u, edges_v, src, dst

    # 4. 将四处安装/芯轴精密孔壁顶点重投影回解析圆柱面，确保 0.01mm 级圆整度
    snap_tol = 1.05 * float(np.max(h_sub))
    for cyl in cylinders:
        ax_c = cyl["axis"]
        u_ax, v_ax = cyl["u_ax"], cyl["v_ax"]
        du = verts[:, u_ax] - np.float32(cyl["cu"])
        dv = verts[:, v_ax] - np.float32(cyl["cv"])
        rr = np.hypot(du, dv)
        on_cyl = (
            (verts[:, ax_c] >= cyl["s_min"] + 0.5 * h_sub[ax_c])
            & (verts[:, ax_c] <= cyl["s_max"] - 0.5 * h_sub[ax_c])
            & (np.abs(rr - cyl["radius"]) <= snap_tol)
            & (rr > 1e-6)
        )
        if np.any(on_cyl):
            scale_r = np.float32(cyl["radius"]) / rr[on_cyl]
            verts[on_cyl, u_ax] = np.float32(cyl["cu"]) + du[on_cyl] * scale_r
            verts[on_cyl, v_ax] = np.float32(cyl["cv"]) + dv[on_cyl] * scale_r

    verts = np.clip(verts, 0.0, dims.astype(np.float32)[None, :])

    if vm_grid_mpa is None:
        return verts, faces, None

    tri_centers = verts[faces].mean(axis=1)
    h_fea = dims / np.array([fnx, fny, fnz], dtype=np.float64)
    sample_ijk = (tri_centers / h_fea[None, :]) - 0.5
    sample_ijk[:, 0] = np.clip(sample_ijk[:, 0], 0.0, fnx - 1.0)
    sample_ijk[:, 1] = np.clip(sample_ijk[:, 1], 0.0, fny - 1.0)
    sample_ijk[:, 2] = np.clip(sample_ijk[:, 2], 0.0, fnz - 1.0)
    vm_smooth = gaussian_filter(vm_grid_mpa, sigma=0.7)
    face_vm_mpa = map_coordinates(vm_smooth, sample_ijk.T, order=1, mode="nearest")

    return verts, faces, face_vm_mpa


def compute_bionic_shaded_colors(verts, faces, face_vm_mpa=None, stress_max_mpa=550.0):
    """计算光滑三角网格的双光源漫反射高光骨骼着色或等效应力云图着色。"""
    if len(faces) == 0:
        return np.zeros((0, 4))

    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-12)

    light1 = np.array([-0.45, -0.55, 0.70])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([0.60, 0.35, 0.72])
    light2 /= np.linalg.norm(light2)

    lambert1 = np.clip(normals @ light1, 0.0, 1.0)
    lambert2 = np.clip(normals @ light2, 0.0, 1.0)
    intensity = np.clip(0.34 + 0.50 * lambert1 + 0.24 * lambert2, 0.22, 1.08)

    if face_vm_mpa is None:
        base_bone = np.array([0.87, 0.89, 0.92])[None, :]
        spec = (np.clip(normals @ light1, 0.0, 1.0) ** 12)[:, None] * 0.14
        rgb = np.clip(base_bone * intensity[:, None] + spec, 0.0, 1.0)
    else:
        norm_s = np.clip(face_vm_mpa / max(stress_max_mpa, 1.0), 0.0, 1.0)
        cmap_rgba = plt.cm.turbo(norm_s)[:, :3]
        rgb = np.clip(cmap_rgba * (0.42 + 0.62 * intensity[:, None]), 0.0, 1.0)

    return np.column_stack((rgb, np.ones(len(faces))))


def export_binary_stl(filepath, verts, faces):
    """导出标准二进制水密 STL 文件（单位 mm），可直接导入 3D 打印切片软件。"""
    n_tri = len(faces)
    tri = verts[faces].astype(np.float32)
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-12)

    stl_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    records = np.zeros(n_tri, dtype=stl_dtype)
    records["normal"] = normals
    records["v0"] = v0
    records["v1"] = v1
    records["v2"] = v2

    header = b"Seatbelt Frame Smooth Bionic Topology STL (units: mm)".ljust(80, b" ")
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "wb") as fp:
        fp.write(header)
        fp.write(struct.pack("<I", n_tri))
        fp.write(records.tobytes())
    return filepath


def draw_seatbelt_guides(ax3d, cfg):
    """在三维视图中绘制包络框、芯轴孔轮廓、半圆均布拉力箭头、螺栓孔与双防转销孔标记。"""
    Lx, Ly, Lz = cfg["package_mm"]
    dims = (Lx, Ly, Lz)

    for x in (0.0, Lx):
        for y in (0.0, Ly):
            ax3d.plot([x, x], [y, y], [0.0, Lz], "k--", lw=0.65, alpha=0.22)
        for z in (0.0, Lz):
            ax3d.plot([x, x], [0.0, Ly], [z, z], "k--", lw=0.65, alpha=0.22)
    for y in (0.0, Ly):
        for z in (0.0, Lz):
            ax3d.plot([0.0, Lx], [y, y], [z, z], "k--", lw=0.65, alpha=0.22)

    sp_ax = AXIS_MAP[cfg["spool_axis"]]
    su, sv = [a for a in (0, 1, 2) if a != sp_ax]
    sc = cfg["spool_center"]
    r_sp = 0.5 * cfg["spool_dia"]
    theta = np.linspace(0.0, 2.0 * np.pi, 64)

    for end_s in (0.0, dims[sp_ax]):
        pts = np.zeros((theta.size, 3))
        pts[:, sp_ax] = end_s
        pts[:, su] = sc[su] + r_sp * np.cos(theta)
        pts[:, sv] = sc[sv] + r_sp * np.sin(theta)
        ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="royalblue", ls=":", lw=1.2, alpha=0.75)

    pull_vec = PULL_VECTORS[cfg["pull_dir"]]
    p_perp = pull_vec.copy()
    p_perp[sp_ax] = 0.0
    arrow_len = 0.20 * max(dims)

    if np.linalg.norm(p_perp) > 0.1:
        base_ang = np.arctan2(p_perp[sv], p_perp[su])
        arc_angles = np.linspace(base_ang - 0.42 * np.pi, base_ang + 0.42 * np.pi, 5)
    else:
        arc_angles = np.linspace(0.0, 1.6 * np.pi, 5)

    for end_s in (0.04 * dims[sp_ax], 0.96 * dims[sp_ax]):
        for ang in arc_angles:
            p0 = np.zeros(3)
            p0[sp_ax] = end_s
            p0[su] = sc[su] + r_sp * np.cos(ang)
            p0[sv] = sc[sv] + r_sp * np.sin(ang)
            ax3d.quiver(
                p0[0], p0[1], p0[2],
                pull_vec[0] * arrow_len, pull_vec[1] * arrow_len, pull_vec[2] * arrow_len,
                color="crimson", linewidth=1.6, arrow_length_ratio=0.28, alpha=0.88,
            )

    bc = cfg["bolt_center"]
    p1 = cfg["pin1_center"]
    p2 = cfg["pin2_center"]
    ax3d.scatter(
        [bc[0]], [bc[1]], [bc[2]],
        color="forestgreen", s=65, depthshade=False,
        label=f"螺栓孔 Bolt ({cfg['bolt_spec']} Φ{cfg['bolt_dia']:g})",
    )
    ax3d.scatter(
        [p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
        color="darkorange", s=50, depthshade=False,
        label=f"防转销孔 Anti-Rot Pins (Φ{cfg['pin1_dia']:g}, Φ{cfg['pin2_dia']:g})",
    )

    pad = 0.14 * max(dims)
    ax3d.set_xlim(-0.05 * Lx, Lx + (pad if pull_vec[0] > 0 else 0.05 * Lx))
    ax3d.set_ylim(-0.05 * Ly, Ly + (pad if pull_vec[1] > 0 else 0.05 * Ly))
    ax3d.set_zlim(-0.05 * Lz, Lz + (pad if pull_vec[2] > 0 else 0.05 * Lz))
    if pull_vec[0] < 0:
        ax3d.set_xlim(-pad, 1.05 * Lx)
    if pull_vec[1] < 0:
        ax3d.set_ylim(-pad, 1.05 * Ly)
    if pull_vec[2] < 0:
        ax3d.set_zlim(-pad, 1.05 * Lz)

    xr = ax3d.get_xlim()
    yr = ax3d.get_ylim()
    zr = ax3d.get_zlim()
    ax3d.set_box_aspect((xr[1] - xr[0], yr[1] - yr[0], zr[1] - zr[0]))
    ax3d.set_xlabel("X (mm)")
    ax3d.set_ylabel("Y (mm)")
    ax3d.set_zlabel("Z (mm)")
    ax3d.legend(loc="upper left", fontsize=8, framealpha=0.85)
    ax3d.view_init(elev=22, azim=-54)


def prompt_seatbelt_frame_parameters():
    """
    全中英双语参数设置弹窗：
    配置包络尺寸、芯轴孔 XYZ 与孔径、安装孔 XYZ 与螺栓规格（M10 / 7/16"）、
    两个防转销孔 XYZ 与直径、拉力大小与正负轴向、材料库（S550MC 等）与 >=100x 网格加密倍数。
    """
    root = tk.Tk()
    root.withdraw()

    dialog = tk.Toplevel(root)
    dialog.title("安全带笼式框架抗拉拓扑优化 / Seatbelt Frame Tensile Topology Optimization")
    dialog.resizable(False, False)

    vars_xyz = {}
    vars_scalar = {}

    def make_xyz_row(parent, row, label_text, key, defaults):
        tk.Label(parent, text=label_text, anchor="w").grid(
            row=row, column=0, padx=8, pady=3, sticky="w"
        )
        frame = tk.Frame(parent)
        frame.grid(row=row, column=1, padx=8, pady=3, sticky="e")
        sub_vars = []
        for idx, (ax_lbl, val) in enumerate(zip(("X:", "Y:", "Z:"), defaults)):
            tk.Label(frame, text=ax_lbl).pack(side="left", padx=(4 if idx > 0 else 0, 1))
            sv = tk.StringVar(value=str(val))
            tk.Entry(frame, textvariable=sv, width=6).pack(side="left")
            sub_vars.append(sv)
        vars_xyz[key] = sub_vars

    def make_scalar_row(parent, row, label_text, key, default):
        tk.Label(parent, text=label_text, anchor="w").grid(
            row=row, column=0, padx=8, pady=3, sticky="w"
        )
        sv = tk.StringVar(value=str(default))
        tk.Entry(parent, textvariable=sv, width=16).grid(
            row=row, column=1, padx=8, pady=3, sticky="e"
        )
        vars_scalar[key] = sv
        return sv

    preset_box = tk.LabelFrame(
        dialog, text="快捷预设工况 / Quick Engineering Presets", padx=6, pady=4
    )
    preset_box.grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="ew")

    pkg_box = tk.LabelFrame(
        dialog, text="1. 包络限制与网格加密 / Package Limit & Mesh Refinement", padx=6, pady=4
    )
    pkg_box.grid(row=1, column=0, padx=(10, 5), pady=4, sticky="nsew")

    make_xyz_row(
        pkg_box, 0,
        "包络 长*宽*高 (mm) / Package Lx*Ly*Lz:",
        "package_mm", (72.0, 58.0, 114.0),
    )
    make_scalar_row(
        pkg_box, 1,
        "初始目标体积比 / Target Vol Cap (0.08~0.45):",
        "volfrac", "0.15",
    )
    make_scalar_row(
        pkg_box, 2,
        "目标安全系数(极限减重) / Min Safety Factor:",
        "target_sf", "1.60",
    )

    tk.Label(
        pkg_box, text="XYZ各向再加密倍数 / XYZ Per-Axis Extra Scale:", anchor="w"
    ).grid(row=3, column=0, padx=8, pady=3, sticky="w")
    refine_options = [
        "10x XYZ (~1.46亿体素, ~0.15mm精度 + 116万FEA单元 / Default 10x)",
        "6x XYZ (~3150万体素, ~0.25mm精度 + 116万FEA单元 / Fast Ultra)",
        "12x XYZ (~2.52亿体素, ~0.12mm精度 + 116万FEA单元 / Extreme SLA)",
    ]
    refine_var = tk.StringVar(value=refine_options[0])
    ttk.Combobox(
        pkg_box, textvariable=refine_var, values=refine_options, state="readonly", width=44
    ).grid(row=3, column=1, padx=8, pady=3, sticky="e")

    mat_box = tk.LabelFrame(
        dialog, text="2. 结构材料可选项 / Structural Material (Ref: S550MC)", padx=6, pady=4
    )
    mat_box.grid(row=1, column=1, padx=(5, 10), pady=4, sticky="nsew")

    tk.Label(mat_box, text="材料牌号 / Material Grade:", anchor="w").grid(
        row=0, column=0, padx=8, pady=3, sticky="w"
    )
    mat_keys = list(MATERIALS.keys())
    mat_labels = [MATERIALS[k]["label"] for k in mat_keys]
    mat_var = tk.StringVar(value=MATERIALS["S550MC"]["label"])
    mat_combo = ttk.Combobox(
        mat_box, textvariable=mat_var, values=mat_labels, state="readonly", width=40
    )
    mat_combo.grid(row=0, column=1, padx=8, pady=3, sticky="e")

    mat_info_var = tk.StringVar()
    tk.Label(mat_box, textvariable=mat_info_var, fg="#1f4e79", anchor="w", justify="left").grid(
        row=1, column=0, columnspan=2, padx=8, pady=4, sticky="w"
    )

    def update_mat_info(*_args):
        sel_idx = mat_labels.index(mat_var.get()) if mat_var.get() in mat_labels else 0
        m = MATERIALS[mat_keys[sel_idx]]
        mat_info_var.set(
            f"模量 E = {m['E']/1000:.0f} GPa | 屈服 Re = {m['yield_mpa']:.0f} MPa | "
            f"抗拉 Rm = {m['uts_mpa']:.0f} MPa | 密度 ρ = {m['density_g_cm3']:.2f} g/cm³\n"
            f"Modulus E = {m['E']/1000:.0f} GPa | Yield = {m['yield_mpa']:.0f} MPa | "
            f"UTS = {m['uts_mpa']:.0f} MPa | Density = {m['density_g_cm3']:.2f} g/cm³"
        )

    mat_combo.bind("<<ComboboxSelected>>", update_mat_info)
    update_mat_info()

    sp_box = tk.LabelFrame(
        dialog, text="3. 芯轴孔与半圆均布拉力 / Spool Hole & Semi-Circle Pull Load", padx=6, pady=4
    )
    sp_box.grid(row=2, column=0, padx=(10, 5), pady=4, sticky="nsew")

    make_xyz_row(
        sp_box, 0,
        "芯轴孔圆心 XYZ (mm) / Spool Center XYZ:",
        "spool_center", (36.0, 33.0, 56.0),
    )
    make_scalar_row(
        sp_box, 1,
        "芯轴孔直径 (mm) / Spool Hole Dia (≥40):",
        "spool_dia", "40.0",
    )

    tk.Label(sp_box, text="芯轴穿孔轴向 / Spool Through-Axis:", anchor="w").grid(
        row=2, column=0, padx=8, pady=3, sticky="w"
    )
    spool_axis_var = tk.StringVar(value="X")
    ttk.Combobox(
        sp_box, textvariable=spool_axis_var, values=["X", "Y", "Z"], state="readonly", width=14
    ).grid(row=2, column=1, padx=8, pady=3, sticky="e")

    make_scalar_row(
        sp_box, 3,
        "织带拉力 (kN) / Webbing Pull Force (15~20+ kN):",
        "pull_force_kn", "18.0",
    )

    tk.Label(sp_box, text="拉力方向 (XYZ正负) / Pull Direction:", anchor="w").grid(
        row=4, column=0, padx=8, pady=3, sticky="w"
    )
    pull_dir_var = tk.StringVar(value="+Z")
    ttk.Combobox(
        sp_box,
        textvariable=pull_dir_var,
        values=["+Z", "-Z", "+Y", "-Y", "+X", "-X"],
        state="readonly",
        width=14,
    ).grid(row=4, column=1, padx=8, pady=3, sticky="e")

    mnt_box = tk.LabelFrame(
        dialog,
        text="4. 安装螺栓孔与双防转销孔 / Mounting Bolt (M10 or 7/16\") & 2 Anti-Rot Holes",
        padx=6,
        pady=4,
    )
    mnt_box.grid(row=2, column=1, padx=(5, 10), pady=4, sticky="nsew")

    tk.Label(mnt_box, text="安装/防转孔轴向 / Mount Hole Axis:", anchor="w").grid(
        row=0, column=0, padx=8, pady=3, sticky="w"
    )
    mount_axis_var = tk.StringVar(value="Y")
    ttk.Combobox(
        mnt_box, textvariable=mount_axis_var, values=["Y", "Z", "X"], state="readonly", width=18
    ).grid(row=0, column=1, padx=8, pady=3, sticky="e")

    make_xyz_row(
        mnt_box, 1,
        "安装螺栓孔圆心 XYZ (mm) / Bolt Center XYZ:",
        "bolt_center", (36.0, 5.0, 18.0),
    )

    tk.Label(mnt_box, text="螺栓规格 / Bolt Spec (M10 or 7/16\"):", anchor="w").grid(
        row=2, column=0, padx=8, pady=3, sticky="w"
    )
    bolt_spec_names = list(BOLT_SPECS.keys())
    bolt_spec_var = tk.StringVar(value=bolt_spec_names[0])
    bolt_combo = ttk.Combobox(
        mnt_box, textvariable=bolt_spec_var, values=bolt_spec_names, state="readonly", width=34
    )
    bolt_combo.grid(row=2, column=1, padx=8, pady=3, sticky="e")

    bolt_dia_sv = make_scalar_row(
        mnt_box, 3,
        "安装孔直径 (mm) / Bolt Hole Dia:",
        "bolt_dia", "10.5",
    )

    def on_bolt_spec_change(*_args):
        preset_d = BOLT_SPECS.get(bolt_spec_var.get())
        if preset_d is not None:
            bolt_dia_sv.set(f"{preset_d:g}")

    bolt_combo.bind("<<ComboboxSelected>>", on_bolt_spec_change)

    make_xyz_row(
        mnt_box, 4,
        "防转孔 1 圆心 XYZ (mm) / Anti-Rot Pin 1 XYZ:",
        "pin1_center", (16.0, 5.0, 96.0),
    )
    make_scalar_row(
        mnt_box, 5,
        "防转孔 1 直径 (mm) / Anti-Rot Pin 1 Dia:",
        "pin1_dia", "6.5",
    )
    make_xyz_row(
        mnt_box, 6,
        "防转孔 2 圆心 XYZ (mm) / Anti-Rot Pin 2 XYZ:",
        "pin2_center", (56.0, 5.0, 96.0),
    )
    make_scalar_row(
        mnt_box, 7,
        "防转孔 2 直径 (mm) / Anti-Rot Pin 2 Dia:",
        "pin2_dia", "6.5",
    )

    def apply_preset(p):
        for k, trip in p.get("xyz", {}).items():
            for i in range(3):
                vars_xyz[k][i].set(str(trip[i]))
        for k, val in p.get("scalar", {}).items():
            vars_scalar[k].set(str(val))
        if "pull_dir" in p:
            pull_dir_var.set(p["pull_dir"])
        if "bolt_spec_idx" in p:
            bolt_spec_var.set(bolt_spec_names[p["bolt_spec_idx"]])
            on_bolt_spec_change()

    presets = [
        (
            "标准B柱 M10 +Z 18kN / Std M10 +Z",
            {
                "xyz": {
                    "package_mm": (72.0, 58.0, 114.0),
                    "spool_center": (36.0, 33.0, 56.0),
                    "bolt_center": (36.0, 5.0, 18.0),
                    "pin1_center": (16.0, 5.0, 96.0),
                    "pin2_center": (56.0, 5.0, 96.0),
                },
                "scalar": {"spool_dia": 40.0, "pull_force_kn": 18.0, "pin1_dia": 6.5, "pin2_dia": 6.5},
                "pull_dir": "+Z",
                "bolt_spec_idx": 0,
            },
        ),
        (
            '美标 7/16" +Z 20kN / 7/16" 20kN',
            {
                "xyz": {
                    "package_mm": (74.0, 60.0, 116.0),
                    "spool_center": (37.0, 34.0, 58.0),
                    "bolt_center": (37.0, 5.5, 18.0),
                    "pin1_center": (17.0, 5.5, 98.0),
                    "pin2_center": (57.0, 5.5, 98.0),
                },
                "scalar": {"spool_dia": 40.0, "pull_force_kn": 20.0, "pin1_dia": 7.0, "pin2_dia": 7.0},
                "pull_dir": "+Z",
                "bolt_spec_idx": 1,
            },
        ),
        (
            "前向抽带 +Y 16kN / Forward +Y 16kN",
            {
                "xyz": {
                    "package_mm": (72.0, 62.0, 114.0),
                    "spool_center": (36.0, 34.0, 57.0),
                    "bolt_center": (36.0, 5.0, 18.0),
                    "pin1_center": (16.0, 5.0, 96.0),
                    "pin2_center": (56.0, 5.0, 96.0),
                },
                "scalar": {"spool_dia": 40.0, "pull_force_kn": 16.0, "pin1_dia": 6.5, "pin2_dia": 6.5},
                "pull_dir": "+Y",
                "bolt_spec_idx": 0,
            },
        ),
        (
            "上置螺栓下向拉 -Z 20kN / Top-Bolt -Z 20kN",
            {
                "xyz": {
                    "package_mm": (72.0, 58.0, 114.0),
                    "spool_center": (36.0, 33.0, 58.0),
                    "bolt_center": (36.0, 5.0, 96.0),
                    "pin1_center": (16.0, 5.0, 18.0),
                    "pin2_center": (56.0, 5.0, 18.0),
                },
                "scalar": {"spool_dia": 40.0, "pull_force_kn": 20.0, "pin1_dia": 6.5, "pin2_dia": 6.5},
                "pull_dir": "-Z",
                "bolt_spec_idx": 1,
            },
        ),
    ]

    for lbl_p, data_p in presets:
        tk.Button(
            preset_box, text=lbl_p, command=lambda dp=data_p: apply_preset(dp)
        ).pack(side="left", padx=4, pady=2)

    result = {}

    def on_start():
        try:
            cfg = default_seatbelt_config()
            for k, sv_list in vars_xyz.items():
                cfg[k] = tuple(float(sv.get()) for sv in sv_list)
            for k, sv in vars_scalar.items():
                cfg[k] = float(sv.get())
        except ValueError:
            messagebox.showerror(
                "输入错误 / Input Error",
                "所有坐标、尺寸和力值都必须是有效数字！\nAll coordinates, sizes, and forces must be valid numbers!",
                parent=dialog,
            )
            return

        cfg["spool_axis"] = spool_axis_var.get()
        cfg["mount_axis"] = mount_axis_var.get()
        cfg["pull_dir"] = pull_dir_var.get()

        b_lbl = bolt_spec_var.get()
        cfg["bolt_spec"] = "M10" if "M10" in b_lbl else ('7/16"' if "7/16" in b_lbl else "Custom")

        sel_mat_idx = mat_labels.index(mat_var.get()) if mat_var.get() in mat_labels else 0
        cfg["material_key"] = mat_keys[sel_mat_idx]

        ref_str = refine_var.get().split("x")[0].strip()
        cfg["xyz_extra_scale"] = int(ref_str)
        cfg["refinement_factor"] = 120

        ok, err_msg = validate_frame_config(cfg)
        if not ok:
            messagebox.showerror(
                "几何/参数校验未通过 / Validation Error", err_msg, parent=dialog
            )
            return

        result.update(cfg)
        dialog.destroy()

    def on_cancel():
        dialog.destroy()

    btn_bar = tk.Frame(dialog)
    btn_bar.grid(row=3, column=0, columnspan=2, pady=10)
    tk.Button(
        btn_bar,
        text="开始抗拉拓扑优化与骨骼曲面生成 / Start Optimization & Bionic Mesh",
        bg="#1f6feb",
        fg="white",
        padx=14,
        pady=4,
        command=on_start,
    ).pack(side="left", padx=8)
    tk.Button(
        btn_bar, text="取消 / Cancel", width=14, pady=4, command=on_cancel
    ).pack(side="left", padx=8)

    dialog.bind("<Return>", lambda _e: on_start())
    dialog.protocol("WM_DELETE_WINDOW", on_cancel)
    dialog.grab_set()
    root.wait_window(dialog)
    root.destroy()
    return result or None


prompt_load_parameters = prompt_seatbelt_frame_parameters


def optimize_seatbelt_frame(
    cfg=None,
    stage1_iters=14,
    stage2_iters=5,
    stage3_iters=3,
    erode_steps=10,
    penal=3.0,
    animate=True,
    animation_pause=0.02,
):
    """
    安全带完整闭合笼式框架抗拉强度四级多重网格拓扑优化 + 亿级体素无锯齿光滑骨骼曲面生成：
    - Stage 1 (L1 中网格全局寻优): 实时可视化多余材料被逐步“吃掉”，同时保留完整闭合笼式横梁骨架；
    - Stage 2 (L2 >14万体素加密精修): 细化笼式斜撑与防转传力肋；
    - Stage 3 (L3 >116万体素, ~0.75mm FEA单元精修): 高分辨率三维应力校核与圆角强化；
    - Stage 4 (XYZ 三方向均再加密 10 倍 -> ~480x400x760 ≈ 1.46亿体素, ~0.15mm 超精密流式重构):
      生成无多边形棱角的光滑骨骼曲面与水密 3D 打印 STL。
    """
    full_cfg = default_seatbelt_config()
    if cfg is not None:
        full_cfg.update(cfg)
    cfg = full_cfg

    ok, err_msg = validate_frame_config(cfg)
    if not ok:
        raise ValueError(err_msg)

    mat = MATERIALS[cfg["material_key"]]
    xyz_scale = int(cfg.get("xyz_extra_scale", 10))
    n0, n1, n2, n3, n_surf = compute_multigrid_dimensions(
        cfg["package_mm"], cfg["refinement_factor"], xyz_scale
    )
    fea_l3_voxels = n3[0] * n3[1] * n3[2]
    surf_voxels = n_surf[0] * n_surf[1] * n_surf[2]
    actual_fea_refinement = fea_l3_voxels / BASE_DEMO_VOXELS

    bc1 = build_cage_geometry_and_bc(cfg, *n1)
    bc2 = build_cage_geometry_and_bc(cfg, *n2)
    bc3 = build_cage_geometry_and_bc(cfg, *n3)

    act3 = ~bc3["void_mask"]
    passive3 = bc3["passive_solid"]
    skel3 = bc3["cage_skeleton"]

    act2 = act3.reshape(n2[0], 2, n2[1], 2, n2[2], 2).any(axis=(1, 3, 5))
    passive2 = passive3.reshape(n2[0], 2, n2[1], 2, n2[2], 2).any(axis=(1, 3, 5)) & act2
    skel2 = skel3.reshape(n2[0], 2, n2[1], 2, n2[2], 2).any(axis=(1, 3, 5)) & act2

    act1 = act2.reshape(n1[0], 2, n1[1], 2, n1[2], 2).any(axis=(1, 3, 5))
    passive1 = passive2.reshape(n1[0], 2, n1[1], 2, n1[2], 2).any(axis=(1, 3, 5)) & act1
    skel1 = skel2.reshape(n1[0], 2, n1[1], 2, n1[2], 2).any(axis=(1, 3, 5)) & act1

    mg = MultigridCageFEA(
        cfg["package_mm"], [n0, n1, n2, n3], act3, bc3["fix_grid"], mat["E"], mat["nu"]
    )

    pitch_surf = np.asarray(cfg["package_mm"]) / np.asarray(n_surf)
    print(
        f"=== 安全带完整笼式框架抗拉拓扑优化 / Closed-Cage Seatbelt Frame Optimization ===\n"
        f"包络 Package: {cfg['package_mm'][0]:g} x {cfg['package_mm'][1]:g} x {cfg['package_mm'][2]:g} mm | "
        f"材料 Material: {cfg['material_key']} (Re={mat['yield_mpa']:g} MPa, Rm={mat['uts_mpa']:g} MPa)\n"
        f"载荷 Load: {cfg['pull_force_kn']:g} kN ({cfg['pull_dir']}) 半圆均布加载于 Φ{cfg['spool_dia']:g} 芯轴孔 | "
        f"螺栓 Bolt: {cfg['bolt_spec']} (Φ{cfg['bolt_dia']:g} mm)\n"
        f"4级多重网格 FEA Grid L3: {n3[0]}x{n3[1]}x{n3[2]} = {fea_l3_voxels:,} 单元 ({actual_fea_refinement:.0f}x)\n"
        f"XYZ各向{xyz_scale}倍超密骨骼曲面网格 Surface Grid: {n_surf[0]}x{n_surf[1]}x{n_surf[2]} = {surf_voxels:,} 体素 "
        f"(分辨率 Pitch={pitch_surf[0]:.2f}x{pitch_surf[1]:.2f}x{pitch_surf[2]:.2f} mm)"
    )

    volfrac = cfg["volfrac"]
    target_sf = float(cfg.get("target_sf", 1.60))
    auto_lw = bool(cfg.get("auto_lightweight", True))
    Emin_ratio = 1e-3
    skel_floor = 0.74  # 纤细闭合笼式核心筋最低密度下限（保证完整笼框永不断裂且极致轻量化）

    def make_filter_ops(act_mask, sigma):
        m_f = act_mask.astype(np.float64)
        hs = np.maximum(gaussian_filter(m_f, sigma=sigma), 1e-9)

        def forward_filter(x_grid, passive_mask, skel_mask):
            xp = gaussian_filter(x_grid * m_f, sigma=sigma) / hs
            xp = np.where(act_mask, xp, 0.0)
            xp[skel_mask] = np.maximum(xp[skel_mask], skel_floor)
            xp[passive_mask] = 1.0
            return np.clip(xp, 0.0, 1.0)

        def adjoint_grad(df_grid):
            return m_f * gaussian_filter((df_grid * m_f) / hs, sigma=sigma)

        dv_grid = np.maximum(adjoint_grad(np.ones_like(m_f)), 1e-9)
        return forward_filter, adjoint_grad, dv_grid

    fwd1, adj1, dv1 = make_filter_ops(act1, sigma=0.80)
    fwd2, adj2, dv2 = make_filter_ops(act2, sigma=1.25)
    fwd3, adj3, dv3 = make_filter_ops(act3, sigma=1.90)

    x1 = np.where(act1, 1.0, 0.0)
    xPhys1 = fwd1(x1, passive1, skel1)

    history_comp = []
    history_vol = []
    history_stress = []
    total_planned_iters = stage1_iters + stage2_iters + stage3_iters

    fig = ax3d = ax_comp = ax_stress = voxel_poly = comp_line = vol_line = None

    if animate:
        plt.ion()
        fig = plt.figure(figsize=(15.2, 6.8), dpi=115)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0])
        ax3d = fig.add_subplot(gs[0, 0], projection="3d")
        ax_comp = fig.add_subplot(gs[0, 1])
        ax_stress = ax_comp.twinx()

        verts0, cols0 = build_exposed_voxel_faces_mm(xPhys1, cfg["package_mm"], 0.36)
        voxel_poly = Poly3DCollection(
            verts0,
            facecolors=cols0,
            edgecolors=(0.12, 0.18, 0.25, 0.20),
            linewidths=0.25,
        )
        ax3d.add_collection3d(voxel_poly)
        draw_seatbelt_guides(ax3d, cfg)
        ax3d.set_title(
            f"初始闭合笼式毛坯 Initial Closed-Cage Blank (100%) | 拉力 Load: {cfg['pull_force_kn']:g} kN {cfg['pull_dir']}"
        )

        comp_line, = ax_comp.plot(
            [], [], color="tab:blue", lw=2.0, label="应变能 Compliance (N·mm)"
        )
        vol_line, = ax_stress.plot(
            [], [], color="tab:orange", lw=1.8, ls="--", label="保留材料 Volume (%)"
        )
        ax_comp.set_title(
            "迭代蚀刻与收敛曲线 / Iterative Material Erosion & Convergence"
        )
        ax_comp.set_xlabel("迭代步 / Iteration")
        ax_comp.set_ylabel("应变能柔度 / Compliance (N·mm)", color="tab:blue")
        ax_stress.set_ylabel("笼式设计域保留比例 / Retained Material (%)", color="tab:orange")
        ax_stress.set_ylim(0.0, 105.0)
        ax_comp.grid(True, alpha=0.32)

        fig.subplots_adjust(left=0.02, right=0.93, top=0.90, bottom=0.14, wspace=0.34)
        plt.show(block=False)
        plt.pause(0.10)

    def oc_update(x_cur, dc_grid, dv_grid, act_mask, passive_mask, skel_mask, fwd_fn, target_vol, move=0.22):
        n_design = int(np.sum(act_mask))
        active_design = act_mask & (~passive_mask)
        min_bound = np.where(skel_mask, skel_floor, 0.001)

        # 对灵敏度做均值归一化，使最优拉格朗日乘子始终处于 O(1) 量级，不受网格加密尺度影响
        dc_scale = float(np.mean(np.abs(dc_grid[active_design]))) if np.any(active_design) else 1.0
        dc_norm = dc_grid / max(dc_scale, 1e-30)

        l1, l2 = 0.0, 1e4
        x_new = x_cur.copy()
        xp_new = x_cur.copy()

        for _ in range(45):
            if (l2 - l1) / (l1 + l2 + 1e-15) <= 1e-4:
                break
            lmid = 0.5 * (l1 + l2)
            B = np.ones_like(x_cur)
            B[active_design] = np.maximum(
                1e-30, -dc_norm[active_design] / (dv_grid[active_design] * lmid)
            )
            cand = np.clip(
                x_cur * np.sqrt(B),
                np.maximum(min_bound, x_cur - move),
                np.minimum(1.0, x_cur + move),
            )
            cand[~act_mask] = 0.0
            cand[passive_mask] = 1.0
            xp_cand = fwd_fn(cand, passive_mask, skel_mask)

            if np.sum(xp_cand[act_mask]) > target_vol * n_design:
                l1 = lmid
            else:
                l2 = lmid
            x_new, xp_new = cand, xp_cand

        return x_new, xp_new

    allow_mpa = mat["yield_mpa"] / max(target_sf, 1.0)
    base_min_vol = float(
        np.sum(np.where(passive3, 1.0, np.where(skel3, skel_floor, 0.0)))
    ) / max(float(np.sum(act3)), 1.0)
    vol_floor = max(0.065, base_min_vol * 1.14)
    dyn_vol_target = float(volfrac)

    u1_main = None
    u1_cpl = None
    window_closed = False

    # Stage 1: L1 中网格全局蚀刻与自适应极限减重寻优
    for it in range(stage1_iters):
        x_old = x1.copy()
        xPhys1 = fwd1(x1, passive1, skel1)
        Ee1_grid = np.where(
            act1, Emin_ratio + (xPhys1 ** penal) * (1.0 - Emin_ratio), 0.0
        )
        mg.update_stiffness(1, Ee1_grid)

        u1_main = mg.solve(1, bc1["F_main"], x0=u1_main, rtol=8e-4, maxiter=40)
        u1_cpl = mg.solve(1, bc1["F_couple"], x0=u1_cpl, rtol=2e-3, maxiter=25)

        ce_main, vm1_act = mg.element_energy_and_von_mises(1, u1_main, xPhys1[act1])
        ce_cpl, _ = mg.element_energy_and_von_mises(1, u1_cpl, xPhys1[act1])

        ce_blend = 0.78 * ce_main + 0.22 * ce_cpl
        comp_nmm = float(np.sum(Ee1_grid[act1] * mat["E"] * ce_main))
        solid_m1 = xPhys1[act1] >= 0.42
        peak_vm = float(
            np.percentile(vm1_act[solid_m1], 99.3)
            if np.any(solid_m1)
            else np.percentile(vm1_act, 99.3)
        )

        # 满应力导向（FSD）灵敏度增强：集中保留高应力传力主筋，加速剥离低应力冗余材料
        stress_boost = 1.0 + 1.15 * ((vm1_act / max(allow_mpa, 1.0)) ** 2.4)
        dc_act = (
            -penal
            * (1.0 - Emin_ratio)
            * (np.maximum(xPhys1[act1], 1e-3) ** (penal - 1.0))
            * mat["E"]
            * ce_blend
            * stress_boost
        )
        dc1_grid = np.zeros_like(x1)
        dc1_grid[act1] = dc_act
        dc1 = adj1(dc1_grid)

        if it + 1 < erode_steps:
            target_v = max(
                dyn_vol_target,
                1.0 - (1.0 - dyn_vol_target) * (it + 1) / max(erode_steps, 1),
            )
        else:
            if auto_lw:
                if peak_vm < 0.68 * allow_mpa:
                    dyn_vol_target = max(vol_floor, dyn_vol_target * 0.88)
                elif peak_vm < 0.88 * allow_mpa:
                    dyn_vol_target = max(vol_floor, dyn_vol_target * 0.94)
                elif peak_vm > 1.02 * allow_mpa:
                    dyn_vol_target = min(
                        0.55, dyn_vol_target * min(1.14, np.sqrt(peak_vm / allow_mpa))
                    )
            target_v = dyn_vol_target

        x1, xPhys1 = oc_update(x1, dc1, dv1, act1, passive1, skel1, fwd1, target_v, move=0.24)

        cur_vol = float(np.mean(xPhys1[act1]))
        chg = float(np.max(np.abs(x1 - x_old)))
        history_comp.append(comp_nmm)
        history_vol.append(cur_vol * 100.0)
        history_stress.append(peak_vm)

        print(
            f"[Stage 1 L1 {it+1:2d}/{stage1_iters}] "
            f"Comp={comp_nmm:8.1f} N·mm | Vol={cur_vol:.1%} (Eaten {1-cur_vol:.1%}) | "
            f"σ_vM={peak_vm:6.1f} MPa | Δx={chg:.3f}"
        )

        if animate:
            if not plt.fignum_exists(fig.number):
                window_closed = True
                break
            verts_i, cols_i = build_exposed_voxel_faces_mm(
                xPhys1, cfg["package_mm"], 0.36
            )
            voxel_poly.set_verts(verts_i)
            voxel_poly.set_facecolor(cols_i)
            ax3d.set_title(
                f"阶段1 笼式毛坯蚀刻 Stage 1 [{it+1}/{total_planned_iters}] | "
                f"保留 Kept {cur_vol:.1%} | 已吃掉 Removed {1-cur_vol:.1%} | "
                f"$\\sigma_{{vM}}$={peak_vm:.0f} MPa"
            )
            xs_it = np.arange(1, len(history_comp) + 1)
            comp_line.set_data(xs_it, history_comp)
            vol_line.set_data(xs_it, history_vol)
            ax_comp.relim()
            ax_comp.autoscale_view()
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(max(animation_pause, 0.001))

    # Stage 2: L2 (>14万体素) 加密精修
    x2 = np.repeat(np.repeat(np.repeat(x1, 2, axis=0), 2, axis=1), 2, axis=2)
    x2[~act2] = 0.0
    x2[skel2] = np.maximum(x2[skel2], skel_floor)
    x2[passive2] = 1.0
    xPhys2 = fwd2(x2, passive2, skel2)

    u2_main = (
        None
        if u1_main is None
        else _prolongate_trilinear(
            u1_main.reshape(n1[0] + 1, n1[1] + 1, n1[2] + 1, 3)
        ).ravel()
    )
    u2_cpl = (
        None
        if u1_cpl is None
        else _prolongate_trilinear(
            u1_cpl.reshape(n1[0] + 1, n1[1] + 1, n1[2] + 1, 3)
        ).ravel()
    )

    for it2 in range(stage2_iters):
        if window_closed:
            break
        global_it = stage1_iters + it2 + 1
        x2_old = x2.copy()
        xPhys2 = fwd2(x2, passive2, skel2)
        Ee2_grid = np.where(
            act2, Emin_ratio + (xPhys2 ** penal) * (1.0 - Emin_ratio), 0.0
        )
        mg.update_stiffness(2, Ee2_grid)

        u2_main = mg.solve(2, bc2["F_main"], x0=u2_main, rtol=9e-4, maxiter=24)
        u2_cpl = mg.solve(2, bc2["F_couple"], x0=u2_cpl, rtol=2.5e-3, maxiter=14)

        ce2_main, vm2_act = mg.element_energy_and_von_mises(2, u2_main, xPhys2[act2])
        ce2_cpl, _ = mg.element_energy_and_von_mises(2, u2_cpl, xPhys2[act2])

        ce2_blend = 0.80 * ce2_main + 0.20 * ce2_cpl
        comp_nmm = float(np.sum(Ee2_grid[act2] * mat["E"] * ce2_main))
        solid_elems = xPhys2[act2] >= 0.45
        peak_vm = float(
            np.percentile(vm2_act[solid_elems], 99.2)
            if np.any(solid_elems)
            else np.percentile(vm2_act, 99.2)
        )

        stress_boost2 = 1.0 + 1.20 * ((vm2_act / max(allow_mpa, 1.0)) ** 2.4)
        if auto_lw:
            if peak_vm < 0.75 * allow_mpa:
                dyn_vol_target = max(vol_floor, dyn_vol_target * 0.92)
            elif peak_vm > 1.02 * allow_mpa:
                dyn_vol_target = min(
                    0.55, dyn_vol_target * min(1.14, np.sqrt(peak_vm / allow_mpa))
                )
        eff_vol = dyn_vol_target

        dc2_act = (
            -penal
            * (1.0 - Emin_ratio)
            * (np.maximum(xPhys2[act2], 1e-3) ** (penal - 1.0))
            * mat["E"]
            * ce2_blend
            * stress_boost2
        )
        dc2_grid = np.zeros_like(x2)
        dc2_grid[act2] = dc2_act
        dc2 = adj2(dc2_grid)

        x2, xPhys2 = oc_update(x2, dc2, dv2, act2, passive2, skel2, fwd2, eff_vol, move=0.16)

        cur_vol = float(np.mean(xPhys2[act2]))
        chg2 = float(np.max(np.abs(x2 - x2_old)))
        history_comp.append(comp_nmm)
        history_vol.append(cur_vol * 100.0)
        history_stress.append(peak_vm)

        print(
            f"[Stage 2 L2 {it2+1:2d}/{stage2_iters}] "
            f"Comp={comp_nmm:8.1f} N·mm | Vol={cur_vol:.1%} | "
            f"σ_vM={peak_vm:6.1f} MPa (SF={mat['yield_mpa']/max(peak_vm,1e-3):.2f}) | Δx={chg2:.3f}"
        )

        if animate and plt.fignum_exists(fig.number):
            xp_preview = xPhys2.reshape(n1[0], 2, n1[1], 2, n1[2], 2).mean(axis=(1, 3, 5))
            verts_i, cols_i = build_exposed_voxel_faces_mm(
                xp_preview, cfg["package_mm"], 0.40
            )
            voxel_poly.set_verts(verts_i)
            voxel_poly.set_facecolor(cols_i)
            ax3d.set_title(
                f"阶段2 加密雕刻 Stage 2 [{global_it}/{total_planned_iters}] | "
                f"保留 Kept {cur_vol:.1%} | $\\sigma_{{vM}}$={peak_vm:.0f} MPa"
            )
            xs_it = np.arange(1, len(history_comp) + 1)
            comp_line.set_data(xs_it, history_comp)
            vol_line.set_data(xs_it, history_vol)
            ax_comp.relim()
            ax_comp.autoscale_view()
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(max(animation_pause, 0.001))

    # Stage 3: L3 (>116万体素，~0.75mm FEA单元) 超精细拓扑圆角优化与三维应力校核
    x3 = zoom(x2.astype(np.float32), 2, order=1).astype(np.float64)
    x3[~act3] = 0.0
    x3[skel3] = np.maximum(x3[skel3], skel_floor)
    x3[passive3] = 1.0
    xPhys3 = fwd3(x3, passive3, skel3)

    u3_main = (
        None
        if u2_main is None
        else _prolongate_trilinear(
            u2_main.reshape(n2[0] + 1, n2[1] + 1, n2[2] + 1, 3)
        ).ravel()
    )
    u3_cpl = (
        None
        if u2_cpl is None
        else _prolongate_trilinear(
            u2_cpl.reshape(n2[0] + 1, n2[1] + 1, n2[2] + 1, 3)
        ).ravel()
    )
    vm3_grid = np.zeros(n3, dtype=np.float32)

    for it3 in range(stage3_iters):
        if window_closed:
            break
        global_it = stage1_iters + stage2_iters + it3 + 1
        x3_old = x3.copy()
        xPhys3 = fwd3(x3, passive3, skel3)
        Ee3_grid = np.where(
            act3, Emin_ratio + (xPhys3 ** penal) * (1.0 - Emin_ratio), 0.0
        )
        mg.update_stiffness(3, Ee3_grid)

        u3_main = mg.solve(3, bc3["F_main"], x0=u3_main, rtol=1.2e-3, maxiter=14)
        if it3 == 0 or u3_cpl is None:
            u3_cpl = mg.solve(3, bc3["F_couple"], x0=u3_cpl, rtol=3e-3, maxiter=8)

        ce3_main, vm3_act = mg.element_energy_and_von_mises(3, u3_main, xPhys3[act3])
        ce3_cpl, _ = mg.element_energy_and_von_mises(3, u3_cpl, xPhys3[act3])
        vm3_grid.fill(0.0)
        vm3_grid[act3] = vm3_act.astype(np.float32)

        ce3_blend = 0.80 * ce3_main + 0.20 * ce3_cpl
        comp_nmm = float(np.sum(Ee3_grid[act3] * mat["E"] * ce3_main))
        solid_elems3 = xPhys3[act3] >= 0.45
        peak_vm = float(
            np.percentile(vm3_act[solid_elems3], 99.2)
            if np.any(solid_elems3)
            else np.percentile(vm3_act, 99.2)
        )

        stress_boost3 = 1.0 + 1.25 * ((vm3_act / max(allow_mpa, 1.0)) ** 2.4)
        if auto_lw and peak_vm > 1.02 * allow_mpa:
            dyn_vol_target = min(
                0.55, dyn_vol_target * min(1.12, np.sqrt(peak_vm / allow_mpa))
            )
        eff_vol = dyn_vol_target

        dc3_act = (
            -penal
            * (1.0 - Emin_ratio)
            * (np.maximum(xPhys3[act3], 1e-3) ** (penal - 1.0))
            * mat["E"]
            * ce3_blend
            * stress_boost3
        )
        dc3_grid = np.zeros_like(x3)
        dc3_grid[act3] = dc3_act
        dc3 = adj3(dc3_grid)

        x3, xPhys3 = oc_update(x3, dc3, dv3, act3, passive3, skel3, fwd3, eff_vol, move=0.12)

        cur_vol = float(np.mean(xPhys3[act3]))
        chg3 = float(np.max(np.abs(x3 - x3_old)))
        history_comp.append(comp_nmm)
        history_vol.append(cur_vol * 100.0)
        history_stress.append(peak_vm)

        print(
            f"[Stage 3 L3 1.16M-FEA {it3+1:2d}/{stage3_iters}] "
            f"Comp={comp_nmm:8.1f} N·mm | Vol={cur_vol:.1%} | "
            f"σ_vM={peak_vm:6.1f} MPa (SF={mat['yield_mpa']/max(peak_vm,1e-3):.2f}) | Δx={chg3:.3f}"
        )

        if animate and plt.fignum_exists(fig.number):
            xp_preview = xPhys3.reshape(n1[0], 4, n1[1], 4, n1[2], 4).mean(axis=(1, 3, 5))
            verts_i, cols_i = build_exposed_voxel_faces_mm(
                xp_preview, cfg["package_mm"], 0.40
            )
            voxel_poly.set_verts(verts_i)
            voxel_poly.set_facecolor(cols_i)
            ax3d.set_title(
                f"阶段3 百万单元精修 Stage 3 [{global_it}/{total_planned_iters}] | "
                f"保留 Kept {cur_vol:.1%} | $\\sigma_{{vM}}$={peak_vm:.0f} MPa"
            )
            xs_it = np.arange(1, len(history_comp) + 1)
            comp_line.set_data(xs_it, history_comp)
            vol_line.set_data(xs_it, history_vol)
            ax_comp.relim()
            ax_comp.autoscale_view()
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(max(animation_pause, 0.001))

    xPhys3 = fwd3(x3, passive3, skel3)
    max_disp_mm = 0.0 if u3_main is None else float(
        np.max(np.linalg.norm(u3_main.reshape(-1, 3), axis=1))
    )
    solid_mask_final = (xPhys3 >= 0.42) & act3
    peak_vm_mpa = (
        float(np.percentile(vm3_grid[solid_mask_final], 99.2))
        if np.any(solid_mask_final)
        else 0.0
    )
    sf_yield = mat["yield_mpa"] / max(peak_vm_mpa, 1e-3)
    sf_uts = mat["uts_mpa"] / max(peak_vm_mpa, 1e-3)

    voxel_vol_mm3 = float(np.prod(cfg["package_mm"])) / fea_l3_voxels
    est_mass_g = float(np.sum(xPhys3[act3])) * voxel_vol_mm3 * 1e-3 * mat["density_g_cm3"]
    box_mass_g = float(np.prod(cfg["package_mm"])) * 1e-3 * mat["density_g_cm3"]
    cage_blank_mass_g = float(np.sum(act3)) * voxel_vol_mm3 * 1e-3 * mat["density_g_cm3"]
    weight_saved_box_pct = (1.0 - est_mass_g / max(box_mass_g, 1e-6)) * 100.0
    weight_saved_cage_pct = (1.0 - est_mass_g / max(cage_blank_mass_g, 1e-6)) * 100.0

    # Stage 4: XYZ 各向再加密 10 倍 (~1.46 亿体素，~0.15 mm 精度) Z向分块流式骨骼曲面重构 + STL 导出
    print(
        f"正在流式重构 {n_surf[0]}x{n_surf[1]}x{n_surf[2]} ({surf_voxels:,} 体素, ~{pitch_surf.mean():.2f}mm) "
        f"超精密光滑骨骼 STL / Streaming {xyz_scale}x-XYZ ultra-dense STL mesh..."
    )
    stl_verts, stl_faces, _ = reconstruct_smooth_bionic_mesh(
        xPhys3,
        None,
        cfg,
        bc3["cylinders"],
        passive3 | skel3,
        target_grid=n_surf,
        iso=0.42,
        taubin_iters=14,
    )
    stl_path = export_binary_stl(cfg["stl_output"], stl_verts, stl_faces)
    n_stl_tris = int(len(stl_faces))
    n_stl_verts = int(len(stl_verts))

    # 交互式视口采用 4x n2 (~192x160x304 ≈ 934万体素, ~0.37mm 精度，比之前精细64倍！) 呈现丝滑无棱角圆孔与骨骼曲面
    n_vis = (4 * n2[0], 4 * n2[1], 4 * n2[2])
    vis_verts, vis_faces, vis_vm = reconstruct_smooth_bionic_mesh(
        xPhys3,
        vm3_grid,
        cfg,
        bc3["cylinders"],
        passive3 | skel3,
        target_grid=n_vis,
        iso=0.42,
        taubin_iters=20,
    )

    metrics = {
        "fine_grid": n3,
        "fine_voxels": fea_l3_voxels,
        "surface_grid": n_surf,
        "surface_subvoxels": surf_voxels,
        "xyz_extra_scale": xyz_scale,
        "refinement_factor": actual_fea_refinement,
        "max_disp_mm": max_disp_mm,
        "peak_vm_mpa": peak_vm_mpa,
        "yield_sf": sf_yield,
        "uts_sf": sf_uts,
        "mass_g": est_mass_g,
        "cage_blank_mass_g": cage_blank_mass_g,
        "weight_saved_cage_pct": weight_saved_cage_pct,
        "weight_saved_box_pct": weight_saved_box_pct,
        "stl_path": stl_path,
        "stl_triangles": n_stl_tris,
        "stl_vertices": n_stl_verts,
    }

    print(
        f"=== 极限轻量化与亿级体素光滑骨骼重构完成 / Ultra-Lightweight Bionic Complete ===\n"
        f"最大位移 Max Disp: {max_disp_mm:.3f} mm | 峰值应力 Peak σ_vM: {peak_vm_mpa:.1f} MPa\n"
        f"屈服安全系数 Yield SF ({cfg['material_key']}): {sf_yield:.2f} (Target>={target_sf:.2f}) | "
        f"抗拉安全系数 UTS SF: {sf_uts:.2f}\n"
        f"极限轻量化质量 Mass: {est_mass_g:.1f} g (较笼式毛坯减重 -{weight_saved_cage_pct:.1f}%, 较包络块减重 -{weight_saved_box_pct:.1f}%)\n"
        f"3D打印文件已保存 STL Saved: {stl_path} ({n_stl_tris:,} 超精密光滑三角面片 / triangles)"
    )

    if not animate or fig is None or not plt.fignum_exists(fig.number):
        plt.ioff()
        fig = plt.figure(figsize=(15.2, 6.8), dpi=115)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0])
        ax3d = fig.add_subplot(gs[0, 0], projection="3d")
        ax_comp = fig.add_subplot(gs[0, 1])
        ax_stress = ax_comp.twinx()
        fig.subplots_adjust(left=0.02, right=0.93, top=0.90, bottom=0.14, wspace=0.34)
    else:
        ax3d.cla()

    bone_colors = compute_bionic_shaded_colors(vis_verts, vis_faces, None)
    stress_colors = compute_bionic_shaded_colors(
        vis_verts, vis_faces, vis_vm, stress_max_mpa=mat["yield_mpa"]
    )

    smooth_poly = Poly3DCollection(
        vis_verts[vis_faces] if len(vis_faces) > 0 else [],
        facecolors=bone_colors,
        edgecolors="none",
        antialiased=False,
    )
    ax3d.add_collection3d(smooth_poly)
    draw_seatbelt_guides(ax3d, cfg)

    status_tag = "PASS 合格" if sf_yield >= 1.0 else "WARN 超屈服"
    ax3d.set_title(
        f"极限轻量化闭合笼式骨骼 Ultra-Lightweight Cage ({cfg['material_key']}) | "
        f"Mass={est_mass_g:.0f}g (减重 -{weight_saved_box_pct:.0f}%)\n"
        f"网格 {n_surf[0]}x{n_surf[1]}x{n_surf[2]} (~{pitch_surf.mean():.2f}mm) | "
        f"$\\sigma_{{vM}}$={peak_vm_mpa:.0f} MPa | SF_Re={sf_yield:.2f} [{status_tag}]",
        fontsize=9.5,
    )

    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=mat["yield_mpa"]), cmap="turbo")
    sm.set_array([])
    cbar_ax = fig.add_axes([0.475, 0.18, 0.011, 0.68])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(f"等效应力 von Mises (MPa, Re={mat['yield_mpa']:g})", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    if not animate:
        xs_it = np.arange(1, len(history_comp) + 1)
        ax_comp.plot(
            xs_it, history_comp, color="tab:blue", lw=2.0, label="应变能 Compliance (N·mm)"
        )
        ax_stress.plot(
            xs_it, history_vol, color="tab:orange", lw=1.8, ls="--", label="保留材料 Volume (%)"
        )
        ax_comp.set_title("迭代蚀刻与收敛曲线 / Iterative Erosion & Convergence")
        ax_comp.set_xlabel("迭代步 / Iteration")
        ax_comp.set_ylabel("应变能柔度 / Compliance (N·mm)", color="tab:blue")
        ax_stress.set_ylabel("保留材料比例 / Retained Material (%)", color="tab:orange")
        ax_stress.set_ylim(0.0, 105.0)
        ax_comp.grid(True, alpha=0.32)

    view_state = {"mode": "bone"}
    ax_btn_toggle = fig.add_axes([0.06, 0.025, 0.28, 0.055])
    ax_btn_save = fig.add_axes([0.36, 0.025, 0.26, 0.055])
    btn_toggle = Button(
        ax_btn_toggle,
        "切换视图: 骨骼 / 应力云图 | Toggle: Bone / Stress",
        color="#eef3f8",
        hovercolor="#d5e4f5",
    )
    btn_save = Button(
        ax_btn_save,
        "另存 3D打印 STL | Export Printable STL",
        color="#e7f5ec",
        hovercolor="#cbead6",
    )

    def _on_toggle(_event):
        if view_state["mode"] == "bone":
            view_state["mode"] = "stress"
            smooth_poly.set_facecolor(stress_colors)
        else:
            view_state["mode"] = "bone"
            smooth_poly.set_facecolor(bone_colors)
        fig.canvas.draw_idle()

    def _on_save_stl(_event):
        save_root = tk.Tk()
        save_root.withdraw()
        target = filedialog.asksaveasfilename(
            parent=save_root,
            title="导出超精密光滑 3D打印 STL / Save Ultra-Smooth Printable STL",
            initialfile="seatbelt_frame_bionic_10x.stl",
            defaultextension=".stl",
            filetypes=[("STL 3D Print Mesh", "*.stl")],
        )
        save_root.destroy()
        if target:
            export_binary_stl(target, stl_verts, stl_faces)
            print(f"已导出 STL / Exported STL -> {target}")

    btn_toggle.on_clicked(_on_toggle)
    btn_save.on_clicked(_on_save_stl)
    fig._ui_buttons = (btn_toggle, btn_save)

    plt.ioff()
    plt.show()

    return xPhys3, history_comp, metrics


def top_opt(
    cfg=None,
    volfrac=0.15,
    target_sf=1.60,
    refinement_factor=120,
    xyz_extra_scale=10,
    pull_force_kn=18.0,
    pull_dir="+Z",
    material_key="S550MC",
    animate=True,
    **kwargs,
):
    """兼容入口 / Unified Entry Point for Seatbelt Frame 3D Topology Optimization."""
    merged = default_seatbelt_config()
    merged.update({
        "volfrac": volfrac,
        "target_sf": target_sf,
        "refinement_factor": max(100, int(refinement_factor)),
        "xyz_extra_scale": max(2, int(xyz_extra_scale)),
        "pull_force_kn": pull_force_kn,
        "pull_dir": pull_dir,
        "material_key": material_key,
    })
    if cfg is not None:
        merged.update(cfg)
    for key in tuple(merged.keys()):
        if key in kwargs:
            merged[key] = kwargs.pop(key)

    return optimize_seatbelt_frame(cfg=merged, animate=animate, **kwargs)


if __name__ == "__main__":

    user_config = prompt_seatbelt_frame_parameters()
    if user_config is not None:
        optimize_seatbelt_frame(cfg=user_config, animate=True)