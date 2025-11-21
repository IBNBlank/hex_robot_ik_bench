#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2025 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2025-11-20
################################################################

import os
import numpy as np
import matplotlib.pyplot as plt
from hex_robo_utils import part2trans, trans2se3, trans_inv
from hex_robo_utils import quat2rot, quat2so3

ARM_TYPES = [
    "y6",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = f"{BASE_DIR}/csv"
FIG_DIR = f"{BASE_DIR}/fig"


def load_data(csv_path: str, ignore_s: float = 2.0):
    data = np.genfromtxt(csv_path,
                         delimiter=',',
                         names=True,
                         dtype=None,
                         encoding='utf-8')
    print(f"Loaded {len(data)} data points from {csv_path}")

    # Filter data: only keep ts > ignore_s * 1e9
    original_count = len(data)
    data = data[data['ts'] > (ignore_s * 1e9) + data['ts'][0]]
    filtered_count = len(data)

    if filtered_count < original_count:
        print(
            f"Filtered: {original_count - filtered_count} points removed (ts <= {ignore_s}e9)"
        )
        print(f"Analyzing: {filtered_count} data points (ts > {ignore_s}e9)")

    return data


def se3_err_cal(data):
    """Calculate SE(3) errors."""
    trans_tar_in_base = part2trans(
        np.array([data[f'tar_x'], data[f'tar_y'], data[f'tar_z']]).T,
        np.array([
            data[f'tar_qw'], data[f'tar_qx'], data[f'tar_qy'], data[f'tar_qz']
        ]).T,
    )
    trans_ana_in_base = part2trans(
        np.array([data['ana_x'], data['ana_y'], data['ana_z']]).T,
        np.array(
            [data['ana_qw'], data['ana_qx'], data['ana_qy'],
             data['ana_qz']]).T,
    )
    trans_num_in_base = part2trans(
        np.array([data['num_x'], data['num_y'], data['num_z']]).T,
        np.array(
            [data['num_qw'], data['num_qx'], data['num_qy'],
             data['num_qz']]).T,
    )

    trans_tar_inv = trans_inv(trans_tar_in_base)
    trans_ana_in_tar = trans_tar_inv @ trans_ana_in_base
    trans_num_in_tar = trans_tar_inv @ trans_num_in_base

    se3_ana_in_tar = trans2se3(trans_ana_in_tar)
    se3_num_in_tar = trans2se3(trans_num_in_tar)

    return se3_ana_in_tar, se3_num_in_tar


def plot_joint_pos(data, arm_type="", joint_indices=None):
    """Plot joint positions over time."""
    if joint_indices is None:
        joint_indices = range(6)
    fig, axes = plt.subplots(len(joint_indices),
                             1,
                             figsize=(12, 2.5 * len(joint_indices)))
    if len(joint_indices) == 1:
        axes = [axes]

    # Convert timestamp to relative time in seconds
    time = (data['ts'] - data['ts'][0]) / 1e9

    for idx, joint_idx in enumerate(joint_indices):
        ax = axes[idx]
        ax.plot(time,
                data[f'cur_q{joint_idx}'],
                label=f'cur_q{joint_idx} (actual)',
                linewidth=1.5)
        ax.plot(time,
                data[f'ana_q{joint_idx}'],
                label=f'ana_q{joint_idx} (analytical)',
                linewidth=1.5,
                linestyle='--',
                alpha=0.7)
        ax.plot(time,
                data[f'num_q{joint_idx}'],
                label=f'num_q{joint_idx} (numerical)',
                linewidth=1.0,
                linestyle='--',
                alpha=0.7)
        ax.set_ylabel(f'Joint {joint_idx} (rad)')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(f'[{arm_type}] Joint Positions',
                 fontsize=14,
                 fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_work_pose(data, arm_type=""):
    """Plot work space poses over time."""
    # 6 subplots: 3 for position (x, y, z) + 3 for orientation (so3)
    fig, axes = plt.subplots(6, 1, figsize=(12, 17))

    # Convert timestamp to relative time in seconds
    time = (data['ts'] - data['ts'][0]) / 1e9

    # Position components
    pos_components = ['x', 'y', 'z']
    pos_labels = ['X Position (m)', 'Y Position (m)', 'Z Position (m)']

    for idx, (comp, label) in enumerate(zip(pos_components, pos_labels)):
        ax = axes[idx]

        # Plot current, mid, and ik positions
        ax.plot(time,
                data[f'tar_{comp}'],
                label=f'tar_{comp} (target)',
                linewidth=1.5,
                color='blue')
        ax.plot(time,
                data[f'ana_{comp}'],
                label=f'ana_{comp} (analytical)',
                linewidth=1.5,
                color='crimson',
                linestyle='--',
                alpha=0.7)
        ax.plot(time,
                data[f'num_{comp}'],
                label=f'num_{comp} (numerical)',
                linewidth=1.0,
                color='orange',
                linestyle=':',
                alpha=0.7)

        ax.set_ylabel(label)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    # Convert quaternions to SO(3) Lie algebra
    # Extract quaternions (qw, qx, qy, qz) for all data points
    tar_quat = np.array(
        [data[f'tar_qw'], data[f'tar_qx'], data[f'tar_qy'], data[f'tar_qz']]).T
    ana_quat = np.array(
        [data['ana_qw'], data['ana_qx'], data['ana_qy'], data['ana_qz']]).T
    num_quat = np.array(
        [data['num_qw'], data['num_qx'], data['num_qy'], data['num_qz']]).T

    # Convert to so3 (N x 3 arrays)
    tar_so3 = quat2so3(tar_quat)
    ana_so3 = quat2so3(ana_quat)
    num_so3 = quat2so3(num_quat)

    # Orientation components (SO(3) Lie algebra)
    so3_components = ['x', 'y', 'z']
    so3_labels = ['SO(3) X (rad)', 'SO(3) Y (rad)', 'SO(3) Z (rad)']

    for idx, (comp, label) in enumerate(zip(so3_components, so3_labels)):
        ax = axes[idx + 3]  # Start from the 4th subplot

        # Plot current, mid, and ik so3 components
        ax.plot(time,
                tar_so3[:, idx],
                label=f'tar_so3_{comp} (target)',
                linewidth=1.5,
                color='blue')
        ax.plot(time,
                ana_so3[:, idx],
                label=f'ana_so3_{comp} (analytical)',
                linewidth=1.5,
                color='crimson',
                linestyle='--',
                alpha=0.7)
        ax.plot(time,
                num_so3[:, idx],
                label=f'num_so3_{comp} (numerical)',
                linewidth=1.0,
                color='orange',
                linestyle=':',
                alpha=0.7)

        ax.set_ylabel(label)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(
        f'[{arm_type}] Work Space Pose (Position + SO(3) Orientation)',
        fontsize=14,
        fontweight='bold',
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_work_pose_3d(data, arm_type=""):
    """Plot work space positions in 3D with orientation arrows."""
    fig = plt.figure(figsize=(14, 10))

    # Create 3D subplot
    ax = fig.add_subplot(111, projection='3d')

    # Extract position data
    tar_x = data[f'tar_x']
    tar_y = data[f'tar_y']
    tar_z = data[f'tar_z']

    ana_x = data[f'ana_x']
    ana_y = data[f'ana_y']
    ana_z = data[f'ana_z']

    num_x = data[f'num_x']
    num_y = data[f'num_y']
    num_z = data[f'num_z']

    # Plot trajectories
    ax.plot(tar_x,
            tar_y,
            tar_z,
            label='Target',
            linewidth=2.0,
            color='blue',
            alpha=0.8)
    ax.plot(ana_x,
            ana_y,
            ana_z,
            label='Analytical',
            linewidth=1.5,
            color='crimson',
            linestyle='--',
            alpha=0.7)
    ax.plot(num_x,
            num_y,
            num_z,
            label='Numerical',
            linewidth=1.0,
            color='orange',
            linestyle=':',
            alpha=0.7)

    # Add orientation arrows for all trajectories
    # Extract quaternions for all poses
    tar_quat = np.column_stack(
        [data[f'tar_qw'], data[f'tar_qx'], data[f'tar_qy'], data[f'tar_qz']])
    ana_quat = np.column_stack(
        [data['ana_qw'], data['ana_qx'], data['ana_qy'], data['ana_qz']])
    num_quat = np.column_stack(
        [data['num_qw'], data['num_qx'], data['num_qy'], data['num_qz']])

    # Sample points to show orientation (every N points to avoid clutter)
    n_samples = len(tar_x)
    arrow_step = max(1, n_samples // 500)  # Adjust based on data size
    arrow_indices = range(0, n_samples, arrow_step)

    # Arrow length (scaled based on workspace)
    arrow_length = 0.02  # Increased length for better visibility

    # Define trajectory styles: (quat_array, pos_x, pos_y, pos_z, color_suffix, alpha, label_prefix)
    trajectories = [
        (tar_quat, tar_x, tar_y, tar_z, '_tar', 0.9,
         'target'),  # Target - solid colors
        (ana_quat, ana_x, ana_y, ana_z, '_ana', 0.5,
         'analytical'),  # Analytical - lighter
        (num_quat, num_x, num_y, num_z, '_num', 0.5,
         'numerical'),  # Numerical - lighter
    ]

    for _, (quat_array, pos_x, pos_y, pos_z, color_suffix, alpha_val,
            label_prefix) in enumerate(trajectories):
        for i, idx in enumerate(arrow_indices):
            # Convert quaternion to rotation matrix
            rot = quat2rot(
                np.array([
                    quat_array[idx, 0],  # qw
                    quat_array[idx, 1],  # qx
                    quat_array[idx, 2],  # qy
                    quat_array[idx, 3],  # qz
                ])).copy()

            # Extract orientation axes (X, Y, Z in end-effector frame)
            x_axis = rot[:, 0] * arrow_length
            y_axis = rot[:, 1] * arrow_length
            z_axis = rot[:, 2] * arrow_length

            # Color scheme
            if color_suffix == '':  # Current trajectory - full colors
                z_color, x_color, y_color = 'blue', 'red', 'green'
            elif color_suffix == '_mid':  # Mid trajectory - darker tones
                z_color, x_color, y_color = 'darkblue', 'darkred', 'darkgreen'
            else:  # Target trajectory - lighter tones
                z_color, x_color, y_color = 'lightblue', 'lightcoral', 'lightgreen'

            # Only add labels for the first arrow of each trajectory
            add_label = (i == 0)

            # Plot orientation arrows
            # X-axis
            ax.quiver(pos_x[idx],
                      pos_y[idx],
                      pos_z[idx],
                      x_axis[0],
                      x_axis[1],
                      x_axis[2],
                      color=x_color,
                      arrow_length_ratio=0.3,
                      linewidth=0.5,
                      alpha=alpha_val,
                      label=f'{label_prefix} X-axis' if add_label else '')
            # Y-axis
            ax.quiver(pos_x[idx],
                      pos_y[idx],
                      pos_z[idx],
                      y_axis[0],
                      y_axis[1],
                      y_axis[2],
                      color=y_color,
                      arrow_length_ratio=0.3,
                      linewidth=0.5,
                      alpha=alpha_val,
                      label=f'{label_prefix} Y-axis' if add_label else '')
            # Z-axis - typically the approach direction
            ax.quiver(pos_x[idx],
                      pos_y[idx],
                      pos_z[idx],
                      z_axis[0],
                      z_axis[1],
                      z_axis[2],
                      color=z_color,
                      arrow_length_ratio=0.3,
                      linewidth=0.5,
                      alpha=alpha_val,
                      label=f'{label_prefix} Z-axis' if add_label else '')

    # Mark start and end points
    ax.scatter(tar_x[0],
               tar_y[0],
               tar_z[0],
               color='blue',
               s=100,
               marker='o',
               label='Target Start',
               zorder=5)
    ax.scatter(tar_x[-1],
               tar_y[-1],
               tar_z[-1],
               color='blue',
               s=100,
               marker='s',
               label='Target End',
               zorder=5)
    ax.scatter(ana_x[0],
               ana_y[0],
               ana_z[0],
               color='crimson',
               s=100,
               marker='o',
               label='Analytical Start',
               zorder=5)
    ax.scatter(ana_x[-1],
               ana_y[-1],
               ana_z[-1],
               color='crimson',
               s=100,
               marker='s',
               label='Analytical End',
               zorder=5)
    ax.scatter(num_x[0],
               num_y[0],
               num_z[0],
               color='orange',
               s=100,
               marker='o',
               label='Numerical Start',
               zorder=5)
    ax.scatter(num_x[-1],
               num_y[-1],
               num_z[-1],
               color='orange',
               s=100,
               marker='s',
               label='Numerical End',
               zorder=5)

    # Labels and title
    ax.set_xlabel('X (m)', fontsize=11, labelpad=10)
    ax.set_ylabel('Y (m)', fontsize=11, labelpad=10)
    ax.set_zlabel('Z (m)', fontsize=11, labelpad=10)
    ax.set_title(
        f'[{arm_type}] Work Space Trajectories with Orientation',
        fontsize=14,
        fontweight='bold',
        pad=20,
    )

    # Set equal aspect ratio for better visualization
    # Calculate the range for each axis
    ax.set_xlim(0.15, 0.65)
    ax.set_ylim(-0.25, 0.25)
    ax.set_zlim(0.1, 0.6)

    # Add legend
    ax.legend(loc='upper left', fontsize=10)

    # Add grid
    ax.grid(True, alpha=0.3)

    # Set viewing angle for better visualization
    ax.view_init(elev=20, azim=45)

    plt.tight_layout()
    return fig


def plot_ik_errs_joint(
    data,
    arm_type="",
    joint_indices=None,
):
    """Plot inverse kinematics errors (target - actual) for joints."""
    if joint_indices is None:
        joint_indices = range(6)
    fig, axes = plt.subplots(len(joint_indices),
                             1,
                             figsize=(12, 2.5 * len(joint_indices)))
    if len(joint_indices) == 1:
        axes = [axes]

    # Convert timestamp to relative time in seconds
    time = (data['ts'] - data['ts'][0]) / 1e9

    for idx, joint_idx in enumerate(joint_indices):
        ax = axes[idx]
        error_ana_q = data[f'ana_q{joint_idx}'] - data[f'cur_q{joint_idx}']
        error_num_q = data[f'num_q{joint_idx}'] - data[f'cur_q{joint_idx}']

        ax.plot(time,
                error_ana_q,
                label=f'ana_q{joint_idx} error',
                linewidth=1.5)
        ax.plot(time,
                error_num_q,
                label=f'num_q{joint_idx} error',
                linewidth=1.0,
                linestyle='--',
                alpha=0.7)

        ax.set_ylabel(f'Joint {joint_idx} error (rad)')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # Add statistics text
        mean_err_ana = np.mean(np.abs(error_ana_q))
        max_err_ana = np.max(np.abs(error_ana_q))
        mean_err_num = np.mean(np.abs(error_num_q))
        max_err_num = np.max(np.abs(error_num_q))

        ax.text(0.02,
                0.98,
                f'ana_q: Mean={mean_err_ana:.5f}, Max={max_err_ana:.5f}\n' +
                f'num_q: Mean={mean_err_num:.5f}, Max={max_err_num:.5f}',
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(
        f'[{arm_type}] Joint Inverse kinematics Errors (Target - Actual)',
        fontsize=14,
        fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_ik_errs_work(data, arm_type=""):
    """Plot work space inverse kinematics errors using SE(3) representation."""
    fig, axes = plt.subplots(6, 1, figsize=(12, 20))

    # Convert timestamp to relative time in seconds
    time = (data['ts'] - data['ts'][0]) / 1e9

    # Convert to se(3) representation (6D vector: [px, py, pz, rx, ry, rz])
    se3_ana_in_tar, se3_num_in_tar = se3_err_cal(data)

    # Plot se3 errors for each component
    se3_labels = ["px", "py", "pz", "rx", "ry", "rz"]
    se3_units = ["m", "m", "m", "rad", "rad", "rad"]

    for idx in range(6):
        ax = axes[idx]
        error_ana = se3_ana_in_tar[:, idx]
        error_num = se3_num_in_tar[:, idx]

        ax.plot(time,
                error_ana,
                label=f'ana {se3_labels[idx]}',
                linewidth=1.5,
                color='crimson')
        ax.plot(time,
                error_num,
                label=f'num {se3_labels[idx]}',
                linewidth=1.0,
                linestyle='--',
                alpha=0.7,
                color='orange')

        ax.set_ylabel(f'{se3_labels[idx]} ({se3_units[idx]})')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # Add statistics text
        mean_err_ana = np.mean(np.abs(error_ana))
        max_err_ana = np.max(np.abs(error_ana))
        mean_err_num = np.mean(np.abs(error_num))
        max_err_num = np.max(np.abs(error_num))

        ax.text(0.02,
                0.98,
                f'ana: Mean={mean_err_ana:.6f}, Max={max_err_ana:.6f}\n' +
                f'num: Mean={mean_err_num:.6f}, Max={max_err_num:.6f}',
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=8)

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(
        f'[{arm_type}] SE(3) Work Space Inverse kinematics Errors',
        fontsize=14,
        fontweight='bold',
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    return fig


def plot_summary_work(data, arm_type=""):
    """Plot summary statistics for all joints using SE(3) errors."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Convert to se(3) representation (6D vector: [px, py, pz, rx, ry, rz])
    se3_ana_in_tar, se3_num_in_tar = se3_err_cal(data)

    # Calculate position and rotation error norms
    error_mean_ana_se3 = [
        np.mean(np.fabs(se3_ana_in_tar[:, i])) for i in range(6)
    ]
    error_max_ana_se3 = [
        np.max(np.fabs(se3_ana_in_tar[:, i])) for i in range(6)
    ]
    error_mean_num_se3 = [
        np.mean(np.fabs(se3_num_in_tar[:, i])) for i in range(6)
    ]
    error_max_num_se3 = [
        np.max(np.fabs(se3_num_in_tar[:, i])) for i in range(6)
    ]

    # Create bar chart for position and rotation errors
    categories = [
        'Px\n(m)', 'Py\n(m)', 'Pz\n(m)', 'Rx\n(rad)', 'Ry\n(rad)', 'Rz\n(rad)'
    ]
    x = np.arange(len(categories))
    width = 0.2
    ax.bar(x - width * 1.5,
           error_mean_ana_se3,
           width,
           label='ana se3 Mean',
           color='crimson',
           alpha=0.7)
    ax.bar(x - width / 2,
           error_max_ana_se3,
           width,
           label='ana se3 Max',
           color='darkred',
           alpha=0.7)
    ax.bar(x + width / 2,
           error_mean_num_se3,
           width,
           label=f'num se3 Mean',
           color='orange',
           alpha=0.7)
    ax.bar(x + width * 1.5,
           error_max_num_se3,
           width,
           label=f'num se3 Max',
           color='darkorange',
           alpha=0.7)

    ax.set_ylabel('Error Magnitude')
    ax.set_title('SE(3) Work Space Inverse kinematics Errors')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.set_ylim(0, 0.001)
    ax.set_yticks(np.arange(0, 0.0011, 0.0001))
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(
        f'[{arm_type}] se(3) Statistics',
        fontsize=16,
        fontweight='bold',
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_summary_joint(data, arm_type="", joint_indices=None):
    """Plot summary statistics for all joints using joint errors."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Joint inverse kinematics errors
    if joint_indices is None:
        joint_indices = range(6)
    errors_mean_ana_q = [
        np.mean(np.abs(data[f'ana_q{j}'] - data[f'cur_q{j}']))
        for j in joint_indices
    ]
    errors_max_ana_q = [
        np.max(np.abs(data[f'ana_q{j}'] - data[f'cur_q{j}']))
        for j in joint_indices
    ]
    errors_mean_num_q = [
        np.mean(np.abs(data[f'num_q{j}'] - data[f'cur_q{j}']))
        for j in joint_indices
    ]
    errors_max_num_q = [
        np.max(np.abs(data[f'num_q{j}'] - data[f'cur_q{j}']))
        for j in joint_indices
    ]

    x = np.arange(len(joint_indices))
    width = 0.2
    ax.bar(x - width * 1.5,
           errors_mean_ana_q,
           width,
           label='ana_q Mean',
           color='crimson',
           alpha=0.7)
    ax.bar(x - width / 2,
           errors_max_ana_q,
           width,
           label='ana_q Max',
           color='darkred',
           alpha=0.7)
    ax.bar(x + width / 2,
           errors_mean_num_q,
           width,
           label='num_q Mean',
           color='orange',
           alpha=0.7)
    ax.bar(x + width * 1.5,
           errors_max_num_q,
           width,
           label='num_q Max',
           color='darkorange',
           alpha=0.7)

    ax.set_xlabel('Joint Index')
    ax.set_ylabel('Inverse kinematics Error (rad)')
    ax.set_title('Joint Space Inverse kinematics Errors')
    ax.set_xticks(x)
    ax.legend()
    ax.set_ylim(0, 0.1)
    ax.set_yticks(np.arange(0, 0.11, 0.01))
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(
        f'[{arm_type}] Summary Statistics',
        fontsize=16,
        fontweight='bold',
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def print_statistics(data, arm_type=""):
    """Print statistical summary of the data."""
    print("\n" + "=" * 60)
    print(f"{arm_type} TRAJECTORY DATA STATISTICS")
    print("=" * 60)

    time = (data['ts'] - data['ts'][0]) / 1e9
    duration = time[-1]
    n_samples = len(data)
    avg_hz = n_samples / duration if duration > 0 else 0

    print(f"\nTime Information:")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Samples: {n_samples}")
    print(f"  Average frequency: {avg_hz:.2f} Hz")

    print(f"\nJoint Statistics:")
    for j in range(6):
        print(f"\n  Joint {j}:")
        print(
            f"    Position range: [{np.min(data[f'cur_q{j}']):.4f}, {np.max(data[f'cur_q{j}']):.4f}] rad"
        )

        error_ana_q = data[f'ana_q{j}'] - data[f'cur_q{j}']
        error_num_q = data[f'num_q{j}'] - data[f'cur_q{j}']
        print(
            f"    Inverse kinematics error (ana_q) - Mean: {np.mean(np.abs(error_ana_q)):.6f} rad, "
            f"Max: {np.max(np.abs(error_ana_q)):.6f} rad")
        print(
            f"    Inverse kinematics error (num_q)  - Mean: {np.mean(np.abs(error_num_q)):.6f} rad, "
            f"Max: {np.max(np.abs(error_num_q)):.6f} rad")

    print(f"\nSE(3) Statistics:")
    se3_ana_in_tar, se3_num_in_tar = se3_err_cal(data)
    ana_pos = np.linalg.norm(se3_ana_in_tar[:, :3], axis=1)
    num_pos = np.linalg.norm(se3_num_in_tar[:, :3], axis=1)
    ana_rot = np.linalg.norm(se3_ana_in_tar[:, 3:], axis=1)
    num_rot = np.linalg.norm(se3_num_in_tar[:, 3:], axis=1)
    se3_ana_pos_mean = np.mean(np.fabs(ana_pos))
    se3_ana_pos_max = np.max(np.fabs(ana_pos))
    se3_ana_rot_mean = np.mean(np.fabs(ana_rot))
    se3_ana_rot_max = np.max(np.fabs(ana_rot))
    se3_num_pos_mean = np.mean(np.fabs(num_pos))
    se3_num_pos_max = np.max(np.fabs(num_pos))
    se3_num_rot_mean = np.mean(np.fabs(num_rot))
    se3_num_rot_max = np.max(np.fabs(num_rot))
    print("\n  Pos:")
    print(
        f"    se3 ana pos Mean: {se3_ana_pos_mean:.6f}, Max: {se3_ana_pos_max:.6f}"
    )
    print(
        f"    se3 num pos Mean: {se3_num_pos_mean:.6f}, Max: {se3_num_pos_max:.6f}"
    )
    print("\n  Rot:")
    print(
        f"    se3 ana rot Mean: {se3_ana_rot_mean:.6f}, Max: {se3_ana_rot_max:.6f}"
    )
    print(
        f"    se3 num rot Mean: {se3_num_rot_mean:.6f}, Max: {se3_num_rot_max:.6f}"
    )

    print("\n" + "=" * 60 + "\n")
    return se3_ana_pos_mean, se3_ana_pos_max, se3_ana_rot_mean, se3_ana_rot_max


def single_analyze(arm_type: str):
    # path
    csv_path = f"{CSV_DIR}/{arm_type}.csv"
    fig_path = f"{FIG_DIR}/{arm_type}"
    # Load data
    data = load_data(csv_path)

    # Print statistics
    se3_ana_pos_mean, se3_ana_pos_max, se3_ana_rot_mean, se3_ana_rot_max = print_statistics(
        data, arm_type)

    # Create output directory if saving
    os.makedirs(fig_path, exist_ok=True)
    print(f"Saving plots to: {fig_path}")

    # Generate figures
    print("\nGenerating figures...")

    # Plot 1: Joint positions
    fig1 = plot_joint_pos(data, arm_type)
    fig1.savefig(f"{fig_path}/joint_pos.png", dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print("  Saved: joint_pos.png")

    # Plot 2: Work space pose (position + orientation over time)
    fig2 = plot_work_pose(data, arm_type)
    fig2.savefig(f"{fig_path}/work_pose.png", dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print("  Saved: work_pose.png")

    # Plot 3: Work space 3D trajectory with orientation
    fig3 = plot_work_pose_3d(data, arm_type)
    fig3.savefig(f"{fig_path}/work_pose_3d.png", dpi=150, bbox_inches='tight')
    plt.close(fig3)
    print("  Saved: work_pose_3d.png")

    # Plot 4: Joint inverse kinematics errors
    fig4 = plot_ik_errs_joint(data, arm_type)
    fig4.savefig(f"{fig_path}/ik_errs_joint.png", dpi=150, bbox_inches='tight')
    plt.close(fig4)
    print("  Saved: ik_errs_joint.png")

    # Plot 5: Work space inverse kinematics errors
    fig5 = plot_ik_errs_work(data, arm_type)
    fig5.savefig(f"{fig_path}/ik_errs_work.png", dpi=150, bbox_inches='tight')
    plt.close(fig5)
    print("  Saved: ik_errs_work.png")

    # Plot 6: Summary statistics (always for all joints)
    fig6 = plot_summary_work(data, arm_type)
    fig6.savefig(f"{fig_path}/summary_work.png", dpi=150, bbox_inches='tight')
    plt.close(fig6)
    print("  Saved: summary_work.png")

    # Plot 7: Joint summary statistics
    fig7 = plot_summary_joint(data, arm_type)
    fig7.savefig(f"{fig_path}/summary_joint.png", dpi=150, bbox_inches='tight')
    plt.close(fig7)
    print("  Saved: summary_joint.png")

    return se3_ana_pos_mean, se3_ana_pos_max, se3_ana_rot_mean, se3_ana_rot_max


def main():
    for arm_type in ARM_TYPES:
        _, _, _, _ = single_analyze(arm_type)


if __name__ == '__main__':
    main()
