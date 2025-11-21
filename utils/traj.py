#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2025 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2025-11-09
################################################################

import numpy as np
from hex_robo_utils import part2trans, trans2part
from hex_robo_utils import HexDynUtil as DynUtil

INIT_JOINT = np.array(
    [0.0, -0.0205679922, 2.57081467, -0.978840246, 0.0, 0.0],
    dtype=np.float64,
)


def create_traj_joint_arr(
    traj_center,
    traj_radius,
    traj_period,
    traj_center_duration,
    hz,
    dyn_util: DynUtil,
):
    center_pos = traj_center[:3]
    center_quat = traj_center[3:]
    trans_center_in_base = part2trans(center_pos, center_quat)

    trans_start_in_center = part2trans(
        np.array([
            0.0,
            0.0,
            traj_radius,
        ]),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    trans_start_in_base = trans_center_in_base @ trans_start_in_center
    start_pos, _ = trans2part(trans_start_in_base)

    center_num = int(traj_center_duration * hz)
    center_pos_list = np.linspace(center_pos, start_pos, center_num).tolist()
    center_quat_list = [center_quat] * center_num

    circle_pos_list = []
    circle_quat_list = []
    circle_num = int(traj_period * hz)
    for i in range(circle_num):
        theta = 2 * np.pi * i / circle_num
        trans_pt_in_center = part2trans(
            np.array([
                0.0,
                traj_radius * np.sin(theta),
                traj_radius * np.cos(theta),
            ]),
            np.array([1.0, 0.0, 0.0, 0.0]),
        )
        trans_pt_in_base = trans_center_in_base @ trans_pt_in_center
        circle_pos, circle_quat = trans2part(trans_pt_in_base)
        circle_pos_list.append(circle_pos)
        circle_quat_list.append(circle_quat)

    traj_pos_arr = np.array(center_pos_list + circle_pos_list +
                            center_pos_list[::-1])
    traj_quat_arr = np.array(center_quat_list + circle_quat_list +
                             center_quat_list[::-1])
    traj_num = center_num + circle_num + center_num

    traj_joint_list = [
        dyn_util.inverse_kinematics((traj_pos_arr[0], traj_quat_arr[0]),
                                    INIT_JOINT)[1]
    ]
    for i in range(1, traj_num):
        traj_joint_list.append(
            dyn_util.inverse_kinematics(
                (traj_pos_arr[i], traj_quat_arr[i]),
                traj_joint_list[i - 1],
            )[1])
    traj_joint_arr = np.array(traj_joint_list)
    return traj_joint_arr, traj_num


def create_traj_trans_arr(
    traj_center,
    traj_radius,
    traj_period,
    traj_center_duration,
    hz,
):
    center_pos = traj_center[:3]
    center_quat = traj_center[3:]
    trans_center_in_base = part2trans(center_pos, center_quat)

    trans_start_in_center = part2trans(
        np.array([
            0.0,
            0.0,
            traj_radius,
        ]),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    trans_start_in_base = trans_center_in_base @ trans_start_in_center
    start_pos, _ = trans2part(trans_start_in_base)

    center_num = int(traj_center_duration * hz)
    center_pos_list = np.linspace(center_pos, start_pos, center_num)
    center_quat_list = np.array([center_quat] * center_num)
    center_trans_list = [
        part2trans(center_pos_list[i], center_quat_list[i])
        for i in range(center_num)
    ]

    circle_trans_list = []
    circle_num = int(traj_period * hz)
    for i in range(circle_num):
        theta = 2 * np.pi * i / circle_num
        trans_pt_in_center = part2trans(
            np.array([
                0.0,
                traj_radius * np.sin(theta),
                traj_radius * np.cos(theta),
            ]),
            np.array([1.0, 0.0, 0.0, 0.0]),
        )
        trans_pt_in_base = trans_center_in_base @ trans_pt_in_center
        circle_trans_list.append(trans_pt_in_base)

    traj_trans_arr = np.array(center_trans_list + circle_trans_list +
                              center_trans_list[::-1])
    traj_num = center_num + circle_num + center_num
    return traj_trans_arr, traj_num
