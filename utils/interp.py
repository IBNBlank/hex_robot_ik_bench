#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2025 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2025-11-09
################################################################

import numpy as np


def interp_joint(cur_q, tar_joint, err_limit=0.05):
    err = tar_joint - cur_q
    max_err_fab = np.fabs(err).max()
    if max_err_fab < err_limit:
        return tar_joint, False
    else:
        err_norm = err / max_err_fab
        return cur_q + err_norm * err_limit, True


def interp_arm(cur_q, tar_joint, grip_flag, use_gripper=True, err_limit=0.05):
    mid_joint = np.zeros(7 if use_gripper else 6)
    if use_gripper:
        mid_joint[:-1], interp_flag = interp_joint(
            cur_q[:-1],
            tar_joint,
            err_limit=err_limit,
        )
        mid_joint[-1], _ = interp_joint(
            cur_q[-1],
            1.33 if grip_flag else 0.2,
            err_limit=err_limit,
        )
    else:
        mid_joint, interp_flag = interp_joint(
            cur_q,
            tar_joint[:-1],
            err_limit=err_limit,
        )
    return mid_joint, interp_flag


def interp_vec(vec, norm_limit):
    norm = np.linalg.norm(vec)
    if norm < norm_limit:
        return vec, False
    else:
        return vec * (norm_limit / norm), True


def interp_se3(se3, pos_limit=0.1, rot_limit=0.1):
    mid_se3 = np.zeros_like(se3)
    pos_se3 = se3[:3]
    rot_se3 = se3[3:]

    mid_se3[:3], pos_interp_flag = interp_vec(pos_se3, pos_limit)
    mid_se3[3:], rot_interp_flag = interp_vec(rot_se3, rot_limit)

    return mid_se3, pos_interp_flag or rot_interp_flag
