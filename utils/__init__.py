#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2025 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2025-11-09
################################################################

import numpy as np

END_POSE = np.array(
    [0.0, 0.0, 0.187, 0.7071068, 0.0, -0.7071068, 0.0],
    dtype=np.float64,
)
POSE_END_IN_STABLE = [
    np.array(
        [0.0, 0.0, -0.17],
        dtype=np.float64,
    ),
    np.array(
        [0.7071068, 0.0, -0.7071068, 0.0],
        dtype=np.float64,
    ),
]
from .traj import INIT_JOINT

from .traj import create_traj_joint_arr, create_traj_trans_arr
from .interp import interp_arm, interp_se3

__all__ = [
    # constants
    "END_POSE",
    "POSE_END_IN_STABLE",
    "INIT_JOINT",

    # traj
    "create_traj_joint_arr",
    "create_traj_trans_arr",

    # interp
    "interp_arm",
    "interp_se3",
]
