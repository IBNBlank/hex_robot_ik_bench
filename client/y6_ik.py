#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2025 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2025-11-18
################################################################

import os, sys, argparse, json, time, csv
import copy

BASE_DIR = f"{os.path.dirname(os.path.abspath(__file__))}/.."
sys.path.append(BASE_DIR)
from utils import (
    END_POSE,
    INIT_JOINT,
    create_traj_trans_arr,
    interp_arm,
)

import numpy as np
from hex_zmq_servers import (
    HexRate,
    HEX_LOG_LEVEL,
    hex_log,
    HexMujocoArcherY6Client,
)
from hex_robo_utils import angle_norm
from hex_robo_utils import part2trans, trans2part, trans_inv
from hex_robo_utils import rot2euler, single_euler2rot
from hex_robo_utils import HexDynUtil


class HexDynUtilY6(HexDynUtil):

    def __init__(
            self,
            model_path: str,
            last_link: str,
            end_pose: np.ndarray = np.array(
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            gravity: np.ndarray = np.array([0, 0, -9.81]),
    ):
        super().__init__(
            model_path=model_path,
            last_link=last_link,
            end_pose=end_pose,
            gravity=gravity,
        )
        self.__trans_end_in_last = part2trans(end_pose[:3], end_pose[3:])
        self.__trans_last_in_end = trans_inv(self.__trans_end_in_last)
        self.__lower_limit, self.__upper_limit = self.get_limit()
        self.__analytic_dict = self.__cal_analytic_dict()

    def __cal_analytic_dict(self):
        fk_list = self.forward_kinematics(np.zeros(6))

        # trans values
        trans_ik0_in_base = np.eye(4)
        trans_ik0_in_base[2, 3] = fk_list[1][0][2]
        pos_last_in_ik456 = np.array(
            [fk_list[5][0][2] - fk_list[4][0][2], 0.0, 0.0])
        trans_ik6_in_last = trans_inv(
            part2trans(pos_last_in_ik456,
                       np.array([0.7071068, 0.0, 0.7071068, 0.0])))
        trans_ik6_in_end = self.__trans_last_in_end @ trans_ik6_in_last

        # length values
        l_ik3_to_ik456 = fk_list[4][0][2] - fk_list[3][0][2]
        l1 = fk_list[1][0][0] - fk_list[0][0][0]
        l2 = fk_list[2][0][2] - fk_list[1][0][2]
        l3_x = fk_list[3][0][0] - fk_list[2][0][0]
        l3_y = fk_list[3][0][2] - fk_list[2][0][2]
        l3 = np.sqrt(l3_x**2 + l3_y**2)

        # other values
        q2_offset = np.arctan2(l3_x, l3_y)
        min_norm = np.fabs(l2 - l3)
        max_norm = l2 + l3
        joint_rot_list = [
            # (inv, bias, axis)
            (1.0, 0.0, "z"),
            (1.0, -0.5 * np.pi, "y"),
            (1.0, 0.0, "y"),
            (1.0, 0.0, "y"),
            (1.0, 0.0, "z"),
            (1.0, 0.0, "x"),
        ]

        return {
            "trans_ik0_in_base": trans_ik0_in_base,
            "trans_ik6_in_end": trans_ik6_in_end,
            "l_ik3_to_ik456": l_ik3_to_ik456,
            "l1": l1,
            "l2": l2,
            "l3": l3,
            "q2_offset": q2_offset,
            "min_norm": min_norm,
            "max_norm": max_norm,
            "joint_rot_list": joint_rot_list,
        }

    def __triangle_theta(self, a, b, c):
        return np.arccos(
            np.clip((a**2 + b**2 - c**2) / (2.0 * a * b), -1.0, 1.0))

    def __single_joint_rot(self, q: float, idx: int):
        inv, bias, axis = self.__analytic_dict["joint_rot_list"][idx]
        return single_euler2rot(q * inv + bias, axis)

    def inverse_kinematics_analytic(
        self,
        tar_pose: tuple[np.ndarray, np.ndarray],
        start_q: np.ndarray,
        eps: float = 1e-3,
    ) -> tuple[bool, np.ndarray]:
        ik_success = True
        result_q = copy.deepcopy(start_q)
        trans_end_tar_in_base = copy.deepcopy(
            part2trans(
                tar_pose[0],
                tar_pose[1],
            ))
        trans_ik6_in_ik0 = trans_inv(
            self.__analytic_dict["trans_ik0_in_base"]
        ) @ trans_end_tar_in_base @ self.__analytic_dict["trans_ik6_in_end"]
        pos_ik456_in_ik0 = trans_ik6_in_ik0[:3, 3]
        rot_ik6_in_ik0 = trans_ik6_in_ik0[:3, :3]

        # q0
        xy_norm = np.linalg.norm(pos_ik456_in_ik0[:2])
        if xy_norm > eps:
            # print(f"xy_norm: {xy_norm}")
            result_q[0] = np.arctan2(pos_ik456_in_ik0[1], pos_ik456_in_ik0[0])
            delta_q0 = result_q[0] - start_q[0]
            if delta_q0 < -1.57:
                result_q[0] += np.pi
            elif delta_q0 > 1.57:
                result_q[0] -= np.pi
        rot_ik1_in_ik0 = self.__single_joint_rot(result_q[0], 0)

        # pos_ik3_in_ik1
        normal_workplane = np.array([
            -np.sin(result_q[0]),
            np.cos(result_q[0]),
            0.0,
        ])
        axis_to_proj = rot_ik6_in_ik0 @ np.array([1.0, 0.0, 0.0])
        axis_perp = np.dot(axis_to_proj, normal_workplane) * normal_workplane
        axis_in_plane = rot_ik1_in_ik0.T @ (axis_to_proj - axis_perp)
        norm_axis_in_plane = np.linalg.norm(axis_in_plane)
        axis_in_plane = axis_in_plane / norm_axis_in_plane
        pos_ik3_in_ik1 = rot_ik1_in_ik0.T @ pos_ik456_in_ik0 - axis_in_plane * self.__analytic_dict[
            "l_ik3_to_ik456"] - np.array(
                [self.__analytic_dict["l1"], 0.0, 0.0])
        norm_pos_ik3_in_ik1 = np.linalg.norm(pos_ik3_in_ik1) + 1e-6
        if norm_pos_ik3_in_ik1 < self.__analytic_dict["min_norm"]:
            pos_ik3_in_ik1 = pos_ik3_in_ik1 / norm_pos_ik3_in_ik1 * self.__analytic_dict[
                "min_norm"]
            norm_pos_ik3_in_ik1 = self.__analytic_dict["min_norm"]
            ik_success = False
        elif norm_pos_ik3_in_ik1 > self.__analytic_dict["max_norm"]:
            pos_ik3_in_ik1 = pos_ik3_in_ik1 / norm_pos_ik3_in_ik1 * self.__analytic_dict[
                "max_norm"]
            norm_pos_ik3_in_ik1 = self.__analytic_dict["max_norm"]
            ik_success = False

        # q1 and q2
        theta2 = self.__triangle_theta(
            self.__analytic_dict["l2"],
            self.__analytic_dict["l3"],
            norm_pos_ik3_in_ik1,
        )
        result_q[2] = np.pi - (theta2 + self.__analytic_dict["q2_offset"])
        if result_q[2] < 0.0:
            result_q[2] += 2.0 * np.pi
        theta_triangle = self.__triangle_theta(
            norm_pos_ik3_in_ik1,
            self.__analytic_dict["l2"],
            self.__analytic_dict["l3"],
        )
        theta_ik4 = np.arctan2(pos_ik3_in_ik1[2], pos_ik3_in_ik1[0])
        theta1 = theta_ik4 + theta_triangle
        result_q[1] = 0.5 * np.pi - theta1

        # rot_ik6_in_ik3
        rot_ik3_in_ik0 = rot_ik1_in_ik0 @ self.__single_joint_rot(
            result_q[1], 1) @ self.__single_joint_rot(result_q[2], 2)
        rot_ik6_in_ik3 = rot_ik3_in_ik0.T @ trans_ik6_in_ik0[:3, :3]

        # q3, q4, q5
        result_q[3:] = rot2euler(rot_ik6_in_ik3,
                                 format="yzx",
                                 last_euler=result_q[3:].copy())

        # check limit
        result_q = angle_norm(result_q)
        lower_mask = result_q < self.__lower_limit
        upper_mask = result_q > self.__upper_limit
        if np.any(lower_mask) or np.any(upper_mask):
            ik_success = False
            result_q[lower_mask] = self.__lower_limit[lower_mask]
            result_q[upper_mask] = self.__upper_limit[upper_mask]

        return ik_success, result_q


def wait_client_working(client, timeout: float = 5.0) -> bool:
    for _ in range(int(timeout * 10)):
        working = client.is_working()
        if working is not None and working["cmd"] == "is_working_ok":
            if hasattr(client, "seq_clear"):
                client.seq_clear()
            return True
        else:
            time.sleep(0.1)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.cfg)

    try:
        model_path = cfg["model_path"]
        last_link = cfg["last_link"]
        traj_center = np.array(cfg["traj_center"])
        traj_radius = cfg["traj_radius"]
        traj_period = cfg["traj_period"]
        traj_center_duration = cfg["traj_center_duration"]
        csv_dir = cfg["csv_dir"]
        mujoco_net_cfg = cfg["mujoco_net_cfg"]
    except KeyError as ke:
        missing_key = ke.args[0]
        raise ValueError(f"cfg is not valid, missing key: {missing_key}")

    mujoco_client = HexMujocoArcherY6Client(net_config=mujoco_net_cfg)
    dyn_util = HexDynUtilY6(
        model_path=model_path,
        last_link=last_link,
        end_pose=END_POSE,
    )
    state_hz = 500.0
    traj_trans_arr, traj_num = create_traj_trans_arr(
        traj_center,
        traj_radius,
        traj_period,
        traj_center_duration,
        state_hz,
    )
    traj_pos_arr, traj_quat_arr = trans2part(traj_trans_arr)

    # wait servers to work
    if not wait_client_working(mujoco_client):
        hex_log(HEX_LOG_LEVEL["err"], "mujoco server is not working")
        return

    # create CSV file for logging
    os.makedirs(csv_dir, exist_ok=True)
    csv_filename = f"{csv_dir}.csv"
    csv_file = open(csv_filename, 'w', newline='')
    csv_writer = csv.writer(csv_file)

    # write CSV header
    header = ['ts']
    pose_list = ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']
    for item in pose_list:
        header.append(f'tar_{item}')
    for item in pose_list:
        header.append(f'num_{item}')
    for item in pose_list:
        header.append(f'ana_{item}')
    for i in range(6):
        header.append(f'cur_q{i}')
    for i in range(6):
        header.append(f'num_q{i}')
    for i in range(6):
        header.append(f'ana_q{i}')

    csv_writer.writerow(header)
    hex_log(HEX_LOG_LEVEL["info"], f"CSV logging to: {csv_filename}")

    # work loop
    hz = 500.0
    rate = HexRate(hz)
    err_limit = 0.2
    tar_joint = INIT_JOINT.copy()
    try:
        cur_ts = None
        cur_q = None
        traj_idx = 0
        traj_fin_num = 0
        while True:
            # current states
            robot_states_hdr, robot_states = mujoco_client.get_states("robot")
            if robot_states_hdr is not None:
                cur_ts = robot_states_hdr["ts"][
                    "s"] * 1_000_000_000 + robot_states_hdr["ts"]["ns"]
                cur_q = robot_states[:, 0]
            else:
                cur_ts = None

            if cur_ts is not None:
                # interp joint
                mid_q = cur_q.copy()
                if tar_joint is not None:
                    mid_q, interp_flag = interp_arm(
                        cur_q,
                        tar_joint,
                        grip_flag=False,
                        use_gripper=True,
                        err_limit=err_limit,
                    )
                    # arrive target joint
                    if not interp_flag:
                        tar_joint = None
                else:
                    tar_pos, tar_quat = traj_pos_arr[traj_idx], traj_quat_arr[
                        traj_idx]

                    # numerical ik
                    num_success, num_q, num_err = dyn_util.inverse_kinematics(
                        (tar_pos, tar_quat), cur_q[:-1])
                    num_pos, num_quat = dyn_util.forward_kinematics(num_q)[-1]
                    if not num_success:
                        hex_log(HEX_LOG_LEVEL["warn"],
                                f"numerical ik failed, err: {num_err}")

                    # analytic ik
                    ana_success, ana_q = dyn_util.inverse_kinematics_analytic(
                        (tar_pos, tar_quat), cur_q[:-1])
                    ana_pos, ana_quat = dyn_util.forward_kinematics(ana_q)[-1]
                    if not ana_success:
                        hex_log(HEX_LOG_LEVEL["warn"], f"analytic ik failed")

                    mid_q, _ = interp_arm(
                        cur_q,
                        ana_q if ana_success else num_q,
                        grip_flag=False,
                        use_gripper=True,
                        err_limit=err_limit,
                    )

                    # log data to CSV
                    if robot_states_hdr is not None:
                        csv_row = [cur_ts]
                        csv_row.extend(tar_pos.tolist())
                        csv_row.extend(tar_quat.tolist())
                        csv_row.extend(num_pos.tolist())
                        csv_row.extend(num_quat.tolist())
                        csv_row.extend(ana_pos.tolist())
                        csv_row.extend(ana_quat.tolist())
                        csv_row.extend(cur_q[:-1].tolist())
                        csv_row.extend(num_q.tolist())
                        csv_row.extend(ana_q.tolist())
                        csv_writer.writerow(csv_row)

                    # update traj point
                    traj_idx += 1
                    if traj_idx >= traj_num:
                        traj_idx = 0
                        traj_fin_num += 1
                        print(f"traj finished {traj_fin_num} times")
                        if traj_fin_num >= 10:
                            break

                # set cmds
                _ = mujoco_client.set_cmds(mid_q)

            rate.sleep()
    finally:
        csv_file.close()
        hex_log(HEX_LOG_LEVEL["info"], f"CSV file closed: {csv_filename}")


if __name__ == '__main__':
    main()
