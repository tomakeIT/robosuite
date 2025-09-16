import numpy as np

from robosuite.controllers.parts.gripper.gripper_controller import GripperController

class PositionGripController(GripperController):
    """
    简单的夹爪位置控制器：接收连续的绝对位置目标（通常归一化到 [-1, 1]），
    可选插值后线性映射到执行器控制范围，并作为 actuator ctrl 直接输出。
    """

    def __init__(
        self,
        sim,
        joint_indexes,
        actuator_range,
        input_max=1,
        input_min=-1,
        output_max=1,
        output_min=-1,
        policy_freq=20,
        qpos_limits=None,      # 目前未用到（如需裁剪可接入 set_goal_position）
        interpolator=None,
        use_action_scaling=True,
        **kwargs,
    ):
        super().__init__(
            sim,
            joint_indexes,
            actuator_range,
            part_name=kwargs.get("part_name", None),
            naming_prefix=kwargs.get("naming_prefix", None),
        )

        self.control_dim = len(joint_indexes["actuators"])

        # 输入与输出范围（用于 scale_action；最终到执行器范围的映射在 run_controller 内完成）
        self.input_max = self.nums2array(input_max, self.control_dim)
        self.input_min = self.nums2array(input_min, self.control_dim)
        self.output_max = self.nums2array(output_max, self.control_dim)
        self.output_min = self.nums2array(output_min, self.control_dim)

        self.position_limits = np.array(qpos_limits) if qpos_limits is not None else qpos_limits

        self.control_freq = policy_freq
        self.interpolator = interpolator
        self.use_action_scaling = use_action_scaling

        self.goal_qpos = None   # 存储的是“归一化位置目标”（默认 [-1, 1]）

    def set_goal(self, action, set_qpos=None):
        """
        设定目标位置。优先使用 set_qpos（绝对 ctrl 目标，未归一化）。
        若未提供 set_qpos，则 action 被视为归一化的绝对目标（通常在 [-1, 1]）。
        """
        self.update()

        if set_qpos is not None:
            # 直接使用绝对 ctrl 目标：反向映射为归一化，便于插值（可选）
            ctrl_range = np.stack([self.actuator_min, self.actuator_max], axis=-1)
            bias = 0.5 * (ctrl_range[:, 1] + ctrl_range[:, 0])
            weight = 0.5 * (ctrl_range[:, 1] - ctrl_range[:, 0])
            self.goal_qpos = np.clip((np.array(set_qpos) - bias) / weight, -1.0, 1.0)
        else:
            assert len(action) == self.control_dim, (
                f"Position command dim must equal control dim! Expected {self.control_dim}, got {len(action)}"
            )
            scaled = action
            if self.use_action_scaling:
                scaled = self.scale_action(action)
            self.goal_qpos = scaled

        if self.interpolator is not None:
            self.interpolator.set_goal(self.goal_qpos)

    def run_controller(self):
        """
        计算并返回执行器控制输入（位置目标，单位：actuator ctrl 单位）
        """
        if self.goal_qpos is None:
            # 若未设置目标，默认保持当前状态附近（取 0 作为归一化中点）
            self.set_goal(np.zeros(self.control_dim))

        self.update()

        # 归一化空间的期望位置
        if self.interpolator is not None:
            if self.interpolator.order == 1:
                desired_qpos_norm = self.interpolator.get_interpolated_goal()
            else:
                desired_qpos_norm = self.goal_qpos
        else:
            desired_qpos_norm = np.array(self.goal_qpos)

        # 将归一化位置映射到执行器 ctrl 范围
        self.pos = desired_qpos_norm
        ctrl_range = np.stack([self.actuator_min, self.actuator_max], axis=-1)
        bias = 0.5 * (ctrl_range[:, 1] + ctrl_range[:, 0])
        weight = 0.5 * (ctrl_range[:, 1] - ctrl_range[:, 0])
        self.pos = bias + weight * self.pos
        self.pos = np.clip(self.pos, self.actuator_min, self.actuator_max)

        super().run_controller()
        return self.pos

    def reset_goal(self):
        """
        将目标重置为当前关节位置（通过 ctrl 范围反归一化获取归一化目标）
        """
        ctrl_range = np.stack([self.actuator_min, self.actuator_max], axis=-1)
        bias = 0.5 * (ctrl_range[:, 1] + ctrl_range[:, 0])
        weight = 0.5 * (ctrl_range[:, 1] - ctrl_range[:, 0])

        # 用关节位置近似当前 ctrl（常见情况下相近），反归一化到 [-1,1]
        self.goal_qpos = np.clip((self.joint_pos - bias) / weight, -1.0, 1.0)

        if self.interpolator is not None:
            self.interpolator.set_goal(self.goal_qpos)

    @property
    def control_limits(self):
        return self.input_min, self.input_max

    @property
    def name(self):
        return "JOINT_POSITION"