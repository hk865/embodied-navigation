"""在线刺激与封存核验共用高度和距离判据，不共享观测或运行状态。"""


def prone(head_z, hip_z, floor):
    return (head_z - floor < .65) & (hip_z - floor < .45)


def aid_pose(head_above_floor, patient_distance):
    return (head_above_floor < 1.2) & (patient_distance <= 1.45)
