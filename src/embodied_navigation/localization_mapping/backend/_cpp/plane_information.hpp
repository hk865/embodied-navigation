#pragma once

// 输入为连续行主序，输出顺序为固面位姿块、共享面消元后的位姿块与梯度。
int plane_measurement_information(const double* pose_rows, const double* plane_rows,
    const double* weights, const double* residuals, int count, const double* plane_precision,
    double* independent, double* effective, double* gradient);
