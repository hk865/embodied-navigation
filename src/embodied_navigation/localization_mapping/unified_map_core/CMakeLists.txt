cmake_minimum_required(VERSION 3.16)

# 统一地图核心可独立构建，仅依赖 C++17 标准库与 Eigen3。
project(unified_map_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED)

add_library(unified_map_core STATIC
    src/cluster_and_gray.cpp
    src/reversible_voxel_map.cpp
    src/multiview_normal_refine.cpp
    src/realtime_dynamic_filter.cpp
    src/selection_and_zupt.cpp
    src/temporal_visibility.cpp
    src/temporal_texture.cpp
    src/adaptive_surface.cpp
    src/inertial_interval.cpp
    src/retractable_lag.cpp
    src/surface_observation.cpp
    src/prediction_evaluator.cpp
)

target_compile_features(unified_map_core PUBLIC cxx_std_17)
target_include_directories(unified_map_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(unified_map_core PUBLIC Eigen3::Eigen)
set_target_properties(unified_map_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 离线因果预测误差评测命令行入口。
add_executable(eval_surface_prediction tools/eval_surface_prediction_main.cpp)
target_link_libraries(eval_surface_prediction PRIVATE unified_map_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_unified_map_core tests/test_unified_map_core.cpp)
    target_link_libraries(test_unified_map_core PRIVATE unified_map_core)
    add_test(NAME unified_map_core_operators COMMAND test_unified_map_core)

    add_executable(test_unified_surface_observation
        tests/test_unified_surface_observation.cpp
        tests/test_unified_surface_observation_extra.cpp
        tests/test_unified_surface_observation_core.cpp
        tests/test_unified_surface_observation_ledger.cpp
        tests/test_unified_surface_observation_eval.cpp
        tests/test_unified_surface_observation_guards.cpp
    )
    target_link_libraries(test_unified_surface_observation PRIVATE unified_map_core)
    add_test(NAME unified_surface_observation COMMAND test_unified_surface_observation)

    # 仅离线实验使用，无需 ROS。
    add_executable(audit_retirement_delays tools/audit_retirement_delays.cpp)
    target_link_libraries(audit_retirement_delays PRIVATE unified_map_core)
    add_executable(test_delayed_retraction tests/test_delayed_retraction.cpp)
    target_link_libraries(test_delayed_retraction PRIVATE unified_map_core)
    add_test(NAME delayed_retraction COMMAND test_delayed_retraction 1)
endif()
