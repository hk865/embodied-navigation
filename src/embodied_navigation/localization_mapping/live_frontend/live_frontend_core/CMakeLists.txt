cmake_minimum_required(VERSION 3.10)
project(live_frontend_core)

set(CMAKE_BUILD_TYPE "Release")

# Default to C++17
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -fexceptions")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0 -g")
# Keep Eigen/PCL alignment ABI compatible with the distro-provided binaries.
# -march=native may enable wider vector alignment than the installed PCL build,
# which corrupts PointCloud containers across shared-library/template calls.
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -funroll-loops")

add_definitions(-DX86_ARCH)

# 传播、预处理和主循环仍使用 OpenMP 计时。估计器骨架不指定残差并行策略。
find_package(OpenMP REQUIRED)
add_compile_options(${OpenMP_CXX_FLAGS})

# Dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(dynanav_sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Sophus REQUIRED)
find_package(vikit_common REQUIRED)
find_package(vikit_ros REQUIRED)
find_package(Boost REQUIRED COMPONENTS thread)
find_package(fmt REQUIRED)

# Sophus compat
if(NOT Sophus_INCLUDE_DIRS AND TARGET Sophus::Sophus)
  get_target_property(Sophus_INCLUDE_DIRS Sophus::Sophus INTERFACE_INCLUDE_DIRECTORIES)
endif()
if(NOT Sophus_LIBRARIES AND TARGET Sophus::Sophus)
  set(Sophus_LIBRARIES Sophus::Sophus)
endif()

# =============================================
# shared library: live_frontend_core
# =============================================
# 拆分后的活动翻译单元清单（每个文件均 <= 95,000 B）。
# LIVMapper：主流程、配置初始化、入口同步、发布器、后端桥接。
set(LIV_MAPPER_SOURCES
  src/LIVMapper.cpp
  src/liv_config_init.cpp
  src/liv_ingress_sync.cpp
  src/liv_publishers.cpp
  src/liv_backend_bridge.cpp
)
# 统一前端可逆地图与单先验联合估计器（替代旧版双图与串联滤波器）。
set(UNIFIED_FRONTEND_SOURCES
  src/unified_frontend_map.cpp
  src/unified_frontend_map_query.cpp
  src/unified_frontend_map_texel_query.cpp
  src/unified_frontend_map_commit.cpp
  src/unified_frontend_map_delta.cpp
  src/unified_frontend_estimator.cpp
  src/unified_frontend_estimator_lidar.cpp
  src/unified_frontend_estimator_association.cpp
  src/unified_frontend_estimator_visual.cpp
  src/unified_frontend_estimator_joint.cpp
)
# unified_map_core 采用显式源清单而非 add_subdirectory：该目录不是 ROS 包，
# 显式清单可避免 install/export 规则渗入，并让 ament_export_targets 保持零摩擦。
set(UNIFIED_MAP_CORE_SOURCES
  ../../unified_map_core/src/adaptive_surface.cpp
  ../../unified_map_core/src/cluster_and_gray.cpp
  ../../unified_map_core/src/inertial_interval.cpp
  ../../unified_map_core/src/multiview_normal_refine.cpp
  ../../unified_map_core/src/realtime_dynamic_filter.cpp
  ../../unified_map_core/src/retractable_lag.cpp
  ../../unified_map_core/src/reversible_voxel_map.cpp
  ../../unified_map_core/src/selection_and_zupt.cpp
  ../../unified_map_core/src/temporal_texture.cpp
  ../../unified_map_core/src/temporal_visibility.cpp
)

add_library(live_frontend_core SHARED
  src/runner.cpp
  src/backend/snapshot_bridge.cpp
  src/live_control.cpp
  src/IMU_Processing.cpp
  src/frame.cpp
  src/preprocess.cpp
  src/live_surface_frame.cpp
  src/utils.cpp
  ${LIV_MAPPER_SOURCES}
  ${UNIFIED_FRONTEND_SOURCES}
  ${UNIFIED_MAP_CORE_SOURCES}
)

target_include_directories(live_frontend_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/fast_livo2_core>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/fast_livo2_core/core>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../live_map_shm>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../unified_map_core/include>
    # 安装前缀下两套头文件共用 include/ 根：本包是 fast_livo2_core/...，
    # unified_map_core 是 embodied_navigation/unified_map_core/...，两者都必须可解析。
    $<INSTALL_INTERFACE:include>
    # 兼容既有调用方按裸文件名 include（如 "common_lib.h"、"voxel_map.h"）的习惯。
    $<INSTALL_INTERFACE:include/fast_livo2_core>
)

target_include_directories(live_frontend_core
  SYSTEM PUBLIC
    ${EIGEN3_INCLUDE_DIR}
    ${PCL_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${Sophus_INCLUDE_DIRS}
)
# vikit_common headers: use find_package(vikit_common) + ament_target_dependencies
# instead of raw source path (CMake >=3.28 disallows source paths in INTERFACE includes)

# Direct include path for vikit_ros (camera_loader.h needed at compile time)
# TODO: remove when camera_loader.h is separated from vikit_ros
target_include_directories(live_frontend_core PRIVATE
    ${vikit_ros_INCLUDE_DIRS}
)

set(deps
  std_msgs
  rclcpp
  geometry_msgs
  nav_msgs
  sensor_msgs
  dynanav_sensor_msgs
  visualization_msgs
  cv_bridge
  image_transport
  pcl_ros
  pcl_conversions
  tf2_ros
  livox_ros_driver2
  vikit_common
)
ament_target_dependencies(live_frontend_core ${deps})

# 链接接口按“公共头是否暴露该依赖”分两类，避免下游被迫 find_package 本包的内部实现库：
#   PUBLIC  —— include/ 下的公共头直接 #include 的依赖，下游编译时必须能解析：
#              nlohmann/json.hpp（boundary_timing.h 等）、pcl/*（types.h、vio.h）、
#              opencv2/*（common_lib.h）、sophus/se3.hpp（common_lib.h）、
#              vikit/*（frame.h、vio.h，来自 vikit_common）与 boost/noncopyable.hpp（仅头文件）。
#   PRIVATE —— 只在 src/ 实现里使用的库，符号已进本 .so，不进入下游链接行：
#              Boost::thread（frame.cpp 等内部线程原语）、vikit_ros（camera_loader.h 仅在实现内）、
#              fmt 与 OpenMP。
# 这样 ament_export_targets 导出的 INTERFACE_LINK_LIBRARIES 只需再 find_package 公共头依赖，
# 不会再出现下游“找不到 Boost::thread / vikit_ros::vikit_ros 目标”的生成期错误。
# 注意：上面的 ament_target_dependencies 用的是 plain 签名（无关键字），CMake 禁止同一目标
# 混用 plain 与 PUBLIC/PRIVATE 关键字，故公共项继续用 plain 调用，私有项改走 LINK_LIBRARIES
# 属性（只进链接行，不进 INTERFACE_LINK_LIBRARIES，等价于 target_link_libraries(... PRIVATE ...)）。
target_link_libraries(live_frontend_core
  nlohmann_json::nlohmann_json
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${Sophus_LIBRARIES}
  vikit_common::vikit_common
  Boost::headers
)
set_property(TARGET live_frontend_core APPEND PROPERTY LINK_LIBRARIES
  ${Boost_LIBRARIES}
  vikit_ros::vikit_ros
  fmt::fmt
)
if(OpenMP_CXX_FOUND)
  set_property(TARGET live_frontend_core APPEND PROPERTY LINK_LIBRARIES OpenMP::OpenMP_CXX)
endif()

# Install
install(TARGETS live_frontend_core
  EXPORT live_frontend_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/
  DESTINATION include
)

# unified_map_core 不是 ROS 包，但 unified_frontend_map.hpp / unified_frontend_estimator.hpp 会以
# embodied_navigation/unified_map_core/*.hpp 全路径 include 它，因此必须随本包一起安装；
# 否则只有安装前缀的下游（live_frontend_ros）会在编译期缺头文件。
# 源目录末尾的斜杠保留 include/ 下的 embodied_navigation/ 顶层，与 $<INSTALL_INTERFACE:include> 对齐。
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../unified_map_core/include/
  DESTINATION include
)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../../live_map_shm/live_map_shm.hpp
  DESTINATION include/fast_livo2_core
)

ament_export_targets(live_frontend_core HAS_LIBRARY_TARGET)
# 导出 PUBLIC 接口里出现的全部非 ROS 包：deps 已含 ROS 消息/PCL/vikit_common，
# 这里补齐 nlohmann_json、Sophus 与 Boost（Boost::headers 仅头文件，无需 COMPONENTS）。
# PRIVATE 的 Boost::thread / vikit_ros / fmt / OpenMP 已不在链接接口里，故不再导出。
ament_export_dependencies(${deps} nlohmann_json Sophus Boost)

# 统一前端 CTest：每个测试文件独立可执行，失败返回非零并输出 PASS JSON。
# 测试目标直接链接 live_frontend_core，并补齐与核心库相同的公共头与链接依赖，
# 使测试既能引用 src/ 下的内部头，也能独立解析 ROS/PCL/OpenCV/Sophus/vikit 头。
include(CTest)
if(BUILD_TESTING)
  enable_testing()
  set(UNIFIED_FRONTEND_TEST_NAMES
    unified_frontend_map_structure_test
    unified_frontend_map_ray_reset_test
    unified_frontend_estimator_math_test
    unified_frontend_estimator_joint_test
    unified_frontend_corridor_test
    unified_frontend_remediation_test
  )
  foreach(test_name IN LISTS UNIFIED_FRONTEND_TEST_NAMES)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_include_directories(${test_name} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${vikit_ros_INCLUDE_DIRS}
    )
    ament_target_dependencies(${test_name} ${deps})
    target_link_libraries(${test_name}
      live_frontend_core
      nlohmann_json::nlohmann_json
      ${PCL_LIBRARIES}
      ${OpenCV_LIBRARIES}
      ${Sophus_LIBRARIES}
      vikit_common::vikit_common
      Boost::headers
    )
    set_property(TARGET ${test_name} APPEND PROPERTY LINK_LIBRARIES
      ${Boost_LIBRARIES}
      vikit_ros::vikit_ros
      fmt::fmt
    )
    if(OpenMP_CXX_FOUND)
      set_property(TARGET ${test_name} APPEND PROPERTY LINK_LIBRARIES OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
    # 测试进程的间接/动态依赖需要 ROS 资源与共享库搜索路径；把配置期环境注入
    # CTest，使 ctest 在未预先 source ROS/依赖前缀的新 shell 中也能直接运行。
    set(_test_env)
    if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
      list(APPEND _test_env "LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}")
    endif()
    if(NOT "$ENV{AMENT_PREFIX_PATH}" STREQUAL "")
      list(APPEND _test_env "AMENT_PREFIX_PATH=$ENV{AMENT_PREFIX_PATH}")
    endif()
    if(_test_env)
      set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "${_test_env}")
    endif()
  endforeach()
endif()

ament_package()
