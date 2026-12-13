cmake_minimum_required(VERSION 3.10)
project(live_frontend_ros)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -fexceptions")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -funroll-loops")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(live_frontend_core REQUIRED)
find_package(vikit_common REQUIRED)
find_package(vikit_ros REQUIRED)
find_package(image_transport REQUIRED)
find_package(Sophus REQUIRED)
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Boost REQUIRED COMPONENTS thread)
find_package(Eigen3 REQUIRED)
find_package(fmt REQUIRED)

add_executable(live_frontend_mapping src/main.cpp)

target_include_directories(live_frontend_mapping
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../live_frontend_core/include/fast_livo2_core/core
)

set(deps
  rclcpp
  live_frontend_core
  vikit_common
  vikit_ros
  image_transport
)
ament_target_dependencies(live_frontend_mapping ${deps})

target_link_libraries(live_frontend_mapping
  live_frontend_core::live_frontend_core
)

install(TARGETS live_frontend_mapping
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/decompress_images.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  config
  launch
  rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
