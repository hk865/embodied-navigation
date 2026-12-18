# 从仓库根运行，复用在线前端翻译单元，不启动 ROS 节点。
layer := src/embodied_navigation/localization_mapping
front := $(layer)/live_frontend/live_frontend_core
core := $(layer)/unified_map_core
experiment := experiments/surface-scale-occupancy
ROS_PREFIX ?= /opt/ros/jazzy
native ?= $(PROJECT_DATA_ROOT)/embodied-navigation/build_cache/native_validation_20261108T124116Z/project/install/ros
ifndef out
$(error 缺少输出目录 out)
endif
VPATH := $(front)/src:$(core)/src:$(experiment)
CXXFLAGS := -std=gnu++17 -O2 -DNDEBUG -ffunction-sections -fdata-sections -pthread -fopenmp -DX86_ARCH -DEIGEN_HAS_CXX17_OVERALIGN=0
CPPFLAGS := -I$(core)/include -I$(front)/src -I$(front)/include -I$(front)/include/fast_livo2_core -I$(front)/include/fast_livo2_core/core -I$(layer)/live_map_shm
CPPFLAGS += $(shell pkg-config --cflags opencv4 pcl_common) -isystem $(native)/include -isystem $(ROS_PREFIX)/include $(addprefix -isystem ,$(wildcard $(ROS_PREFIX)/include/*/))
LDLIBS := -Wl,--gc-sections -lfmt -lopencv_core -lopencv_imgproc -lopencv_calib3d -lglog -lgflags -L$(ROS_PREFIX)/lib -lrclcpp -lrcutils
modules := unified_frontend_map unified_frontend_map_commit unified_frontend_map_query unified_frontend_map_texel_query unified_frontend_estimator_association unified_frontend_estimator unified_frontend_estimator_lidar unified_frontend_estimator_visual unified_frontend_estimator_joint live_surface_frame live_control reversible_voxel_map selection_and_zupt multiview_normal_refine cluster_and_gray adaptive_surface
objects := $(addprefix $(out)/,$(addsuffix .o,$(modules)))
.PHONY: kernels
kernels: $(objects)
$(out)/%.o: %.cpp
	@echo 编译 $<
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
$(out)/probe: $(out)/probe.o $(objects)
	@$(CXX) $(CXXFLAGS) $^ $(LDLIBS) -o $@
-include $(wildcard $(out)/*.d)

# 读取器固定在实验共同父提交，独立进程避免跨版本地图类型混用。
$(out)/export_observations: $(experiment)/export_observations.cpp $(reader)/src/surface_observation.cpp
	@$(CXX) -I$(reader)/include -isystem /usr/include/eigen3 $(CXXFLAGS) $^ -Wl,--gc-sections -o $@
