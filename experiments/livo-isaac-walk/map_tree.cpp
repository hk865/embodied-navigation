// 保留原与整叶对照入口，逐扫读取和写图逻辑供局部撤销实验共用。
#include "map_driver.hpp"

int main(int argc, char** argv) {
    return map_driver<retirement::History>(argc, argv);
}
