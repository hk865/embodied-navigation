#pragma once

// 表面评测工具共用的数值参数解析。
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace embodied_navigation::unified_map {

inline size_t parse_size(const std::string &text, const std::string &name) {
    if (text.empty() ||
        !std::all_of(text.begin(), text.end(),
                     [](unsigned char c) { return c >= '0' && c <= '9'; })) {
        throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    }
    try {
        size_t consumed = 0;
        const unsigned long long value = std::stoull(text, &consumed, 10);
        if (consumed != text.size() || value > std::numeric_limits<size_t>::max()) {
            throw std::runtime_error(name + " 参数不是完整整数或超出范围");
        }
        return static_cast<size_t>(value);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    } catch (const std::out_of_range &) {
        throw std::runtime_error(name + " 参数超出整数范围");
    }
}

// 解析严格有限浮点参数：拒绝空串、空白、非数字、NaN、Inf 与尾随字符。
inline double parse_finite_double(const std::string &text, const std::string &name) {
    if (text.empty()) {
        throw std::runtime_error(name + " 参数必须为有限浮点数");
    }
    for (unsigned char c : text) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            throw std::runtime_error(name + " 参数不能包含空白字符");
        }
    }
    size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error(name + " 参数必须为有限浮点数");
    } catch (const std::out_of_range &) {
        throw std::runtime_error(name + " 参数超出有限浮点数范围");
    }
    if (consumed != text.size() || !std::isfinite(value)) {
        throw std::runtime_error(name + " 参数必须为有限浮点数");
    }
    return value;
}

} // 命名空间 embodied_navigation::unified_map
