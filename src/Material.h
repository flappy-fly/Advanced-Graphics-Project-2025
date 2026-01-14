#pragma once
#include "long_march.h"

// Simple material structure for ray tracing

struct Material {
    glm::vec3 base_color;
    float roughness;
    float metallic;

    float ior;            // 新增：折射率，默认 1.5 (玻璃)
    float transmission;   // 新增：透射度 0.0-1.0，默认 0.0

    uint32_t start_vertex_location;  // 顶点位置偏移
    uint32_t start_index_location;   // 索引偏移
    uint32_t start_normal_location;  // 法线偏移
    uint32_t start_tex_coord_location; //  UV偏移
    uint32_t start_tangent_location;   //  切线偏移

    int has_texture; // 0 = 纯色, 1 = 使用纹理（UV） 2 = 不用UV直接算地面
    int has_normal_map;
    int has_roughness_map;
    float padding; //占位

    glm::vec3 emissive; // 发光颜色和强度
    float padding2; // 保持 16 字节对齐

    Material() : base_color(0.8f), roughness(0.5f), metallic(0.0f),
        ior(1.5f), transmission(0.0f), emissive(0.0f){
        ResetOffsets();
    }

    Material(const glm::vec3& color, float rough = 0.5f, float metal = 0.0f, float io = 1.5f, float tra = 0.0f, const glm::vec3& emi= glm::vec3(0.0f))
        : base_color(color), roughness(rough), metallic(metal), ior(io), transmission(tra), emissive(emi){
        ResetOffsets();
    }
    void ResetOffsets() {
        start_vertex_location = 0;
        start_index_location = 0;
        start_normal_location = 0;
        start_tex_coord_location = 0;
        start_tangent_location = 0;
        has_texture = 0;
        has_normal_map = 0;
        has_roughness_map = 0;
        padding = 0;
        padding2 = 0;
    }
};