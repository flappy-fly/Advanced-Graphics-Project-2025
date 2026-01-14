#pragma once
#include "long_march.h"
#include "Entity.h"
#include "Material.h"
#include <vector>
#include <memory>

struct EmissiveTriangle {
    glm::vec3 v0;    // 三个顶点
    float area;              // 面积（用于计算 PDF）
    glm::vec3 v1;
    float p1;
    glm::vec3 v2;
    float p2;
    glm::vec3 normal;        // 表面法线
    float p3;
    glm::vec3 emissive;      // 发光颜色
    float p4;
    EmissiveTriangle() {
        v0 = v1 = v2 = normal = emissive = glm::vec3(0.0f);
        area = p1 = p2 = p3 = p4 = 0.0f;
    }
};

// Scene manages a collection of entities and builds the TLAS
class Scene {
public:
    Scene(grassland::graphics::Core* core);
    ~Scene();

    // Add an entity to the scene
    void AddEntity(std::shared_ptr<Entity> entity);

    // Remove all entities
    void Clear();

    // Build/rebuild the TLAS from all entities
    void BuildAccelerationStructures();

    // Update TLAS instances (e.g., for animation)
    void UpdateInstances();

    // Get the TLAS for rendering
    grassland::graphics::AccelerationStructure* GetTLAS() const { return tlas_.get(); }

    // Get materials buffer for all entities
    grassland::graphics::Buffer* GetMaterialsBuffer() const { return materials_buffer_.get(); }

    // Get all entities
    const std::vector<std::shared_ptr<Entity>>& GetEntities() const { return entities_; }

    // Get number of entities
    size_t GetEntityCount() const { return entities_.size(); }

    size_t GetEmissiveTriangleCount() const { return  emissive_triangles_.size(); }


    grassland::graphics::Buffer* GetGlobalVertexBuffer() const { return global_vertex_buffer_.get(); }
    grassland::graphics::Buffer* GetGlobalIndexBuffer() const { return global_index_buffer_.get(); }

    grassland::graphics::Buffer* GetGlobalNormalBuffer() const { return global_normal_buffer_.get(); }
    grassland::graphics::Buffer* GetGlobalTexCoordBuffer() const { return global_tex_coord_buffer_.get(); }
    grassland::graphics::Buffer* GetGlobalTangentBuffer() const { return global_tangent_buffer_.get(); }

    grassland::graphics::Buffer* GetEmissiveTriangleBuffer() const {
        return emissive_triangle_buffer_.get();
    }

private:
    void UpdateMaterialsBuffer();

    grassland::graphics::Core* core_;
    std::vector<std::shared_ptr<Entity>> entities_;
    std::unique_ptr<grassland::graphics::AccelerationStructure> tlas_;
    std::unique_ptr<grassland::graphics::Buffer> materials_buffer_;


    std::unique_ptr<grassland::graphics::Buffer> global_vertex_buffer_;
    std::unique_ptr<grassland::graphics::Buffer> global_index_buffer_;

    std::unique_ptr<grassland::graphics::Buffer> global_normal_buffer_;
    std::unique_ptr<grassland::graphics::Buffer> global_tex_coord_buffer_;
    std::unique_ptr<grassland::graphics::Buffer> global_tangent_buffer_;

    std::vector<EmissiveTriangle> emissive_triangles_;
    std::unique_ptr<grassland::graphics::Buffer> emissive_triangle_buffer_;

};

