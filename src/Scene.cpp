#include "Scene.h"

Scene::Scene(grassland::graphics::Core* core)
    : core_(core) {
}

Scene::~Scene() {
    Clear();
}

void Scene::AddEntity(std::shared_ptr<Entity> entity) {
    if (!entity || !entity->IsValid()) {
        grassland::LogError("Cannot add invalid entity to scene");
        return;
    }

    // Build BLAS for the entity
    entity->BuildBLAS(core_);
    
    entities_.push_back(entity);
    grassland::LogInfo("Added entity to scene (total: {})", entities_.size());
}

void Scene::Clear() {
    entities_.clear();
    tlas_.reset();
    materials_buffer_.reset();
}

void Scene::BuildAccelerationStructures() {
    if (entities_.empty()) {
        grassland::LogWarning("No entities to build acceleration structures");
        return;
    }

    // Create TLAS instances from all entities
    std::vector<grassland::graphics::RayTracingInstance> instances;
    instances.reserve(entities_.size());

    for (size_t i = 0; i < entities_.size(); ++i) {
        auto& entity = entities_[i];
        if (entity->GetBLAS()) {
            // Create instance with entity's transform
            // instanceCustomIndex is used to index into materials buffer
            // Convert mat4 to mat4x3 (drop the last row which is always [0,0,0,1] for affine transforms)
            glm::mat4x3 transform_3x4 = glm::mat4x3(entity->GetTransform());
            
            auto instance = entity->GetBLAS()->MakeInstance(
                transform_3x4,
                static_cast<uint32_t>(i),  // instanceCustomIndex for material lookup
                0xFF,                       // instanceMask
                0,                          // instanceShaderBindingTableRecordOffset
                grassland::graphics::RAYTRACING_INSTANCE_FLAG_NONE
            );
            instances.push_back(instance);
        }
    }

    // Build TLAS
    core_->CreateTopLevelAccelerationStructure(instances, &tlas_);
    grassland::LogInfo("Built TLAS with {} instances", instances.size());

    // Update materials buffer
    UpdateMaterialsBuffer();
}

void Scene::UpdateInstances() {
    if (!tlas_ || entities_.empty()) {
        return;
    }

    // Recreate instances with updated transforms
    std::vector<grassland::graphics::RayTracingInstance> instances;
    instances.reserve(entities_.size());

    for (size_t i = 0; i < entities_.size(); ++i) {
        auto& entity = entities_[i];
        if (entity->GetBLAS()) {
            // Convert mat4 to mat4x3
            glm::mat4x3 transform_3x4 = glm::mat4x3(entity->GetTransform());
            
            auto instance = entity->GetBLAS()->MakeInstance(
                transform_3x4,
                static_cast<uint32_t>(i),
                0xFF,
                0,
                grassland::graphics::RAYTRACING_INSTANCE_FLAG_NONE
            );
            instances.push_back(instance);
        }
    }

    // Update TLAS
    tlas_->UpdateInstances(instances);
}
void Scene::UpdateMaterialsBuffer() {
    grassland::LogInfo("DEBUG: sizeof(Material) = {},sizeof(EmissiveTriangle) = {}", sizeof(Material), sizeof(EmissiveTriangle));
    if (entities_.empty()) {
        return;
    }

    // Collect all materials vertices indices

    std::vector<glm::vec3> all_vertices;
    std::vector<uint32_t> all_indices;
    std::vector<Material> materials;

    std::vector<glm::vec3> all_normals;    
    std::vector<glm::vec2> all_tex_coords; 
    std::vector<glm::vec3> all_tangents;  

    materials.reserve(entities_.size());

    emissive_triangles_.clear();

    for (const auto& entity : entities_) {
        Material mat = entity->GetMaterial();

        mat.start_vertex_location = static_cast<uint32_t>(all_vertices.size());
        mat.start_index_location = static_cast<uint32_t>(all_indices.size());

        mat.start_normal_location = static_cast<uint32_t>(all_normals.size());
        mat.start_tex_coord_location = static_cast<uint32_t>(all_tex_coords.size());
        mat.start_tangent_location = static_cast<uint32_t>(all_tangents.size());

        materials.push_back(mat);

        const auto& mesh = entity->GetMesh();


        {
            const auto* ptr = mesh.Positions();
            const glm::vec3* start = reinterpret_cast<const glm::vec3*>(ptr);
            all_vertices.insert(all_vertices.end(), start, start + mesh.NumVertices());
        }

        {
            const uint32_t* start = mesh.Indices();
            all_indices.insert(all_indices.end(), start, start + mesh.NumIndices());
        }

        if (mesh.Normals()) {
            const auto* ptr = mesh.Normals();
            const glm::vec3* start = reinterpret_cast<const glm::vec3*>(ptr);
            all_normals.insert(all_normals.end(), start, start + mesh.NumVertices());
        }
        else {
            // 如果模型没有法线，填入默认值 (0,1,0)
            all_normals.insert(all_normals.end(), mesh.NumVertices(), glm::vec3(0, 1, 0));
        }

        if (mesh.TexCoords()) {
            const auto* ptr = mesh.TexCoords();
            const glm::vec2* start = reinterpret_cast<const glm::vec2*>(ptr);
            all_tex_coords.insert(all_tex_coords.end(), start, start + mesh.NumVertices());
        }
        else {
            // 默认 UV (0,0)
            all_tex_coords.insert(all_tex_coords.end(), mesh.NumVertices(), glm::vec2(0, 0));
        }

        if (mesh.Tangents()) {
            const auto* ptr = mesh.Tangents();
            const glm::vec3* start = reinterpret_cast<const glm::vec3*>(ptr);
            all_tangents.insert(all_tangents.end(), start, start + mesh.NumVertices());
        }
        else {
            // 默认切线 (1,0,0)
            all_tangents.insert(all_tangents.end(), mesh.NumVertices(), glm::vec3(1, 0, 0));
        }

        if (glm::length(mat.emissive) > 0.001f) {
            glm::mat4 transform = entity->GetTransform();

            // 提取每一组三角形（3个索引为一个三角形）
            for (uint32_t i = 0; i < mesh.NumIndices(); i += 3) {
                uint32_t i0 = mesh.Indices()[i];
                uint32_t i1 = mesh.Indices()[i + 1];
                uint32_t i2 = mesh.Indices()[i + 2];
                const glm::vec3* pos_ptr = reinterpret_cast<const glm::vec3*>(mesh.Positions());
                // 关键：必须把局部坐标转为世界坐标！
                glm::vec3 v0 = glm::vec3(transform * glm::vec4(pos_ptr[i0], 1.0f));
                glm::vec3 v1 = glm::vec3(transform * glm::vec4(pos_ptr[i1], 1.0f));
                glm::vec3 v2 = glm::vec3(transform * glm::vec4(pos_ptr[i2], 1.0f));

                EmissiveTriangle tri;
                tri.v0 = v0; tri.v1 = v1; tri.v2 = v2;
                tri.normal = glm::normalize(glm::cross(v1 - v0, v2 - v0));
                tri.area = 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0));
                tri.emissive = mat.emissive;

                emissive_triangles_.push_back(tri);
            }
        }

    }

    // Create/update buffer
   /* auto UploadBuffer = [&](std::unique_ptr<grassland::graphics::Buffer>& buffer, const void* data, size_t size, size_t size2) {
        size = size * size2;
        if (!buffer || buffer->Size() < size) {
            core_->CreateBuffer(size, grassland::graphics::BUFFER_TYPE_DYNAMIC, &buffer);
        }

        if (size > 0) {
            buffer->UploadData(data, size);
        }
    };*/
    auto UploadBuffer = [&](std::unique_ptr<grassland::graphics::Buffer>& buffer, const void* data, size_t count, size_t element_size) {
        size_t size = count * element_size;
        // 如果大小变了，必须重新创建，否则 Shader 的 GetDimensions 会拿到旧的大小
        if (!buffer || buffer->Size() != size) {
            core_->CreateBuffer(size, grassland::graphics::BUFFER_TYPE_DYNAMIC, &buffer);
        }
        if (size > 0) {
            buffer->UploadData(data, size);
        }
        };
    if (!emissive_triangles_.size())emissive_triangles_.push_back(EmissiveTriangle());//防止buffer为空

    UploadBuffer(materials_buffer_, materials.data(), materials.size() , sizeof(Material));
    UploadBuffer(global_vertex_buffer_, all_vertices.data(), all_vertices.size() , sizeof(glm::vec3));
    UploadBuffer(global_index_buffer_, all_indices.data(), all_indices.size() , sizeof(uint32_t));

    UploadBuffer(global_normal_buffer_, all_normals.data(), all_normals.size() , sizeof(glm::vec3));
    UploadBuffer(global_tex_coord_buffer_, all_tex_coords.data(), all_tex_coords.size() , sizeof(glm::vec2));
    UploadBuffer(global_tangent_buffer_, all_tangents.data(), all_tangents.size() , sizeof(glm::vec3));
    UploadBuffer(emissive_triangle_buffer_, emissive_triangles_.data(), emissive_triangles_.size() , sizeof(EmissiveTriangle));

    grassland::LogInfo("Scene Updated: {} Verts, {} Normals, {} UVs, {} EmissiveTriangles, {} Materials, {} Indices, {} Tangents",
        all_vertices.size(), all_normals.size(), all_tex_coords.size(), emissive_triangles_.size(), materials.size(), all_indices.size(), all_tangents.size());

    }

    
