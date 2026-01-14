#include "Entity.h"

Entity::Entity(const std::string& obj_file_path, 
               const Material& material,
               const glm::mat4& transform)
    : material_(material)
    , transform_(transform)
    , mesh_loaded_(false) {
    
    LoadMesh(obj_file_path);
}

Entity::~Entity() {
    blas_.reset();
    index_buffer_.reset();
    vertex_buffer_.reset();
}

bool Entity::LoadMesh(const std::string& obj_file_path) {
    // Try to load the OBJ file
    std::string full_path = grassland::FindAssetFile(obj_file_path);
    
    if (mesh_.LoadObjFile(full_path) != 0) {
        grassland::LogError("Failed to load mesh from: {}", obj_file_path);
        mesh_loaded_ = false;
        return false;
    }

    if (mesh_.Normals() == nullptr) {
        // 参数 0.8f 是平滑阈值 (Threshold)。
        // 如果两个面的夹角余弦值 > 0.8 (即夹角很小)，就合并法线做平滑处理；
        // 否则就保留硬边。
        mesh_.GenerateNormals(0.8f);
        grassland::LogInfo("Auto-generated normals for {}", obj_file_path);
    }
    //检查并生成切线
    if (mesh_.Tangents() == nullptr) {
        mesh_.GenerateTangents();
        grassland::LogInfo("Auto-generated tangents for {}", obj_file_path);
    }

    grassland::LogInfo("Successfully loaded mesh: {} ({} vertices, {} indices)", 
                       obj_file_path, mesh_.NumVertices(), mesh_.NumIndices());
    
    mesh_loaded_ = true;
    return true;
}

void Entity::BuildBLAS(grassland::graphics::Core* core) {
    if (!mesh_loaded_) {
        grassland::LogError("Cannot build BLAS: mesh not loaded");
        return;
    }

    // Create vertex buffer
    size_t vertex_buffer_size = mesh_.NumVertices() * sizeof(glm::vec3);
    core->CreateBuffer(vertex_buffer_size, 
                      grassland::graphics::BUFFER_TYPE_DYNAMIC, 
                      &vertex_buffer_);
    vertex_buffer_->UploadData(mesh_.Positions(), vertex_buffer_size);

    // Create index buffer
    size_t index_buffer_size = mesh_.NumIndices() * sizeof(uint32_t);
    core->CreateBuffer(index_buffer_size, 
                      grassland::graphics::BUFFER_TYPE_DYNAMIC, 
                      &index_buffer_);
    index_buffer_->UploadData(mesh_.Indices(), index_buffer_size);

    // Build BLAS
    core->CreateBottomLevelAccelerationStructure(
        vertex_buffer_.get(), 
        index_buffer_.get(), 
        sizeof(glm::vec3), 
        &blas_);

    grassland::LogInfo("Built BLAS for entity");
}

