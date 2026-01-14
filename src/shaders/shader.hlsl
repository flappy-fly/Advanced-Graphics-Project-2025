struct CameraInfo
{
    float4x4 screen_to_camera;
    float4x4 camera_to_world;
};

struct Material
{
    float3 base_color;
    float roughness;
    float metallic;
    float ior;
    float transmission;
    uint start_vertex_location;
    uint start_index_location;
    uint start_normal_location;
    uint start_tex_coord_location;
    uint start_tangent_location;
    int has_texture;
    int has_normal_map;
    int has_roughness_map;
    float padding;
    float3 emissive;
    float padding2;
};

struct PointLight
{
    float3 position;
    float p1;
    float3 intensity;
    float p2;
};

struct EmissiveTriangle
{
    float3 v0;
    float area;
    float3 v1;
    float p1;
    float3 v2;
    float p2;
    float3 normal;
    float p3;
    float3 emissive;
    float p4;
};

struct SceneInfo
{
    int material_count;
    int emissive_tri_count;
    int point_light_count;
    float padding;
};

struct HoverInfo
{
    int hovered_entity_id;
};

RaytracingAccelerationStructure as : register(t0, space0);
RWTexture2D<float4> output : register(u0, space1);
ConstantBuffer<CameraInfo> camera_info : register(b0, space2);
StructuredBuffer<Material> materials : register(t0, space3);
ConstantBuffer<HoverInfo> hover_info : register(b0, space4);
RWTexture2D<int> entity_id_output : register(u0, space5);
RWTexture2D<float4> accumulated_color : register(u0, space6);
RWTexture2D<int> accumulated_samples : register(u0, space7);


StructuredBuffer<float3> global_vertices : register(t0, space8);
StructuredBuffer<uint> global_indices : register(t0, space9);
StructuredBuffer<float3> global_normals : register(t0, space10);
StructuredBuffer<float2> global_uvs : register(t0, space11);
StructuredBuffer<float3> global_tangents : register(t0, space12);

//HDR 纹理和采样器
Texture2D<float4> environment_map : register(t0, space13);
SamplerState g_sampler : register(s0, space14);

Texture2D<float4> albedo_texture : register(t0, space15);

Texture2D<float4> normal_texture : register(t0, space16);

Texture2D<float4> roughness_texture : register(t0, space17);

StructuredBuffer<PointLight> point_lights : register(t0, space18);

StructuredBuffer<EmissiveTriangle> emissive_triangles : register(t0, space19);

ConstantBuffer<SceneInfo> scene_info : register(b0, space20);

float3 Sanitize(float3 x, float bound = 500.0)
{
    return (any(isnan(x)) || any(isinf(x)) || any(x > bound) || any(x < -bound)) ? float3(0, 0, 0) : x;
}

static const float PI = 3.14159265359;


// --- PBR 核心函数 ---

// 1. D项: Trowbridge-Reitz GGX (法线分布函数)
float D_GGX(float NdotH, float roughness)
{
    float a2 = roughness * roughness;
    a2 = a2 * a2;
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-7);
}

// 2. G项: Smith 几何遮蔽 (Schlick-GGX 近似)
float G_SchlickGGX(float NdotV, float k)
{
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-7);
}

float G_Smith(float NdotV, float NdotL, float roughness)
{
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    return G_SchlickGGX(NdotV, k) * G_SchlickGGX(NdotL, k);
}

// 3. F项: Schlick 菲涅尔
float3 F_Schlick(float cosTheta, float3 F0)
{
    return F0 + (1.0 - F0) * pow(max(1.0 - cosTheta, 0.0), 5.0);
}

// 4. 重要性采样 GGX (生成微表面法线 H)
float3 SampleGGX(float2 xi, float3 N, float roughness)
{
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cosTheta = sqrt(max(0.0, (1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-7)));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    
    float3 H = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
    
    // 构建正交基将 H 转到世界空间
    float3 up = abs(N.z) < 0.999 ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 tangent = normalize(cross(up, N));
    float3 bitangent = cross(N, tangent);
    
    return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

// 1. MIS 权重函数 (Power Heuristic)
float PowerHeuristic(float a, float b)
{
    float a2 = a * a;
    float b2 = b * b;
    return a2 / max(a2 + b2, 1e-7);
}
float Get_BSDF_PDF(float3 N, float3 V, float3 L, float roughness, float metallic, float spec_chance)
{
    float3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);
    float NdotL = max(dot(N, L), 0.0);

    float pdf_diff = NdotL / PI;
    float D = D_GGX(NdotH, roughness);
    float pdf_spec = D * NdotH / max(4.0 * VdotH, 1e-7);

    return lerp(pdf_diff, pdf_spec, spec_chance);
}


float2 DirectionToUV(float3 dir)
{
    float u = 0.5 + atan2(dir.z, dir.x) / (2 * PI);
    float v = 0.5 - asin(dir.y) / PI;
    return float2(u, v);
}


uint next_u32(inout uint state)
{
    uint state_old = state;
    state = state_old * 747796405u + 2891336453u;
    uint word = ((state_old >> ((state_old >> 28u) + 4u)) ^ state_old) * 277803737u;
    return (word >> 22u) ^ word;
}

float next_rand(inout uint state)
{
    return float(next_u32(state)) / 4294967296.0;
}

float3 sample_hemisphere_cosine(float3 normal, inout uint seed)
{
    float r1 = next_rand(seed);
    float r2 = next_rand(seed);
    
    float3 up = abs(normal.z) < 0.999 ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 tangent = normalize(cross(up, normal));
    float3 bitangent = cross(normal, tangent);
    
    float phi = 2.0 * 3.1415926 * r1;
    float cos_theta = sqrt(r2);
    float sin_theta = sqrt(1.0 - r2);
    
    float3 local_dir = float3(
        sin_theta * cos(phi),
        sin_theta * sin(phi),
        cos_theta
    );
    return normalize(tangent * local_dir.x + bitangent * local_dir.y + normal * local_dir.z);
}

struct RayPayload
{
    float3 throughput;
    float3 origin;
    float3 direction;
    uint seed;
    bool hit;
    bool stop;
    uint instance_id;
    float3 emitted_light; // 新增：记录当前交点发出的光
    
    // --- 新增：为了 NEE 计算需要传回的数据 ---
    float3 hit_pos;
    float3 hit_normal;
    float3 hit_albedo;
    float hit_roughness;
    float hit_metallic;
    float3 hit_f0; // 记录交点处的基础反射率
    
    float last_pdf; // 新增：刚才 BSDF 采样出那个方向的概率
    float spec_chance; // 新增：刚才采样时 Specular 分支的概率
    float hit_dist; // 新增：记录交点距离
    float hit_area; // 新增：如果是光源，记录面积
    bool is_shadow_ray;
    float shadow_transmission; // 新增：传回撞击点的透明度
    float wavelength; // 波长，范围通常在 380nm (紫) 到 780nm (红)
};

static const float3 MAX_RADIANCE = float3(50.0, 50.0, 50.0);

    
static const float LENS_RADIUS = 0.00f; // 光圈大小：0.0 是针孔，0.2 非常糊
static const float FOCUS_DIST = 4.5f; // 对焦距离，这个距离的目标是清晰的
static const float3 CAM_VELOCITY = float3(0.0f, 0.0f, 0.0f); // 模拟相机水平向右快速移动
 
// 一个通用的波长转 RGB 的近似函数
float3 WavelengthToRGB(float lambda)
{
    float3 color;
    if (lambda >= 380 && lambda < 440)
    {
        color = float3(-(lambda - 440) / (440 - 380), 0.0, 1.0);
    }
    else if (lambda >= 440 && lambda < 490)
    {
        color = float3(0.0, (lambda - 440) / (490 - 440), 1.0);
    }
    else if (lambda >= 490 && lambda < 510)
    {
        color = float3(0.0, 1.0, -(lambda - 510) / (510 - 490));
    }
    else if (lambda >= 510 && lambda < 580)
    {
        color = float3((lambda - 510) / (580 - 510), 1.0, 0.0);
    }
    else if (lambda >= 580 && lambda < 645)
    {
        color = float3(1.0, -(lambda - 645) / (645 - 580), 0.0);
    }
    else if (lambda >= 645 && lambda <= 780)
    {
        color = float3(1.0, 0.0, 0.0);
    }
    else
    {
        color = float3(0.0, 0.0, 0.0);
    }

    // 强度修正：靠近光谱边缘（紫/红）的光强度会减弱
    float factor;
    if (lambda >= 380 && lambda < 420)
        factor = 0.3 + 0.7 * (lambda - 380) / (420 - 380);
    else if (lambda >= 420 && lambda < 701)
        factor = 1.0;
    else if (lambda >= 701 && lambda <= 780)
        factor = 0.3 + 0.7 * (780 - lambda) / (780 - 701);
    else
        factor = 0.0;
    
    return color * factor;
}

[shader("raygeneration")]void RayGenMain()
{
    uint2 pixel_coords = DispatchRaysIndex().xy;
    uint2 screen_size = DispatchRaysDimensions().xy;
    int frame_count = accumulated_samples[pixel_coords];
    uint seed = pixel_coords.x + pixel_coords.y * screen_size.x + uint(frame_count) * 54321u;
    uint seed2 = seed + 12345u;
    
    float2 pixel_center = (float2) pixel_coords + float2(0.5, 0.5);
    //antialiasing
    pixel_center += float2(next_rand(seed) - 0.5, next_rand(seed) - 0.5);

    float2 uv = pixel_center / float2(screen_size);
    uv.y = 1.0 - uv.y;
    float2 d = uv * 2.0 - 1.0;
  
    float4 origin = mul(camera_info.camera_to_world, float4(0, 0, 0, 1));
    float4 target = mul(camera_info.screen_to_camera, float4(d, 1, 1));
    float4 direction = mul(camera_info.camera_to_world, float4(target.xyz, 0));
    float t_min = 0.001;
    float t_max = 10000.0;
    
    RayPayload payload;
    payload.throughput = float3(1, 1, 1);
    payload.stop = false;
    payload.seed = seed;
    payload.instance_id = -1;
    payload.last_pdf = 1.0;
    next_rand(seed2);
    float wavelength = lerp(380.0, 780.0, next_rand(seed2));
    
    float3 ray_dir = normalize(mul((float3x3) camera_info.camera_to_world, target.xyz));
    float3 cam_pos = mul(camera_info.camera_to_world, float4(0, 0, 0, 1)).xyz;
    
    // 运动模糊 采样快门时间
    float shutter_time = next_rand(seed); // 随机生成 0~1 的时间点
    
    // 计算该时间点的相机位置 
    float3 moving_cam_pos = cam_pos + (CAM_VELOCITY * shutter_time);

//  找到焦平面上的点
    
    float3 p_focus = cam_pos + ray_dir * FOCUS_DIST;

//  在透镜圆盘上随机偏移起点
    float r1_lens = next_rand(seed);
    float r2_lens = next_rand(seed);
    float angle = 2.0 * PI * r1_lens;
    float r_lens = LENS_RADIUS * sqrt(r2_lens);
    float dx = r_lens * cos(angle);
    float dy = r_lens * sin(angle);

    float3 cam_right = camera_info.camera_to_world[0].xyz;
    float3 cam_up = camera_info.camera_to_world[1].xyz;
   // float3 modified_origin = cam_pos + cam_right * dx + cam_up * dy;
    float3 modified_origin = moving_cam_pos + cam_right * dx + cam_up * dy;
//  生成最终射线
    RayDesc ray;
    ray.Origin = modified_origin;
    ray.Direction = normalize(p_focus - modified_origin);
    ray.TMin = t_min;
    ray.TMax = t_max;
    
    
    
    float3 final_color = float3(0, 0, 0);
    
   /* // 1. 获取点光源的数量
    uint num_point_lights, light_stride;
    point_lights.GetDimensions(num_point_lights, light_stride);
    //发光三角形
    uint num_emissive_tris, tri_stride;
    emissive_triangles.GetDimensions(num_emissive_tris, tri_stride);*/
    uint num_point_lights = scene_info.point_light_count;
    uint num_emissive_tris = scene_info.emissive_tri_count;
    for (int i = 0; i < 10; ++i)
    {
        //wavelength = lerp(380.0, 780.0, next_rand(seed));
        // 每次追踪前重置
        payload.emitted_light = float3(0, 0, 0);
        payload.hit = false;
        payload.is_shadow_ray = 0;
        payload.wavelength = wavelength;
        //wavelength;
        TraceRay(
        as,
        RAY_FLAG_NONE, // 这里必须是 NONE 或 CULL_BACK_FACING，不能是 ACCEPT_FIRST_HIT
        0xFF, // 这里必须是 0xFF，保证能撞到所有物体
        0, 1, 0,
        ray,
        payload
    );
        payload.throughput = Sanitize(payload.throughput, 50.0);
        if (!payload.hit)
        {
            // HDR 采样
            // 计算 UV 坐标
            float2 uv = DirectionToUV(normalize(ray.Direction));
            
            // 采样 HDR 纹理
            // mipmap level 0 (最高清晰度)
            float3 env_color = environment_map.SampleLevel(g_sampler, uv, 0).rgb;
            
            // 钳制最高亮度 (Firefly Clamp)
            // 如果某个通道超过 20，就强制截断。这个值可以自己调，越小噪点越少，但光照越平。
            float max_radiance = 20.0;
            env_color = min(env_color, float3(max_radiance, max_radiance, max_radiance));
            
            final_color += payload.throughput * env_color;
            
            break;
        }
        // --- 修改这里解决重复计算 ---
        if (any(payload.emitted_light > 0.0))
        {
            if (i == 0)
            {
                // 第一跳直接撞灯，累加（为了让灯泡本身看起来是亮的）
                final_color += payload.throughput * payload.emitted_light;
            }
            else
            {
                float distSq = payload.hit_dist * payload.hit_dist;
                float cosL = max(dot(payload.hit_normal, -ray.Direction), 0.0);
                float pdf_light = (1.0 / max(num_emissive_tris, 1.0)) * (1.0 / payload.hit_area) * (distSq / max(cosL, 1e-7));
            
            // 计算权重并累加
                float weight = PowerHeuristic(payload.last_pdf, pdf_light);
                final_color += payload.throughput * min(MAX_RADIANCE, payload.emitted_light * weight);
            }
        }
        if (payload.stop)
            break;
        
        //点光源
        float3 P = payload.hit_pos;
        float3 N = payload.hit_normal;
        float3 V = -ray.Direction;

        // 遍历所有点光源
        for (uint light_idx = 0; light_idx < num_point_lights; ++light_idx)
            if (any(point_lights[light_idx].intensity > 0.0))
            {
                float3 L_vector = point_lights[light_idx].position - P;
                float dist = length(L_vector);
                float3 L = normalize(L_vector);

                float NdotL = dot(N, L);
                if (NdotL > 0)
                {
                // 1. 可见性测试 (Shadow Ray)
                    RayDesc shadowRay;
                    shadowRay.Origin = P + N * 0.001; // 防止自遮挡
                    shadowRay.Direction = L;
                    shadowRay.TMin = 0.001;
                    shadowRay.TMax = dist - 0.001; // 只检测到光源为止

                    RayPayload shadowPayload = (RayPayload) 0;
                    shadowPayload.hit = false;
                // 使用简单的探测，如果撞到任何东西就代表被遮挡
                    shadowPayload.is_shadow_ray = 1;
                    TraceRay(as, RAY_FLAG_NONE, 0xFF, 0, 1, 0, shadowRay, shadowPayload);

                    if (!shadowPayload.hit)
                    {
                    // 2. 计算 BRDF (简单的合并计算)
                        float rough = payload.hit_roughness;
                        float3 F0 = payload.hit_f0;
                    
                    // 计算中间变量
                        float3 H = normalize(V + L);
                        float NdotV = max(dot(N, V), 1e-7);
                        float NdotH = max(dot(N, H), 1e-7);
                        float VdotH = max(dot(V, H), 1e-7);

                    // D, G, F 项
                        float D = D_GGX(NdotH, rough);
                        float G = G_Smith(NdotV, NdotL, rough);
                        float3 F = F_Schlick(VdotH, F0);

                        float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-7);
                        float3 diff = payload.hit_albedo * (1.0 - F) * (1.0 - payload.hit_metallic) / PI;

                    // 3. 累加贡献：(BRDF * Cos * Intensity) / Dist^2
                        float3 light_contrib = (diff + spec) * NdotL * point_lights[light_idx].intensity / (dist * dist);
                        final_color += payload.throughput * min(MAX_RADIANCE, light_contrib);
                    }
                }
            }
          // 1. 随机选一个三角形
        uint tri_idx = min(uint(next_rand(payload.seed) * num_emissive_tris), num_emissive_tris - 1);
        EmissiveTriangle tri = emissive_triangles[tri_idx];
        if (any(tri.emissive > 0.0))
        {
    // 2. 在三角形内随机采样一个点 L (重心坐标采样)
            float r1 = sqrt(next_rand(payload.seed));
            float r2 = next_rand(payload.seed);
            float u = 1.0 - r1;
            float v = r1 * (1.0 - r2);
            float w = r1 * r2;
            float3 L_pos = u * tri.v0 + v * tri.v1 + w * tri.v2;

            float3 L_vector = L_pos - P;
            float distSq = dot(L_vector, L_vector);
            float dist = sqrt(distSq);
            float3 L = L_vector / dist;

            float NdotL = dot(N, L);
            float cosL = dot(tri.normal, -L); // 光源表面的 cos

    // 只有两面相对时才有光
            if (NdotL > 0.0 && cosL > 0.0)
            {
        // 3. 可见性测试 (Shadow Ray)
                float3 current_shadow_origin = P + N * 0.001;
                float3 transmission_factor = float3(1.0, 1.0, 1.0); // 阴影颜色乘数
                bool visible = true;
                for (int hop = 0; hop < 3; hop++)
                {
                    RayDesc shadowRay;
                    shadowRay.Origin = current_shadow_origin;
                    shadowRay.Direction = L;
                    shadowRay.TMin = 0.001;
                    shadowRay.TMax = dist - 0.001; // dist 是 P 到光源 L_pos 的距离

                    RayPayload shadowPayload = (RayPayload) 0;
                    shadowPayload.is_shadow_ray = true;
                    shadowPayload.hit = false;

                    TraceRay(as, RAY_FLAG_NONE, 0xFF, 0, 1, 0, shadowRay, shadowPayload);

                    if (!shadowPayload.hit)
                    {
        // 没撞到任何东西，说明看到灯了
                        break;
                    }
                    else
                    {
                        if (shadowPayload.shadow_transmission > 0.01)
                        {
            // 撞到了透明物体！
            // 1. 减少能量（如果是彩色玻璃，这里可以乘 mat.base_color）
                            transmission_factor *= (shadowPayload.shadow_transmission * shadowPayload.hit_albedo);
            // 2. 偏移起点，继续往后射 (跳过这个物体)
                            current_shadow_origin = current_shadow_origin + L * (shadowPayload.hit_dist + 0.001);
            
            // 如果能量扣光了，也直接判定为遮挡
                            if (length(transmission_factor) < 0.01)
                            {
                                visible = false;
                                break;
                            }
                        }
                        else
                        {
            // 撞到了不透明物体，彻底遮挡
                            visible = false;
                            break;
                        }
                    }
                }

                if (visible)
                {
    // ... 这里算 BRDF, PDF ...
    // 最后累加时乘上穿透系数 transmission_factor
                    cosL = max(cosL, 0.01);
                    distSq = max(distSq, 0.01);
            // 4. 计算 BRDF (复用之前的 Principled BSDF 逻辑)
                    float3 F0 = payload.hit_f0;
                    float3 H = normalize(V + L);
                    float NdotV = max(dot(N, V), 1e-7);
                    float NdotH = max(dot(N, H), 1e-7);
                    float VdotH = max(dot(V, H), 1e-7);

                    float D = D_GGX(NdotH, payload.hit_roughness);
                    float G = G_Smith(NdotV, NdotL, payload.hit_roughness);
                    float3 F = F_Schlick(VdotH, F0);

                    float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-7);
                    float3 diff = payload.hit_albedo * (1.0 - F) * (1.0 - payload.hit_metallic) / PI;

                    float pdf_light = (1.0 / float(num_emissive_tris)) * (1.0 / tri.area) * (distSq / max(cosL, 1e-7));
                    float pdf_bsdf = Get_BSDF_PDF(N, V, L, payload.hit_roughness, payload.hit_metallic, payload.spec_chance);
            
                    float weight = PowerHeuristic(pdf_light, pdf_bsdf);
                    float3 light_contrib = (diff + spec) * NdotL * tri.emissive / max(pdf_light, 1e-4) * weight;
                    
                    
                    final_color += payload.throughput * min(Sanitize(light_contrib *  transmission_factor), MAX_RADIANCE);
                }
            }
        }
        
        
        ray.Origin = payload.origin;
        ray.Direction = payload.direction;

    }
   // payload.wavelength = lerp(380.0, 780.0, next_rand(seed));
    //wavelength = lerp(380.0, 780.0, next_rand(seed));
    float3 sw = WavelengthToRGB(wavelength);
    float3 spectral_weight = sw / float3(0.5661, 0.3687, 0.2650);
 //   spectral_weight = float3(1.0, 1.0, 1.0);
    final_color = Sanitize(final_color);
    final_color = clamp(final_color, 0.0, 20.0) * spectral_weight;
    output[pixel_coords] = float4(final_color, 1);
    float4 prev_color = accumulated_color[pixel_coords];
    int prev_samples = accumulated_samples[pixel_coords];
    accumulated_color[pixel_coords] = prev_color + float4(final_color, 1);
    accumulated_samples[pixel_coords] = prev_samples + 1;
    entity_id_output[pixel_coords] = payload.instance_id;
}

[shader("miss")]void MissMain(inout RayPayload payload)
{
    payload.hit = false;
    payload.instance_id = -1;
}



[shader("closesthit")]void ClosestHitMain(inout RayPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    payload.hit = true;
    uint instance_id = InstanceID();
    payload.instance_id = instance_id;
    payload.hit_dist = RayTCurrent(); // 记录距离
    
    
  
    // --- 1. 读取基础几何数据 ---
    Material mat = materials[instance_id];
    if (payload.is_shadow_ray)
    {
        // 传回该物体的透明度。如果是玻璃(transmission=1.0)，射线就能穿过去
        payload.shadow_transmission = mat.transmission;
        payload.hit_albedo = mat.base_color;//假设透明物体没有用texture
        return;
    }
    if (any(mat.emissive > 0.0))
    {
        payload.emitted_light = mat.emissive;
        payload.stop = true;
        payload.last_pdf = 0.0;
        float3 v0 = global_vertices[mat.start_vertex_location + global_indices[mat.start_index_location + PrimitiveIndex() * 3 + 0]];
        float3 v1 = global_vertices[mat.start_vertex_location + global_indices[mat.start_index_location + PrimitiveIndex() * 3 + 1]];
        float3 v2 = global_vertices[mat.start_vertex_location + global_indices[mat.start_index_location + PrimitiveIndex() * 3 + 2]];
        
        // 转换到世界空间
        v0 = mul(ObjectToWorld3x4(), float4(v0, 1.0)).xyz;
        v1 = mul(ObjectToWorld3x4(), float4(v1, 1.0)).xyz;
        v2 = mul(ObjectToWorld3x4(), float4(v2, 1.0)).xyz;
        
        payload.hit_normal = normalize(cross(v1 - v0, v2 - v0));
        if (dot(payload.hit_normal, WorldRayDirection()) > 0.0)
        {
            payload.hit_normal = -payload.hit_normal;
        }
        payload.hit_area = 0.5 * length(cross(v1 - v0, v2 - v0)); //光源通常被视为平整的发光面，所以不用normalmap
        return; // <--- 直接结束，后面的插值和复杂计算都不跑了
    }
    
    uint global_tri_start = mat.start_index_location + PrimitiveIndex() * 3;
    uint idx0 = global_indices[global_tri_start + 0];
    uint idx1 = global_indices[global_tri_start + 1];
    uint idx2 = global_indices[global_tri_start + 2];
  
    float3 bary = float3(1.0 - attr.barycentrics.x - attr.barycentrics.y, attr.barycentrics.x, attr.barycentrics.y);
    float3 hit_pos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();

    // --- 2. 准备法线/UV/切线 ---
    float3 world_normal = normalize(mul((float3x3) ObjectToWorld3x4(), global_normals[mat.start_normal_location + idx0] * bary.x 
        + global_normals[mat.start_normal_location + idx1] * bary.y + global_normals[mat.start_normal_location + idx2] * bary.z));

    float2 current_uv = (mat.has_texture == 2) ? hit_pos.xz * 0.5 :
        (global_uvs[mat.start_tex_coord_location + idx0] * bary.x +
         global_uvs[mat.start_tex_coord_location + idx1] * bary.y +
         global_uvs[mat.start_tex_coord_location + idx2] * bary.z);

    // --- 3. 采样贴图 ---
    float3 current_albedo = mat.base_color;
    if (mat.has_texture > 0)
    {
        current_albedo = pow(max(albedo_texture.SampleLevel(g_sampler, current_uv, 0).rgb, 0.0), 2.2);
    }

    if (mat.has_normal_map == 1)
    {
        float3 T = (mat.has_texture == 2) ? float3(1, 0, 0) :
            normalize(mul((float3x3) ObjectToWorld3x4(),
                global_tangents[mat.start_tangent_location + idx0] * bary.x +
                global_tangents[mat.start_tangent_location + idx1] * bary.y +
                global_tangents[mat.start_tangent_location + idx2] * bary.z)); //world_tangent
        
        // 鲁棒的 TBN 构建，防止 T 与 N 平行导致 NaN
        if (abs(dot(T, world_normal)) > 0.99)
            T = (abs(world_normal.z) < 0.99) ? float3(0, 0, 1) : float3(1, 0, 0);
        T = normalize(T - dot(T, world_normal) * world_normal);
        float3 B = cross(world_normal, T);
        float3 map_n = normal_texture.SampleLevel(g_sampler, current_uv, 0).rgb * 2.0 - 1.0;
        world_normal = normalize(mul(map_n, float3x3(T, B, world_normal)));
    }

    float rough = (mat.has_roughness_map == 1) ? roughness_texture.SampleLevel(g_sampler, current_uv, 0).r : mat.roughness;
    rough = clamp(rough, 0.02, 1.0);
    
        // --- 4. 判定进入/离开与折射率 ---
    float3 V = -normalize(WorldRayDirection());
    float3 N = world_normal; // 原始法线
    
    float n1 = 1.0; // 空气折射率
    float n2 = max(mat.ior, 1.0);
    
    // 核心判定：V和N的点积。如果 > 0，光线从外面射入；如果 < 0，光线从内部射出
    bool entering = dot(V, N) > 0.0;
    float eta = entering ? (n1 / n2) : (n2 / n1);
    
    // shading_normal 始终指向视线 V 这一侧
    float3 shading_normal = entering ? N : -N;
    float NdotV = max(dot(V, shading_normal), 1e-7);

    // --- 5. 计算反射概率 (Fresnel) ---
    // 非金属的基础反射率 F0 由 IOR 决定
    float f0_ior = pow((n1 - n2) / (n1 + n2), 2.0);
    float3 F0 = lerp(float3(f0_ior, f0_ior, f0_ior), current_albedo, mat.metallic);
    float3 F = F_Schlick(NdotV, F0);
    
    // 决定反射概率 (取RGB分量最大值，并根据金属度调整)
    float spec_chance = lerp(clamp(max(F.r, max(F.g, F.b)), 0.1, 0.9), 1.0, mat.metallic);
    
    // 5.5填充 NEE 所需数据
    payload.hit_pos = hit_pos;
    payload.hit_normal = shading_normal;
    payload.hit_albedo = current_albedo;
    payload.hit_roughness = rough;
    payload.hit_metallic = mat.metallic;
    payload.hit_f0 = F0; // 传给 RayGen
    payload.spec_chance = spec_chance; // [MIS 新增] 传回当前的反射概率

    // --- 6. 随机采样决策 ---
    float rnd = next_rand(payload.seed);

    if (rnd < spec_chance)
    {
        // === 分支 A: 镜面反射 (Specular) ===
        float2 xi = float2(next_rand(payload.seed), next_rand(payload.seed));
        float3 H = SampleGGX(xi, shading_normal, rough);
        float3 L = normalize(reflect(-V, H));

        float NdotL = dot(shading_normal, L);
        if (NdotL > 0)
        {
            float VdotH = max(dot(V, H), 1e-7);
            float NdotH = max(dot(shading_normal, H), 1e-7);
            float G = G_Smith(NdotV, NdotL, rough);
            float3 F_spec = F_Schlick(VdotH, F0);

            // 权重 = (F * G * VdotH) / (NdotV * NdotH * spec_chance)
            payload.throughput *= (F_spec * G * VdotH) / max(NdotV * NdotH * spec_chance, 1e-7);
            payload.direction = L;
            payload.origin = hit_pos + shading_normal * 0.001; // 反射向外偏移
            
            // [MIS 新增]: 计算 Specular 分支采样到 L 的 PDF
            float D = D_GGX(NdotH, rough);
            float pdf_spec = D * NdotH / max(4.0 * VdotH, 1e-7);
            payload.last_pdf = pdf_spec * spec_chance; // 必须乘以选择该分支的概率
        }
        else
        {
            payload.stop = true;
            payload.last_pdf = 0.0;
        }
    }
    else
    {
        // 判定进入折射还是漫反射
        float rnd2 = next_rand(payload.seed);
        if (rnd2 < mat.transmission)
        {
            // === 分支 B: 折射 (Refraction) ===
            // 只有非金属才折射，金属没有折射。
            
            float lambda = payload.wavelength;
        // 柯西公式简化版。0.02是色散系数，可以根据需求调整。
        // 我们把 550nm (绿光) 作为基准 IOR
            float base_ior = max(mat.ior, 1.0);
            float dispersion = 0.02;
            float eta_lambda = base_ior + dispersion * (1.0 / pow(lambda / 550.0, 2.0) - 1.0);

            float current_eta = entering ? (1.0 / eta_lambda) : eta_lambda;
            float3 L_refract = refract(-V, shading_normal, current_eta);
            
            
            // 检查全反射 (Total Internal Reflection)
            if (length(L_refract) < 0.01)
            {
                // TIR 发生时，光线被迫反射
                payload.direction = reflect(-V, shading_normal);
                payload.origin = hit_pos + shading_normal * 0.001;
            }
            else
            {
                
                payload.direction = normalize(L_refract);
        // --- 核心修改：这里不再乘 spectral_weight ---
                payload.throughput *= current_albedo / max(1.0 - spec_chance, 1e-7);
                payload.origin = hit_pos - shading_normal * 0.001;
              /*  payload.direction = normalize(L_refract);
                // 折射权重补偿
                    // 1. 获取光谱颜色
                float3 sw = WavelengthToRGB(lambda);
                
                float3 spectral_weight = sw / float3(0.5661,0.3687, 0.2650);
                payload.throughput *= (current_albedo * spectral_weight) / max(1.0 - spec_chance, 1e-7);
                payload.origin = hit_pos - shading_normal * 0.001; // 折射向内偏移*/
            }
            // [MIS 新增]: 理想折射是 Delta 分布（概率无限大），不参与 MIS 权重
            // 设为 0 可以让下一跳撞灯时，NEE 拿到 100% 的权重
            payload.last_pdf = 0.0;
        }
        else
        {
            // === 分支 C: 漫反射 (Diffuse) ===
            float3 L = sample_hemisphere_cosine(shading_normal, payload.seed);
            
            // 权重 = Albedo * (1 - Metallic) / (1 - spec_chance)
            payload.throughput *= current_albedo * (1.0 - mat.metallic) / max((1.0 - spec_chance) * (1.0 - mat.transmission), 1e-7);
            payload.direction = L;
            payload.origin = hit_pos + shading_normal * 0.001; // 漫反射向外偏移
            
             // [MIS 新增]: 计算 Diffuse 分支采样到 L 的 PDF
            float NdotL = max(dot(shading_normal, L), 1e-7);
            float pdf_diff = NdotL / PI;
            payload.last_pdf = pdf_diff * (1.0 - spec_chance) * (1.0 - mat.transmission);
        }
    }

    // --- 7. 俄罗斯轮盘赌 ---
    if (payload.stop == true)
        return;
    float p = max(payload.throughput.r, max(payload.throughput.g, payload.throughput.b));
    if (p < 0.1)
    {
        if (next_rand(payload.seed) < p)
        {
            payload.throughput /= max(p, 1e-7);
            payload.last_pdf *= p;
        }
        else
            payload.stop = true;
    }
}