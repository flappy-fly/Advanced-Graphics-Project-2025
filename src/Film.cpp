#include "Film.h"

Film::Film(grassland::graphics::Core* core, int width, int height)
    : core_(core)
    , width_(width)
    , height_(height)
    , sample_count_(0) {
    
    CreateImages();
    Reset();
}

Film::~Film() {
    accumulated_color_image_.reset();
    accumulated_samples_image_.reset();
    output_image_.reset();
}

void Film::CreateImages() {
    // Create accumulated color image (RGBA32F for high precision accumulation)
    core_->CreateImage(width_, height_, 
                      grassland::graphics::IMAGE_FORMAT_R32G32B32A32_SFLOAT,
                      &accumulated_color_image_);
    
    // Create accumulated samples image (R32_SINT to count samples)
    core_->CreateImage(width_, height_, 
                      grassland::graphics::IMAGE_FORMAT_R32_SINT,
                      &accumulated_samples_image_);
    
    // Create output image (RGBA32F for final result)
    core_->CreateImage(width_, height_, 
                      grassland::graphics::IMAGE_FORMAT_R32G32B32A32_SFLOAT,
                      &output_image_);
}

void Film::Reset() {
    // Clear accumulated color to black
    std::unique_ptr<grassland::graphics::CommandContext> cmd_context;
    core_->CreateCommandContext(&cmd_context);
    cmd_context->CmdClearImage(accumulated_color_image_.get(), { {0.0f, 0.0f, 0.0f, 0.0f} });
    cmd_context->CmdClearImage(accumulated_samples_image_.get(), { {0, 0, 0, 0} });
    cmd_context->CmdClearImage(output_image_.get(), { {0.0f, 0.0f, 0.0f, 0.0f} });
    core_->SubmitCommandContext(cmd_context.get());
    
    sample_count_ = 0;
    grassland::LogInfo("Film accumulation reset");
}

float ACESFilm(float x) {
    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

void Film::DevelopToOutput() {
    // This would ideally be done in a compute shader for efficiency
    // For now, we'll do it on the CPU (simple but potentially slow)
    if (sample_count_ == 0) {
        return;
    }

    // Download accumulated color and samples
    size_t color_size = width_ * height_ * sizeof(float) * 4;
    std::vector<float> accumulated_colors(width_ * height_ * 4);
    accumulated_color_image_->DownloadData(accumulated_colors.data());

    // Divide by sample count to get average
    std::vector<float> output_colors(width_ * height_ * 4);
  /*  for (int i = 0; i < width_ * height_ * 4; i++) {
        output_colors[i] = accumulated_colors[i] / static_cast<float>(sample_count_);
    }*/
    for (int i = 0; i < width_ * height_ * 4; i += 4) {
        float count = static_cast<float>(sample_count_);

        // --- A. 求平均值 (得到线性的 Radiance) ---
        float r = accumulated_colors[i + 0] / count;
        float g = accumulated_colors[i + 1] / count;
        float b = accumulated_colors[i + 2] / count;
        float a = accumulated_colors[i + 3] / count;
        
        // --- B. 增加曝光 (Exposure) ---
        // 建议在这里乘 1.5 或 2.0，你会发现颜色立刻亮了起来
        float exposure = 2.0f;
        r *= exposure; g *= exposure; b *= exposure;

        r = ACESFilm(r);
        g = ACESFilm(g);
        b = ACESFilm(b);

        // --- C. 色调映射 (Reinhard Tone Mapping) ---
        // 这一步是把 HDR 转为 LDR
       /* r = r / (r + 1.0f);
        g = g / (g + 1.0f);
        b = b / (b + 1.0f);*/

        // --- D. 伽马校正 (Gamma Correction) ---
        // 将线性空间转回显示器使用的 sRGB 空间
       /* r = pow(std::max(0.0f, r), 1.0f / 2.2f);
        g = pow(std::max(0.0f, g), 1.0f / 2.2f);
        b = pow(std::max(0.0f, b), 1.0f / 2.2f);*/
        
        output_colors[i + 0] = r;
        output_colors[i + 1] = g;
        output_colors[i + 2] = b;
        output_colors[i + 3] = a;
    }

    // Upload to output image
    output_image_->UploadData(output_colors.data());
}

void Film::Resize(int width, int height) {
    if (width == width_ && height == height_) {
        return;
    }

    width_ = width;
    height_ = height;

    // Recreate images with new dimensions
    accumulated_color_image_.reset();
    accumulated_samples_image_.reset();
    output_image_.reset();

    CreateImages();
    Reset();
    
    grassland::LogInfo("Film resized to {}x{}", width, height);
}

