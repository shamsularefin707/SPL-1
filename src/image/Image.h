#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <stdexcept>

namespace fer {

// Row-major order: index = (y * width + x) * channels + c.
class Image {
public:
    Image();

    Image(int width, int height, int channels, uint8_t initialValue = 0);

    Image(int width, int height, int channels, const std::vector<uint8_t>& data);

    Image(int width, int height, int channels, std::vector<uint8_t>&& data);

    Image(const Image& other);

    Image& operator=(const Image& other);

    Image(Image&& other) noexcept;

    Image& operator=(Image&& other) noexcept;

    ~Image() = default;

    int width() const noexcept { return width_; }

    int height() const noexcept { return height_; }

    int channels() const noexcept { return channels_; }

    size_t totalPixels() const noexcept {
        return static_cast<size_t>(width_) * static_cast<size_t>(height_);
    }

    size_t totalBytes() const noexcept {
        return totalPixels() * static_cast<size_t>(channels_);
    }

    bool empty() const noexcept {
        return width_ <= 0 || height_ <= 0 || channels_ <= 0 || data_.empty();
    }

    bool isValid() const noexcept {
        return !empty() && (data_.size() == totalBytes());
    }

    uint8_t getPixel(int x, int y, int channel) const;

    uint8_t getPixel(int x, int y) const {
        return getPixel(x, y, 0);
    }

    void setPixel(int x, int y, int channel, uint8_t value);

    void setPixel(int x, int y, uint8_t value) {
        setPixel(x, y, 0, value);
    }

    // No bounds checking.
    uint8_t getPixelFast(int x, int y, int channel) const noexcept {
        return data_[(static_cast<size_t>(y) * static_cast<size_t>(width_) + static_cast<size_t>(x))
                     * static_cast<size_t>(channels_) + static_cast<size_t>(channel)];
    }

    uint8_t getPixelFast(int x, int y) const noexcept {
        return getPixelFast(x, y, 0);
    }

    // No bounds checking.
    void setPixelFast(int x, int y, int channel, uint8_t value) noexcept {
        data_[(static_cast<size_t>(y) * static_cast<size_t>(width_) + static_cast<size_t>(x))
              * static_cast<size_t>(channels_) + static_cast<size_t>(channel)] = value;
    }

    void setPixelFast(int x, int y, uint8_t value) noexcept {
        setPixelFast(x, y, 0, value);
    }

    const uint8_t* data() const noexcept { return data_.data(); }

    uint8_t* data() noexcept { return data_.data(); }

    const std::vector<uint8_t>& rawData() const noexcept { return data_; }

    std::vector<uint8_t>& rawData() noexcept { return data_; }

private:
    int width_{0};
    int height_{0};
    int channels_{0};
    std::vector<uint8_t> data_;

    size_t getIndex(int x, int y, int channel) const;
};

} // namespace fer
