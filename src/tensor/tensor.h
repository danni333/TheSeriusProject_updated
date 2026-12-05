#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/serius_check.h"
#include "../hal/device.h"

namespace serius {
namespace core {

// Forward declaration
namespace memory {
class MemoryPool;
}

class Tensor
{
   public:
    // --- Constructors ---

    /// Default-constructed tensor is valid as a placeholder for containers and maps.
    Tensor() = default;

    /// Create a tensor with the given shape, zero-initialized
    explicit Tensor(const std::vector<size_t> &shape, hal::DType dtype = hal::DType::Float32);

    /// Create a tensor with the given shape, using memory pool
    Tensor(const std::vector<size_t> &shape, memory::MemoryPool *pool, hal::DType dtype = hal::DType::Float32);

    /// Create a view on external data (does NOT own the data)
    Tensor(void *data_ptr, const std::vector<size_t> &shape);

    /// Create a view on external data with custom strides
    Tensor(void *data_ptr, const std::vector<size_t> &shape, const std::vector<size_t> &strides);

    /// Copy constructor (deep copy)
    Tensor(const Tensor &other);

    /// Move constructor
    Tensor(Tensor &&other) noexcept;

    /// Copy assignment (deep copy)
    Tensor &operator=(const Tensor &other);

    /// Move assignment
    Tensor &operator=(Tensor &&other) noexcept;

    /// Destructor
    ~Tensor();

    // --- Element Access ---

    /// Access element by flat index (Float32 only)
    float &operator[](size_t idx);
    const float &operator[](size_t idx) const;

    /// Access element by multi-dimensional indices (Float32 only)
    float &at(const std::vector<size_t> &indices);
    const float &at(const std::vector<size_t> &indices) const;

    /// 2D convenience accessor (Float32 only)
    float &at(size_t row, size_t col);
    const float &at(size_t row, size_t col) const;

    /// 3D convenience accessor (Float32 only)
    float &at(size_t dim0, size_t dim1, size_t dim2);
    const float &at(size_t dim0, size_t dim1, size_t dim2) const;

    /// 4D convenience accessor (Float32 only)
    float &at(size_t dim0, size_t dim1, size_t dim2, size_t dim3);
    const float &at(size_t dim0, size_t dim1, size_t dim2, size_t dim3) const;

    /// Value-based accessors for any DType (converts on-the-fly)
    float item(size_t idx) const;
    void set_item(size_t idx, float val);

    float item(const std::vector<size_t> &indices) const;
    void set_item(const std::vector<size_t> &indices, float val);

    float item(size_t row, size_t col) const { return item(std::vector<size_t>{row, col}); }
    float item(size_t dim0, size_t dim1, size_t dim2) const { return item(std::vector<size_t>{dim0, dim1, dim2}); }
    float item(size_t dim0, size_t dim1, size_t dim2, size_t dim3) const
    {
        return item(std::vector<size_t>{dim0, dim1, dim2, dim3});
    }

    void set_item(size_t row, size_t col, float val) { set_item(std::vector<size_t>{row, col}, val); }
    void set_item(size_t dim0, size_t dim1, size_t dim2, float val)
    {
        set_item(std::vector<size_t>{dim0, dim1, dim2}, val);
    }
    void set_item(size_t dim0, size_t dim1, size_t dim2, size_t dim3, float val)
    {
        set_item(std::vector<size_t>{dim0, dim1, dim2, dim3}, val);
    }

    /// Raw data pointer
    float *data()
    {
        if (dtype_ != hal::DType::Float32) throw std::runtime_error("Tensor::data() used on non-float32 tensor");
        syncToHost();
        // Host pointer may be written through: the GPU copy is now stale.
        if (data_gpu_ != nullptr) {
            location_ = DataLocation::CPU;
        }
        return static_cast<float *>(data_);
    }
    const float *data() const
    {
        if (dtype_ != hal::DType::Float32) throw std::runtime_error("Tensor::data() const used on non-float32 tensor");
        syncToHost();
        return static_cast<const float *>(data_);
    }

    void *raw_data()
    {
        syncToHost();
        if (data_gpu_ != nullptr) {
            location_ = DataLocation::CPU;
        }
        return data_;
    }
    const void *raw_data() const { return data_; }

    /// Make the tensor contiguous in memory
    Tensor contiguous() const;

    /// Broadcast tensor to a new shape
    Tensor expand(const std::vector<size_t> &new_shape) const;

    /// Reshape the tensor (in-place, no data copy if contiguous)
    Tensor reshape(const std::vector<size_t> &new_shape) const;

    /// Slice along a dimension
    Tensor slice(size_t dim, size_t start, size_t end) const;

    /// Transpose (swaps last two dimensions by default)
    Tensor transpose() const;

    /// Transpose specific dimensions
    Tensor transpose(size_t dim0, size_t dim1) const;

    /// Permute dimensions
    Tensor permute(const std::vector<size_t> &dims) const;

    /// Sum along a dimension
    Tensor sum(size_t dim) const;

    /// Deep copy
    Tensor copy() const;

    /// Cast to a different data type (FP32 ↔ FP16 ↔ BF16)
    Tensor cast(hal::DType target_dtype) const;

    // --- Fill & Initialize ---

    /// Fill all elements with a value
    void fill(float value);

    /// Fill with zeros (in-place)
    void zeros();

    /// Fill with ones (in-place)
    void ones();

    /// Non-owning view over a device buffer: no host allocation, no memset,
    /// destructor does not free the GPU memory. For wrapping persistent
    /// scratch buffers as Tensor arguments to BLAS/dispatch calls.
    static Tensor gpu_view(void *gpu_data, const std::vector<size_t> &shape, hal::DType dtype);

    /// Non-owning view over BOTH a host and a device buffer (e.g. logits that
    /// were copied D2H but are also consumed by GPU kernels). Neither pointer
    /// is freed by the Tensor.
    static Tensor host_gpu_view(void *host_data, void *gpu_data, const std::vector<size_t> &shape, hal::DType dtype);

    /// Create a new tensor filled with zeros
    static Tensor zeros(const std::vector<size_t> &shape, memory::MemoryPool *pool = nullptr);

    /// Create a new tensor filled with ones
    static Tensor ones(const std::vector<size_t> &shape, memory::MemoryPool *pool = nullptr);

    /// Fill with random values in [0, 1)
    void rand();

    // --- Operators ---

    Tensor &operator+=(const Tensor &other);
    Tensor &operator-=(const Tensor &other);
    Tensor operator+(const Tensor &other) const;
    Tensor operator-(const Tensor &other) const;
    Tensor operator*(const Tensor &other) const;
    Tensor operator/(const Tensor &other) const;

    Tensor operator+(float scalar) const;
    Tensor operator-(float scalar) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;

    // --- Properties ---

    const std::vector<size_t> &shape() const { return shape_; }
    const std::vector<size_t> &strides() const { return strides_; }
    size_t size() const { return size_; }
    size_t ndim() const { return shape_.size(); }
    bool owns_data() const { return owns_data_; }
    bool is_contiguous() const;
    hal::DType dtype() const { return dtype_; }
    size_t element_size() const;

    /// Human-readable string
    std::string to_string() const;

    enum class DataLocation : std::uint8_t { CPU, GPU, SYNCED };

    const float *data_gpu() const { return static_cast<const float *>(data_gpu_); }
    float *data_gpu() { return static_cast<float *>(data_gpu_); }
    const void *raw_data_gpu() const { return data_gpu_; }
    void *raw_data_gpu() { return data_gpu_; }

    bool is_gpu() const { return data_gpu_ != nullptr; }

    void set_device(hal::DeviceType type)
    {
        if (type == hal::DeviceType::CUDA) {
            syncToDevice();
        } else {
            syncToHost();
        }
    }

    DataLocation location() const { return location_; }
    void mark_dirty(DataLocation loc) { location_ = loc; }

    bool is_gpu_dirty() const { return location_ == DataLocation::GPU; }
    bool is_cpu_dirty() const { return location_ == DataLocation::CPU; }

    /// Synchronize data to the compute device (GPU if available)
    void syncToDevice() const;

    /// Synchronize data back to the host (CPU)
    void syncToHost() const;

    /// Allocate device memory WITHOUT uploading host data. Use for buffers
    /// that will be fully overwritten by device kernels (avoids a draining
    /// H2D copy of uninitialized data).
    void alloc_gpu();

    /// Create a tensor that lives only on the GPU: no host allocation, no
    /// memset. Falls back to a normal (zero-initialized) tensor when no GPU
    /// backend is available. Use for large scratch/KV buffers.
    static Tensor gpu_only(const std::vector<size_t> &shape, hal::DType dtype);

   private:
    void *data_ = nullptr;                               // Host pointer
    void *data_gpu_ = nullptr;                           // Device pointer
    mutable DataLocation location_ = DataLocation::CPU;  // Where is the most recent data?

    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
    size_t size_ = 0;
    hal::DType dtype_ = hal::DType::Float32;
    bool owns_data_ = false;
    bool owns_gpu_ = false;               // data_gpu_ was allocated by this Tensor
    memory::MemoryPool *pool_ = nullptr;  // nullptr if heap-allocated
    bool is_gpu_pool_ = false;            // Is the GPU memory from a pool?
    bool is_pinned_ = false;              // Whether host memory is pinned

    /// Internal memory cleanup (handles both CPU and GPU)
    void free_data();

    /// Calculate strides from shape (row-major, C-order)
    static std::vector<size_t> compute_strides(const std::vector<size_t> &shape);

    /// Compute linear offset from multi-dimensional indices
    size_t compute_offset(const std::vector<size_t> &indices) const;

    /// Number of elements the underlying buffer must hold to represent this
    /// tensor's strided layout: max linear offset + 1. Equals size() for
    /// contiguous tensors; larger for views whose strides span a bigger
    /// parent buffer (e.g. column slices).
    size_t storage_extent() const;
};

}  // namespace core
}  // namespace serius
