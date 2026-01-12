#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cstring>
#include <mma.h>
#include <cuda_fp16.h>

// ===================================================================================
// Helper for CUDA Error Handling - DO NOT MODIFY BEGIN
// ===================================================================================
#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)
void check(cudaError_t err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
        exit(1);
    }
}
// ===================================================================================
// Helper for CUDA Error Handling - DO NOT MODIFY END
// ===================================================================================

#define USE_INLINE_PTX_ADD 1

// ===================================================================================
// Data and Parameter Loading Functions - DO NOT MODIFY BEGIN
// ===================================================================================
std::vector<std::vector<float>> read_mnist_images(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open file: " << path << std::endl; return {}; }
    int magic_number = 0, num_images = 0, num_rows = 0, num_cols = 0;
    file.read((char*)&magic_number, 4); magic_number = __builtin_bswap32(magic_number);
    file.read((char*)&num_images, 4); num_images = __builtin_bswap32(num_images);
    file.read((char*)&num_rows, 4); num_rows = __builtin_bswap32(num_rows);
    file.read((char*)&num_cols, 4); num_cols = __builtin_bswap32(num_cols);
    std::vector<std::vector<float>> images(num_images, std::vector<float>(num_rows * num_cols));
    std::vector<unsigned char> buffer(num_rows * num_cols);
    for (int i = 0; i < num_images; ++i) {
        file.read((char*)buffer.data(), buffer.size());
        for (size_t j = 0; j < buffer.size(); ++j) {
            images[i][j] = (static_cast<float>(buffer[j]) / 255.0f - 0.5f) / 0.5f;
        }
    }
    return images;
}

std::vector<int> read_mnist_labels(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open file: " << path << std::endl; return {}; }
    int magic_number = 0, num_items = 0;
    file.read((char*)&magic_number, 4); magic_number = __builtin_bswap32(magic_number);
    file.read((char*)&num_items, 4); num_items = __builtin_bswap32(num_items);
    std::vector<int> labels(num_items);
    std::vector<unsigned char> buffer(num_items);
    file.read((char*)buffer.data(), num_items);
    for(int i = 0; i < num_items; ++i) { labels[i] = static_cast<int>(buffer[i]); }
    return labels;
}

std::vector<float> read_param(const std::string& path) {
    std::ifstream file(path);
    if (!file) { std::cerr << "Cannot open parameter file: " << path << std::endl; return {}; }
    std::vector<float> params; float param;
    while (file >> param) { params.push_back(param); }
    return params;
}
// ===================================================================================
// Data and Parameter Loading Functions - DO NOT MODIFY END
// ===================================================================================

// Network architecture constants (New scheme: 8->20->256->128->10, T=2)
static const int IMG_C = 1, IMG_H = 28, IMG_W = 28, K = 5;
static const int C1_OUT = 8, C1_H = 24, C1_W = 24;
static const int P1_H = 12, P1_W = 12;
static const int C2_OUT = 20, C2_H = 8, C2_W = 8;
static const int P2_H = 4, P2_W = 4;
static const int FC1_IN = 320, FC1_OUT = 256;   // 20 * 4 * 4
static const int FC2_IN = 256, FC2_OUT = 128;
static const int FC3_IN = 128, FC3_OUT = 10;

// WMMA configuration for FC layers
static const int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;
static const int BLOCK_ROWS = 64, BLOCK_COLS = 64;
static const int THREADS_PER_BLOCK = 512;

__device__ __forceinline__ float if_threshold() { return 1.0f; }

// ========== Auxiliary kernels ==========
__global__ void add_kernel(const float* input, float* output, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float out_val = output[idx];
        float in_val  = input[idx];
#if USE_INLINE_PTX_ADD
        asm volatile("add.f32 %0, %1, %2;"
                     : "=f"(out_val)
                     : "f"(out_val), "f"(in_val));
#else
        out_val += in_val;
#endif
        output[idx] = out_val;
    }
}

// IF node kernel: applies spiking neuron logic
__global__ void if_node_kernel(const float* linear_out, float* membrane_potential, 
                                float* spikes, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float v = membrane_potential[idx] + linear_out[idx];
        float spike = (v >= 1.0f) ? 1.0f : 0.0f;
        spikes[idx] = spike;
        membrane_potential[idx] = v * (1.0f - spike);
    }
}

// ========== Pooling kernels ==========
// Conv1后的pooling: (8, 24, 24) -> (8, 12, 12)
__global__ void maxpool2d_kernel1(const float* input, float* output,
                                    int batch_size, int channels, int in_h, int in_w,
                                    int out_h, int out_w, int pool_size) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    
    if (b < batch_size && out_y < out_h && out_x < out_w) {
        long long input_batch_offset = (long long)b * channels * in_h * in_w;
        long long output_batch_offset = (long long)b * channels * out_h * out_w;
        
        for (int c = 0; c < channels; ++c) {
            int in_y_start = out_y * pool_size;
            int in_x_start = out_x * pool_size;
            
            float max_val = -1e9f;
            for (int py = 0; py < pool_size; ++py) {
                for (int px = 0; px < pool_size; ++px) {
                    int in_y = in_y_start + py;
                    int in_x = in_x_start + px;
                    long long input_idx = input_batch_offset + (long long)c * in_h * in_w + (long long)in_y * in_w + in_x;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
            long long output_idx = output_batch_offset + (long long)c * out_h * out_w + (long long)out_y * out_w + out_x;
            output[output_idx] = max_val;
        }
    }
}

// Conv2后的pooling: (20, 8, 8) -> (20, 4, 4)，使用z维度并行化通道
__global__ void maxpool2d_kernel2(const float* input, float* output,
                                    int batch_size, int channels, int in_h, int in_w,
                                    int out_h, int out_w, int pool_size) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    int c0 = threadIdx.z;
    
    if (b < batch_size && out_y < out_h && out_x < out_w) {
        long long input_batch_offset = (long long)b * channels * in_h * in_w;
        long long output_batch_offset = (long long)b * channels * out_h * out_w;
        
        int in_y_start = out_y * pool_size;
        int in_x_start = out_x * pool_size;
        
        // 遍历该线程负责的所有通道：c = threadIdx.z, threadIdx.z + blockDim.z, ...
        for (int c = c0; c < channels; c += blockDim.z) {
            float max_val = -1e9f;
            for (int py = 0; py < pool_size; ++py) {
                for (int px = 0; px < pool_size; ++px) {
                    int in_y = in_y_start + py;
                    int in_x = in_x_start + px;
                    long long input_idx = input_batch_offset + (long long)c * in_h * in_w + (long long)in_y * in_w + in_x;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
            long long output_idx = output_batch_offset + (long long)c * out_h * out_w + (long long)out_y * out_w + out_x;
            output[output_idx] = max_val;
        }
    }
}

// ========== Conv1 kernel: 1->8, 28x28->24x24, with software pipelining ==========
__global__ void fused_conv_if_kernel1(const float* input, const float* weights, const float* biases,
                                       float* membrane_potential, float* spikes,
                                       int N, int C, int H, int W,
                                       int K, int R, int S,
                                       int Oh, int Ow) {
    // Constants for Conv1: 1 input channel, 8 output channels, 5x5 kernel
    const int INPUT_C = 1;
    const int INPUT_H = 28;
    const int INPUT_W = 28;
    const int FILTER_K = 8;
    const int FILTER_R = 5;
    const int FILTER_S = 5;
    
    // Shared memory
    __shared__ float s_input[INPUT_H][INPUT_W];
    __shared__ float s_weights[FILTER_K][INPUT_C][FILTER_R][FILTER_S];
    __shared__ float s_biases[FILTER_K];
    
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;
    int b = blockIdx.z;
    
    // Load weights (200 floats = 50 float4s)
    float4* s_weights_f4 = (float4*)&s_weights[0][0][0][0];
    const float4* global_weights_f4 = (const float4*)weights;
    for (int i = tid; i < 50; i += threads_per_block) {
        s_weights_f4[i] = global_weights_f4[i];
    }
    
    // Load biases
    if (tid < FILTER_K) {
        s_biases[tid] = biases[tid];
    }
    
    // Load input for this batch (784 floats = 196 float4s)
    const int INPUT_SIZE_F4 = (INPUT_H * INPUT_W) / 4;
    const float4* global_input_f4 = (const float4*)(input + (long long)b * H * W);
    float4* s_input_f4 = (float4*)&s_input[0][0];
    
    for (int i = tid; i < INPUT_SIZE_F4; i += threads_per_block) {
        s_input_f4[i] = global_input_f4[i];
    }
    
    __syncthreads();
    
    // Compute
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (b < N && out_y < Oh && out_x < Ow) {
        long long batch_offset = (long long)b * K * Oh * Ow;
        
        #pragma unroll
        for (int out_c = 0; out_c < FILTER_K; ++out_c) {
            float accum = s_biases[out_c];
            
            #pragma unroll
            for (int ky = 0; ky < FILTER_R; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < FILTER_S; ++kx) {
                    int in_y = out_y + ky;
                    int in_x = out_x + kx;
                    float input_val = s_input[in_y][in_x];
                    accum += input_val * s_weights[out_c][0][ky][kx];
                }
            }
            
            long long element_idx = batch_offset + (long long)out_c * Oh * Ow + (long long)out_y * Ow + out_x;
            float Vmem = membrane_potential[element_idx];
            Vmem += accum;
            float spike = (Vmem >= 1.0f) ? 1.0f : 0.0f;
            spikes[element_idx] = spike;
            membrane_potential[element_idx] = Vmem * (1.0f - spike);
        }
    }
}

// ========== Conv2 kernel: 8->20, 12x12->8x8, with ping-pong buffer pipelining ==========
__global__ void fused_conv_if_kernel2(const float* input, const float* weights, const float* biases,
                                       float* membrane_potential, float* spikes,
                                       int N, int C, int H, int W,
                                       int K, int R, int S,
                                       int Oh, int Ow) {
    const int INPUT_C = 8, INPUT_H = 12, INPUT_W = 12;
    const int FILTER_K = 20, FILTER_R = 5, FILTER_S = 5;
    
    __shared__ float s_input_pingpong[2][INPUT_H][INPUT_W];
    __shared__ float s_weights[FILTER_K][INPUT_C][FILTER_R][FILTER_S];
    __shared__ float s_biases[FILTER_K];
    
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;
    int b = blockIdx.z;
    
    // Load weights (4000 floats = 1000 float4s)
    float4* s_weights_f4 = (float4*)&s_weights[0][0][0][0];
    const float4* global_weights_f4 = (const float4*)weights;
    for (int i = tid; i < 1000; i += threads_per_block) {
        s_weights_f4[i] = global_weights_f4[i];
    }
    
    if (tid < FILTER_K) s_biases[tid] = biases[tid];
    
    float accum[FILTER_K];
    #pragma unroll
    for (int i = 0; i < FILTER_K; ++i) accum[i] = 0.0f;
    
    const int SLICE_SIZE_F4 = (INPUT_H * INPUT_W) / 4;
    const float4* global_input_base_f4 = (const float4*)(input + (long long)b * C * H * W);
    
    // Prologue: Load first slice
    float4* s_input_slice0_f4 = (float4*)&s_input_pingpong[0][0][0];
    for (int i = tid; i < SLICE_SIZE_F4; i += threads_per_block) {
        s_input_slice0_f4[i] = global_input_base_f4[i];
    }
    __syncthreads();
    
    // Main loop
    #pragma unroll 1
    for (int in_c = 0; in_c < INPUT_C; ++in_c) {
        int current_buf = in_c % 2;
        int next_buf = (in_c + 1) % 2;
        
        // Prefetch next slice
        if (in_c < INPUT_C - 1) {
            const float4* global_next_f4 = global_input_base_f4 + (long long)(in_c + 1) * SLICE_SIZE_F4;
            float4* s_next_f4 = (float4*)&s_input_pingpong[next_buf][0][0];
            for (int i = tid; i < SLICE_SIZE_F4; i += threads_per_block) {
                s_next_f4[i] = global_next_f4[i];
            }
        }
        
        // Compute
        int out_x = blockIdx.x * blockDim.x + threadIdx.x;
        int out_y = blockIdx.y * blockDim.y + threadIdx.y;
        
        if (b < N && out_y < Oh && out_x < Ow) {
            #pragma unroll
            for (int ky = 0; ky < FILTER_R; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < FILTER_S; ++kx) {
                    float input_val = s_input_pingpong[current_buf][out_y + ky][out_x + kx];
                    
                    // ========== 稀疏性优化：利用SNN的spikes稀疏性 ==========
                    // input_val来自IF node的spikes，是二值的（0.0或1.0）
                    // 跳过零值可以节省大量计算
                    if (input_val != 0.0f) {
                        #pragma unroll
                        for (int out_c = 0; out_c < FILTER_K; ++out_c) {
                            // 当input_val=1.0时，直接加权重（避免乘法运算）
                            accum[out_c] += s_weights[out_c][in_c][ky][kx];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (b < N && out_y < Oh && out_x < Ow) {
        long long batch_offset = (long long)b * K * Oh * Ow;
        #pragma unroll
        for (int out_c = 0; out_c < FILTER_K; ++out_c) {
            float conv_out = accum[out_c] + s_biases[out_c];
            long long idx = batch_offset + (long long)out_c * Oh * Ow + (long long)out_y * Ow + out_x;
            float Vmem = membrane_potential[idx] + conv_out;
            float spike = (Vmem >= 1.0f) ? 1.0f : 0.0f;
            spikes[idx] = spike;
            membrane_potential[idx] = Vmem * (1.0f - spike);
        }
    }
}

__global__ void linear_if_fused_kernel_wmma(
    const half* input, const half* weights, const float* biases,
    float* membrane_potential, float* spikes,
    int M, int K, int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    // 1 个 block = 1 个 warp，使用共享内存暂存 16x16 tile
    __shared__ float c_tile_sh[16 * 16];

    int warp_row = blockIdx.y;
    int warp_col = blockIdx.x;
    int row = warp_row * 16;
    int col = warp_col * 16;
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        const half* tileA = input + (long long)row * K + k;
        const half* tileB = weights + (long long)k + (long long)K * col;
        wmma::load_matrix_sync(a_frag, tileA, K);
        wmma::load_matrix_sync(b_frag, tileB, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // 将 C tile 写入共享内存，再由 32 个线程共同融合 bias + IF
    wmma::store_matrix_sync(c_tile_sh, c_frag, 16, wmma::mem_row_major);
    __syncthreads();

    int tid = threadIdx.x; // 0..31
    for (int idx = tid; idx < 16 * 16; idx += blockDim.x) {
        int i = idx / 16;      // tile 内行索引 0..15
        int j = idx % 16;      // tile 内列索引 0..15
        int r = row + i;
        int c = col + j;
        if (r < M && c < N) {
            float linear_out = c_tile_sh[idx] + biases[c];
            long long g_idx = (long long)r * N + c;
            float v = membrane_potential[g_idx] + linear_out;
            float spike = (v >= 1.0f) ? 1.0f : 0.0f;
            spikes[g_idx] = spike;
            membrane_potential[g_idx] = v * (1.0f - spike);
        }
    }
#endif
}

__global__ void convert_fc_activation_float_to_half(
    const float* src,
    half* dst,
    int rows,
    int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)rows * cols;
    if (idx < total) {
        float v = src[idx];
        dst[idx] = __float2half(v);
    }
}

__global__ void convert_fc_weight_rowmajor_to_colmajor_half(
    const float* src,
    half* dst,
    int out_features,
    int in_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)out_features * in_features;
    if (idx < total) {
        int out_c = (int)(idx / in_features);
        int in_c  = (int)(idx % in_features);
        float w = src[(long long)out_c * in_features + in_c];
        long long dst_idx = (long long)in_c + (long long)in_features * out_c;
        dst[dst_idx] = __float2half(w);
    }
}

__global__ void fc_wmma_gemm_kernel(const half* A,
                                    const half* B,
                                    float* C,
                                    int M, int K, int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    int warp_row = blockIdx.y;
    int warp_col = blockIdx.x;
    int row = warp_row * 16;
    int col = warp_col * 16;
    if (row >= M || col >= N) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k = 0; k < K; k += 16) {
        const half* tileA = A + (long long)row * K + k;
        const half* tileB = B + (long long)k + (long long)K * col;
        wmma::load_matrix_sync(a_frag, tileA, K);
        wmma::load_matrix_sync(b_frag, tileB, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + (long long)row * N + col, c_frag, N, wmma::mem_row_major);
#endif
}

// Fallback simple FC kernel (for devices without WMMA or very small layers)
__global__ void linear_kernel_simple(
    const float* input, const float* weights, const float* biases,
    float* output, int batch_size, int in_features, int out_features) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < batch_size && col < out_features) {
        const float* in_row = input   + (long long)row * in_features;
        const float* w_row  = weights + (long long)col * in_features;
        float acc = biases[col];
        for (int k = 0; k < in_features; ++k) {
            acc += in_row[k] * w_row[k];
        }
        output[(long long)row * out_features + col] = acc;
    }
}

// FC3 kernel: currently implemented as a simple GEMM (no IF),
// the main acceleration comes from FC1/FC2 WMMA fused kernels.
__global__ void linear_kernel_wmma(
    const float* input, const float* weights, const float* biases,
    float* output, int batch_size, int in_features, int out_features) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // For the relatively small FC3 (128->10), a simple GEMM is sufficient.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < batch_size && col < out_features) {
        const float* in_row = input   + (long long)row * in_features;
        const float* w_row  = weights + (long long)col * in_features;
        float acc = biases[col];
        for (int k = 0; k < in_features; ++k) {
            acc += in_row[k] * w_row[k];
        }
        output[(long long)row * out_features + col] = acc;
    }
#endif
}

std::vector<int> scnn_inference(
    const std::vector<std::vector<float>>& images,
    float* d_conv1_w, float* d_conv1_b, float* d_conv2_w, float* d_conv2_b,
    float* d_fc1_w,   float* d_fc1_b,   float* d_fc2_w,   float* d_fc2_b,
    float* d_fc3_w,   float* d_fc3_b
)
{   
    static int compute_major = -1;
    if (compute_major == -1) {
        cudaDeviceProp prop;
        checkCudaErrors(cudaGetDeviceProperties(&prop, 0));
        compute_major = prop.major;
    }

    const int total_images = images.size();
    const int batch_size = 1024;
    const int num_batches = (total_images + batch_size - 1) / batch_size;
    const int T = 2;

    // ========== 常量定义 ==========
    const int block_size = 256;
    const int in_size = IMG_H * IMG_W;
    
    const int c1_in_c = IMG_C, c1_in_h = IMG_H, c1_in_w = IMG_W, c1_k = K;
    const int c1_out_c = C1_OUT, c1_out_h = C1_H, c1_out_w = C1_W;
    const int c1_out_size = c1_out_c * c1_out_h * c1_out_w;
    
    const int p1_k = 2, p1_out_c = c1_out_c, p1_out_h = P1_H, p1_out_w = P1_W;
    const int p1_out_size = p1_out_c * p1_out_h * p1_out_w;

    const int c2_in_c = p1_out_c, c2_in_h = p1_out_h, c2_in_w = p1_out_w, c2_k = K;
    const int c2_out_c = C2_OUT, c2_out_h = C2_H, c2_out_w = C2_W;
    const int c2_out_size = c2_out_c * c2_out_h * c2_out_w;

    const int p2_k = 2, p2_out_c = c2_out_c, p2_out_h = P2_H, p2_out_w = P2_W;
    const int p2_out_size = p2_out_c * p2_out_h * p2_out_w;

    const int fc1_in = p2_out_size, fc1_out = FC1_OUT;
    const int fc2_in = fc1_out, fc2_out = FC2_OUT;
    const int fc3_in = fc2_out, fc3_out = FC3_OUT;
    
    long long batch_in_size   = (long long)batch_size * in_size;
    long long c1_out_batch_size = (long long)batch_size * c1_out_size;
    long long p1_out_batch_size = (long long)batch_size * p1_out_size;
    long long c2_out_batch_size = (long long)batch_size * c2_out_size;
    long long p2_out_batch_size = (long long)batch_size * p2_out_size;
    long long fc1_out_batch_size = (long long)batch_size * fc1_out;
    long long fc2_out_batch_size = (long long)batch_size * fc2_out;
    long long fc3_out_batch_size = (long long)batch_size * fc3_out;

    long long workspace_size_elements = 
        batch_in_size + c1_out_batch_size + c1_out_batch_size + p1_out_batch_size +
        c2_out_batch_size + c2_out_batch_size + p2_out_batch_size +
        fc1_out_batch_size + fc1_out_batch_size + fc1_out_batch_size +
        fc2_out_batch_size + fc2_out_batch_size + fc2_out_batch_size +
        fc3_out_batch_size + fc3_out_batch_size;

    // ========== WMMA FC1/FC2 权重转换 ==========
    half* d_fc1_w_half_col = nullptr;
    half* d_fc2_w_half_col = nullptr;
    if (compute_major >= 7) {
        long long fc1_elems = (long long)fc1_in * fc1_out;
        long long fc2_elems = (long long)fc2_in * fc2_out;

        checkCudaErrors(cudaMalloc(&d_fc1_w_half_col, fc1_elems * sizeof(half)));
        checkCudaErrors(cudaMalloc(&d_fc2_w_half_col, fc2_elems * sizeof(half)));

        int threads = 256;
        int blocks_fc1 = (int)((fc1_elems + threads - 1) / threads);
        int blocks_fc2 = (int)((fc2_elems + threads - 1) / threads);

        convert_fc_weight_rowmajor_to_colmajor_half<<<blocks_fc1, threads>>>(
            d_fc1_w, d_fc1_w_half_col, fc1_out, fc1_in);
        convert_fc_weight_rowmajor_to_colmajor_half<<<blocks_fc2, threads>>>(
            d_fc2_w, d_fc2_w_half_col, fc2_out, fc2_in);
        checkCudaErrors(cudaDeviceSynchronize());
    }

    // ========== 双缓冲流水线设置 ==========
    const int num_streams = 2;
    cudaStream_t streams[num_streams];
    for (int i = 0; i < num_streams; i++) {
        checkCudaErrors(cudaStreamCreate(&streams[i]));
    }
    
    float* h_pinned_images[num_streams];
    float* h_pinned_output[num_streams];
    float* d_workspace[num_streams];
    half*  d_fc1_input_half[num_streams];
    half*  d_fc2_input_half[num_streams];

    for (int s = 0; s < num_streams; s++) {
        d_fc1_input_half[s] = nullptr;
        d_fc2_input_half[s] = nullptr;
    }
    
    for (int s = 0; s < num_streams; s++) {
        checkCudaErrors(cudaMallocHost(&h_pinned_images[s], batch_in_size * sizeof(float)));
        checkCudaErrors(cudaMallocHost(&h_pinned_output[s], fc3_out_batch_size * sizeof(float)));
        checkCudaErrors(cudaMalloc(&d_workspace[s], workspace_size_elements * sizeof(float)));

        if (compute_major >= 7) {
            long long fc1_act_max_elems = (long long)batch_size * fc1_in;
            long long fc2_act_max_elems = (long long)batch_size * fc2_in;
            checkCudaErrors(cudaMalloc(&d_fc1_input_half[s], fc1_act_max_elems * sizeof(half)));
            checkCudaErrors(cudaMalloc(&d_fc2_input_half[s], fc2_act_max_elems * sizeof(half)));
        }
    }
    
    // ========== 关键修正1: 预分配predictions，避免push_back导致的顺序问题 ==========
    std::vector<int> predictions(total_images);
    
    // ========== 软件流水线主循环 ==========
    for (int batch_idx = 0; batch_idx < num_batches; batch_idx++) {
        int stream_id = batch_idx % num_streams;
        cudaStream_t stream = streams[stream_id];
        
        // ========== 关键修正2: 先同步并提取之前的结果，再准备新数据 ==========
        // 如果这个stream之前处理过batch，先同步并提取结果
        if (batch_idx >= num_streams) {
            int prev_batch_idx = batch_idx - num_streams;  // 修正: 改为 - num_streams
            
            checkCudaErrors(cudaStreamSynchronize(stream));
            
            // 提取之前batch的结果
            int prev_start_idx = prev_batch_idx * batch_size;
            int prev_end_idx = std::min(prev_start_idx + batch_size, total_images);
            int prev_batch_size = prev_end_idx - prev_start_idx;
            
            // ========== 关键修正3: 直接写入正确位置，保证顺序 ==========
            for (int i = 0; i < prev_batch_size; i++) {
                float* start_ptr = h_pinned_output[stream_id] + (long long)i * fc3_out;
                int prediction = std::distance(start_ptr, std::max_element(start_ptr, start_ptr + fc3_out));
                predictions[prev_start_idx + i] = prediction;  // 写入正确位置
            }
        }
        
        // 计算当前batch的范围
        int start_idx = batch_idx * batch_size;
        int end_idx = std::min(start_idx + batch_size, total_images);
        int current_batch_size = end_idx - start_idx;
        
        // ========== Stage 1: 准备输入数据 (CPU) ==========
        for (int i = 0; i < current_batch_size; i++) {
            memcpy(
                h_pinned_images[stream_id] + (long long)i * in_size,
                images[start_idx + i].data(),
                in_size * sizeof(float)
            );
        }
        
        // ========== 设置workspace指针 ==========
        long long offset = 0;
        float *d_image        = d_workspace[stream_id] + offset; offset += batch_in_size;
        float *d_v1           = d_workspace[stream_id] + offset; offset += c1_out_batch_size;
        float *d_if1_spikes   = d_workspace[stream_id] + offset; offset += c1_out_batch_size;
        float *d_pool1_out    = d_workspace[stream_id] + offset; offset += p1_out_batch_size;
        float *d_v2           = d_workspace[stream_id] + offset; offset += c2_out_batch_size;
        float *d_if2_spikes   = d_workspace[stream_id] + offset; offset += c2_out_batch_size;
        float *d_pool2_out    = d_workspace[stream_id] + offset; offset += p2_out_batch_size;
        float *d_fc1_out      = d_workspace[stream_id] + offset; offset += fc1_out_batch_size;
        float *d_v3           = d_workspace[stream_id] + offset; offset += fc1_out_batch_size;
        float *d_if3_spikes   = d_workspace[stream_id] + offset; offset += fc1_out_batch_size;
        float *d_fc2_out      = d_workspace[stream_id] + offset; offset += fc2_out_batch_size;
        float *d_v4           = d_workspace[stream_id] + offset; offset += fc2_out_batch_size;
        float *d_if4_spikes   = d_workspace[stream_id] + offset; offset += fc2_out_batch_size;
        float *d_fc3_out      = d_workspace[stream_id] + offset; offset += fc3_out_batch_size;
        float *d_final_output = d_workspace[stream_id] + offset; offset += fc3_out_batch_size;
        
        // ========== Stage 2: H2D ==========
        checkCudaErrors(cudaMemcpyAsync(
            d_image, h_pinned_images[stream_id], 
            current_batch_size * in_size * sizeof(float), 
            cudaMemcpyHostToDevice, stream
        ));
        
        checkCudaErrors(cudaMemsetAsync(d_v1, 0, c1_out_batch_size * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(d_v2, 0, c2_out_batch_size * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(d_v3, 0, fc1_out_batch_size * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(d_v4, 0, fc2_out_batch_size * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(d_final_output, 0, fc3_out_batch_size * sizeof(float), stream));

        // ========== Stage 3: 计算 ==========
        for (int t = 0; t < T; ++t) {
            dim3 block_dim_2d(8, 8);
            dim3 grid_dim_conv1((c1_out_w + block_dim_2d.x - 1) / block_dim_2d.x, 
                                (c1_out_h + block_dim_2d.y - 1) / block_dim_2d.y, 
                                current_batch_size);
            fused_conv_if_kernel1<<<grid_dim_conv1, block_dim_2d, 0, stream>>>(
                d_image, d_conv1_w, d_conv1_b, d_v1, d_if1_spikes, 
                current_batch_size, c1_in_c, c1_in_h, c1_in_w, c1_out_c, c1_k, c1_k, c1_out_h, c1_out_w);
            
            dim3 block_dim_p1(16, 16);
            dim3 grid_dim_p1((p1_out_w + block_dim_p1.x - 1) / block_dim_p1.x, 
                             (p1_out_h + block_dim_p1.y - 1) / block_dim_p1.y, 
                             current_batch_size);
            maxpool2d_kernel1<<<grid_dim_p1, block_dim_p1, 0, stream>>>(
                d_if1_spikes, d_pool1_out, 
                current_batch_size, p1_out_c, c1_out_h, c1_out_w, p1_out_h, p1_out_w, p1_k);
            
            dim3 grid_dim_conv2((c2_out_w + block_dim_2d.x - 1) / block_dim_2d.x, 
                                (c2_out_h + block_dim_2d.y - 1) / block_dim_2d.y, 
                                current_batch_size);
            fused_conv_if_kernel2<<<grid_dim_conv2, block_dim_2d, 0, stream>>>(
                d_pool1_out, d_conv2_w, d_conv2_b, d_v2, d_if2_spikes, 
                current_batch_size, c2_in_c, c2_in_h, c2_in_w, c2_out_c, c2_k, c2_k, c2_out_h, c2_out_w);
            
            dim3 block_dim_p2(4, 4, 16);
            dim3 grid_dim_p2((p2_out_w + block_dim_p2.x - 1) / block_dim_p2.x, 
                             (p2_out_h + block_dim_p2.y - 1) / block_dim_p2.y, 
                             current_batch_size);
            maxpool2d_kernel2<<<grid_dim_p2, block_dim_p2, 0, stream>>>(
                d_if2_spikes, d_pool2_out, 
                current_batch_size, p2_out_c, c2_out_h, c2_out_w, p2_out_h, p2_out_w, p2_k);

            // FC1: 使用基于 half 激活 + half 列主序权重的 WMMA fused kernel（如果硬件支持），否则退回 simple + IF
            if (compute_major >= 7) {
                long long fc1_act_elems = (long long)current_batch_size * fc1_in;
                int threads_act = 256;
                int blocks_act_fc1 = (int)((fc1_act_elems + threads_act - 1) / threads_act);
                convert_fc_activation_float_to_half<<<blocks_act_fc1, threads_act, 0, stream>>>(
                    d_pool2_out, d_fc1_input_half[stream_id], current_batch_size, fc1_in);

                dim3 block_wmma_fc1(32);
                dim3 grid_wmma1((fc1_out + 15) / 16, (current_batch_size + 15) / 16);
                linear_if_fused_kernel_wmma<<<grid_wmma1, block_wmma_fc1, 0, stream>>>(
                    d_fc1_input_half[stream_id], d_fc1_w_half_col, d_fc1_b, d_v3, d_if3_spikes,
                    current_batch_size, fc1_in, fc1_out);
            } else {
                dim3 grid_simple1((fc1_out + block_size - 1) / block_size, current_batch_size);
                linear_kernel_simple<<<grid_simple1, block_size, 0, stream>>>(
                    d_pool2_out, d_fc1_w, d_fc1_b, d_fc1_out, current_batch_size, fc1_in, fc1_out);
                
                long long current_fc1_out_batch_size = (long long)current_batch_size * fc1_out;
                if_node_kernel<<<(current_fc1_out_batch_size + block_size - 1) / block_size, block_size, 0, stream>>>(
                    d_fc1_out, d_v3, d_if3_spikes, current_fc1_out_batch_size);
            }

            // FC2: 使用基于 half 激活 + half 列主序权重的 WMMA fused kernel（如果硬件支持），否则退回 simple + IF
            if (compute_major >= 7) {
                long long fc2_act_elems = (long long)current_batch_size * fc2_in;
                int threads_act = 256;
                int blocks_act_fc2 = (int)((fc2_act_elems + threads_act - 1) / threads_act);
                convert_fc_activation_float_to_half<<<blocks_act_fc2, threads_act, 0, stream>>>(
                    d_if3_spikes, d_fc2_input_half[stream_id], current_batch_size, fc2_in);

                dim3 block_wmma_fc2(32);
                dim3 grid_wmma2((fc2_out + 15) / 16, (current_batch_size + 15) / 16);
                linear_if_fused_kernel_wmma<<<grid_wmma2, block_wmma_fc2, 0, stream>>>(
                    d_fc2_input_half[stream_id], d_fc2_w_half_col, d_fc2_b, d_v4, d_if4_spikes,
                    current_batch_size, fc2_in, fc2_out);
            } else {
                dim3 grid_simple2((fc2_out + block_size - 1) / block_size, current_batch_size);
                linear_kernel_simple<<<grid_simple2, block_size, 0, stream>>>(
                    d_if3_spikes, d_fc2_w, d_fc2_b, d_fc2_out, current_batch_size, fc2_in, fc2_out);
                
                long long current_fc2_out_batch_size = (long long)current_batch_size * fc2_out;
                if_node_kernel<<<(current_fc2_out_batch_size + block_size - 1) / block_size, block_size, 0, stream>>>(
                    d_fc2_out, d_v4, d_if4_spikes, current_fc2_out_batch_size);
            }

            // FC3: simple linear，时间维上累加
            long long current_fc3_out_batch_size = (long long)current_batch_size * fc3_out;
            dim3 grid_simple3((fc3_out + block_size - 1) / block_size, current_batch_size);
            linear_kernel_simple<<<grid_simple3, block_size, 0, stream>>>(
                d_if4_spikes, d_fc3_w, d_fc3_b, d_fc3_out, current_batch_size, fc3_in, fc3_out);
            add_kernel<<<(current_fc3_out_batch_size + block_size - 1) / block_size, block_size, 0, stream>>>(
                d_fc3_out, d_final_output, current_fc3_out_batch_size);
        }

        // ========== Stage 4: D2H ==========
        checkCudaErrors(cudaMemcpyAsync(
            h_pinned_output[stream_id], d_final_output, 
            current_batch_size * fc3_out * sizeof(float), 
            cudaMemcpyDeviceToHost, stream
        ));
    }
    
    // ========== 关键修正4: 处理最后num_streams个batch ==========
    int num_remaining = std::min(num_streams, num_batches);
    for (int i = 0; i < num_remaining; i++) {
        int last_batch_idx = num_batches - num_remaining + i;
        int stream_id = last_batch_idx % num_streams;
        
        checkCudaErrors(cudaStreamSynchronize(streams[stream_id]));
        
        int last_start_idx = last_batch_idx * batch_size;
        int last_end_idx = std::min(last_start_idx + batch_size, total_images);
        int last_batch_size = last_end_idx - last_start_idx;
        
        for (int j = 0; j < last_batch_size; j++) {
            float* start_ptr = h_pinned_output[stream_id] + (long long)j * fc3_out;
            int prediction = std::distance(start_ptr, std::max_element(start_ptr, start_ptr + fc3_out));
            predictions[last_start_idx + j] = prediction;  // 写入正确位置
        }
    }
    
    // ========== 清理资源 ==========
    for (int s = 0; s < num_streams; s++) {
        checkCudaErrors(cudaStreamDestroy(streams[s]));
        checkCudaErrors(cudaFreeHost(h_pinned_images[s]));
        checkCudaErrors(cudaFreeHost(h_pinned_output[s]));
        checkCudaErrors(cudaFree(d_workspace[s]));
        if (d_fc1_input_half[s]) {
            checkCudaErrors(cudaFree(d_fc1_input_half[s]));
        }
        if (d_fc2_input_half[s]) {
            checkCudaErrors(cudaFree(d_fc2_input_half[s]));
        }
    }

    if (d_fc1_w_half_col) {
        checkCudaErrors(cudaFree(d_fc1_w_half_col));
    }
    if (d_fc2_w_half_col) {
        checkCudaErrors(cudaFree(d_fc2_w_half_col));
    }
    
    checkCudaErrors(cudaGetLastError());
    return predictions;
}

// ===================================================================================
// Main Function -  DO NOT MODIFY BEGIN
// ===================================================================================

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_model_and_data_dir>" << std::endl;
        return 1;
    }
	std::string dir = argv[1];
	
    // Load test data
    auto images = read_mnist_images(dir + "/../../.." + "/data/FashionMNIST/raw/t10k-images-idx3-ubyte");
    auto labels = read_mnist_labels(dir + "/../../.." + "/data/FashionMNIST/raw/t10k-labels-idx1-ubyte");
    if (images.empty() || labels.empty()) return 1;

    // Load model parameters to host memory
    auto conv1_w = read_param(dir + "/conv1.weight.txt");
    auto conv1_b = read_param(dir + "/conv1.bias.txt");
    auto conv2_w = read_param(dir + "/conv2.weight.txt");
    auto conv2_b = read_param(dir + "/conv2.bias.txt");
    auto fc1_w = read_param(dir + "/fc1.weight.txt");
    auto fc1_b = read_param(dir + "/fc1.bias.txt");
    auto fc2_w = read_param(dir + "/fc2.weight.txt");
    auto fc2_b = read_param(dir + "/fc2.bias.txt");
    auto fc3_w = read_param(dir + "/fc3.weight.txt");
    auto fc3_b = read_param(dir + "/fc3.bias.txt");
    
    // --- 1. Allocate all necessary GPU memory ---
    // Device pointers for parameters
    float *d_conv1_w, *d_conv1_b, *d_conv2_w, *d_conv2_b;
    float *d_fc1_w, *d_fc1_b, *d_fc2_w, *d_fc2_b, *d_fc3_w, *d_fc3_b;

    // Allocate parameters
    checkCudaErrors(cudaMalloc(&d_conv1_w, conv1_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv1_b, conv1_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv2_w, conv2_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv2_b, conv2_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc1_w,   fc1_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc1_b,   fc1_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc2_w,   fc2_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc2_b,   fc2_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc3_w,   fc3_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc3_b,   fc3_b.size() * sizeof(float)));

    // --- 2. Copy constant parameters from host to device ---
    checkCudaErrors(cudaMemcpy(d_conv1_w, conv1_w.data(), conv1_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv1_b, conv1_b.data(), conv1_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv2_w, conv2_w.data(), conv2_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv2_b, conv2_b.data(), conv2_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc1_w, fc1_w.data(), fc1_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc1_b, fc1_b.data(), fc1_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc2_w, fc2_w.data(), fc2_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc2_b, fc2_b.data(), fc2_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc3_w, fc3_w.data(), fc3_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc3_b, fc3_b.data(), fc3_b.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Start timer
    auto start = std::chrono::high_resolution_clock::now();
    
// ===================================================================================
// Main Function -  DO NOT MODIFY END
// ===================================================================================

    // --- 3. Perform inference ---
    // Pass device pointers to the inference function
    std::vector<int> predictions = scnn_inference(images,
        d_conv1_w, d_conv1_b, d_conv2_w, d_conv2_b,
        d_fc1_w, d_fc1_b, d_fc2_w, d_fc2_b, d_fc3_w, d_fc3_b
        // YOU CAN ADD MORE PARAMETERS HERE!!!
        );
    
// ===================================================================================
// Main Function -  DO NOT MODIFY BEGIN
// ===================================================================================

    // Synchronize to ensure all GPU work is done before stopping the timer
    checkCudaErrors(cudaDeviceSynchronize());
    
    // Stop timer
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    
    // --- 4. Free all allocated GPU memory ---
    checkCudaErrors(cudaFree(d_conv1_w));
    checkCudaErrors(cudaFree(d_conv1_b));
    checkCudaErrors(cudaFree(d_conv2_w));
    checkCudaErrors(cudaFree(d_conv2_b));
    checkCudaErrors(cudaFree(d_fc1_w));
    checkCudaErrors(cudaFree(d_fc1_b));
    checkCudaErrors(cudaFree(d_fc2_w));
    checkCudaErrors(cudaFree(d_fc2_b));
    checkCudaErrors(cudaFree(d_fc3_w));
    checkCudaErrors(cudaFree(d_fc3_b));
    
    // Calculate accuracy
    int correct_predictions = 0;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (predictions[i] == labels[i]) {
            correct_predictions++;
        }
    }
    double accuracy = static_cast<double>(correct_predictions) / labels.size();
    
    // Output result in the required format
    std::cout << std::fixed << std::setprecision(4) << diff.count() << ":" << accuracy << std::endl;
    
    return 0;
}
// ===================================================================================
// Main Function -  DO NOT MODIFY END
// ===================================================================================