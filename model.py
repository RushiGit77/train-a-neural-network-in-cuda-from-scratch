"""
Train a Neural Network in CUDA from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - report_cuda_error
#include <cstdio>
#include <cuda_runtime.h>

int report_cuda_error(cudaError_t err, const char* what) {
    // TODO: return 0 on cudaSuccess; otherwise print
    if(err == cudaSuccess){
        return 0;
    }
    else{
        const char*message = cudaGetErrorString(err);
        fprintf(stderr,"CUDA error in %s : %s ",what,message);
        return 1;
    }
    // "CUDA error in <what>: <cudaGetErrorString(err)>" to stderr and return 1
}

# Step 2 - device_upload
#include <cuda_runtime.h>

float* device_upload(const float* host, int n) {
    // TODO: cudaMalloc n floats, cudaMemcpy host -> device, return the device pointer
    float *din ;
    cudaError_t err = cudaMalloc(&din,n*sizeof(float));
    if(report_cuda_error(err , "device_upload: cudaMalloc") == 1){
        return nullptr;
    }
    err = cudaMemcpy(din, host, n*sizeof(float),cudaMemcpyHostToDevice);
    if(report_cuda_error(err , "device_upload: cudaMemcpy") == 1){
        cudaFree(din);
        return nullptr;
    }
    return din;
}

int* device_upload(const int* host, int n) {
    // TODO: same for ints
    int *din ;
    cudaError_t err = cudaMalloc(&din,n*sizeof(int));
    if(report_cuda_error(err , "device_upload(INT): cudaMalloc") == 1){
        return nullptr;
    }
    err = cudaMemcpy(din, host, n*sizeof(int),cudaMemcpyHostToDevice);
    if(report_cuda_error(err , "device_upload(INT): cudaMemcpy") == 1){
        cudaFree(din);
        return nullptr;
    }
    return din;
}

void device_download(float* host, const float* dev, int n) {
    // TODO: cudaMemcpy device -> host
    float *din ;
    cudaError_t err = cudaMalloc(&din,n*sizeof(float));
    if(report_cuda_error(err , "device_download: cudaMalloc") == 1){
    }
    err = cudaMemcpy(din,dev,n*sizeof(float),cudaMemcpyHostToDevice);
    if(report_cuda_error(err , "device_download: cudaMemcpytoDevice") == 1){
        cudaFree(din);
    }
    err =cudaMemcpy(host,din,n*sizeof(float),cudaMemcpyDeviceToHost);
    if(report_cuda_error(err , "device_download: cudaMemcpytoHost") == 1){
        cudaFree(din);
    }
}

# Step 3 - make_spiral
#include <cmath>

float lcg_uniform(unsigned* state) {
    // TODO: *state = *state * 1664525u + 1013904223u; return (*state >> 8) / 16777216.0f
    *state = *state * 1664525u + 1013904223u;
    return (*state >> 8) / 16777216.0f;
}

float lcg_normal(unsigned* state) {
    // TODO: Box-Muller from two lcg_uniform draws (u1 first, then u2)
    float u1 = lcg_uniform(state);
    float u2 = lcg_uniform(state);
    return sqrtf(-2.0f * logf(u1 + 1e-7f)) * cosf(6.2831853f * u2);
}

void make_spiral(float* X, int* y, int points_per_class, int classes, float noise, unsigned seed) {
    // TODO: one generator seeded with `seed`; for each class c, for each point i:
    unsigned state = seed ;
    for(int c = 0 ; c < classes; c++){
        for(int i = 0 ; i < points_per_class;i++){
            int k= c*points_per_class+i;
            y[k]=c;
            float r = (float)i / (float)(points_per_class - 1);
            float t = 4.0f * c + 4.0f * r + noise * lcg_normal(&state);
            X[2*k]  = r*sinf(t);
            X[2*k+1] =r*cosf(t);
        }
    }
    // r = i / (points_per_class - 1), t = 4c + 4r + noise * normal, X = (r sin t, r cos t), y = c
}

# Step 4 - matmul_kernel
#include <cuda_runtime.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // TODO: col from x, row from y, guard, accumulate over k, store C[row * N + col]
    int row = blockDim.y*blockIdx.y + threadIdx.y;
    int col = blockDim.x*blockIdx.x + threadIdx.x;
    if(row<M && col <N){
        float sum = 0.0f;
        for(int k = 0 ; k < K ; k++){
            sum+=A[row*K+k]*B[k*N+col];;
        }
        C[row*N+col ]= sum;
    }
}

void launch_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    // TODO: 16 x 16 blocks, grid covering N columns (x) and M rows (y)
    float *dA , *dB,*dC;
    cudaMalloc(&dA,M*K*sizeof(float));
    cudaMalloc(&dB,N*K*sizeof(float));
    cudaMalloc(&dC,M*N*sizeof(float));

    cudaMemcpy(dA,A,M*K*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(dB,B,N*K*sizeof(float),cudaMemcpyHostToDevice);
    
    dim3 blocks(16,16);
    dim3 grid((N +15) / 16,(M + 15) /16);
    matmul_kernel<<<grid,blocks>>>(dA,dB,dC,M,N,K);

    cudaMemcpy(C,dC,M*N*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}

# Step 5 - add_bias_kernel
#include <cuda_runtime.h>

__global__ void add_bias_kernel(float* Z, const float* b, int rows, int cols) {
    // TODO: one thread per element; element i gets b[i % cols]
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    int n = cols*rows;
    if(i<n){
        int col = i%cols;
        int row = i%rows;
        Z[i]+=b[col];
    }
    
}

void launch_add_bias(float* Z, const float* b, int rows, int cols) {
    // TODO: 256 threads per block over rows * cols elements
    int n = rows*cols;
    int threads = 256;
    int blocks = (n+threads-1)/threads;
    add_bias_kernel<<<blocks,threads>>>(Z,b,rows,cols);
}

# Step 6 - relu_kernel
#include <cuda_runtime.h>

__global__ void relu_kernel(float* Z, int n) {
    // TODO: Z[i] = max(Z[i], 0) for i < n
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if(i<n){
    Z[i]=max(Z[i],0.0f);}
}

void launch_relu(float* Z, int n) {
    // TODO: 256 threads per block
    int threads = 256;
    int blocks = (n+256-1)/256;
    relu_kernel<<<blocks,threads>>>(Z,n);

}

# Step 7 - softmax_rows_kernel
#include <cuda_runtime.h>

__global__ void softmax_rows_kernel(const float* logits, float* probs, int rows, int cols) {
    // TODO: one thread per row: max, sum of exp(z - max), then normalise
    float m = -FLT_MAX ;
    int id = blockDim.x*blockIdx.x+threadIdx.x;
    if(id<rows){
    for(int i = 0 ; i < cols ; i ++){
        if(m<logits[id*cols + i]){
            m = logits[id*cols + i];
        }
    }
    float sum = 0.0f ;
    for(int i = 0 ; i < cols ; i++){
        sum+= expf(logits[id*cols + i]-m);
    }
    for(int i = 0 ; i < cols ; i++){
        probs[id*cols + i]=expf(logits[id*cols +i ]-m)/sum;
    }
}
}

void launch_softmax_rows(const float* logits, float* probs, int rows, int cols) {
    // TODO: 128 threads per block, one thread per row
    int threads = 128;
    int blocks = (rows+threads-1)/threads;
    softmax_rows_kernel<<<blocks,threads>>>(logits,probs,rows,cols);
}

# Step 8 - cross_entropy_kernel
#include <cmath>
#include <cuda_runtime.h>

__global__ void cross_entropy_kernel(const float* probs, const int* labels, int rows, int cols, float* total) {
    // TODO: per-thread -log(max(p[label], 1e-12)), shared-memory tree sum of 256 values,
    int id = blockDim.x*blockIdx.x + threadIdx.x;
    __shared__ float arr[256];
    // LOAD GLOBAL TO SHARED
    if( id < rows){
        arr[threadIdx.x]=-logf(fmaxf(probs[id * cols + labels[id]], 1e-12f));
    }
    else{
        arr[threadIdx.x]=0;
    }
    __syncthreads();
    // RRDUCTION USING STRIDE 
    for(int s = blockDim.x/2;s > 0; s>>=1){
        if(threadIdx.x < s){
            arr[threadIdx.x] += arr[threadIdx.x + s];
        }
        __syncthreads();
    }
    // thread 0 atomicAdds the block sum into *total
    if(threadIdx.x == 0){
        atomicAdd(total,arr[0]);
    }
}

float cross_entropy_loss(const float* probs, const int* labels, int rows, int cols) {
    // TODO: zeroed device float, launch 256-thread blocks, copy back, free, return total / rows
    float *out;
    cudaMalloc(&out,sizeof(float));
    float zero = 0.0f;
    cudaMemcpy(out, &zero, sizeof(float), cudaMemcpyHostToDevice);
    int threads = 256;
    int n = rows;
    int blocks = (n+256-1)/256;
    cross_entropy_kernel<<<blocks,threads>>>(probs,labels,rows,cols,out);
    float hout ;
    cudaMemcpy(&hout,out,sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(out);
    return (hout/rows);
}

# Step 9 - init_mlp
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

struct MLP {
    int in_dim, hidden, out_dim;
    float *W1, *b1, *W2, *b2;   // device pointers
};

MLP init_mlp(int in_dim, int hidden, int out_dim, unsigned seed) {
    MLP m = {in_dim, hidden, out_dim, nullptr, nullptr, nullptr, nullptr};
    // TODO: one generator seeded with `seed`; W1 then W2, (2u - 1) * sqrt(6 / fan_in); zero biases;
    std::vector<float> hW1(in_dim * hidden);
    std::vector<float> hb1(hidden,0.0f);
    std::vector<float> hW2(out_dim * hidden);
    std::vector<float> hb2(out_dim,0.0f);

    unsigned state = seed;
    float s1 = sqrtf(6.0f / in_dim);  
    for (int i = 0; i < in_dim * hidden; i++) {
        float u = lcg_uniform(&state);
        hW1[i] = (2.0f * u - 1.0f) * s1;
    }

    float s2 = sqrtf(6.0f / hidden); 
    for (int i = 0; i < hidden * out_dim; i++) {
        float u = lcg_uniform(&state);
        hW2[i] = (2.0f * u - 1.0f) * s2;
    }
    // upload all four with device_upload
    m.W1 = device_upload(hW1.data(), hW1.size());
    m.b1 = device_upload(hb1.data(), hb1.size());
    m.W2 = device_upload(hW2.data(), hW2.size());
    m.b2 = device_upload(hb2.data(), hb2.size());
    return m;
}

void free_mlp(MLP& m) {
    cudaFree(m.W1);
    cudaFree(m.b1);
    cudaFree(m.W2);
    cudaFree(m.b2);
    m.W1 = m.b1 = m.W2 = m.b2 = nullptr;
}

# Step 10 - alloc_workspace
#include <cuda_runtime.h>

struct Workspace {
    int batch;
    float *H, *P;                    // forward: hidden activations, probabilities
    float *dZ2, *dH;                 // backward: gradients w.r.t. logits and hidden
    float *dW1, *db1, *dW2, *db2;    // parameter gradients
};

Workspace alloc_workspace(const MLP& m, int batch) {
    Workspace w = {batch, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    float** bufs[] = {&w.H, &w.dH, &w.P, &w.dZ2, &w.dW1, &w.db1, &w.dW2, &w.db2};
    size_t sizes[] = {
        (size_t)batch * m.hidden,      // H
        (size_t)batch * m.hidden,      // dH
        (size_t)batch * m.out_dim,     // P
        (size_t)batch * m.out_dim,     // dZ2
        (size_t)m.in_dim * m.hidden,   // dW1
        (size_t)m.hidden,              // db1
        (size_t)m.hidden * m.out_dim,  // dW2
        (size_t)m.out_dim              // db2
    };

    for (int i = 0; i < 8; i++) {
        size_t bytes = sizes[i] * sizeof(float);
        report_cuda_error(cudaMalloc(bufs[i], bytes), "cudaMalloc");
        report_cuda_error(cudaMemset(*bufs[i], 0, bytes), "cudaMemset");
    }
    return w;
}

void free_workspace(Workspace& w) {
    float** bufs[] = {&w.H, &w.dH, &w.P, &w.dZ2, &w.dW1, &w.db1, &w.dW2, &w.db2};

    for (float** p : bufs) {
        cudaFree(*p);
        *p = nullptr;
    }
}

# Step 11 - forward_mlp
void forward_mlp(const MLP& m, const float* X, int batch, Workspace& w) {
    // TODO: H = relu(X @ W1 + b1); P = softmax(H @ W2 + b2), using the earlier launchers
    // Layer 1: H = relu(X @ W1 + b1)
    launch_matmul(X, m.W1, w.H, batch, m.hidden, m.in_dim);
    launch_add_bias(w.H, m.b1, batch, m.hidden);
    launch_relu(w.H, batch * m.hidden);

    // Layer 2: P = softmax(H @ W2 + b2)
    launch_matmul(w.H, m.W2, w.P, batch, m.out_dim, m.hidden);
    launch_add_bias(w.P, m.b2, batch, m.out_dim);
    launch_softmax_rows(w.P, w.P, batch, m.out_dim);
}

# Step 12 - softmax_ce_grad_kernel (not yet solved)
# TODO: implement

# Step 13 - matmul_tn_kernel (not yet solved)
# TODO: implement

# Step 14 - matmul_nt_kernel (not yet solved)
# TODO: implement

# Step 15 - column_sum_kernel (not yet solved)
# TODO: implement

# Step 16 - relu_backward_kernel (not yet solved)
# TODO: implement

# Step 17 - backward_mlp (not yet solved)
# TODO: implement

# Step 18 - sgd_update_kernel (not yet solved)
# TODO: implement

# Step 19 - train_step (not yet solved)
# TODO: implement

# Step 20 - train_mlp (not yet solved)
# TODO: implement

# Step 21 - accuracy_kernel (not yet solved)
# TODO: implement

# Step 22 - time_train_step_ms (not yet solved)
# TODO: implement

