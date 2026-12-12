//! Raw FFI bindings to the libtorch C++ shim.
//!
//! Every function that can fail returns a `*mut c_char` error string (caller
//! must free it with [`flodl_free_string`]). A null pointer means success.
//!
//! `FlodlTensor` is an opaque `*mut c_void` handle to a heap-allocated
//! `torch::Tensor`. Caller owns it and must free with [`flodl_free_tensor`].

use std::ffi::{c_char, c_void};

/// Parses `shim.h` + this file and asserts the two `extern "C"` surfaces
/// match (ABI). Guards the hand-written bindings against silent drift.
#[cfg(test)]
mod ffi_parity;

/// Opaque handle to a `torch::Tensor` on the C++ side.
pub type FlodlTensor = *mut c_void;

// --- DType constants (must match shim.h) ---
pub const FLODL_FLOAT16: i32 = 5;
pub const FLODL_BFLOAT16: i32 = 15;
pub const FLODL_FLOAT32: i32 = 6;
pub const FLODL_FLOAT64: i32 = 7;
pub const FLODL_INT32: i32 = 3;
pub const FLODL_INT64: i32 = 4;

// --- Device constants (must match shim.h) ---
pub const FLODL_CPU: i32 = 0;
pub const FLODL_CUDA: i32 = 1;
pub const FLODL_MPS: i32 = 2;

unsafe extern "C" {
    // --- Tensor creation ---

    pub fn flodl_zeros(
        shape: *mut i64,
        ndim: i32,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_ones(
        shape: *mut i64,
        ndim: i32,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_rand(
        shape: *mut i64,
        ndim: i32,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_randn(
        shape: *mut i64,
        ndim: i32,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_from_blob(
        data: *mut c_void,
        shape: *mut i64,
        ndim: i32,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_linspace(
        start: f64,
        end: f64,
        steps: i64,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_arange(
        start: f64,
        end: f64,
        step: f64,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_expand(
        t: FlodlTensor,
        new_shape: *mut i64,
        ndim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Tensor lifecycle ---

    pub fn flodl_free_tensor(t: FlodlTensor);
    pub fn flodl_shallow_clone(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_deep_clone(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    // --- Tensor metadata ---

    pub fn flodl_ndim(t: FlodlTensor) -> i32;
    pub fn flodl_shape(t: FlodlTensor, dim: i32) -> i64;
    pub fn flodl_dtype(t: FlodlTensor) -> i32;
    pub fn flodl_device_type(t: FlodlTensor) -> i32;
    pub fn flodl_device_index(t: FlodlTensor) -> i32;
    pub fn flodl_numel(t: FlodlTensor) -> i64;
    pub fn flodl_storage_nbytes(t: FlodlTensor) -> i64;

    // --- Data access ---

    pub fn flodl_copy_data(t: FlodlTensor, buffer: *mut c_void, buffer_bytes: i64) -> *mut c_char;

    // --- Arithmetic ---

    pub fn flodl_add(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_sub(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_mul(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_div(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_matmul(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_add_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_mul_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_div_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_neg(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    // --- Activations ---

    pub fn flodl_relu(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_sigmoid(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_tanh_op(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_softmax(t: FlodlTensor, dim: i32, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_log_softmax(t: FlodlTensor, dim: i32, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_gelu(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_gelu_tanh(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_silu(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_leaky_relu(
        t: FlodlTensor,
        negative_slope: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_elu(t: FlodlTensor, alpha: f64, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_softplus(
        t: FlodlTensor,
        beta: f64,
        threshold: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_mish(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_selu(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_hardswish(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_hardsigmoid(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_prelu(
        t: FlodlTensor,
        weight: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- RMS normalization ---

    pub fn flodl_rms_norm(
        input: FlodlTensor,
        normalized_size: i64,
        weight: FlodlTensor,
        eps: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Layer normalization ---

    pub fn flodl_native_layer_norm(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        normalized_size: i64,
        eps: f64,
        output: *mut FlodlTensor,
        mean: *mut FlodlTensor,
        rstd: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Group normalization ---

    pub fn flodl_group_norm(
        input: FlodlTensor,
        num_groups: i64,
        weight: FlodlTensor,
        bias: FlodlTensor,
        eps: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Element-wise math ---

    pub fn flodl_exp(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_log(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_sqrt(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_abs(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_triu(t: FlodlTensor, diagonal: i64, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_tril(t: FlodlTensor, diagonal: i64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_pow_scalar(t: FlodlTensor, exponent: f64, result: *mut FlodlTensor)
    -> *mut c_char;

    pub fn flodl_clamp(
        t: FlodlTensor,
        min_val: f64,
        max_val: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_clamp_min(t: FlodlTensor, min_val: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_clamp_max(t: FlodlTensor, max_val: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_log1p(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_expm1(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_log2(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_log10(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    // --- Reductions ---

    pub fn flodl_sum(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_mean(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_sum_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_mean_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_prod(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_prod_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_cumsum(t: FlodlTensor, dim: i32, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_logsumexp(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_min(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_max(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_norm(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_min_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_max_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_argmax(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Comparison (return float masks: 0.0 or 1.0) ---

    pub fn flodl_gt_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_ge_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_le_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_lt_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_eq_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_ne_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;

    // --- Boolean / detection (return float masks) ---

    pub fn flodl_isnan(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_isinf(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_logical_and(
        a: FlodlTensor,
        b: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_logical_or(
        a: FlodlTensor,
        b: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_logical_not(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_any(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_all(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    // --- Shape operations ---

    pub fn flodl_reshape(
        t: FlodlTensor,
        shape: *mut i64,
        ndim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_transpose(
        t: FlodlTensor,
        dim0: i32,
        dim1: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_permute(
        t: FlodlTensor,
        dims: *mut i64,
        ndim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_select(
        t: FlodlTensor,
        dim: i32,
        index: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_narrow(
        t: FlodlTensor,
        dim: i32,
        start: i64,
        length: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_squeeze(t: FlodlTensor, dim: i32, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_unsqueeze(t: FlodlTensor, dim: i32, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_flatten(
        t: FlodlTensor,
        start_dim: i32,
        end_dim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Scatter ---

    pub fn flodl_select_scatter(
        input: FlodlTensor,
        src: FlodlTensor,
        dim: i32,
        index: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_narrow_scatter(
        input: FlodlTensor,
        src: FlodlTensor,
        dim: i32,
        start: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Indexing ---

    pub fn flodl_index_select(
        t: FlodlTensor,
        dim: i32,
        index: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_index_copy(
        t: FlodlTensor,
        dim: i32,
        index: FlodlTensor,
        src: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_index_add(
        t: FlodlTensor,
        dim: i32,
        index: FlodlTensor,
        src: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Concatenation ---

    pub fn flodl_cat2(
        a: FlodlTensor,
        b: FlodlTensor,
        dim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_cat(
        tensors: *mut FlodlTensor,
        count: i32,
        dim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_stack(
        tensors: *mut FlodlTensor,
        count: i32,
        dim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Masking ---

    pub fn flodl_masked_fill(
        t: FlodlTensor,
        mask: FlodlTensor,
        value: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Conditional ---

    pub fn flodl_where(
        condition: FlodlTensor,
        x: FlodlTensor,
        y: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Like constructors ---

    pub fn flodl_zeros_like(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_ones_like(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_full_like(t: FlodlTensor, value: f64, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_rand_like(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_randn_like(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    // --- Tensor creation (tier 2) ---

    pub fn flodl_randint(
        low: i64,
        high: i64,
        shape: *mut i64,
        ndim: i32,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_empty(
        shape: *mut i64,
        ndim: i32,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_one_hot(t: FlodlTensor, num_classes: i64, result: *mut FlodlTensor)
    -> *mut c_char;

    pub fn flodl_bernoulli(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    // --- Convolution ---

    pub fn flodl_conv2d(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        stride: *mut i64,
        padding: *mut i64,
        dilation: *mut i64,
        groups: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- 1D convolution ---

    pub fn flodl_conv1d(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        stride: i64,
        padding: i64,
        dilation: i64,
        groups: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Transposed convolution ---

    pub fn flodl_conv_transpose2d(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        stride: *mut i64,
        padding: *mut i64,
        output_padding: *mut i64,
        dilation: *mut i64,
        groups: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Transposed 1D convolution ---

    pub fn flodl_conv_transpose1d(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        stride: i64,
        padding: i64,
        output_padding: i64,
        dilation: i64,
        groups: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Pooling ---

    pub fn flodl_max_pool2d(
        input: FlodlTensor,
        kernel_size: *mut i64,
        stride: *mut i64,
        padding: *mut i64,
        dilation: *mut i64,
        ceil_mode: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_avg_pool2d(
        input: FlodlTensor,
        kernel_size: *mut i64,
        stride: *mut i64,
        padding: *mut i64,
        ceil_mode: i32,
        count_include_pad: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_adaptive_avg_pool2d(
        input: FlodlTensor,
        output_size: *mut i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_adaptive_max_pool2d(
        input: FlodlTensor,
        output_size: *mut i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Unfold / Fold (im2col / col2im) ---

    pub fn flodl_im2col(
        input: FlodlTensor,
        kernel_size: *mut i64,
        dilation: *mut i64,
        padding: *mut i64,
        stride: *mut i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_col2im(
        input: FlodlTensor,
        output_size: *mut i64,
        kernel_size: *mut i64,
        dilation: *mut i64,
        padding: *mut i64,
        stride: *mut i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- 3D convolution ---

    pub fn flodl_conv3d(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        stride: *mut i64,
        padding: *mut i64,
        dilation: *mut i64,
        groups: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_conv_transpose3d(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        stride: *mut i64,
        padding: *mut i64,
        output_padding: *mut i64,
        dilation: *mut i64,
        groups: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- 1D pooling ---

    pub fn flodl_max_pool1d(
        input: FlodlTensor,
        kernel_size: i64,
        stride: i64,
        padding: i64,
        dilation: i64,
        ceil_mode: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_avg_pool1d(
        input: FlodlTensor,
        kernel_size: i64,
        stride: i64,
        padding: i64,
        ceil_mode: i32,
        count_include_pad: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Instance normalization ---

    pub fn flodl_instance_norm(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        running_mean: FlodlTensor,
        running_var: FlodlTensor,
        use_input_stats: i32,
        momentum: f64,
        eps: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- PixelShuffle ---

    pub fn flodl_pixel_shuffle(
        input: FlodlTensor,
        upscale_factor: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_pixel_unshuffle(
        input: FlodlTensor,
        downscale_factor: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Bilinear ---

    pub fn flodl_bilinear(
        input1: FlodlTensor,
        input2: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Grid sampling ---

    pub fn flodl_grid_sample(
        input: FlodlTensor,
        grid: FlodlTensor,
        mode: i32,
        padding_mode: i32,
        align_corners: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Scaled dot-product attention ---

    pub fn flodl_scaled_dot_product_attention(
        query: FlodlTensor,
        key: FlodlTensor,
        value: FlodlTensor,
        attn_mask: FlodlTensor,
        dropout_p: f64,
        is_causal: i32,
        scale: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_attention_keep_mask(blocked: FlodlTensor, result: *mut FlodlTensor)
    -> *mut c_char;

    // --- Device ---

    pub fn flodl_to_device(
        t: FlodlTensor,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_to_device_async(
        t: FlodlTensor,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_gpu_is_available() -> i32;
    pub fn flodl_mps_is_available() -> i32;
    pub fn flodl_mps_synchronize();
    pub fn flodl_gpu_device_count() -> i32;
    pub fn flodl_force_gpu_link() -> i32;
    pub fn flodl_set_current_device(device_index: i32);
    pub fn flodl_get_current_device() -> i32;
    pub fn flodl_gpu_synchronize(device_index: i32);

    // --- CUDA memory/utilization (monitor support) ---

    pub fn flodl_gpu_mem_info(
        device_index: i32,
        used_bytes: *mut u64,
        total_bytes: *mut u64,
    ) -> *mut c_char;

    pub fn flodl_gpu_alloc_bytes(device_index: i32, allocated_bytes: *mut u64) -> *mut c_char;

    pub fn flodl_gpu_active_bytes(device_index: i32, active_bytes: *mut u64) -> *mut c_char;

    pub fn flodl_gpu_peak_active_bytes(device_index: i32, peak_bytes: *mut u64) -> *mut c_char;

    pub fn flodl_gpu_peak_reserved_bytes(device_index: i32, peak_bytes: *mut u64) -> *mut c_char;

    pub fn flodl_gpu_reset_peak_stats(device_index: i32);

    pub fn flodl_gpu_empty_cache();

    pub fn flodl_gpu_utilization(device_index: i32) -> i32;

    pub fn flodl_gpu_smi_mem_info(
        device_index: i32,
        used_bytes: *mut u64,
        total_bytes: *mut u64,
    ) -> i32;

    pub fn flodl_gpu_has_primary_context(device_index: i32) -> i32;

    pub fn flodl_gpu_device_name(device_index: i32, buf: *mut c_char, buf_len: i32) -> *mut c_char;

    pub fn flodl_gpu_arch_name(device_index: i32, buf: *mut c_char, buf_len: i32) -> *mut c_char;

    pub fn flodl_gpu_is_integrated(device_index: i32, out: *mut i32) -> *mut c_char;

    pub fn flodl_cuda_compute_capability(
        device_index: i32,
        major: *mut i32,
        minor: *mut i32,
    ) -> *mut c_char;

    // --- Dtype casting ---

    pub fn flodl_to_dtype(t: FlodlTensor, dtype: i32, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_all_finite(t: FlodlTensor, result: *mut i32) -> *mut c_char;

    // --- Comparison (tensor-tensor, return float masks: 0.0 or 1.0) ---

    pub fn flodl_gt_tensor(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor)
    -> *mut c_char;

    pub fn flodl_lt_tensor(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor)
    -> *mut c_char;

    pub fn flodl_ge_tensor(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor)
    -> *mut c_char;

    pub fn flodl_le_tensor(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor)
    -> *mut c_char;

    pub fn flodl_eq_tensor(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor)
    -> *mut c_char;

    pub fn flodl_ne_tensor(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor)
    -> *mut c_char;

    // --- Element-wise binary (differentiable) ---

    pub fn flodl_atan2(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_maximum(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_minimum(a: FlodlTensor, b: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    // --- Additional reductions ---

    pub fn flodl_argmin(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_var(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_std_op(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_var_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_std_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_cumprod(t: FlodlTensor, dim: i32, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_norm_p_dim(
        t: FlodlTensor,
        p: f64,
        dim: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_sum_dims(
        t: FlodlTensor,
        dims: *mut i64,
        ndims: i32,
        keepdim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_median(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_median_dim(
        t: FlodlTensor,
        dim: i32,
        keepdim: i32,
        values: *mut FlodlTensor,
        indices: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_count_nonzero(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_count_nonzero_dim(
        t: FlodlTensor,
        dim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Query ops ---

    pub fn flodl_nonzero(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_unique(
        t: FlodlTensor,
        sorted: i32,
        return_inverse: i32,
        output: *mut FlodlTensor,
        inverse_indices: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_unique_consecutive(
        t: FlodlTensor,
        return_inverse: i32,
        output: *mut FlodlTensor,
        inverse_indices: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_searchsorted(
        sorted_seq: FlodlTensor,
        values: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Shape ops (advanced) ---

    pub fn flodl_diagonal(
        t: FlodlTensor,
        offset: i64,
        dim1: i32,
        dim2: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_movedim(
        t: FlodlTensor,
        src: i64,
        dst: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_tile(
        t: FlodlTensor,
        reps: *mut i64,
        ndim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Element-wise math (trig, rounding, sign) ---

    pub fn flodl_sin(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_cos(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_tan(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_asin(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_acos(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_atan(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_sign(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_floor(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_ceil(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_round(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_reciprocal(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_erf(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_erfc(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_trunc(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_frac(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_fmod_scalar(t: FlodlTensor, scalar: f64, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_fmod_tensor(
        a: FlodlTensor,
        b: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_remainder_scalar(
        t: FlodlTensor,
        scalar: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_remainder_tensor(
        a: FlodlTensor,
        b: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_lerp(
        a: FlodlTensor,
        b: FlodlTensor,
        weight: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_lerp_tensor(
        a: FlodlTensor,
        b: FlodlTensor,
        weight: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_isclose(
        a: FlodlTensor,
        b: FlodlTensor,
        rtol: f64,
        atol: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Fused mul-add ---

    pub fn flodl_addmm(
        bias: FlodlTensor,
        mat1: FlodlTensor,
        mat2: FlodlTensor,
        beta: f64,
        alpha: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_addcmul(
        self_: FlodlTensor,
        t1: FlodlTensor,
        t2: FlodlTensor,
        value: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_addcdiv(
        self_: FlodlTensor,
        t1: FlodlTensor,
        t2: FlodlTensor,
        value: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Advanced indexing ---

    pub fn flodl_gather(
        t: FlodlTensor,
        dim: i32,
        index: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_scatter_add(
        t: FlodlTensor,
        dim: i32,
        index: FlodlTensor,
        src: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Sorting ---

    pub fn flodl_topk(
        t: FlodlTensor,
        k: i64,
        dim: i32,
        largest: i32,
        sorted: i32,
        values: *mut FlodlTensor,
        indices: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_sort(
        t: FlodlTensor,
        dim: i32,
        descending: i32,
        values: *mut FlodlTensor,
        indices: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Tensor creation (additional) ---

    pub fn flodl_eye(
        n: i64,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_full(
        shape: *mut i64,
        ndim: i32,
        value: f64,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_randperm(
        n: i64,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_multinomial(
        probs: FlodlTensor,
        num_samples: i64,
        replacement: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Normalization ---

    pub fn flodl_normalize(
        t: FlodlTensor,
        p: f64,
        dim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Shape operations (additional) ---

    pub fn flodl_chunk(
        t: FlodlTensor,
        chunks: i32,
        dim: i32,
        results: *mut *mut FlodlTensor,
        count: *mut i32,
    ) -> *mut c_char;

    pub fn flodl_repeat(
        t: FlodlTensor,
        repeats: *mut i64,
        ndim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_pad(
        t: FlodlTensor,
        padding: *mut i64,
        pad_len: i32,
        value: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // mode: 0=constant, 1=reflect, 2=replicate, 3=circular
    pub fn flodl_pad_mode(
        t: FlodlTensor,
        padding: *mut i64,
        pad_len: i32,
        mode: i32,
        value: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // mode: 0=nearest, 1=bilinear, 2=bicubic, 3=trilinear
    pub fn flodl_interpolate(
        input: FlodlTensor,
        output_size: *mut i64,
        ndim: i32,
        mode: i32,
        align_corners: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_flip(
        t: FlodlTensor,
        dims: *mut i64,
        ndim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_roll(
        t: FlodlTensor,
        shift: i64,
        dim: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_split(
        t: FlodlTensor,
        split_size: i64,
        dim: i32,
        results: *mut *mut FlodlTensor,
        count: *mut i32,
    ) -> *mut c_char;

    pub fn flodl_unbind(
        t: FlodlTensor,
        dim: i32,
        results: *mut *mut FlodlTensor,
        count: *mut i32,
    ) -> *mut c_char;

    pub fn flodl_contiguous(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_is_contiguous(t: FlodlTensor) -> i32;

    pub fn flodl_argsort(
        t: FlodlTensor,
        dim: i32,
        descending: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_scatter(
        t: FlodlTensor,
        dim: i32,
        index: FlodlTensor,
        src: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Autograd ---

    pub fn flodl_set_requires_grad(
        t: FlodlTensor,
        requires_grad: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_requires_grad(t: FlodlTensor) -> i32;

    /// Force creation of the AccumulateGrad node for a leaf tensor with
    /// `requires_grad=true`. The node's stream is pinned to the current
    /// CUDA stream at the moment of this call. Use under `StreamGuard`
    /// to ensure DDP workers' parameters accumulate on the training
    /// stream, not the autograd engine's default stream.
    ///
    /// Writes an opaque handle to `*handle_out` that keeps the node
    /// alive. The caller must later pass it to
    /// [`flodl_grad_accumulator_delete`] to free it. For non-leaf or
    /// non-requires-grad tensors `*handle_out` is set to null.
    pub fn flodl_ensure_grad_accumulator(
        t: FlodlTensor,
        handle_out: *mut *mut c_void,
    ) -> *mut c_char;

    /// Free a handle returned by [`flodl_ensure_grad_accumulator`].
    /// Safe to call with a null pointer.
    pub fn flodl_grad_accumulator_delete(handle: *mut c_void);

    pub fn flodl_backward(t: FlodlTensor) -> *mut c_char;

    pub fn flodl_grad(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_set_grad(t: FlodlTensor, grad: FlodlTensor) -> *mut c_char;

    pub fn flodl_zero_grad(t: FlodlTensor) -> *mut c_char;

    pub fn flodl_detach(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;

    pub fn flodl_detach_(t: FlodlTensor) -> *mut c_char;

    pub fn flodl_is_leaf(t: FlodlTensor) -> i32;

    // --- Autograd context ---

    pub fn flodl_no_grad_guard_new() -> *mut c_void;
    pub fn flodl_no_grad_guard_delete(guard: *mut c_void);
    pub fn flodl_is_grad_enabled() -> i32;

    // --- Autocast (automatic mixed precision) ---

    pub fn flodl_autocast_guard_new(device_type: i32, dtype: i32) -> *mut c_void;
    pub fn flodl_autocast_guard_delete(guard: *mut c_void);
    pub fn flodl_is_autocast_enabled(device_type: i32) -> i32;

    // --- Meshgrid ---

    pub fn flodl_meshgrid(
        tensors: *mut FlodlTensor,
        count: i32,
        results: *mut *mut FlodlTensor,
        result_count: *mut i32,
    ) -> *mut c_char;

    // --- Pairwise distance ---

    pub fn flodl_cdist(
        x: FlodlTensor,
        y: FlodlTensor,
        p: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Cosine similarity ---

    pub fn flodl_cosine_similarity(
        a: FlodlTensor,
        b: FlodlTensor,
        dim: i64,
        eps: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Fused ops ---

    pub fn flodl_linear(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_gru_cell(
        input: FlodlTensor,
        hx: FlodlTensor,
        w_ih: FlodlTensor,
        w_hh: FlodlTensor,
        b_ih: FlodlTensor,
        b_hh: FlodlTensor,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_lstm_cell(
        input: FlodlTensor,
        hx: FlodlTensor,
        cx: FlodlTensor,
        w_ih: FlodlTensor,
        w_hh: FlodlTensor,
        b_ih: FlodlTensor,
        b_hh: FlodlTensor,
        h_out: *mut FlodlTensor,
        c_out: *mut FlodlTensor,
    ) -> *mut c_char;

    // Fused sequence ops (cuDNN-accelerated)
    pub fn flodl_lstm(
        input: FlodlTensor,
        h_0: FlodlTensor,
        c_0: FlodlTensor,
        params: *const FlodlTensor,
        num_params: i64,
        num_layers: i64,
        batch_first: bool,
        flatten: bool,
        output: *mut FlodlTensor,
        h_n: *mut FlodlTensor,
        c_n: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_gru(
        input: FlodlTensor,
        h_0: FlodlTensor,
        params: *const FlodlTensor,
        num_params: i64,
        num_layers: i64,
        batch_first: bool,
        flatten: bool,
        output: *mut FlodlTensor,
        h_n: *mut FlodlTensor,
    ) -> *mut c_char;

    // Cached RNN params (zero per-forward overhead)
    pub fn flodl_rnn_params_create(
        params: *const FlodlTensor,
        num_params: i64,
        mode: i64,
        num_layers: i64,
        batch_first: bool,
        flatten: bool,
        out: *mut *mut std::os::raw::c_void,
    ) -> *mut c_char;
    pub fn flodl_rnn_params_free(rp: *mut std::os::raw::c_void);
    pub fn flodl_lstm_cached(
        input: FlodlTensor,
        h_0: FlodlTensor,
        c_0: FlodlTensor,
        rp: *mut std::os::raw::c_void,
        num_layers: i64,
        batch_first: bool,
        output: *mut FlodlTensor,
        h_n: *mut FlodlTensor,
        c_n: *mut FlodlTensor,
    ) -> *mut c_char;
    pub fn flodl_gru_cached(
        input: FlodlTensor,
        h_0: FlodlTensor,
        rp: *mut std::os::raw::c_void,
        num_layers: i64,
        batch_first: bool,
        output: *mut FlodlTensor,
        h_n: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- cuDNN benchmark ---

    pub fn flodl_set_cudnn_benchmark(enable: i32);

    // --- RNG seed ---

    pub fn flodl_manual_seed(seed: u64);
    pub fn flodl_gpu_manual_seed_all(seed: u64);

    // --- In-place operations ---

    pub fn flodl_add_(t: FlodlTensor, other: FlodlTensor) -> *mut c_char;
    pub fn flodl_sub_(t: FlodlTensor, other: FlodlTensor) -> *mut c_char;
    pub fn flodl_mul_scalar_(t: FlodlTensor, scalar: f64) -> *mut c_char;
    pub fn flodl_add_scalar_(t: FlodlTensor, scalar: f64) -> *mut c_char;
    pub fn flodl_zero_(t: FlodlTensor) -> *mut c_char;
    pub fn flodl_mul_(t: FlodlTensor, other: FlodlTensor) -> *mut c_char;
    pub fn flodl_div_scalar_(t: FlodlTensor, scalar: f64) -> *mut c_char;
    pub fn flodl_div_(t: FlodlTensor, other: FlodlTensor) -> *mut c_char;
    pub fn flodl_fill_(t: FlodlTensor, value: f64) -> *mut c_char;

    // --- Fused Adam step ---

    pub fn flodl_adam_step(
        param: FlodlTensor,
        grad: FlodlTensor,
        m: FlodlTensor,
        v: FlodlTensor,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: i64,
    ) -> *mut c_char;

    // --- Batched Adam step ---

    pub fn flodl_adam_step_batched(
        params: *mut FlodlTensor,
        grads: *mut FlodlTensor,
        ms: *mut FlodlTensor,
        vs: *mut FlodlTensor,
        lrs: *mut f64,
        count: i32,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: i64,
    ) -> *mut c_char;

    // --- Fused Adam/AdamW (multi-tensor kernel) ---

    pub fn flodl_fused_adam_capturable_(
        params: *mut FlodlTensor,
        grads: *mut FlodlTensor,
        exp_avgs: *mut FlodlTensor,
        exp_avg_sqs: *mut FlodlTensor,
        count: i32,
        lr: FlodlTensor,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        steps: *mut FlodlTensor,
        adamw: i32,
    ) -> *mut c_char;

    pub fn flodl_fused_adam_(
        params: *mut FlodlTensor,
        grads: *mut FlodlTensor,
        exp_avgs: *mut FlodlTensor,
        exp_avg_sqs: *mut FlodlTensor,
        count: i32,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        steps: *const i64,
        grad_scale: FlodlTensor,
        found_inf: FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_fused_adamw_(
        params: *mut FlodlTensor,
        grads: *mut FlodlTensor,
        exp_avgs: *mut FlodlTensor,
        exp_avg_sqs: *mut FlodlTensor,
        count: i32,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        steps: *const i64,
        grad_scale: FlodlTensor,
        found_inf: FlodlTensor,
    ) -> *mut c_char;

    // --- Pinned memory ---

    pub fn flodl_pin_memory(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_is_pinned(t: FlodlTensor) -> i32;

    // --- Memory diagnostics ---

    pub fn flodl_malloc_trim() -> i32;

    // --- Zero grad (set_to_none) ---

    pub fn flodl_zero_grad_set_to_none(t: FlodlTensor);

    // --- Fused clip_grad_norm ---

    pub fn flodl_clip_grad_norm(
        params: *mut FlodlTensor,
        count: i32,
        max_norm: f64,
        total_norm_out: *mut f64,
    ) -> *mut c_char;

    // --- Fused gradient unscale (loss-scaled training) ---

    pub fn flodl_amp_unscale_grads(
        params: *mut FlodlTensor,
        count: i32,
        inv_scale: f64,
        found_inf_out: *mut i32,
    ) -> *mut c_char;

    // --- Multi-tensor foreach operations ---

    pub fn flodl_foreach_add_scalar_(
        tensors: *mut FlodlTensor,
        count: i32,
        scalar: f64,
    ) -> *mut c_char;

    pub fn flodl_foreach_mul_scalar_(
        tensors: *mut FlodlTensor,
        count: i32,
        scalar: f64,
    ) -> *mut c_char;

    pub fn flodl_foreach_zero_(tensors: *mut FlodlTensor, count: i32) -> *mut c_char;

    pub fn flodl_foreach_add_list_(
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
        alpha: f64,
    ) -> *mut c_char;

    pub fn flodl_foreach_mul_list_(
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
    ) -> *mut c_char;

    pub fn flodl_foreach_div_list_(
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
    ) -> *mut c_char;

    pub fn flodl_foreach_norm(
        tensors: *mut FlodlTensor,
        count: i32,
        ord: f64,
        results: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_foreach_lerp_scalar_(
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
        weight: f64,
    ) -> *mut c_char;

    pub fn flodl_foreach_sqrt_(tensors: *mut FlodlTensor, count: i32) -> *mut c_char;

    pub fn flodl_foreach_sqrt(
        tensors: *mut FlodlTensor,
        count: i32,
        results: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_foreach_add_list(
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
        alpha: f64,
        results: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_foreach_addcmul_(
        this: *mut FlodlTensor,
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
        value: f64,
    ) -> *mut c_char;

    pub fn flodl_foreach_addcdiv_(
        this: *mut FlodlTensor,
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
        value: f64,
    ) -> *mut c_char;

    pub fn flodl_foreach_addcdiv_scalars_(
        this: *mut FlodlTensor,
        tensors1: *mut FlodlTensor,
        tensors2: *mut FlodlTensor,
        count: i32,
        values: *const f64,
    ) -> *mut c_char;

    // --- Autograd diagnostics ---

    pub fn flodl_autograd_node_count(t: FlodlTensor) -> i64;
    #[allow(clippy::too_many_arguments)]
    pub fn flodl_autograd_unknown_leaves(
        roots: *const FlodlTensor,
        n_roots: i32,
        stops: *const FlodlTensor,
        n_stops: i32,
        known: *const FlodlTensor,
        n_known: i32,
        count: *mut i64,
        first_shape: *mut i64,
        first_ndim: *mut i32,
    ) -> *mut c_char;

    // --- Masked loops ---

    pub fn flodl_loop_rows_done(
        mask: FlodlTensor,
        done: FlodlTensor,
        rows: i64,
        ends_on: i32,
        read_all: i32,
        done_out: *mut FlodlTensor,
        all_done: *mut i32,
    ) -> *mut c_char;
    pub fn flodl_loop_active_rows(
        mask: FlodlTensor,
        idx: FlodlTensor,
        active: i64,
        keep_on: i32,
        idx_out: *mut FlodlTensor,
        count: *mut i64,
    ) -> *mut c_char;
    pub fn flodl_loop_rows_idle(
        done: *const FlodlTensor,
        count: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Fused loss functions ---

    pub fn flodl_mse_loss(
        pred: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_cross_entropy_loss(
        pred: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        ignore_index: i64,
        label_smoothing: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_bce_with_logits_loss(
        pred: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_bce_loss(
        pred: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_l1_loss(
        pred: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_smooth_l1_loss(
        pred: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        beta: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_kl_div_loss(
        input: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        log_target: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_nll_loss(
        input: FlodlTensor,
        target: FlodlTensor,
        reduction: i64,
        ignore_index: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_ctc_loss(
        log_probs: FlodlTensor,
        targets: FlodlTensor,
        input_lengths: FlodlTensor,
        target_lengths: FlodlTensor,
        blank: i64,
        reduction: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Fused batch normalization ---

    pub fn flodl_batch_norm(
        input: FlodlTensor,
        weight: FlodlTensor,
        bias: FlodlTensor,
        running_mean: FlodlTensor,
        running_var: FlodlTensor,
        training: i32,
        momentum: f64,
        eps: f64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Fused dropout ---

    pub fn flodl_dropout(
        input: FlodlTensor,
        p: f64,
        training: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    pub fn flodl_feature_dropout(
        input: FlodlTensor,
        p: f64,
        training: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- In-place copy ---

    pub fn flodl_copy_(dst: FlodlTensor, src: FlodlTensor, non_blocking: i32) -> *mut c_char;

    // --- Memory format ---

    pub fn flodl_to_channels_last(t: FlodlTensor, result: *mut FlodlTensor) -> *mut c_char;
    pub fn flodl_is_channels_last(t: FlodlTensor) -> i32;

    // --- Embedding lookup ---

    pub fn flodl_embedding(
        weight: FlodlTensor,
        indices: FlodlTensor,
        padding_idx: i64,
        scale_grad_by_freq: i32,
        sparse: i32,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- Embedding bag ---

    pub fn flodl_embedding_bag(
        weight: FlodlTensor,
        indices: FlodlTensor,
        offsets: FlodlTensor,
        mode: i64,
        result: *mut FlodlTensor,
    ) -> *mut c_char;

    // --- CUDA Graphs ---

    pub fn flodl_gpu_graph_new(graph_out: *mut *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_graph_capture_begin(
        graph: *mut c_void,
        pool_hi: u64,
        pool_lo: u64,
        mode: i32,
    ) -> *mut c_char;
    pub fn flodl_gpu_graph_capture_end(graph: *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_graph_replay(graph: *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_graph_reset(graph: *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_graph_delete(graph: *mut c_void);
    pub fn flodl_gpu_graph_pool(graph: *mut c_void, pool_hi: *mut u64, pool_lo: *mut u64);
    pub fn flodl_gpu_graph_pool_handle(pool_hi: *mut u64, pool_lo: *mut u64);

    // --- CUDA Events ---

    pub fn flodl_gpu_event_new(flags: i32, event_out: *mut *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_event_record(event: *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_event_record_on_stream(event: *mut c_void, stream: *mut c_void)
    -> *mut c_char;
    pub fn flodl_gpu_event_synchronize(event: *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_event_elapsed_time(
        start: *mut c_void,
        end: *mut c_void,
        ms_out: *mut f32,
    ) -> *mut c_char;
    pub fn flodl_gpu_event_query(event: *mut c_void) -> i32;
    pub fn flodl_gpu_event_delete(event: *mut c_void);

    // --- CUDA Streams ---

    pub fn flodl_gpu_stream_new(
        device_index: i32,
        high_priority: i32,
        stream_out: *mut *mut c_void,
    ) -> *mut c_char;
    pub fn flodl_gpu_stream_synchronize(stream: *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> *mut c_char;
    pub fn flodl_tensor_record_stream(tensor: *mut c_void, stream: *mut c_void) -> *mut c_char;
    pub fn flodl_gpu_stream_query(stream: *mut c_void) -> i32;
    pub fn flodl_gpu_stream_set_current(stream: *mut c_void);
    pub fn flodl_gpu_stream_get_current(device_index: i32) -> *mut c_void;
    pub fn flodl_gpu_stream_restore_default(device_index: i32);
    pub fn flodl_gpu_stream_delete(stream: *mut c_void);

    // --- NCCL Collective Operations ---

    pub fn flodl_nccl_init(
        ndev: i32,
        devlist: *const i32,
        handle_out: *mut *mut c_void,
    ) -> *mut c_char;
    pub fn flodl_nccl_destroy(handle: *mut c_void);
    pub fn flodl_nccl_all_reduce(
        handle: *mut c_void,
        tensors: *mut FlodlTensor,
        streams: *mut *mut c_void,
        op: i32,
    ) -> *mut c_char;
    pub fn flodl_nccl_broadcast(
        handle: *mut c_void,
        tensors: *mut FlodlTensor,
        streams: *mut *mut c_void,
        root: i32,
    ) -> *mut c_char;
    pub fn flodl_nccl_size(handle: *mut c_void) -> i32;

    // --- NCCL Per-Rank Operations ---

    pub fn flodl_nccl_runtime_version(version_out: *mut i32) -> *mut c_char;
    pub fn flodl_nccl_get_unique_id(uid_out: *mut u8) -> *mut c_char;
    pub fn flodl_nccl_init_rank(
        rank: i32,
        nranks: i32,
        uid: *const u8,
        handle_out: *mut *mut c_void,
    ) -> *mut c_char;
    pub fn flodl_nccl_destroy_rank(handle: *mut c_void);
    pub fn flodl_nccl_abort_rank(handle: *mut c_void) -> *mut c_char;
    pub fn flodl_nccl_all_reduce_rank(
        handle: *mut c_void,
        tensors: *mut FlodlTensor,
        ntensors: i32,
        stream: *mut c_void,
        op: i32,
    ) -> *mut c_char;
    pub fn flodl_nccl_redop_premulsum_create_rank(
        handle: *mut c_void,
        scalar: f32,
        op_out: *mut i32,
    ) -> *mut c_char;
    pub fn flodl_nccl_redop_destroy_rank(handle: *mut c_void, op: i32) -> *mut c_char;
    pub fn flodl_nccl_broadcast_rank(
        handle: *mut c_void,
        tensors: *mut FlodlTensor,
        ntensors: i32,
        stream: *mut c_void,
        root: i32,
    ) -> *mut c_char;
    pub fn flodl_nccl_split_rank(
        group_handle: *mut c_void,
        rank: i32,
        rank_handle_out: *mut *mut c_void,
    ) -> *mut c_char;

    // --- Utility ---

    pub fn flodl_free_string(s: *mut c_char);
}
