/* SPDX-License-Identifier: MIT */
/*
 * up2p_ggml.h — Header-only llama.cpp / GGML cross-backend P2P tensor copy adapter.
 *
 * Bridges heterogeneous GGML GPU backends (e.g. GGML-CUDA on NVIDIA + GGML-Vulkan/ROCm
 * on AMD + GGML-SYCL/Vulkan on Intel) via libup2p.so so multi-GPU layer/tensor splits
 * can push activations directly over PCIe dma-buf instead of staging through host RAM.
 *
 * Usage:
 *   #include "up2p.h"
 *   #include "adapters/ggml/up2p_ggml.h"
 */
#ifndef UP2P_GGML_H
#define UP2P_GGML_H

#include <stddef.h>
#include <stdint.h>
#include "up2p.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct up2p_ggml_ctx {
    Up2pComm *comm;
    size_t    world_size;
} up2p_ggml_ctx_t;

static inline int32_t up2p_ggml_init(up2p_ggml_ctx_t *ctx, uint32_t backend_kind)
{
    int32_t rc;
    if (!ctx)
        return UP2P_ERR_INVALID_ARG;
    ctx->comm = NULL;
    ctx->world_size = 0;
    rc = up2p_comm_create(backend_kind, 0, &ctx->comm);
    if (rc != UP2P_OK)
        return rc;
    ctx->world_size = up2p_comm_world_size(ctx->comm);
    return UP2P_OK;
}

static inline void up2p_ggml_shutdown(up2p_ggml_ctx_t *ctx)
{
    if (ctx && ctx->comm) {
        up2p_comm_destroy(ctx->comm);
        ctx->comm = NULL;
        ctx->world_size = 0;
    }
}

/*
 * Direct posted P2P copy of a GGML tensor activation buffer between two GPUs
 * (potentially of different vendors: e.g. NVIDIA layer N -> AMD layer N+1).
 */
static inline int32_t up2p_ggml_copy_tensor_p2p(const up2p_ggml_ctx_t *ctx,
                                                size_t src_rank, uint64_t src_buf, uint64_t src_off,
                                                size_t dst_rank, uint64_t dst_buf, uint64_t dst_off,
                                                uint64_t nbytes)
{
    if (!ctx || !ctx->comm)
        return UP2P_ERR_INVALID_ARG;
    return up2p_send_recv(ctx->comm, src_rank, src_buf, src_off, dst_rank, dst_buf, dst_off, nbytes);
}

/*
 * AllReduce across tensor-parallel GGML shards (e.g. row-parallel MLP/attention outputs).
 */
static inline int32_t up2p_ggml_all_reduce_f32(const up2p_ggml_ctx_t *ctx,
                                               const uint64_t *shard_bufs,
                                               size_t n_shards,
                                               size_t n_elements)
{
    if (!ctx || !ctx->comm)
        return UP2P_ERR_INVALID_ARG;
    return up2p_all_reduce(ctx->comm, shard_bufs, n_shards, n_elements, UP2P_DTYPE_F32, UP2P_OP_SUM);
}

#ifdef __cplusplus
}
#endif

#endif /* UP2P_GGML_H */
