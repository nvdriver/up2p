/* SPDX-License-Identifier: MIT */
#ifndef UP2P_H
#define UP2P_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Up2pComm Up2pComm;

/* Status codes */
#define UP2P_OK                   0
#define UP2P_ERR_INVALID_ARG     -1
#define UP2P_ERR_UNSUPPORTED     -2
#define UP2P_ERR_P2P_UNAVAILABLE -3
#define UP2P_ERR_IO              -4
#define UP2P_ERR_BACKEND         -5
#define UP2P_ERR_TIMEOUT         -6

/* Backend selectors */
#define UP2P_BACKEND_AUTO        0u
#define UP2P_BACKEND_VULKAN      1u
#define UP2P_BACKEND_CUDA        2u
#define UP2P_BACKEND_ROCM        3u
#define UP2P_BACKEND_LEVEL_ZERO  4u
#define UP2P_BACKEND_MOCK        5u

/* Reduction scalar types */
#define UP2P_DTYPE_F32           0u
#define UP2P_DTYPE_F64           1u
#define UP2P_DTYPE_I32           2u
#define UP2P_DTYPE_U8            3u

/* Reduction operations */
#define UP2P_OP_SUM              0u
#define UP2P_OP_MIN              1u
#define UP2P_OP_MAX              2u

typedef struct Up2pDeviceInfo {
    uint32_t index;
    uint16_t vendor_id;
    uint16_t device_id;
    int32_t  numa_node;
    uint8_t  rebar_enabled;
    uint8_t  _pad[3];
    uint64_t vram_bar_bytes;
    char     bdf[32];
    char     driver[32];
} Up2pDeviceInfo;

const char *up2p_last_error(void);

int32_t up2p_comm_create(uint32_t backend_kind, size_t mock_gpu_count, Up2pComm **out_comm);
void    up2p_comm_destroy(Up2pComm *comm);
size_t  up2p_comm_world_size(const Up2pComm *comm);
int32_t up2p_comm_device_info(const Up2pComm *comm, size_t rank, Up2pDeviceInfo *out_info);

int32_t up2p_alloc_vram(Up2pComm *comm, size_t rank, uint64_t size_bytes, uint64_t *out_buf_id);
int32_t up2p_free_vram(Up2pComm *comm, size_t rank, uint64_t buf_id);

int32_t up2p_write_host(Up2pComm *comm, size_t rank, uint64_t buf_id,
                        uint64_t offset, const void *src, size_t len);
int32_t up2p_read_host(Up2pComm *comm, size_t rank, uint64_t buf_id,
                       uint64_t offset, void *dst, size_t len);

int32_t up2p_send_recv(Up2pComm *comm,
                       size_t src_rank, uint64_t src_buf, uint64_t src_off,
                       size_t dst_rank, uint64_t dst_buf, uint64_t dst_off,
                       uint64_t len);

int32_t up2p_broadcast(Up2pComm *comm, size_t root_rank,
                       const uint64_t *buf_ids, size_t num_ranks, uint64_t len);

int32_t up2p_all_gather(Up2pComm *comm, const uint64_t *buf_ids,
                        size_t num_ranks, uint64_t total_bytes);

int32_t up2p_all_reduce(Up2pComm *comm, const uint64_t *buf_ids,
                        size_t num_ranks, size_t num_elements,
                        uint32_t dtype, uint32_t op);

int32_t up2p_topology_json(char *buf, size_t buf_len, size_t *out_required);

#ifdef __cplusplus
}
#endif

#endif /* UP2P_H */
