//! Clean-room SPIR-V 1.0 compute shader emitter for GPU-resident element-wise reductions.
//!
//! Generates minimal, self-contained SPIR-V 1.0 compute shaders (workgroup size `256 x 1 x 1`)
//! requiring only `OpCapability Shader` and standard Vulkan 1.0/1.1 SSBO + push constants:
//!
//! ```glsl
//! layout(local_size_x = 256) in;
//! layout(set = 0, binding = 0) buffer DstBuf { T data[]; } dst;
//! layout(set = 0, binding = 1) buffer SrcBuf { T data[]; } src;
//! layout(push_constant) uniform Params {
//!     uint dst_elem_off;
//!     uint src_elem_off;
//!     uint count;
//! } pc;
//! void main() {
//!     uint gid = gl_GlobalInvocationID.x;
//!     if (gid < pc.count) {
//!         dst.data[pc.dst_elem_off + gid] = op(dst.data[pc.dst_elem_off + gid],
//!                                              src.data[pc.src_elem_off + gid]);
//!     }
//! }
//! ```

use up2p_core::{DataType, ReduceOp};

/// Workgroup X dimension used by all generated reduction compute shaders.
pub const WORKGROUP_SIZE_X: u32 = 256;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// Core SPIR-V 1.0 opcodes
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_SELECT: u16 = 169;
const OP_ULESS_THAN: u16 = 176;
const OP_SLESS_THAN: u16 = 177;
const OP_SGREATER_THAN: u16 = 179;
const OP_FORD_LESS_THAN: u16 = 184;
const OP_FORD_GREATER_THAN: u16 = 186;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// SPIR-V enums
const CAPABILITY_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_MODEL_GLSL450: u32 = 1;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

fn emit(words: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let count = (1 + operands.len()) as u32;
    words.push((count << 16) | u32::from(opcode));
    words.extend_from_slice(operands);
}

/// Generates SPIR-V 1.0 binary words for `(dtype, op)`, or `None` if not natively supported.
pub fn build_reduce_shader(dtype: DataType, op: ReduceOp) -> Option<Vec<u32>> {
    if !matches!(dtype, DataType::F32 | DataType::I32) {
        return None;
    }

    // Fixed SSA IDs (strictly 1..BOUND)
    const ID_MAIN: u32 = 1;
    const ID_VOID: u32 = 2;
    const ID_FN_VOID: u32 = 3;
    const ID_BOOL: u32 = 4;
    const ID_U32: u32 = 5;
    const ID_ELEM: u32 = 6;
    const ID_V3U32: u32 = 7;
    const ID_PTR_IN_V3U32: u32 = 8;
    const ID_PTR_IN_U32: u32 = 9;
    const ID_RUNTIME_ARR: u32 = 10;
    const ID_SSBO_STRUCT: u32 = 11;
    const ID_PTR_UNI_SSBO: u32 = 12;
    const ID_PTR_UNI_ELEM: u32 = 13;
    const ID_PC_STRUCT: u32 = 14;
    const ID_PTR_PC_STRUCT: u32 = 15;
    const ID_PTR_PC_U32: u32 = 16;
    const ID_C0: u32 = 17;
    const ID_C1: u32 = 18;
    const ID_C2: u32 = 19;
    const ID_GID_VAR: u32 = 20;
    const ID_DST_VAR: u32 = 21;
    const ID_SRC_VAR: u32 = 22;
    const ID_PC_VAR: u32 = 23;
    const ID_LBL_ENTRY: u32 = 24;
    const ID_LBL_BODY: u32 = 25;
    const ID_LBL_END: u32 = 26;
    const ID_P_GID_X: u32 = 27;
    const ID_GID: u32 = 28;
    const ID_P_CNT: u32 = 29;
    const ID_CNT: u32 = 30;
    const ID_IN_BOUNDS: u32 = 31;
    const ID_P_DST_OFF: u32 = 32;
    const ID_DST_OFF: u32 = 33;
    const ID_P_SRC_OFF: u32 = 34;
    const ID_SRC_OFF: u32 = 35;
    const ID_DST_IDX: u32 = 36;
    const ID_SRC_IDX: u32 = 37;
    const ID_P_DST: u32 = 38;
    const ID_P_SRC: u32 = 39;
    const ID_A: u32 = 40;
    const ID_B: u32 = 41;
    const ID_CMP: u32 = 42;
    const ID_RES: u32 = 43;
    const ID_BOUND: u32 = 44;

    let mut w = Vec::with_capacity(200);
    // Header
    w.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_0, 0, ID_BOUND, 0]);

    // 1. Capabilities
    emit(&mut w, OP_CAPABILITY, &[CAPABILITY_SHADER]);
    // 2. MemoryModel
    emit(
        &mut w,
        OP_MEMORY_MODEL,
        &[ADDRESSING_LOGICAL, MEMORY_MODEL_GLSL450],
    );
    // 3. EntryPoint: "main\0" -> 0x6e69616d, 0x00000000
    emit(
        &mut w,
        OP_ENTRY_POINT,
        &[
            EXEC_MODEL_GLCOMPUTE,
            ID_MAIN,
            u32::from_le_bytes(*b"main"),
            0,
            ID_GID_VAR,
        ],
    );
    // 4. ExecutionMode LocalSize 256 1 1
    emit(
        &mut w,
        OP_EXECUTION_MODE,
        &[ID_MAIN, EXEC_MODE_LOCAL_SIZE, WORKGROUP_SIZE_X, 1, 1],
    );

    // 5. Annotations (Decorations)
    emit(
        &mut w,
        OP_DECORATE,
        &[ID_GID_VAR, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );
    emit(&mut w, OP_DECORATE, &[ID_RUNTIME_ARR, DEC_ARRAY_STRIDE, 4]);
    emit(&mut w, OP_DECORATE, &[ID_SSBO_STRUCT, DEC_BUFFER_BLOCK]);
    emit(
        &mut w,
        OP_MEMBER_DECORATE,
        &[ID_SSBO_STRUCT, 0, DEC_OFFSET, 0],
    );
    emit(&mut w, OP_DECORATE, &[ID_DST_VAR, DEC_DESCRIPTOR_SET, 0]);
    emit(&mut w, OP_DECORATE, &[ID_DST_VAR, DEC_BINDING, 0]);
    emit(&mut w, OP_DECORATE, &[ID_SRC_VAR, DEC_DESCRIPTOR_SET, 0]);
    emit(&mut w, OP_DECORATE, &[ID_SRC_VAR, DEC_BINDING, 1]);
    emit(&mut w, OP_DECORATE, &[ID_PC_STRUCT, DEC_BLOCK]);
    emit(
        &mut w,
        OP_MEMBER_DECORATE,
        &[ID_PC_STRUCT, 0, DEC_OFFSET, 0],
    );
    emit(
        &mut w,
        OP_MEMBER_DECORATE,
        &[ID_PC_STRUCT, 1, DEC_OFFSET, 4],
    );
    emit(
        &mut w,
        OP_MEMBER_DECORATE,
        &[ID_PC_STRUCT, 2, DEC_OFFSET, 8],
    );

    // 6. Types, Constants, Global Variables
    emit(&mut w, OP_TYPE_VOID, &[ID_VOID]);
    emit(&mut w, OP_TYPE_FUNCTION, &[ID_FN_VOID, ID_VOID]);
    emit(&mut w, OP_TYPE_BOOL, &[ID_BOOL]);
    emit(&mut w, OP_TYPE_INT, &[ID_U32, 32, 0]);
    match dtype {
        DataType::F32 => emit(&mut w, OP_TYPE_FLOAT, &[ID_ELEM, 32]),
        DataType::I32 => emit(&mut w, OP_TYPE_INT, &[ID_ELEM, 32, 1]),
        _ => unreachable!(),
    }
    emit(&mut w, OP_TYPE_VECTOR, &[ID_V3U32, ID_U32, 3]);
    emit(
        &mut w,
        OP_TYPE_POINTER,
        &[ID_PTR_IN_V3U32, STORAGE_INPUT, ID_V3U32],
    );
    emit(
        &mut w,
        OP_TYPE_POINTER,
        &[ID_PTR_IN_U32, STORAGE_INPUT, ID_U32],
    );
    emit(&mut w, OP_TYPE_RUNTIME_ARRAY, &[ID_RUNTIME_ARR, ID_ELEM]);
    emit(&mut w, OP_TYPE_STRUCT, &[ID_SSBO_STRUCT, ID_RUNTIME_ARR]);
    emit(
        &mut w,
        OP_TYPE_POINTER,
        &[ID_PTR_UNI_SSBO, STORAGE_UNIFORM, ID_SSBO_STRUCT],
    );
    emit(
        &mut w,
        OP_TYPE_POINTER,
        &[ID_PTR_UNI_ELEM, STORAGE_UNIFORM, ID_ELEM],
    );
    emit(
        &mut w,
        OP_TYPE_STRUCT,
        &[ID_PC_STRUCT, ID_U32, ID_U32, ID_U32],
    );
    emit(
        &mut w,
        OP_TYPE_POINTER,
        &[ID_PTR_PC_STRUCT, STORAGE_PUSH_CONSTANT, ID_PC_STRUCT],
    );
    emit(
        &mut w,
        OP_TYPE_POINTER,
        &[ID_PTR_PC_U32, STORAGE_PUSH_CONSTANT, ID_U32],
    );

    emit(&mut w, OP_CONSTANT, &[ID_U32, ID_C0, 0]);
    emit(&mut w, OP_CONSTANT, &[ID_U32, ID_C1, 1]);
    emit(&mut w, OP_CONSTANT, &[ID_U32, ID_C2, 2]);

    emit(
        &mut w,
        OP_VARIABLE,
        &[ID_PTR_IN_V3U32, ID_GID_VAR, STORAGE_INPUT],
    );
    emit(
        &mut w,
        OP_VARIABLE,
        &[ID_PTR_UNI_SSBO, ID_DST_VAR, STORAGE_UNIFORM],
    );
    emit(
        &mut w,
        OP_VARIABLE,
        &[ID_PTR_UNI_SSBO, ID_SRC_VAR, STORAGE_UNIFORM],
    );
    emit(
        &mut w,
        OP_VARIABLE,
        &[ID_PTR_PC_STRUCT, ID_PC_VAR, STORAGE_PUSH_CONSTANT],
    );

    // 7. Function `main`
    emit(&mut w, OP_FUNCTION, &[ID_VOID, ID_MAIN, 0, ID_FN_VOID]);
    emit(&mut w, OP_LABEL, &[ID_LBL_ENTRY]);
    emit(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ID_PTR_IN_U32, ID_P_GID_X, ID_GID_VAR, ID_C0],
    );
    emit(&mut w, OP_LOAD, &[ID_U32, ID_GID, ID_P_GID_X]);
    emit(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ID_PTR_PC_U32, ID_P_CNT, ID_PC_VAR, ID_C2],
    );
    emit(&mut w, OP_LOAD, &[ID_U32, ID_CNT, ID_P_CNT]);
    emit(
        &mut w,
        OP_ULESS_THAN,
        &[ID_BOOL, ID_IN_BOUNDS, ID_GID, ID_CNT],
    );
    emit(&mut w, OP_SELECTION_MERGE, &[ID_LBL_END, 0]);
    emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[ID_IN_BOUNDS, ID_LBL_BODY, ID_LBL_END],
    );

    emit(&mut w, OP_LABEL, &[ID_LBL_BODY]);
    emit(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ID_PTR_PC_U32, ID_P_DST_OFF, ID_PC_VAR, ID_C0],
    );
    emit(&mut w, OP_LOAD, &[ID_U32, ID_DST_OFF, ID_P_DST_OFF]);
    emit(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ID_PTR_PC_U32, ID_P_SRC_OFF, ID_PC_VAR, ID_C1],
    );
    emit(&mut w, OP_LOAD, &[ID_U32, ID_SRC_OFF, ID_P_SRC_OFF]);
    emit(&mut w, OP_IADD, &[ID_U32, ID_DST_IDX, ID_DST_OFF, ID_GID]);
    emit(&mut w, OP_IADD, &[ID_U32, ID_SRC_IDX, ID_SRC_OFF, ID_GID]);
    emit(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ID_PTR_UNI_ELEM, ID_P_DST, ID_DST_VAR, ID_C0, ID_DST_IDX],
    );
    emit(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ID_PTR_UNI_ELEM, ID_P_SRC, ID_SRC_VAR, ID_C0, ID_SRC_IDX],
    );
    emit(&mut w, OP_LOAD, &[ID_ELEM, ID_A, ID_P_DST]);
    emit(&mut w, OP_LOAD, &[ID_ELEM, ID_B, ID_P_SRC]);

    match (dtype, op) {
        (DataType::F32, ReduceOp::Sum) => {
            emit(&mut w, OP_FADD, &[ID_ELEM, ID_RES, ID_A, ID_B]);
        }
        (DataType::F32, ReduceOp::Min) => {
            emit(&mut w, OP_FORD_LESS_THAN, &[ID_BOOL, ID_CMP, ID_A, ID_B]);
            emit(&mut w, OP_SELECT, &[ID_ELEM, ID_RES, ID_CMP, ID_A, ID_B]);
        }
        (DataType::F32, ReduceOp::Max) => {
            emit(&mut w, OP_FORD_GREATER_THAN, &[ID_BOOL, ID_CMP, ID_A, ID_B]);
            emit(&mut w, OP_SELECT, &[ID_ELEM, ID_RES, ID_CMP, ID_A, ID_B]);
        }
        (DataType::I32, ReduceOp::Sum) => {
            emit(&mut w, OP_IADD, &[ID_ELEM, ID_RES, ID_A, ID_B]);
        }
        (DataType::I32, ReduceOp::Min) => {
            emit(&mut w, OP_SLESS_THAN, &[ID_BOOL, ID_CMP, ID_A, ID_B]);
            emit(&mut w, OP_SELECT, &[ID_ELEM, ID_RES, ID_CMP, ID_A, ID_B]);
        }
        (DataType::I32, ReduceOp::Max) => {
            emit(&mut w, OP_SGREATER_THAN, &[ID_BOOL, ID_CMP, ID_A, ID_B]);
            emit(&mut w, OP_SELECT, &[ID_ELEM, ID_RES, ID_CMP, ID_A, ID_B]);
        }
        _ => unreachable!(),
    }

    emit(&mut w, OP_STORE, &[ID_P_DST, ID_RES]);
    emit(&mut w, OP_BRANCH, &[ID_LBL_END]);

    emit(&mut w, OP_LABEL, &[ID_LBL_END]);
    emit(&mut w, OP_RETURN, &[]);
    emit(&mut w, OP_FUNCTION_END, &[]);

    Some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_module_framing_is_well_formed() {
        for dtype in [DataType::F32, DataType::I32] {
            for op in [ReduceOp::Sum, ReduceOp::Min, ReduceOp::Max] {
                let words = build_reduce_shader(dtype, op).expect("supported shader");
                assert_eq!(words[0], SPIRV_MAGIC);
                assert_eq!(words[1], SPIRV_VERSION_1_0);
                // Walk every instruction after the 5-word header and ensure exact framing.
                let mut pc = 5usize;
                while pc < words.len() {
                    let count = (words[pc] >> 16) as usize;
                    assert!(count >= 1, "zero-length SPIR-V instruction at {pc}");
                    pc += count;
                }
                assert_eq!(pc, words.len(), "SPIR-V instruction stream misaligned");
            }
        }
        assert!(build_reduce_shader(DataType::U8, ReduceOp::Sum).is_none());
    }
}
