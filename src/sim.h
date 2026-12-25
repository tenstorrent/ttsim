// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Central simulator header: shared types, global state, and interfaces between modules.
#pragma once
#include "common.h"
#include "config.h"
#include "tensix_regs.h" // generated
#include "tile_regs.h" // generated

struct Rv32HartState {
    char tile_type;
    uint32_t tile_id;
    uint32_t riscv_id;
    uint32_t pc;
    uint32_t x_regs[32];
#if TT_ARCH_VERSION >= 1
    uint32_t f_regs[32];
    uint32_t chicken_bits;
#endif

    uint8_t *p_sram;
    uint8_t *p_local_mem;
    uint32_t sram_size;
    uint32_t local_mem_base;
    uint32_t local_mem_size;
};

struct Rv64HartState {
    char tile_type;
    uint32_t tile_id;
    uint32_t riscv_id;
    uint64_t pc;
    uint64_t x_regs[32];

    uint64_t mstatus;
    uint64_t mie;
    uint64_t mtvec;
    uint64_t mepc;
    uint64_t mcause;
    bool irq; // mstatus.MIE && an interrupt mie enables is pending

    uint8_t *p_sram;
    uint32_t sram_size;
};

#define TENSIX_INST_PIPES 3
// Far deeper than the hardware's: ttsim's FIFO also holds what the MOP and Replay Expanders have expanded, which the
// hardware's expanders emit only as their FIFO drains
#define TENSIX_INST_FIFO_SIZE 1024
#define REPLAY_BUF_SIZE 32
#define REPLAY_BUF_ENTRIES REPLAY_BUF_SIZE
#define SRC_ROWS 64
#define SRC_RWC_ROWS SRC_ROWS
#define DST_ROWS 1024
#if TT_ARCH_VERSION == 0
#define DST_RWC_ROWS 4096 // WH: dst_rwc and dst_rwc_cr are 12 bits; a Dest row address uses the low 10
#else
#define DST_RWC_ROWS DST_ROWS
#endif
#define ROW_SIZE 16
#define CC_STACK_SIZE 8
#define ADC_X_MASK 0x3FFFF // 18 bits
#define ADC_Y_MASK 0x1FFF // 13 bits
#if TT_ARCH_VERSION == 1
#define ADC_Z_MASK 0x1FFF // 13 bits, widened on BH
#define ADC_W_MASK 0x1FFF // 13 bits, widened on BH
#else
#define ADC_Z_MASK 0xFF // 8 bits
#define ADC_W_MASK 0xFF // 8 bits
#endif
#define TENSIX_SEMAPHORES 8
#if TT_ARCH_VERSION == 1
#define TENSIX_CFG_STATE_SIZE 56
#define TENSIX_THD_STATE_SIZE 68
#else
#define TENSIX_CFG_STATE_SIZE 47
#define TENSIX_THD_STATE_SIZE 57
#endif

#if TT_ARCH_VERSION == 0
#define NUM_TILE_COLS 10
#define NUM_TILE_ROWS 12
#define NONTENSIX_COL_MASK 0x21
#define NONTENSIX_ROW_MASK 0x41
#elif TT_ARCH_VERSION == 1
#define NUM_TILE_COLS 17
#define NUM_TILE_ROWS 12
#define NONTENSIX_COL_MASK 0x301
#define NONTENSIX_ROW_MASK 0x03
#endif

struct TensixThreadState {
#define THREAD_CFG_REG_UNION(i) THREAD_CFG##i##_REG_UNION()
    FOR_EACH_THREAD_CFG_REG(THREAD_CFG_REG_UNION)
#undef THREAD_CFG_REG_UNION
};

struct TensixConfigState {
    CFG0_REG_UNION()
    CFG1_REG_UNION()
    CFG2_REG_UNION()
    CFG3_REG_UNION()
#if TT_ARCH_VERSION == 0
    CFG8_REG_UNION()
    CFG9_REG_UNION()
    CFG14_REG_UNION()
    CFG16_REG_UNION()
    CFG17_REG_UNION()
    CFG20_REG_UNION()
    CFG21_REG_UNION()
    CFG22_REG_UNION()
    CFG23_REG_UNION()
    CFG24_REG_UNION()
    CFG25_REG_UNION()
    CFG26_REG_UNION()
    CFG27_REG_UNION()
    CFG41_REG_UNION()
    CFG44_REG_UNION()
    CFG45_REG_UNION()
    CFG46_REG_UNION()
    CFG47_REG_UNION()
    CFG49_REG_UNION()
    CFG52_REG_UNION()
    uint32_t cfg53; // XXX 128-bit register not supported by our flow
    CFG56_REG_UNION()
    CFG57_REG_UNION()
    CFG58_REG_UNION()
    CFG59_REG_UNION()
    CFG60_REG_UNION()
    CFG61_REG_UNION()
    CFG64_REG_UNION()
    CFG65_REG_UNION()
    CFG72_REG_UNION()
    CFG74_REG_UNION()
    CFG80_REG_UNION()
    CFG81_REG_UNION()
    CFG84_REG_UNION()
    CFG85_REG_UNION()
    CFG86_REG_UNION()
    CFG87_REG_UNION()
    CFG92_REG_UNION()
    uint32_t cfg93; // XXX 128-bit register not supported by our flow
    CFG96_REG_UNION()
    CFG97_REG_UNION()
    CFG98_REG_UNION()
    CFG99_REG_UNION()
    CFG100_REG_UNION()
    CFG101_REG_UNION()
    CFG104_REG_UNION()
    CFG105_REG_UNION()
    CFG120_REG_UNION()
    CFG121_REG_UNION()
    CFG124_REG_UNION()
    CFG125_REG_UNION()
    CFG126_REG_UNION()
    CFG127_REG_UNION()
#elif TT_ARCH_VERSION == 1
    CFG12_REG_UNION()
    CFG13_REG_UNION()
    CFG14_REG_UNION()
    CFG15_REG_UNION()
    CFG17_REG_UNION()
    CFG18_REG_UNION()
    CFG19_REG_UNION()
    CFG20_REG_UNION()
    CFG21_REG_UNION()
    CFG24_REG_UNION()
    CFG25_REG_UNION()
    CFG28_REG_UNION()
    CFG36_REG_UNION()
    CFG40_REG_UNION()
    CFG50_REG_UNION()
    CFG56_REG_UNION()
    CFG57_REG_UNION()
    CFG58_REG_UNION()
    CFG59_REG_UNION()
    CFG62_REG_UNION()
    CFG64_REG_UNION()
    uint32_t cfg65; // XXX 128-bit register not supported by our flow
    CFG68_REG_UNION()
    CFG69_REG_UNION()
    CFG70_REG_UNION()
    CFG71_REG_UNION()
    CFG72_REG_UNION()
    CFG73_REG_UNION()
    CFG76_REG_UNION()
    CFG77_REG_UNION()
    CFG84_REG_UNION()
    CFG86_REG_UNION()
    CFG92_REG_UNION()
    CFG93_REG_UNION()
    CFG112_REG_UNION()
    uint32_t cfg113; // XXX 128-bit register not supported by our flow
    CFG119_REG_UNION()
    CFG120_REG_UNION()
    CFG121_REG_UNION()
    CFG124_REG_UNION()
    CFG125_REG_UNION()
    CFG140_REG_UNION()
    CFG141_REG_UNION()
#endif
};

struct TensixAddrCtrl {
    uint32_t ch0_x;
    uint32_t ch0_y;
    uint32_t ch0_z;
    uint32_t ch0_w;
    uint32_t ch1_x;
    uint32_t ch1_y;
    uint32_t ch1_z;
    uint32_t ch1_w;
    uint32_t ch0_x_cr;
    uint32_t ch0_y_cr;
    uint32_t ch0_z_cr;
    uint32_t ch0_w_cr;
    uint32_t ch1_x_cr;
    uint32_t ch1_y_cr;
    uint32_t ch1_z_cr;
    uint32_t ch1_w_cr;
};

// A MOP being expanded: the MOP instruction, its configuration as sampled when it was ingested, and the next step
struct TensixMopState {
    bool busy;
    uint32_t inst;
    uint32_t zmask;
    uint32_t cfg[9];
    uint32_t iter;
    uint32_t step;
};

// Where an instruction FIFO entry came from: the last (or only) instruction of a push, or one a MOP or a REPLAY expanded
// with more of its expansion to follow
enum InstOrigin : uint8_t { INST_PUSH, INST_MOP, INST_REPLAY };

struct TensixState {
    uint32_t tile_id;
    uint32_t tensix_id;

    uint32_t inst_pipes_active;
    uint32_t inst[TENSIX_INST_PIPES][TENSIX_INST_FIFO_SIZE];
    uint32_t inst_rd_ptr[TENSIX_INST_PIPES];
    uint32_t inst_wr_ptr[TENSIX_INST_PIPES];
    uint8_t inst_origin[TENSIX_INST_PIPES][TENSIX_INST_FIFO_SIZE]; // InstOrigin of each entry
    uint32_t inst_origin_count[TENSIX_INST_PIPES][3]; // entries in the FIFO by InstOrigin

    uint16_t mop_zmask_hi16[TENSIX_INST_PIPES];
    uint32_t mop_cfg[TENSIX_INST_PIPES][9];
    uint32_t replay_buf[TENSIX_INST_PIPES][REPLAY_BUF_ENTRIES];
    uint32_t replay_index[TENSIX_INST_PIPES];
    uint32_t replay_left[TENSIX_INST_PIPES];
    bool replay_execute_while_loading[TENSIX_INST_PIPES];
    uint32_t replay_play_index[TENSIX_INST_PIPES]; // next replay buffer entry to emit
    uint32_t replay_play_left[TENSIX_INST_PIPES]; // replay buffer entries still to emit
    TensixMopState mop[TENSIX_INST_PIPES];
    uint32_t expand_pipes_active; // pipes whose MOP or Replay Expander has instructions still to emit

    uint8_t mutex[TT_ARCH_VERSION ? 5 : 8]; // odd, but per docs, BH has fewer mutexes than WH
    uint8_t sem[TENSIX_SEMAPHORES];
    uint8_t sem_max[TENSIX_SEMAPHORES];
    // The block mask and semaphores of each thread's last STALLWAIT or SEMWAIT, until an instruction that block mask
    // holds reaches the Wait Gate; block mask 0 = none
    uint32_t wait_block[TENSIX_INST_PIPES];
    uint32_t wait_sems[TENSIX_INST_PIPES];
#if TT_ARCH_VERSION == 0
    uint32_t wait_sem_cond[TENSIX_INST_PIPES];
#endif

    uint32_t dma_regs[TENSIX_INST_PIPES][64];
    uint32_t src_a[2][SRC_ROWS][ROW_SIZE]; // only 19 real bits per cell; make sure low 13 bits are always zero
    uint32_t src_b[2][SRC_ROWS][ROW_SIZE]; // only 19 real bits per cell; make sure low 13 bits are always zero
    uint16_t dst[DST_ROWS][ROW_SIZE];
    bool dst_row_valid[DST_ROWS]; // would be nice to make this a bitmask, but this is easier for bringup
    uint32_t src_a_valid, src_a_unpack_bank, src_a_matrix_bank;
    bool src_a_wr_to_dst; // whether unpacker 0's last UNPACR wrote Dst rather than SrcA
    uint32_t src_b_valid, src_b_unpack_bank, src_b_matrix_bank;
    // [SrcA/SrcB], a bit per bank: banks the Matrix Unit has waited for since it got them, banks an unpacker wrote (per
    // issuing thread, until it waits for that unpacker) since the Matrix Unit last released them, and banks a move
    // wrote before the Matrix Unit got them
    uint8_t src_waited[2], src_unpacked[2][TENSIX_INST_PIPES], src_moved[2];
#if TT_ARCH_VERSION >= 1
    uint32_t src_a_format[2], src_b_format[2];
#endif
#if TT_ARCH_VERSION == 1
    uint32_t pack_held_pipe; // 1 + the thread whose PACR output the packer holds until the next PACR, or 0
#endif
    uint32_t src_a_rwc[TENSIX_INST_PIPES];
    uint32_t src_a_rwc_cr[TENSIX_INST_PIPES];
    uint32_t src_b_rwc[TENSIX_INST_PIPES];
    uint32_t src_b_rwc_cr[TENSIX_INST_PIPES];
    uint32_t dst_rwc[TENSIX_INST_PIPES];
    uint32_t dst_rwc_cr[TENSIX_INST_PIPES];
    uint32_t bias[TENSIX_INST_PIPES];
    uint32_t fidelity[TENSIX_INST_PIPES];
    uint32_t l_regs[16][32]; // only 8 fully usable regs, but 16 sources easier to implement this way
    uint32_t lane_config[8]; // LaneConfig of each SFPU instance; lane l is in instance l & 7
    uint32_t prng_state[32];
    bool cc_en;
    uint32_t cc;
    bool cc_en_stack[CC_STACK_SIZE];
    uint32_t cc_stack[CC_STACK_SIZE];
    uint32_t cc_sp;

    // Tensix cfg registers
    TensixThreadState thread[TENSIX_INST_PIPES];
    TensixAddrCtrl addr_ctrl[TENSIX_INST_PIPES][3]; // [pipe][unpack0, unpack1, pack]
    bool packer_valid[4]; // per packer, for carried state (below) across PACRs within a tile
    uint32_t packer_l1_base[4]; // the L1 address (16B units) a tile's first PACR computed, before Exp_section_size
    uint32_t packer_tpg_x[4];
    uint32_t packer_tpg_y[4];
    uint32_t packer_tpg_z[4];
    uint32_t packer_dst_addr[4];
    uint32_t packer_dst_exp_addr[4];
    uint32_t packer_dst_data_start[4];
    bool mailbox_has_data[4][4]; // [writer][reader]
    uint32_t mailbox_data[4][4]; // [writer][reader]
    TensixConfigState config[2];
#if TT_ARCH_VERSION == 0
    CFG152_REG_UNION()
    CFG153_REG_UNION()
    CFG154_REG_UNION()
    CFG155_REG_UNION()
#elif TT_ARCH_VERSION == 1
    CFG180_REG_UNION()
    CFG181_REG_UNION()
    CFG182_REG_UNION()
    CFG183_REG_UNION()
    CFG209_REG_UNION()
    CFG210_REG_UNION()
    CFG211_REG_UNION()
    CFG220_REG_UNION()
#endif
};

struct BaseTile {
    uint32_t niu_cfg_0[NUM_NOCS];
    uint32_t router_cfg_0[NUM_NOCS];
    uint32_t router_cfg_1[NUM_NOCS];
    uint32_t router_cfg_2[NUM_NOCS];
    uint32_t router_cfg_3[NUM_NOCS];
    uint32_t noc_translation_x[NUM_NOCS][NUM_NOC_TRANSLATION_TABLES];
    uint32_t noc_translation_y[NUM_NOCS][NUM_NOC_TRANSLATION_TABLES];
    uint32_t noc_id_logical[NUM_NOCS];
#if TT_ARCH_VERSION == 1
    uint32_t noc_id_translate_col_mask[NUM_NOCS];
    uint32_t noc_id_translate_row_mask[NUM_NOCS];
#endif
};

struct TensixTile {
    BaseTile base;
    uint32_t rv32_cores_active;
    uint32_t rv32_cores_parked; // out of reset, but stalled on a read only a reset can end, so not stepped
    uint32_t rv32_cores_paused; // executed PAUSE, so not stepped until the next multiple of PAUSE_CLOCKS
#if RV64_CORES_PER_T_TILE
    uint32_t rv64_cores_active;
    uint32_t rv64_cores_wfi; // out of reset, but waiting in WFI for an interrupt mie enables, so not stepped
#endif
    Rv32HartState rv32[RV32_CORES_PER_T_TILE];
#if RV64_CORES_PER_T_TILE
    Rv64HartState rv64[RV64_CORES_PER_T_TILE];
#endif
    TensixState tensix[TENSIX_CORES_PER_T_TILE];

    uint8_t sram[TENSIX_SRAM_SIZE];
    uint8_t rv32_local_ram[RV32_CORES_PER_T_TILE][BRISC_LOCAL_MEM_SIZE]; // different size for TRISC, use larger B/NCRISC size for simplicity
#if TT_ARCH_VERSION == 0
    uint8_t ncrisc_iram[RV32_IRAM_SIZE];
    uint32_t tdma_xmov_src_addr;
    uint32_t tdma_xmov_size;
#endif

    uint32_t noc_targ_addr_lo[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_targ_addr_mid[NUM_NOCS][NUM_NOC_CMD_BUFS];
#if TT_ARCH_VERSION >= 1
    uint32_t noc_targ_addr_hi[NUM_NOCS][NUM_NOC_CMD_BUFS];
#endif
    uint32_t noc_ret_addr_lo[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_ret_addr_mid[NUM_NOCS][NUM_NOC_CMD_BUFS];
#if TT_ARCH_VERSION >= 1
    uint32_t noc_ret_addr_hi[NUM_NOCS][NUM_NOC_CMD_BUFS];
#endif
    uint32_t noc_packet_tag[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_ctrl[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_at_len_be[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_at_data[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t niu_mst_atomic_resp_received[NUM_NOCS];
    uint32_t niu_mst_wr_ack_received[NUM_NOCS];
    uint32_t niu_mst_rd_resp_received[NUM_NOCS];
    uint32_t niu_mst_posted_atomic_sent[NUM_NOCS];
    uint32_t niu_mst_nonposted_wr_req_sent[NUM_NOCS];
    uint32_t niu_mst_posted_wr_req_sent[NUM_NOCS];
    uint8_t niu_mst_reqs_outstanding[NUM_NOCS][NUM_NOC_TRANSACTION_IDS];
#if (TT_ARCH_VERSION == 1)
    uint8_t noc_fifo_room[NUM_NOCS][NUM_NOC_CMD_BUFS]; // requests software knows each command FIFO has room for
#endif
    uint32_t overlay_stream_remote_src[TENSIX_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_remote_dest_buf_start[TENSIX_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_remote_dest_buf_size[TENSIX_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_remote_dest_buf_space_available[TENSIX_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_perf_config;
    uint32_t dbg_array_rd_en;
    uint32_t dbg_array_rd_cmd;
    uint32_t dbg_bus_ctrl;
    uint32_t tensix_creg_rddata;
    uint32_t soft_reset_0;
    uint32_t trisc0_reset_pc;
    uint32_t trisc1_reset_pc;
    uint32_t trisc2_reset_pc;
    uint32_t trisc_reset_pc_override;
    uint32_t ncrisc_reset_pc;
    uint32_t ncrisc_reset_pc_override;
    uint32_t risc_prefetch_ctrl;
};

// An eth core that was sent work or started some in the last ETH_BUSY_CLOCKS clocks takes ETH_BUSY_STEPS steps per
// clock (libttsim.cpp)
constexpr uint64_t ETH_BUSY_CLOCKS = 1024;
constexpr uint32_t ETH_BUSY_STEPS = 16;

struct EthTile {
    BaseTile base;
    uint8_t sram[ETH_SRAM_SIZE];
    Rv32HartState rv32[RV32_CORES_PER_E_TILE];
    uint8_t rv32_local_ram[RV32_CORES_PER_E_TILE][ERISC_LOCAL_MEM_SIZE];
    uint64_t busy_until; // g_clock until which the cores take several steps per clock (eth_set_busy)
#if TT_ARCH_VERSION == 0
    uint8_t erisc_iram[RV32_IRAM_SIZE];
    uint32_t erisc_iram_load;
    uint32_t erisc_mac_0;
    uint32_t erisc_mac_1;
#endif
    uint32_t noc_targ_addr_lo[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_targ_addr_mid[NUM_NOCS][NUM_NOC_CMD_BUFS];
#if TT_ARCH_VERSION == 1
    uint32_t noc_targ_addr_hi[NUM_NOCS][NUM_NOC_CMD_BUFS];
#endif
    uint32_t noc_ret_addr_lo[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_ret_addr_mid[NUM_NOCS][NUM_NOC_CMD_BUFS];
#if TT_ARCH_VERSION == 1
    uint32_t noc_ret_addr_hi[NUM_NOCS][NUM_NOC_CMD_BUFS];
#endif
    uint32_t noc_packet_tag[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_ctrl[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_at_len_be[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t noc_at_data[NUM_NOCS][NUM_NOC_CMD_BUFS];
    uint32_t niu_mst_atomic_resp_received[NUM_NOCS];
    uint32_t niu_mst_wr_ack_received[NUM_NOCS];
    uint32_t niu_mst_rd_resp_received[NUM_NOCS];
    uint32_t niu_mst_posted_atomic_sent[NUM_NOCS];
    uint32_t niu_mst_nonposted_wr_req_sent[NUM_NOCS];
    uint32_t niu_mst_posted_wr_req_sent[NUM_NOCS];
    uint8_t niu_mst_reqs_outstanding[NUM_NOCS][NUM_NOC_TRANSACTION_IDS];
#if (TT_ARCH_VERSION == 1)
    uint8_t noc_fifo_room[NUM_NOCS][NUM_NOC_CMD_BUFS];
#endif
    uint32_t overlay_stream_remote_src[ETH_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_remote_dest_buf_start[ETH_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_remote_dest_buf_size[ETH_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_remote_dest_buf_space_available[ETH_NUM_NOC_OVERLAY_STREAMS];
    uint32_t overlay_stream_perf_config;
    uint32_t soft_reset_0;
    uint32_t eth_txq_control[ETH_NUM_TX_RX_QUEUES];
    uint32_t eth_txq_cmd[ETH_NUM_TX_RX_QUEUES];
    uint32_t eth_txq_status[ETH_NUM_TX_RX_QUEUES];
    uint32_t eth_txq_transfer_start_addr[ETH_NUM_TX_RX_QUEUES];
    uint32_t eth_txq_transfer_size_bytes[ETH_NUM_TX_RX_QUEUES];
    uint32_t eth_txq_dest_addr[ETH_NUM_TX_RX_QUEUES];
    uint32_t eth_txq_remote_reg_data[ETH_NUM_TX_RX_QUEUES];
#if TT_ARCH_VERSION == 1
    uint32_t eth_txq_local_seq_update_timeout[ETH_NUM_TX_RX_QUEUES];
    uint32_t eth_mac_rx_addr_routing;
#endif
    uint32_t eth_rxq_control[ETH_NUM_TX_RX_QUEUES];
    uint32_t ierisc_reset_pc;
#if TT_ARCH_VERSION == 1
    uint32_t subordinate_ierisc_reset_pc;
#endif
};

#define ARC_CSM_SIZE (ARC_CSM_LIMIT - ARC_CSM_BASE + 1)

struct ArcTile {
    BaseTile base;
    uint8_t csm[ARC_CSM_SIZE];
    uint32_t reset_unit_scratch[8];
    uint32_t arc_misc_cntl;
#if TT_ARCH_VERSION == 1
    uint32_t scratch_ram[16];
#endif
};

#define IATU_REGION_ENABLE (1ull << 31)
struct IatuRegion {
    uint32_t ctrl_1;
    uint32_t ctrl_2;
    uint32_t lower_base;
    uint32_t upper_base;
    uint32_t lower_limit;
    uint32_t lower_target;
    uint32_t upper_target;
#if TT_ARCH_VERSION == 1
    uint32_t ctrl_3;
    uint32_t upper_limit;
#endif
};

struct DmaEngine {
#if TT_ARCH_VERSION == 0
    uint32_t write_engine_en;
    uint32_t write_doorbell;
    uint32_t write_int_mask;
    uint32_t write_done_imwr_low;
    uint32_t write_done_imwr_high;
    uint32_t write_abort_imwr_low;
    uint32_t write_abort_imwr_high;
    uint32_t write_imwr_data;
    uint32_t write_control1;
    uint32_t write_transfer_size;
    uint32_t write_sar_low;
    uint32_t write_sar_high;
    uint32_t write_dar_low;
    uint32_t write_dar_high;
    uint32_t read_engine_en;
    uint32_t read_doorbell;
    uint32_t read_int_mask;
    uint32_t read_done_imwr_low;
    uint32_t read_done_imwr_high;
    uint32_t read_abort_imwr_low;
    uint32_t read_abort_imwr_high;
    uint32_t read_imwr_data;
    uint32_t read_control1;
    uint32_t read_transfer_size;
    uint32_t read_sar_low;
    uint32_t read_sar_high;
    uint32_t read_dar_low;
    uint32_t read_dar_high;
#elif TT_ARCH_VERSION == 1
    uint32_t read_engine_en;
    uint32_t read_doorbell;
    uint32_t read_transfer_size;
    uint32_t read_sar_low;
    uint32_t read_sar_high;
    uint32_t read_dar_low;
    uint32_t read_dar_high;
    uint32_t read_int_setup;
    uint32_t read_msi_stop_low;
    uint32_t read_msi_stop_high;
    uint32_t read_msi_abort_low;
    uint32_t read_msi_abort_high;
    uint32_t read_msi_msgd;
#endif
};

#if TT_ARCH_VERSION == 1
uint32_t pcie_niu_rd32(uint32_t noc_instance, uint32_t offset);
uint32_t pcie_coord(); // the current chip's endpoint PCIe tile
#endif

struct PcieTile {
    BaseTile base;
    uint32_t pci_cfg_command_status;
    uint32_t pci_cfg_cache_latency_header;
    uint32_t pci_cfg_bar0_lo; // XXX These are programmable for BAR sizing, but not relocatable at present
    uint32_t pci_cfg_bar0_hi;
    uint32_t pci_cfg_bar2_lo;
    uint32_t pci_cfg_bar2_hi;
    uint32_t pci_cfg_bar4_lo;
    uint32_t pci_cfg_bar4_hi;
    uint32_t pci_cfg_interrupt_line_pin;
    IatuRegion iatu_outbound[16];
    IatuRegion iatu_inbound[16];
    DmaEngine dma;
#if TT_ARCH_VERSION == 0
    uint64_t tlb_cfg[186];
#elif TT_ARCH_VERSION == 1
    uint32_t tlb_cfg[210 * 3];
#endif
    uint32_t dbi_device_control;
};

struct DramChannel {
    uint8_t *p_mem;
};

struct ChipState {
    TensixTile t_tiles[NUM_T_TILES];
    EthTile e_tiles[NUM_E_TILES];
    ArcTile a_tile;
    PcieTile p_tile;
    DramChannel dram[NUM_DRAM_CHANNELS];
    uint64_t rv32_cores_active;
    uint64_t t_tiles_busy[(NUM_T_TILES + 63) / 64]; // T tiles that may have a core or Tensix pipe active
    bool t_tile_cores_paused; // some T tile has a core in rv32_cores_paused
};

// The chip count is known only to sim.cpp, so every other file builds once for all configurations.
extern const uint32_t g_num_chips;
extern const uint32_t g_num_mmio_chips; // chips 0 to g_num_mmio_chips - 1 have a host PCIe link
extern ChipState g_chips[]; // not hidden: small-model code then reaches it through the GOT, wherever -mcmodel=medium puts it
extern uint32_t g_current_chip_id;
extern ChipState *g_chip; // &g_chips[g_current_chip_id]
extern uint64_t g_clock;

// XXX transitional
#define g_t_tiles g_chip->t_tiles
#define g_e_tiles g_chip->e_tiles
#define g_a_tile g_chip->a_tile
#define g_p_tile g_chip->p_tile
#define g_dram g_chip->dram
#define g_rv32_cores_active g_chip->rv32_cores_active
#define g_t_tiles_busy g_chip->t_tiles_busy

// Called whenever a T tile's core or Tensix pipe becomes active, so the clock loop visits it
static inline void ttsim_t_tile_set_busy(uint32_t tile_id) {
    g_t_tiles_busy[tile_id / 64] |= 1ull << (tile_id % 64);
}

// Called on each write to an E tile's sram and each NOC or eth command its cores issue
static inline void eth_set_busy(EthTile *p_tile) {
    p_tile->busy_until = g_clock + ETH_BUSY_CLOCKS;
}

void libttsim_pci_dma_mem_rd_bytes(uint64_t paddr, void *p, uint32_t size);
void libttsim_pci_dma_mem_wr_bytes(uint64_t paddr, const void *p, uint32_t size);

void ttsim_init();
void ttsim_exit();
void ttsim_select_chip(uint32_t chip_id);
bool ttsim_rv32_get_core_active(char tile_type, uint32_t tile_id, uint32_t rv32_id);
void ttsim_rv32_set_core_active(char tile_type, uint32_t tile_id, uint32_t rv32_id, bool active);
void ttsim_heartbeat();

void rv32_init(Rv32HartState *p_hart, char tile_type, uint32_t tile_id, uint32_t riscv_id);
void rv32_icache_invalidate(Rv32HartState *p_hart);
void rv32_step(Rv32HartState *p_hart);

void rv64_init(Rv64HartState *p_hart, char tile_type, uint32_t tile_id, uint32_t riscv_id);
void rv64_reset_caches(Rv64HartState *p_hart);
void rv64_step(Rv64HartState *p_hart);

void tensix_init(TensixState *p_tensix, uint32_t tile_id, uint32_t tensix_id);
bool tensix_can_push_inst(const TensixState *p_tensix, uint32_t pipe, bool bypass_mop_expander);
bool tensix_thread_idle(const TensixState *p_tensix, uint32_t pipe);
bool tensix_mop_expander_idle(const TensixState *p_tensix, uint32_t pipe);
void tensix_mop_reset(TensixState *p_tensix, uint32_t pipe);
void tensix_frontend_step(TensixState *p_tensix, uint32_t pipe);
void tensix_push_inst(TensixState *p_tensix, uint32_t pipe, uint32_t inst, bool bypass_mop_expander);
uint32_t tensix_cfg_rd32(TensixState *p_tensix, uint32_t bank, uint32_t offset);
void tensix_cfg_wr32(TensixState *p_tensix, uint32_t bank, uint32_t offset, uint32_t data);
void risc_prefetch_ctrl_wr(uint32_t tile_id, uint32_t tensix_id, uint32_t data);
uint32_t tensix_debug_array_rd32(const TensixState *p_tensix, uint32_t cmd);
uint32_t tensix_dst_window_load(TensixState *p_tensix, uint32_t pipe, uint32_t offset, uint32_t size);
uint32_t tensix_tile_counter_rd32(TensixState *p_tensix, uint32_t counter, uint32_t index);
void tensix_tile_counter_wr32(TensixState *p_tensix, uint32_t counter, uint32_t index, uint32_t data);
void tile_counter_write_local(TensixState *p_tensix, uint32_t counter, uint32_t index, uint32_t data);
void tc_remap_cross(uint32_t tile_id, uint32_t client, uint32_t counter, uint32_t index, uint32_t data);
void tc_remap_check_view(uint32_t tile_id, uint32_t client, uint32_t counter, bool reset);
bool tensix_decode_and_execute(TensixState *p_tensix, uint32_t pipe, uint32_t inst);

uint32_t sfpu_mad(uint32_t a, uint32_t b, uint32_t c);

void t_tile_init(uint32_t tile_id);
void e_tile_init(uint32_t tile_id);
void p_tile_init();
void a_tile_init();
uint32_t remap_virtual_coordinate(const BaseTile *p_tile, uint32_t noc_instance, uint32_t coord);
// XXX probably turn these into template functions so we can do 8-bit/16-bit MMIOs as well
std::pair<bool, uint32_t> tile_mmio_rd16(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr);
std::pair<bool, uint32_t> tile_mmio_rd32(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr);
std::pair<bool, uint64_t> tile_mmio_rd64(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr);
[[nodiscard]] bool tile_mmio_wr32(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr, uint32_t data);
[[nodiscard]] bool tile_mmio_wr64(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr, uint64_t data);
void tile_rd_bytes(uint32_t coord, uint64_t addr, void *p, uint32_t size);
void tile_wr_bytes(uint32_t coord, uint64_t addr, const void *p, uint32_t size);
