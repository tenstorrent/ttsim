// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Per-tile infrastructure: tile init, NOC routing, TDMA, Ethernet, DRAM, debug/config registers.
#include "sim.h"
#include "riscv_defines.h"
#include "topology.h"
#include "eth_fw_blob.h" // generated

#if TT_ARCH_VERSION == 0
static constexpr uint64_t PCIE_HOST_WINDOW_BASE = 0x800000000ull;
#endif

static constexpr uint32_t NIU_CFG_0_TILE_CLK_OFF = 1u << 12;
static constexpr uint32_t NIU_CFG_0_NOC_ID_TRANSLATE_EN = 1u << 14;
#if TT_ARCH_VERSION == 1
static constexpr uint32_t NIU_CFG_0_CMD_BUFFER_FIFO_EN = 1u << 16;
#endif

static uint64_t translate_pci_dma_addr(uint64_t addr, uint32_t size);
static std::pair<char, uint32_t> coord_to_tile(uint32_t coord);
static uint32_t tile_to_coord(char tile_type, uint32_t tile_id);
#if TT_ARCH_VERSION == 1
static uint32_t pcie_usage(uint32_t chip_id);
#endif

template<char tile_type>
static inline auto get_tile(uint32_t tile_id) {
    static_assert((tile_type == 'T') || (tile_type == 'E'));
    if constexpr (tile_type == 'T') {
        return &g_t_tiles[tile_id];
    } else {
        return &g_e_tiles[tile_id];
    }
}

static uint32_t logical_harvesting_mask(uint32_t chip_id) {
    TTSIM_ASSERT(chip_id < g_num_chips);
#if TT_ARCH_VERSION == 0
    static constexpr uint32_t N150[] = {0x40};
    static constexpr uint32_t N300[] = {0x41, 0x05};
    static constexpr uint32_t T3000[] = {0x220, 0x201, 0x280, 0x201, 0x240, 0x201, 0x201, 0x210};
    switch (g_num_chips) {
        case 1: return N150[chip_id];
        case 2: return N300[chip_id];
        case 8: return T3000[chip_id];
        case 32: return 0; // WH Galaxy
        default: TTSIM_ERROR(ConfigurationError, "unsupported Wormhole topology: num_chips=%d", g_num_chips);
    }
#else
    static constexpr uint32_t P150[] = {0xC0};
    static constexpr uint32_t P300[] = {0x2080, 0x110};
    static constexpr uint32_t QUIETBOX_2[] = {0x201, 0x12, 0x300, 0x900};
    static constexpr uint32_t LOUDBOX[] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80}; // blackhole_8xP150.yaml
    static constexpr uint32_t BH_GALAXY[] = {
        0x40,  0x80, 0x200,  0x2000, 0x20,   0x20,  0x4,   0x1,
        0x8,   0x1,  0x800,  0x2,    0x20,   0x200, 0x800, 0x8,
        0x2,   0x4,  0x20,   0x2,    0x1000, 0x40,  0x200, 0x20,
        0x100, 0x10, 0x2000, 0x4,    0x80,   0x100, 0x100, 0x20};
    switch (g_num_chips) {
        case 1: return P150[chip_id];
        case 2: return P300[chip_id];
        case 4: return QUIETBOX_2[chip_id];
        case 8: return LOUDBOX[chip_id];
        case 32: return BH_GALAXY[chip_id];
        default: TTSIM_ERROR(ConfigurationError, "unsupported Blackhole topology: num_chips=%d", g_num_chips);
    }
#endif
}

#if TT_ARCH_VERSION == 0
static constexpr uint8_t TENSIX_COLUMNS[] = {1, 2, 3, 4, 6, 7, 8, 9};
static constexpr uint8_t TENSIX_ROWS[] = {1, 2, 3, 4, 5, 7, 8, 9, 10, 11};
#elif TT_ARCH_VERSION == 1
static constexpr uint8_t TENSIX_COLUMNS[] = {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16};
static constexpr uint8_t TENSIX_HARVESTING_ORDER[] = {1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10};
static constexpr uint8_t GDDR_ROWS[] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};
#define ETH_LIVE_STATUS_MASK 0x0FFF // eth tiles 12,13 harvested
#endif

uint32_t tensix_harvested_row_mask() {
#if TT_ARCH_VERSION == 0
    // Harvesting mask bits index TENSIX_ROWS, but router_cfg_3 is indexed by physical row.
    uint32_t logical_mask = logical_harvesting_mask(g_current_chip_id);
    uint32_t physical_mask = 0;
    for (uint32_t row = 0; row < std::size(TENSIX_ROWS); row++) {
        if (logical_mask & (1u << row)) {
            physical_mask |= 1u << TENSIX_ROWS[row];
        }
    }
    return physical_mask;
#else
    return 0;
#endif
}

uint32_t tensix_harvested_column_mask() {
#if TT_ARCH_VERSION == 1
    // Harvesting mask bits index TENSIX_COLUMNS, but router_cfg_1 is indexed by physical column.
    uint32_t logical_mask = logical_harvesting_mask(g_current_chip_id);
    uint32_t physical_mask = 0;
    for (uint32_t column = 0; column < std::size(TENSIX_COLUMNS); column++) {
        if (logical_mask & (1u << column)) {
            physical_mask |= 1u << TENSIX_COLUMNS[column];
        }
    }
    return physical_mask;
#endif
    return 0;
}

static uint32_t noc_translation_table_get(const uint32_t table[NUM_NOC_TRANSLATION_TABLES], uint32_t index) {
    TTSIM_ASSERT(index < 32);
#if TT_ARCH_VERSION == 0
    return (table[index / 8] >> (4 * (index & 7))) & 0xF;
#else
    return (table[index / 6] >> (5 * (index % 6))) & 0x1F;
#endif
}

static void noc_translation_table_set(uint32_t table[NUM_NOC_TRANSLATION_TABLES], uint32_t index, uint32_t value) {
#if TT_ARCH_VERSION == 0
    TTSIM_ASSERT(index < 32);
    TTSIM_ASSERT(value < 16);
    uint32_t shift = 4 * (index & 7);
    table[index / 8] = (table[index / 8] & ~(0xFu << shift)) | (value << shift);
#else
    TTSIM_ASSERT(index < 32);
    TTSIM_ASSERT(value < 32);
    uint32_t shift = 5 * (index % 6);
    table[index / 6] = (table[index / 6] & ~(0x1Fu << shift)) | (value << shift);
#endif
}

static uint32_t noc_translation_table_find(
    const uint32_t table[NUM_NOC_TRANSLATION_TABLES], uint32_t physical_coord, uint32_t first, uint32_t last) {
    for (uint32_t logical_coord = first; logical_coord <= last; logical_coord++) {
        if (noc_translation_table_get(table, logical_coord) == physical_coord) {
            return logical_coord;
        }
    }
    TTSIM_UNREACHABLE("physical_coord=%d first=%d last=%d", physical_coord, first, last);
}

template<char tile_type>
void base_tile_init(BaseTile *p_tile, uint32_t tile_id) {
    static_assert((tile_type == 'T') || (tile_type == 'E') || (tile_type == 'P') || (tile_type == 'A'));
    uint32_t physical_coord = tile_to_coord(tile_type, tile_id);
    uint32_t logical_mask = logical_harvesting_mask(g_current_chip_id);
    for (uint32_t noc = 0; noc < NUM_NOCS; noc++) {
        p_tile->router_cfg_1[noc] = NONTENSIX_COL_MASK | tensix_harvested_column_mask();
        p_tile->router_cfg_3[noc] = NONTENSIX_ROW_MASK | tensix_harvested_row_mask();
        p_tile->niu_cfg_0[noc] = NOC_REGS_NIU_CFG_0_RESET_VALUE | NIU_CFG_0_NOC_ID_TRANSLATE_EN;
        p_tile->router_cfg_0[noc] = NOC_REGS_ROUTER_CFG_0_RESET_VALUE;
#if TT_ARCH_VERSION == 1
        // The ARC turns off the clocks of fused-off tiles at boot
        if (((tile_type == 'T') && ((tensix_harvested_column_mask() >> (physical_coord & 63)) & 1)) ||
            ((tile_type == 'E') && !((ETH_LIVE_STATUS_MASK >> tile_id) & 1))) {
            p_tile->niu_cfg_0[noc] |= NIU_CFG_0_TILE_CLK_OFF;
        }
#endif
#if TT_ARCH_VERSION == 0
        for (uint32_t coord = 0; coord < 16; coord++) {
            noc_translation_table_set(p_tile->noc_translation_x[noc], coord, coord);
            noc_translation_table_set(p_tile->noc_translation_y[noc], coord, coord);
        }
        noc_translation_table_set(p_tile->noc_translation_x[noc], 16, noc ? 9 : 0);
        noc_translation_table_set(p_tile->noc_translation_x[noc], 17, noc ? 4 : 5);
        noc_translation_table_set(p_tile->noc_translation_y[noc], 16, noc ? 11 : 0);
        noc_translation_table_set(p_tile->noc_translation_y[noc], 17, noc ? 5 : 6);
        for (uint32_t column = 0; column < std::size(TENSIX_COLUMNS); column++) {
            uint32_t physical_column = TENSIX_COLUMNS[column];
            noc_translation_table_set(p_tile->noc_translation_x[noc], 18 + column, noc ? (9 - physical_column) : physical_column);
        }
        uint32_t translated_row = 0;
        // Firmware assigns logical rows to active physical rows first, then appends harvested rows.
        for (uint32_t harvested = 0; harvested <= 1; harvested++) {
            for (uint32_t physical_row = 0; physical_row < std::size(TENSIX_ROWS); physical_row++) {
                if (((logical_mask >> physical_row) & 1) == harvested) {
                    uint32_t physical_y = TENSIX_ROWS[physical_row];
                    noc_translation_table_set(
                        p_tile->noc_translation_y[noc], 18 + translated_row, noc ? (11 - physical_y) : physical_y);
                    translated_row++;
                }
            }
        }
        // noc logical id
        uint32_t physical_x = physical_coord & 63;
        uint32_t physical_y = physical_coord >> 6;
        if (noc) {
            physical_x = 9 - physical_x;
            physical_y = 11 - physical_y;
        }
        uint32_t logical_x;
        uint32_t logical_y;
        if constexpr (tile_type == 'T') {
            logical_x = noc_translation_table_find(p_tile->noc_translation_x[noc], physical_x, 18, 25);
            logical_y = noc_translation_table_find(p_tile->noc_translation_y[noc], physical_y, 18, 27);
        } else if constexpr (tile_type == 'E') {
            logical_x = noc_translation_table_find(p_tile->noc_translation_x[noc], physical_x, 18, 25);
            logical_y = noc_translation_table_find(p_tile->noc_translation_y[noc], physical_y, 16, 17);
        } else {
            static_assert((tile_type == 'P') || (tile_type == 'A'));
            logical_x = noc_translation_table_find(p_tile->noc_translation_x[noc], physical_x, 16, 17);
            logical_y = physical_y;
        }
        p_tile->noc_id_logical[noc] = logical_x | (logical_y << 6);
#else
        p_tile->noc_id_translate_col_mask[noc] = 0;
        p_tile->noc_id_translate_row_mask[noc] = 3; // ARC blocks X translation on PCIe and Ethernet rows.
        for (uint32_t coord = 0; coord < 32; coord++) {
            uint32_t physical_x = (coord < NUM_TILE_COLS) ? coord : 0;
            uint32_t physical_y = (coord < NUM_TILE_ROWS) ? coord : 0;
            noc_translation_table_set(p_tile->noc_translation_x[noc], coord, noc ? 16 - physical_x : physical_x);
            noc_translation_table_set(p_tile->noc_translation_y[noc], coord, noc ? 11 - physical_y : physical_y);
        }
        uint32_t translated_column = 0;
        for (uint32_t column = 0; column < std::size(TENSIX_COLUMNS); column++) {
            if (!(logical_mask & (1u << column))) {
                uint32_t physical_x = TENSIX_COLUMNS[column];
                noc_translation_table_set(
                    p_tile->noc_translation_x[noc], TENSIX_COLUMNS[translated_column++], noc ? 16 - physical_x : physical_x);
            }
        }
        translated_column = std::size(TENSIX_COLUMNS);
        for (uint32_t physical_x : TENSIX_HARVESTING_ORDER) {
            for (uint32_t column = 0; column < std::size(TENSIX_COLUMNS); column++) {
                if ((TENSIX_COLUMNS[column] == physical_x) && (logical_mask & (1u << column))) {
                    noc_translation_table_set(
                        p_tile->noc_translation_x[noc], TENSIX_COLUMNS[--translated_column], noc ? 16 - physical_x : physical_x);
                }
            }
        }
        TTSIM_ASSERT(translated_column + __builtin_popcount(logical_mask) == std::size(TENSIX_COLUMNS));
        for (uint32_t physical_y = 2; physical_y <= 11; physical_y++) {
            noc_translation_table_set(p_tile->noc_translation_y[noc], physical_y, noc ? 11 - physical_y : physical_y);
        }
        noc_translation_table_set(p_tile->noc_translation_x[noc], 17, noc ? 16 : 0);
        noc_translation_table_set(p_tile->noc_translation_x[noc], 18, noc ? 7 : 9);
        for (uint32_t row = 0; row < std::size(GDDR_ROWS); row++) {
            uint32_t physical_y = GDDR_ROWS[row];
            noc_translation_table_set(p_tile->noc_translation_y[noc], 12 + row, noc ? 11 - physical_y : physical_y);
        }
        uint32_t pcie_x = tile_to_coord('P', 0) & 63;
        noc_translation_table_set(p_tile->noc_translation_x[noc], 19, noc ? 16 - pcie_x : pcie_x);
        noc_translation_table_set(p_tile->noc_translation_y[noc], 24, noc ? 11 : 0);
        for (uint32_t eth = 0; eth < __builtin_popcount(ETH_LIVE_STATUS_MASK); eth++) {
            uint32_t physical_x = TENSIX_HARVESTING_ORDER[eth];
            noc_translation_table_set(p_tile->noc_translation_x[noc], 20 + eth, noc ? 16 - physical_x : physical_x);
        }
        noc_translation_table_set(p_tile->noc_translation_y[noc], 25, noc ? 10 : 1);
        // noc logical id
        if constexpr (tile_type == 'T') {
            uint32_t physical_x = physical_coord & 63;
            uint32_t physical_y = physical_coord >> 6;
            uint32_t logical_x = noc_translation_table_find(p_tile->noc_translation_x[noc],
                noc ? 16 - physical_x : physical_x, TENSIX_COLUMNS[0],
                TENSIX_COLUMNS[std::size(TENSIX_COLUMNS) - 1]);
            p_tile->noc_id_logical[noc] = logical_x | (physical_y << 6);
        } else if constexpr (tile_type == 'E') { // Ethernet tiles use logical coordinates translated by the NIU
            p_tile->noc_id_logical[noc] = (tile_id < 12) ? ((20 + tile_id) | (25 << 6)) : physical_coord;
        } else if constexpr (tile_type == 'P') {
            p_tile->noc_id_logical[noc] = 19 | (24 << 6);
        } else {
            static_assert(tile_type == 'A');
            p_tile->noc_id_logical[noc] = 8;
        }
#endif
    }
}

void t_tile_init(uint32_t tile_id) {
    TensixTile *p_tile = &g_t_tiles[tile_id];
    base_tile_init<'T'>(&p_tile->base, tile_id);
    for (uint32_t rv32_id = 0; rv32_id < std::size(p_tile->rv32); rv32_id++) {
        rv32_init(&p_tile->rv32[rv32_id], 'T', tile_id, rv32_id);
    }
#if RV64_CORES_PER_T_TILE
    for (uint32_t rv64_id = 0; rv64_id < std::size(p_tile->rv64); rv64_id++) {
        rv64_init(&p_tile->rv64[rv64_id], 'T', tile_id, rv64_id);
    }
#endif
    for (uint32_t tensix_id = 0; tensix_id < std::size(p_tile->tensix); tensix_id++) {
        tensix_init(&p_tile->tensix[tensix_id], tile_id, tensix_id);
    }
    // BRISC runs from reset; ttsim starts it held too, as software does before it loads firmware
    p_tile->soft_reset_0 = RISCV_DEBUG_REGS_SOFT_RESET_0_RESET_VALUE | 0x800;
}

// Look up the inter-chip Ethernet peer of (current chip, tile_id). Returns false when
// the tile has no peer (a single chip has no table; an unconnected tile misses).
static bool eth_peer(uint32_t tile_id, uint32_t *p_chip_id, uint32_t *p_tile_id) {
    for (const EthLink &link: eth_peer_table()) {
        if ((link.src_chip == g_current_chip_id) && (link.src_tile == tile_id)) {
            *p_chip_id = link.dst_chip;
            *p_tile_id = link.dst_tile;
            return true;
        }
    }
    return false;
}

#if TT_ARCH_VERSION == 0
static void wh_x2_eth_link_init(uint32_t tile_id);
#elif TT_ARCH_VERSION == 1
static void bh_eth_link_init(uint32_t tile_id);
#endif

void e_tile_init(uint32_t tile_id) {
    EthTile *p_tile = &g_e_tiles[tile_id];
    base_tile_init<'E'>(&p_tile->base, tile_id);
    for (uint32_t rv32_id = 0; rv32_id < std::size(p_tile->rv32); rv32_id++) {
        rv32_init(&p_tile->rv32[rv32_id], 'E', tile_id, rv32_id);
    }
    p_tile->soft_reset_0 = TT_ARCH_VERSION ? 0x1800 : 0x800;
    constexpr uint32_t riscv_ret_inst = 0x8067;
    p_tile->ierisc_reset_pc = 0;
#if TT_ARCH_VERSION == 0
    mem_wr<uint32_t>(&p_tile->sram[0x210], (6 << 16) | (14 << 12)); // ETH_FW_VERSION_ADDR = 6.14.0
    mem_wr<uint32_t>(&p_tile->sram[0x1104], 3); // ETH_TRAIN_STATUS_ADDR = NOT_CONNECTED
    constexpr uint32_t jmp_addr = 0x440; // This is the address jumped to by the context switch
    mem_wr<uint32_t>(&p_tile->sram[0x9020], jmp_addr); // This is the jump table
    mem_wr<uint32_t>(&p_tile->sram[jmp_addr], riscv_ret_inst); // Make this function a no-op
    p_tile->erisc_mac_0 = ETH_MAC_REGS_ERISC_MAC_0_RESET_VALUE;
    p_tile->erisc_mac_1 = ETH_MAC_REGS_ERISC_MAC_1_RESET_VALUE;
    for (uint32_t i = 0; i < ETH_NUM_TX_RX_QUEUES; i++) {
        p_tile->eth_txq_control[i] = ETH_TXQ_CONTROL_RESET_VALUE;
    }
    wh_x2_eth_link_init(tile_id);
#elif TT_ARCH_VERSION == 1
    uint32_t jmp_addr = 0x71574;
    mem_wr<uint32_t>(&p_tile->sram[0x7CF00], jmp_addr); // send_eth_msg function address
    mem_wr<uint32_t>(&p_tile->sram[jmp_addr], riscv_ret_inst); // Make this function a no-op
    jmp_addr = 0x759AC;
    mem_wr<uint32_t>(&p_tile->sram[0x7CF04], jmp_addr); // service_eth_msg function address
    mem_wr<uint32_t>(&p_tile->sram[jmp_addr], riscv_ret_inst); // Make this function a no-op
    jmp_addr = 0x75414;
    mem_wr<uint32_t>(&p_tile->sram[0x7CF08], jmp_addr); // eth_link_status_check function address
    mem_wr<uint32_t>(&p_tile->sram[jmp_addr], riscv_ret_inst); // Make this function a no-op
    // Queue 2 has zero values for all of the following registers
    p_tile->eth_txq_control[0] = ETH_TXQ_CONTROL_RESET_VALUE;
    p_tile->eth_txq_control[1] = ETH_TXQ_CONTROL_RESET_VALUE;
    for (uint32_t i = 0; i < ETH_NUM_TX_RX_QUEUES; i++) {
        p_tile->eth_txq_local_seq_update_timeout[i] = ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT_RESET_VALUE;
    }
    p_tile->eth_mac_rx_addr_routing = ETH_CTRL_REGS_MAC_RX_ADDR_ROUTING_RESET_VALUE;
    p_tile->eth_rxq_control[0] = ETH_RXQ_CONTROL_RESET_VALUE;
    p_tile->eth_rxq_control[1] = ETH_RXQ_CONTROL_RESET_VALUE;
    mem_wr<uint32_t>(&p_tile->sram[0x7CC04], 2); // eth_status.port_status = PORT_DOWN (no link)
    mem_wr<uint32_t>(&p_tile->sram[0x7CC00], 0xC0DEA000); // eth_status.postcode = POSTCODE_ETH_INIT_PASS
    mem_wr<uint32_t>(&p_tile->sram[0x7CFBC], 0x010700); // eth_fw_ver = 1.7.0 {patch, minor, major}
    bh_eth_link_init(tile_id);
#endif
}

void p_tile_init() {
    base_tile_init<'P'>(&g_p_tile.base, 0);
}

#define ARC_TELEMETRY_TABLE_CSM_OFFSET 0x100
#define ARC_TELEMETRY_VALUES_CSM_OFFSET 0x200
#define GDDR_STATUS_TRAINED (0x55555555u >> (32 - 2 * NUM_DRAM_CHANNELS)) // Mark every channel trained.
#define AICLK_MHZ 1000
#if TT_ARCH_VERSION == 0
#define ARC_SMBUS_TELEMETRY_CSM_OFFSET 0x78d60 // matches management firmware placement
#define LEGACY_TELEM_FW_BUNDLE_VERSION 49
#define FLASH_BUNDLE_VERSION 0x12040000 // v18.4
#define ETH_LIVE_STATUS_MASK 0xFFFF     // all 16 eth tiles live
#elif TT_ARCH_VERSION == 1
#define FLASH_BUNDLE_VERSION 0x12050000 // v18.5
#define ARC_MSG_QCB_CSM_OFFSET 0x300
#define ARC_MSG_QUEUE_CSM_OFFSET 0x400
#define ARC_MSG_NUM_QUEUES 4
#define ARC_MSG_QUEUE_NUM_ENTRIES 8
#define ARC_MSG_QUEUE_HEADER_SIZE 32
#define ARC_MSG_ENTRY_SIZE 32
#define ENABLED_GDDR_MASK ((1u << NUM_DRAM_CHANNELS) - 1)
#define ENABLED_L2CPU_MASK 0 // no L2 cpus modeled
#define TELEM_UPDATE_SPEED_MS 100
#endif

static uint64_t board_id(uint32_t chip_id) {
#if TT_ARCH_VERSION == 0
    switch (g_num_chips) {
        case 1: return (uint64_t(0x180) << 32) | 1; // N150
        case 32: return (uint64_t(0x350) << 32) | 1; // WH Galaxy
        default: {
            constexpr uint64_t N300_BOARD_ID = uint64_t(0x01000146) << 32 | 0x118320AE;
            uint32_t serial_offset = (g_num_chips > g_num_mmio_chips) ? (chip_id % g_num_mmio_chips) : 0;
            return N300_BOARD_ID + serial_offset;
        }
    }
#else
    switch (g_num_chips) {
        case 1: return (uint64_t(0x400) << 32) | 1; // P150
        case 4: return ((uint64_t(0x440) << 32) | 1) + (chip_id / 2); // QuietBox 2: two P300 cards
        case 8: return (uint64_t(0x400) << 32) | (1 + chip_id); // LoudBox: eight P150 cards
        case 32: return (uint64_t(0x470) << 32) | 1; // BH Galaxy
        default: return (uint64_t(0x440) << 32) | 1; // P300
    }
#endif
}

static uint32_t asic_location(uint32_t chip_id) {
#if TT_ARCH_VERSION == 0
    switch (g_num_chips) {
        case 32: return 1 + (chip_id / 4); // WH Galaxy: 1-based slot within the tray (see pci_device_from_bdf)
        default: return chip_id;
    }
#else
    switch (g_num_chips) {
        case 8: return 0; // each P150 card has one ASIC
        case 4: return 1 - (chip_id & 1);
        case 32: return 1 + (chip_id % 8); // BH Galaxy: 1-based slot within the tray (see pci_device_from_bdf)
        default: return chip_id;
    }
#endif
}

#if TT_ARCH_VERSION == 1
// PCIe 1 is the endpoint (4) on a P300's location-1 chip and on every BH Galaxy chip; PCIe 0 (1) everywhere else
static uint32_t pcie_usage(uint32_t chip_id) {
    return ((g_num_chips == 32) || ((g_num_chips <= 4) && asic_location(chip_id))) ? 4 : 1;
}
#endif

#if TT_ARCH_VERSION == 0
static uint32_t wh_mangled_board_id(uint32_t chip_id) {
    uint64_t id = board_id(chip_id);
    return ((id >> 4) & 0xF0000000) | (id & 0x0FFFFFFF);
}

// Map a remote-queue command's destination mesh coordinate (chip_x, chip_y from sys_addr bits
// 48-53/54-59) to a chip id. Must match the cluster descriptor's chips: [x, y, ...] coords.
// n300 is a single row (id == chip_x); the 4x2 mesh (wh_x8/T3000) needs the 2-D grid.
static uint32_t chip_coord_to_id(uint32_t chip_x, uint32_t chip_y) {
    if (g_num_chips == 8) { // wh_x8 = T3000 4x2 mesh
        static constexpr uint8_t GRID[4][2] = {{4, 5}, {0, 1}, {2, 3}, {6, 7}};  // [chip_x][chip_y]
        return (chip_x < 4 && chip_y < 2) ? GRID[chip_x][chip_y] : g_num_chips;
    }
    return chip_y ? g_num_chips : chip_x; // n300: single row of chips, id == chip_x
}

static uint32_t chip_id_to_coord(uint32_t chip_id) {
    for (uint32_t chip_y = 0; chip_y < 64; chip_y++) {
        for (uint32_t chip_x = 0; chip_x < 64; chip_x++) {
            if (chip_coord_to_id(chip_x, chip_y) == chip_id) {
                return chip_x | (chip_y << 6);
            }
        }
    }
    TTSIM_UNREACHABLE("chip id has no matching coord %d", chip_id);
}

static constexpr uint32_t ETH_FW_ROUTE_TABLE_ADDR = 0x15140; // must match eth fw
static constexpr uint32_t ETH_FW_BCAST_TABLE_ADDR = 0x15200; // must match eth fw
static void eth_fw_write_topology_tables(uint32_t tile_id) {
    uint8_t *sram = &g_e_tiles[tile_id].sram[0];
    uint32_t n = 0;
    // Route forward table: The sibling eth tiles that are directly connected to the remote chip
    for (const EthLink &link: eth_peer_table()) {
        if (link.src_chip != g_current_chip_id) {
            continue;
        }
        mem_wr<uint32_t>(&sram[ETH_FW_ROUTE_TABLE_ADDR + 4 + 8 * n + 0], chip_id_to_coord(link.dst_chip));
        mem_wr<uint32_t>(&sram[ETH_FW_ROUTE_TABLE_ADDR + 4 + 8 * n + 4], tile_to_coord('E', link.src_tile));
        n++;
    }
    mem_wr<uint32_t>(&sram[ETH_FW_ROUTE_TABLE_ADDR], n);

    // Broadcast forward table: the distinct tunneled-remote peer chips (id >= g_num_mmio_chips) this chip
    // forwards an eth broadcast to. MMIO-sibling peers are excluded here.
    uint32_t bn = 0;
    for (const EthLink &link: eth_peer_table()) {
        if (link.src_chip != g_current_chip_id || link.dst_chip < g_num_mmio_chips) {
            continue;
        }
        uint32_t coord = chip_id_to_coord(link.dst_chip);
        bool dup = false;
        for (uint32_t j = 0; j < bn; j++) {
            if (mem_rd<uint32_t>(&sram[ETH_FW_BCAST_TABLE_ADDR + 4 + 4 * j]) == coord) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            mem_wr<uint32_t>(&sram[ETH_FW_BCAST_TABLE_ADDR + 4 + 4 * bn], coord);
            bn++;
        }
    }
    mem_wr<uint32_t>(&sram[ETH_FW_BCAST_TABLE_ADDR], bn);
}

// Encode `jal x0, target`
static constexpr uint32_t eth_jal_x0(uint32_t target) {
    return 0x6Fu | (((target >> 20) & 1) << 31) | (((target >> 1) & 0x3FF) << 21) |
           (((target >> 11) & 1) << 20) | (((target >> 12) & 0xFF) << 12);
}

// Fake the eth link-training / boot_results state that UMD topology discovery reads, so
// the n300's two chips present as a trained, connected pair. This is faithful
// initialization data (nothing in the simulator consumes it; the actual inter-chip
// transport is modeled separately), derived from the same ETH_PEER_TABLE used for
// delivery so the advertised topology cannot drift from the routed one.
static void wh_x2_eth_link_init(uint32_t tile_id) {
    if (g_num_chips == 1) {
        return;
    }
    constexpr uint32_t eth_fw_base = 0x13000;
    constexpr uint32_t eth_fw_scratch_base = 0x15000;
    EthTile *p_tile = &g_e_tiles[tile_id];
    uint32_t remote_chip_id = 0;
    uint32_t remote_eth_id = 0;
    static_assert(eth_fw_base + sizeof(eth_fw_blob) <= eth_fw_scratch_base);
    memcpy(&p_tile->sram[eth_fw_base], eth_fw_blob, sizeof(eth_fw_blob));
    ttsim_rv32_set_core_active('E', tile_id, 0, true);
    p_tile->soft_reset_0 = 0;
    p_tile->rv32[0].pc = eth_fw_base;
    mem_wr<uint32_t>(&p_tile->sram[0], eth_jal_x0(eth_fw_base)); // seed reset pc with jump to fw
    eth_fw_write_topology_tables(tile_id);
    if (eth_peer(tile_id, &remote_chip_id, &remote_eth_id)) {
        p_tile->ierisc_reset_pc = eth_fw_base;
        mem_wr<uint32_t>(&p_tile->sram[0x1104], 1); // ETH_TRAIN_STATUS_ADDR = LINK_TRAIN_SUCCESS
        mem_wr<uint32_t>(&p_tile->sram[0x104C], g_num_chips == 32); // ROUTING_FIRMWARE_STATE: 1 = disabled on 6U
        mem_wr<uint32_t>(&p_tile->sram[0x1EC0 + 4 * 64], wh_mangled_board_id(g_current_chip_id)); // local board id lo
        mem_wr<uint32_t>(&p_tile->sram[0x1EC0 + 4 * 65], g_current_chip_id); // local ASIC id hi
        mem_wr<uint32_t>(&p_tile->sram[0x1EC0 + 4 * 72], wh_mangled_board_id(remote_chip_id)); // remote board id lo
        mem_wr<uint32_t>(&p_tile->sram[0x1EC0 + 4 * 73], remote_chip_id); // remote ASIC id hi
        mem_wr<uint32_t>(&p_tile->sram[0x1EC0 + 4 * 76], remote_eth_id); // remote eth id
        mem_wr<uint32_t>(&p_tile->sram[0x1EC0 + 4 * 77], wh_mangled_board_id(remote_chip_id)); // remote board type
        uint32_t local_coord = chip_id_to_coord(g_current_chip_id);
        uint32_t remote_coord = chip_id_to_coord(remote_chip_id);
        mem_wr<uint32_t>(&p_tile->sram[0x1100 + 4 * 2],
            ((local_coord & 0x3F) << 16) | (((local_coord >> 6) & 0x3F) << 24)); // NODE_INFO local x[23:16] y[31:24]
        mem_wr<uint32_t>(&p_tile->sram[0x1100 + 4 * 9],
            ((remote_coord & 0x3F) << 16) | (((remote_coord >> 6) & 0x3F) << 22)); // NODE_INFO remote x[21:16] y[27:22]
        mem_wr<uint32_t>(&p_tile->sram[0x1100 + 4 * 10], 0); // NODE_INFO remote rack[7:0] shelf[15:8] (both 0)
    }
}
#endif

#if TT_ARCH_VERSION == 1
static constexpr uint32_t eth_fw_base = 0x76000; // must match fw/eth/rules.py
// Boot the mock eth base FW
static void bh_eth_link_init(uint32_t tile_id) {
    if (g_num_chips == 1) {
        return;
    }
    EthTile *p_tile = &g_e_tiles[tile_id];
    uint32_t remote_chip = 0, remote_eth = 0;
    bool peered = eth_peer(tile_id, &remote_chip, &remote_eth);
    constexpr uint32_t eth_fw_peer_flag = 0x75FFC; // must match fw/eth/bh_eth_fw.c
    static_assert(eth_fw_base + sizeof(eth_fw_blob) <= 0x7CC00); // fw fits below boot_results
    memcpy(&p_tile->sram[eth_fw_base], eth_fw_blob, sizeof(eth_fw_blob));
    mem_wr<uint32_t>(&p_tile->sram[eth_fw_peer_flag], peered);
    if (peered) {
        mem_wr<uint32_t>(&p_tile->sram[0x7CC04], 1); // eth_status.port_status = PORT_UP
        // The fw's chip_info inputs (layout per fw/eth/bh_eth_fw.c). The one committed fw image
        // serves every Blackhole config, so anything that depends on the chip count is resolved here.
        constexpr uint32_t LOCAL = 0x75FC8, REMOTE = LOCAL + 24; // must match fw/eth/bh_eth_fw.c
        uint64_t local_board_id = board_id(g_current_chip_id);
        uint64_t remote_board_id = board_id(remote_chip);
        mem_wr<uint32_t>(&p_tile->sram[LOCAL + 0], asic_location(g_current_chip_id)); // asic_location
        mem_wr<uint32_t>(&p_tile->sram[LOCAL + 4], tile_id); // eth_id
        mem_wr<uint32_t>(&p_tile->sram[LOCAL + 8], uint32_t(local_board_id >> 32)); // board_id_hi
        mem_wr<uint32_t>(&p_tile->sram[LOCAL + 12], uint32_t(local_board_id)); // board_id_lo
        mem_wr<uint32_t>(&p_tile->sram[LOCAL + 16], 0); // asic_id_hi
        mem_wr<uint32_t>(&p_tile->sram[LOCAL + 20], 1 + g_current_chip_id); // asic_id_lo
        mem_wr<uint32_t>(&p_tile->sram[REMOTE + 0], asic_location(remote_chip)); // asic_location
        mem_wr<uint32_t>(&p_tile->sram[REMOTE + 4], remote_eth); // eth_id
        mem_wr<uint32_t>(&p_tile->sram[REMOTE + 8], uint32_t(remote_board_id >> 32)); // board_id_hi
        mem_wr<uint32_t>(&p_tile->sram[REMOTE + 12], uint32_t(remote_board_id)); // board_id_lo
        mem_wr<uint32_t>(&p_tile->sram[REMOTE + 16], 0); // asic_id_hi
        mem_wr<uint32_t>(&p_tile->sram[REMOTE + 20], 1 + remote_chip); // asic_id_lo
        // P150 base FW before 18.12 numbers logical channels after the four PCIe SerDes channels.
        mem_wr<uint32_t>(&p_tile->sram[REMOTE + 24], (g_num_chips == 8) ? (remote_eth - 4) : remote_eth); // logical_eth_id
    }
    ttsim_rv32_set_core_active('E', tile_id, 0, true);
    p_tile->rv32[0].pc = eth_fw_base;
    p_tile->ierisc_reset_pc = eth_fw_base; // also the restart PC; 0 stays the "no base fw" guard
    p_tile->soft_reset_0 &= ~0x800u;
}

static uint32_t tensix_enabled_column_telemetry() {
    // ENABLED_TENSIX_COL bits index TENSIX_HARVESTING_ORDER, not physical NOC columns.
    uint32_t physical_mask = tensix_harvested_column_mask();
    uint32_t enabled_mask = 0;
    for (uint32_t column = 0; column < std::size(TENSIX_HARVESTING_ORDER); column++) {
        if (!(physical_mask & (1u << TENSIX_HARVESTING_ORDER[column]))) {
            enabled_mask |= 1u << column;
        }
    }
    return enabled_mask;
}
#endif

void a_tile_init() {
    base_tile_init<'A'>(&g_a_tile.base, 0);
#if TT_ARCH_VERSION == 0
    g_a_tile.reset_unit_scratch[0] = 0xC0DE0001;

    // UMD requires firmware version written to legacy csm region
    mem_wr<uint32_t>(
        &g_a_tile.csm[ARC_SMBUS_TELEMETRY_CSM_OFFSET + LEGACY_TELEM_FW_BUNDLE_VERSION * 4], FLASH_BUNDLE_VERSION);
#elif TT_ARCH_VERSION == 1
    g_a_tile.scratch_ram[13] = ARC_CSM_BASE + ARC_TELEMETRY_TABLE_CSM_OFFSET;
    g_a_tile.scratch_ram[12] = ARC_CSM_BASE + ARC_TELEMETRY_VALUES_CSM_OFFSET;
    g_a_tile.scratch_ram[2] = 0x5;  // ARC_BOOT_STATUS: bit 2 = ARC core started. bit 0 = ready to receive messages
    mem_wr<uint32_t>(&g_a_tile.csm[ARC_MSG_QCB_CSM_OFFSET + 0], ARC_CSM_BASE + ARC_MSG_QUEUE_CSM_OFFSET);
    // QCB word 1: entries-per-queue in byte 0, queue count in byte 1
    mem_wr<uint32_t>(&g_a_tile.csm[ARC_MSG_QCB_CSM_OFFSET + 4], ARC_MSG_QUEUE_NUM_ENTRIES | (ARC_MSG_NUM_QUEUES << 8));
    g_a_tile.scratch_ram[11] = ARC_CSM_BASE + ARC_MSG_QCB_CSM_OFFSET; // message-queue control block ptr
#endif

    // Not static: the table captures g_current_chip_id (ASIC_ID / ASIC_LOCATION below), so
    // it must be rebuilt for each chip rather than frozen at the first chip's a_tile_init.
    uint64_t chip_board_id = board_id(g_current_chip_id);
    uint32_t chip_asic_location = asic_location(g_current_chip_id);
#if TT_ARCH_VERSION == 1
    uint32_t chip_pcie_usage = pcie_usage(g_current_chip_id);
    uint32_t enabled_tensix_cols = tensix_enabled_column_telemetry();
#endif
    bool any_rows_harvested = logical_harvesting_mask(g_current_chip_id) != 0;

    const struct {
        uint16_t tag;
        uint32_t value;
    } telem[] = {
        {1, uint32_t(chip_board_id >> 32)},
        {2, uint32_t(chip_board_id)},
        {3, 1 + g_current_chip_id},     // ASIC_ID
        {4, any_rows_harvested},        // HARVESTING_STATE
        {11, 40u << 16},                // ASIC_TEMPERATURE: 40 C
        {13, 35u << 16},                // BOARD_TEMPERATURE: 35 C
        {14, AICLK_MHZ},                // AICLK (MHz)
        {15, 900},                      // AXICLK (MHz)
        {16, 540},                      // ARCCLK (MHz)
        {21, ETH_LIVE_STATUS_MASK},     // ETH_LIVE_STATUS: one bit per live eth tile
        {22, GDDR_STATUS_TRAINED},      // GDDR_STATUS: all channels trained (2 bits/channel, 0b01)
        {28, FLASH_BUNDLE_VERSION},
        {32, 1},                        // TIMER_HEARTBEAT
        {52, chip_asic_location},       // ASIC_LOCATION
#if TT_ARCH_VERSION == 1
        {5, TELEM_UPDATE_SPEED_MS},     // UPDATE_TELEM_SPEED
        {34, enabled_tensix_cols},      // ENABLED_TENSIX_COL
        {38, chip_pcie_usage},          // PCIE_USAGE
        {35, ETH_LIVE_STATUS_MASK},     // ENABLED_ETH
        {36, ENABLED_GDDR_MASK},        // ENABLED_GDDR
        {37, ENABLED_L2CPU_MASK},       // ENABLED_L2CPU
        {61, 0x0},                      // ASIC_ID_HIGH
        {62, 1 + g_current_chip_id},    // ASIC_ID_LOW
        {66, AICLK_MHZ},                // AICLK_ARB_MAX: arbiter index 0, AICLK unclamped
#endif
    };
    constexpr uint32_t n = std::size(telem);
    mem_wr<uint32_t>(&g_a_tile.csm[ARC_TELEMETRY_TABLE_CSM_OFFSET + 0], 1); // version
    mem_wr<uint32_t>(&g_a_tile.csm[ARC_TELEMETRY_TABLE_CSM_OFFSET + 4], n); // entry_count
    for (uint32_t i = 0; i < n; i++) {
        mem_wr<uint32_t>(&g_a_tile.csm[(ARC_TELEMETRY_TABLE_CSM_OFFSET + 8) + 4 * i], telem[i].tag | (i << 16));
        mem_wr<uint32_t>(&g_a_tile.csm[ARC_TELEMETRY_VALUES_CSM_OFFSET + 4 * i], telem[i].value);
    }
}

static uint32_t tile_to_coord(char tile_type, uint32_t tile_id) {
    if (tile_type == 'T') {
        TTSIM_ASSERT(tile_id < NUM_T_TILES);
#if TT_ARCH_VERSION == 0
        uint32_t tile_x = tile_id % 8;
        uint32_t tile_y = tile_id / 8;
        tile_x += (tile_x >= 4) ? 2 : 1;
        tile_y += (tile_y >= 5) ? 2 : 1;
        return tile_x | (tile_y << 6);
#elif TT_ARCH_VERSION == 1
        uint32_t tile_x = tile_id % 14;
        uint32_t tile_y = tile_id / 14;
        tile_x += (tile_x >= 7) ? 3 : 1;
        tile_y += 2;
        return tile_x | (tile_y << 6);
#else
#error unsupported
#endif
    } else
    if (tile_type == 'E') {
        TTSIM_ASSERT(tile_id < NUM_E_TILES);
#if TT_ARCH_VERSION == 0
        uint32_t tile_x = tile_id % 8;
        uint32_t tile_y = (tile_id / 8) * 6;
        if (tile_x & 1) {
            tile_x = tile_x / 2;
        } else {
            tile_x = (6 - tile_x) / 2 + 4;
        }
        tile_x += (tile_x >= 4) ? 2 : 1;
        return tile_x | (tile_y << 6);
#else
        uint32_t tile_x;
        if (tile_id & 1) {
            tile_x = (13 - tile_id) / 2 + 7;
        } else {
            tile_x = tile_id / 2;
        }
        tile_x += (tile_x >= 7) ? 3 : 1;
        return tile_x | (1 << 6);
#endif
    } else if (tile_type == 'A') {
        TTSIM_ASSERT(tile_id == 0);
#if TT_ARCH_VERSION == 0
        return (0 | (10 << 6));
#else
        return (8 | (0 << 6));
#endif
    } else if (tile_type == 'P') {
#if TT_ARCH_VERSION == 0
        TTSIM_ASSERT(tile_id == 0);
        return (0 | (3 << 6));
#else
        TTSIM_ASSERT(!tile_id); // the chip's endpoint
        return (pcie_usage(g_current_chip_id) == 4) ? 11 : 2;
#endif
    } else
    {
        TTSIM_UNREACHABLE("tile_type=%c", tile_type);
    }
}

static std::pair<char, uint32_t> coord_to_tile(uint32_t coord) {
    switch (coord) {
#if TT_ARCH_VERSION == 0
        case 0 | (0 << 6):
        case 0 | (1 << 6):
        case 0 | (11 << 6):
            return {'D', 0}; // DRAM channel 0
        case 0 | (5 << 6):
        case 0 | (6 << 6):
        case 0 | (7 << 6):
            return {'D', 1}; // DRAM channel 1
        case 5 | (0 << 6):
        case 5 | (1 << 6):
        case 5 | (11 << 6):
            return {'D', 2}; // DRAM channel 2
        case 5 | (2 << 6):
        case 5 | (9 << 6):
        case 5 | (10 << 6):
            return {'D', 3}; // DRAM channel 3
        case 5 | (3 << 6):
        case 5 | (4 << 6):
        case 5 | (8 << 6):
            return {'D', 4}; // DRAM channel 4
        case 5 | (5 << 6):
        case 5 | (6 << 6):
        case 5 | (7 << 6):
            return {'D', 5}; // DRAM channel 5
        case 0 | (3 << 6):
            return {'P', 0}; // PCIE tile (just one)
        case 0 | (10 << 6):
            return {'A', 0}; // ARC tile (just one)
#elif TT_ARCH_VERSION == 1
        case 0 | (0 << 6):
        case 0 | (1 << 6):
        case 0 | (11 << 6):
            return {'D', 0}; // DRAM channel 0
        case 0 | (2 << 6):
        case 0 | (3 << 6):
        case 0 | (10 << 6):
            return {'D', 1}; // DRAM channel 1
        case 0 | (4 << 6):
        case 0 | (8 << 6):
        case 0 | (9 << 6):
            return {'D', 2}; // DRAM channel 2
        case 0 | (5 << 6):
        case 0 | (6 << 6):
        case 0 | (7 << 6):
            return {'D', 3}; // DRAM channel 3
        case 9 | (0 << 6):
        case 9 | (1 << 6):
        case 9 | (11 << 6):
            return {'D', 4}; // DRAM channel 4
        case 9 | (2 << 6):
        case 9 | (3 << 6):
        case 9 | (10 << 6):
            return {'D', 5}; // DRAM channel 5
        case 9 | (4 << 6):
        case 9 | (8 << 6):
        case 9 | (9 << 6):
            return {'D', 6}; // DRAM channel 6
        case 9 | (5 << 6):
        case 9 | (6 << 6):
        case 9 | (7 << 6):
            return {'D', 7}; // DRAM channel 7
        case 2 | (0 << 6):
        case 11 | (0 << 6):
            TTSIM_VERIFY(coord == tile_to_coord('P', 0), UnsupportedFunctionality, "access to the PCIe tile that isn't the endpoint");
            return {'P', 0};
        case 8 | (0 << 6):
            return {'A', 0}; // ARC tile (just one)
#endif
        default:
            break;
    }
    uint32_t coord_x = coord & 63;
    uint32_t coord_y = coord >> 6;
    uint32_t tile_x, tile_y;
    switch (coord_x) {
#if TT_ARCH_VERSION == 0
        case 1 ... 4:
            tile_x = coord_x - 1;
            break;
        case 6 ... 9:
            tile_x = coord_x - 2;
            break;
#elif TT_ARCH_VERSION == 1
        case 1 ... 7:
            tile_x = coord_x - 1;
            break;
        case 10 ... 16:
            tile_x = coord_x - 3;
            break;
#endif
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "coord (%d,%d)", coord_x, coord_y);
    }
    uint32_t tile_id;
    switch (coord_y) {
#if TT_ARCH_VERSION == 0
        case 0: case 6:
            if (tile_x < 4) {
                tile_id = 2*tile_x + 1;
            } else {
                tile_id = 6 - 2*(tile_x - 4);
            }
            if (coord_y) {
                tile_id += 8;
            }
            TTSIM_ASSERT(tile_id < NUM_E_TILES);
            return {'E', tile_id};
        case 1 ... 5:
            tile_y = coord_y - 1;
            tile_id = tile_x + tile_y*8;
            TTSIM_ASSERT(tile_id < NUM_T_TILES);
            return {'T', tile_id};
        case 7 ... 11:
            tile_y = coord_y - 2;
            tile_id = tile_x + tile_y*8;
            TTSIM_ASSERT(tile_id < NUM_T_TILES);
            return {'T', tile_id};
#elif TT_ARCH_VERSION == 1
        case 1:
            if (tile_x < 7) {
                tile_id = 2*tile_x;
            } else {
                tile_id = 13 - 2*(tile_x - 7);
            }
            TTSIM_ASSERT(tile_id < NUM_E_TILES);
            return {'E', tile_id};
        case 2 ... 11:
            tile_y = coord_y - 2;
            tile_id = tile_x + tile_y*14;
            TTSIM_ASSERT(tile_id < NUM_T_TILES);
            return {'T', tile_id};
#endif
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "coord (%d,%d)", coord_x, coord_y);
    }
}

static uint32_t riscv_tdma_regs_rd32(uint32_t tile_id, uint32_t offset) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    RISCV_TDMA_REGS_SWITCH(offset) {
#if TT_ARCH_VERSION == 0
        RISCV_TDMA_REGS_STATUS_CASES() return RISCV_TDMA_REGS_STATUS_RESET_VALUE;
#endif
        RISCV_TDMA_REGS_RD_DEFAULT_CASES()
        default: TTSIM_ERROR(UnsupportedFunctionality, "offset=0x%x", offset);
    }
}

static void riscv_tdma_regs_wr32(uint32_t tile_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
#if TT_ARCH_VERSION == 0
    TensixTile *p_tile = &g_t_tiles[tile_id];
#endif
    RISCV_TDMA_REGS_SWITCH(offset) {
#if TT_ARCH_VERSION == 0
        RISCV_TDMA_REGS_XMOV_SRC_ADDR_CASES() p_tile->tdma_xmov_src_addr = data; break; // L1 address >> 4
        RISCV_TDMA_REGS_XMOV_DST_ADDR_CASES() // must be MEM_MOVER_VIEW_IRAM_BASE_ADDR (0x4 << 12)
            TTSIM_VERIFY(data == 0x4000, UnsupportedFunctionality, "XMOV_DST_ADDR=0x%x", data);
            break;
        RISCV_TDMA_REGS_XMOV_SIZE_CASES() p_tile->tdma_xmov_size = data; break; // size in bytes >> 4
        RISCV_TDMA_REGS_XMOV_DIRECTION_CASES() // must be XMOV_L1_TO_L0
            TTSIM_VERIFY(data == 1, UnsupportedFunctionality, "XMOV_DIRECTION=0x%x", data);
            break;
        RISCV_TDMA_REGS_COMMAND_ADDR_CASES() {
            TTSIM_VERIFY(data == 0x40, UnsupportedFunctionality, "data=0x%x", data); // cmd=CMD_TDMA_XMOV, mover_number=0
            uint32_t src_addr = p_tile->tdma_xmov_src_addr;
            uint32_t size = p_tile->tdma_xmov_size;
            TTSIM_VERIFY(size <= (RV32_IRAM_SIZE / 16), UndefinedBehavior, "TDMA xmov_size=%d", size);
            TTSIM_VERIFY(in_bounds(src_addr, size, TENSIX_SRAM_SIZE / 16), UndefinedBehavior, "TDMA xmov_src_addr=0x%x size=%d", src_addr, size);
            memcpy(p_tile->ncrisc_iram, &p_tile->sram[src_addr * 16], size * 16);
            break;
        }
        RISCV_TDMA_REGS_STATUS_CASES() break; // discards stores, so they can fill the store queue to order memory operations
#endif
        RISCV_TDMA_REGS_CLK_GATE_EN_CASES() break;
        RISCV_TDMA_REGS_WR_DEFAULT_CASES()
        default: TTSIM_ERROR(UnsupportedFunctionality, "offset=0x%x", offset);
    }
}

static inline void set_bits(uint32_t *array, uint32_t n_words, uint32_t shift, uint32_t data) {
    uint32_t word = shift / 32;
    array[word] |= uint64_t(data) << (shift & 31);
    if (word + 1 < n_words) {
        array[word + 1] |= uint64_t(data) >> (32 - (shift & 31));
    }
}

static uint32_t debug_bus_rd_data(const TensixState *p_tensix, uint32_t ctrl) {
    TTSIM_VERIFY((bits<29,29>(ctrl)), UnsupportedFunctionality, "DBG_BUS_CTRL must be enabled");
    uint32_t signal_sel = bits<15,0>(ctrl);
    uint32_t daisy_sel = bits<23,16>(ctrl);
    uint32_t read32_sel = bits<26,25>(ctrl);

    uint32_t data[4] = {0};
    if (daisy_sel == 6) {
        if (signal_sel <= 5) { // ADCs
            uint32_t which = signal_sel >> 1;
            uint32_t channel = signal_sel & 1;
            uint32_t pipe = (which == 2) ? 2 : 0; // always reads thread 2's ADCs for packer, thread 0's ADCs for both unpackers
            const TensixAddrCtrl *p = &p_tensix->addr_ctrl[pipe][which];
            set_bits(data, 4, 0,   channel ? p->ch1_x    : p->ch0_x);
            set_bits(data, 4, 18,  channel ? p->ch1_x_cr : p->ch0_x_cr);
            set_bits(data, 4, 64,  channel ? p->ch1_y    : p->ch0_y);
            set_bits(data, 4, 80,  channel ? p->ch1_y_cr : p->ch0_y_cr);
            // Z and W only get 8 bits each of readback, even where the counters are wider
            set_bits(data, 4, 96,  (channel ? p->ch1_z    : p->ch0_z)    & 0xFF);
            set_bits(data, 4, 104, (channel ? p->ch1_z_cr : p->ch0_z_cr) & 0xFF);
            set_bits(data, 4, 112, (channel ? p->ch1_w    : p->ch0_w)    & 0xFF);
            set_bits(data, 4, 120, (channel ? p->ch1_w_cr : p->ch0_w_cr) & 0xFF);
            return data[read32_sel];
        }
    } else if (daisy_sel == 3) {
        if (signal_sel == 4) { // fidelity phases
            constexpr uint32_t FIDELITY_BASE_BIT = TT_ARCH_VERSION ? 60 : 62;
            for (uint32_t pipe = 0; pipe < 3; pipe++) {
                set_bits(data, 4, FIDELITY_BASE_BIT + 2*pipe, p_tensix->fidelity[pipe]);
            }
            return data[read32_sel];
        }
#if TT_ARCH_VERSION == 0
        if (signal_sel == 2) { // RWCs
            for (uint32_t pipe = 0; pipe < 3; pipe++) {
                set_bits(data, 4, 16*pipe,      p_tensix->src_a_rwc[pipe]);
                set_bits(data, 4, 16*pipe + 8,  p_tensix->src_a_rwc_cr[pipe]);
                set_bits(data, 4, 16*pipe + 48, p_tensix->src_b_rwc[pipe]);
                set_bits(data, 4, 16*pipe + 56, p_tensix->src_b_rwc_cr[pipe]);
            }
            set_bits(data, 4, 96,  p_tensix->dst_rwc[0]);
            set_bits(data, 4, 112, p_tensix->dst_rwc_cr[0]);
            return data[read32_sel];
        } else if (signal_sel == 3) {
            set_bits(data, 4, 0,  p_tensix->dst_rwc[1]);
            set_bits(data, 4, 16, p_tensix->dst_rwc_cr[1]);
            set_bits(data, 4, 32, p_tensix->dst_rwc[2]);
            set_bits(data, 4, 48, p_tensix->dst_rwc_cr[2]);
            return data[read32_sel];
        }
#else
        if ((signal_sel == 2) || (signal_sel == 3)) { // RWCs
            uint32_t dbus[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t pipe = 0; pipe < 3; pipe++) {
                set_bits(dbus, 8, 16*pipe,       p_tensix->src_a_rwc[pipe]);
                set_bits(dbus, 8, 16*pipe + 8,   p_tensix->src_a_rwc_cr[pipe]);
                set_bits(dbus, 8, 16*pipe + 60,  p_tensix->src_b_rwc[pipe]);
                set_bits(dbus, 8, 16*pipe + 68,  p_tensix->src_b_rwc_cr[pipe]);
                set_bits(dbus, 8, 20*pipe + 120, p_tensix->dst_rwc[pipe]);
                set_bits(dbus, 8, 20*pipe + 130, p_tensix->dst_rwc_cr[pipe]);
            }
            return dbus[((signal_sel == 3) ? 4 : 0) + read32_sel];
        }
#endif
    }
    TTSIM_ERROR(UnsupportedFunctionality, "daisy_sel=%d signal_sel=%d read32_sel=%d", daisy_sel, signal_sel, read32_sel);
}

template<char tile_type>
static uint32_t riscv_debug_regs_rd32(uint32_t tile_id, uint32_t tensix_id, uint32_t offset) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    auto *p_tile = get_tile<tile_type>(tile_id);
    RISCV_DEBUG_REGS_SWITCH(offset) {
        RISCV_DEBUG_REGS_DBG_ARRAY_RD_DATA_CASES()
            if constexpr (tile_type == 'T') {
                TTSIM_VERIFY(p_tile->dbg_array_rd_en, UnsupportedFunctionality, "DBG_ARRAY_RD_DATA when DBG_ARRAY_RD_EN=0");
                return tensix_debug_array_rd32(&p_tile->tensix[0], p_tile->dbg_array_rd_cmd);
            }
            TTSIM_ERROR(UnsupportedFunctionality, "DBG_ARRAY_RD_DATA in eth tile");
        RISCV_DEBUG_REGS_DBG_RD_DATA_CASES()
            if constexpr (tile_type == 'T') {
                return debug_bus_rd_data(&p_tile->tensix[0], p_tile->dbg_bus_ctrl);
            }
            TTSIM_ERROR(UnsupportedFunctionality, "DBG_RD_DATA in eth tile");
        RISCV_DEBUG_REGS_DBG_INSTRN_BUF_STATUS_CASES() TTSIM_ERROR(UnsupportedFunctionality, "DBG_INSTRN_BUF_STATUS");
        RISCV_DEBUG_REGS_DBG_FEATURE_DISABLE_CASES()
            if constexpr (tile_type == 'T') {
                return 0;
            }
            TTSIM_ERROR(UnsupportedFunctionality, "DBG_FEATURE_DISABLE in eth tile");
        RISCV_DEBUG_REGS_TENSIX_CREG_RDDATA_CASES()
            if constexpr (tile_type == 'T') {
                return p_tile->tensix_creg_rddata;
            }
            TTSIM_ERROR(UnsupportedFunctionality, "TENSIX_CREG_RDDATA in eth tile");
        RISCV_DEBUG_REGS_SOFT_RESET_0_CASES() return p_tile->soft_reset_0;
        RISCV_DEBUG_REGS_WALL_CLOCK_0_CASES() return uint32_t(g_clock);
        RISCV_DEBUG_REGS_WALL_CLOCK_1_CASES() return uint32_t(g_clock >> 32); // high part, unlatched
        // On Wormhole and Blackhole the latched high part follows the counter from any access to WALL_CLOCK_0 until
        // the next access to another register, so its value depends on bus timing. The live high part differs from
        // what the hardware returns only across a carry out of the low part, so no latch is modeled.
        RISCV_DEBUG_REGS_WALL_CLOCK_1_AT_CASES() return uint32_t(g_clock >> 32);
#if TT_ARCH_VERSION == 1
        RISCV_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_CASES()
            if constexpr (tile_type == 'T') {
                return p_tile->trisc_reset_pc_override;
            }
            TTSIM_ERROR(UnsupportedFunctionality, "TRISC_RESET_PC_OVERRIDE in eth tile");
        RISCV_DEBUG_REGS_TRISC0_RESET_PC_CASES()
            if constexpr (tile_type == 'T') {
                return p_tile->trisc0_reset_pc;
            }
            TTSIM_ERROR(UnsupportedFunctionality, "TRISC0_RESET_PC in eth tile");
        RISCV_DEBUG_REGS_TRISC1_RESET_PC_CASES()
            if constexpr (tile_type == 'T') {
                return p_tile->trisc1_reset_pc;
            }
            TTSIM_ERROR(UnsupportedFunctionality, "TRISC1_RESET_PC in eth tile");
        RISCV_DEBUG_REGS_TRISC2_RESET_PC_CASES()
            if constexpr (tile_type == 'T') {
                return p_tile->trisc2_reset_pc;
            }
            TTSIM_ERROR(UnsupportedFunctionality, "TRISC2_RESET_PC in eth tile");
#endif
        RISCV_DEBUG_REGS_RD_DEFAULT_CASES()
        default: TTSIM_ERROR(UndefinedBehavior, "offset=0x%x", offset);
    }
}

// RISC_PREFETCH_CTRL turns on the I$ stream prefetcher of chosen cores and sets how many lines it runs ahead
// (Max_Req_Count). Prefetching changes only timing. Supported: everything off, or prefetch on for any of the TRISCs
// and BRISC with a count of 2 to 7, the counts measured to help
void risc_prefetch_ctrl_wr(uint32_t tile_id, uint32_t tensix_id, uint32_t data) {
    TensixTile *p_tile = &g_t_tiles[tile_id];
    // Enable_Trisc [2:0], Enable_Brisc [3], Enable_NocRisc [4], Max_Req_Count [12:5]
    uint32_t enables = data & 0xF;
    uint32_t count = (data >> 5) & 0xFF;
    TTSIM_VERIFY(!(data & 0x10), UnsupportedFunctionality, "RISC_PREFETCH_CTRL=0x%x: NCRISC I$ prefetch", data);
    TTSIM_VERIFY(!(data & ~0x1FFF), UnsupportedFunctionality, "RISC_PREFETCH_CTRL=0x%x sets reserved bits", data);
    TTSIM_VERIFY(!enables || ((count >= 2) && (count <= 7)), UnsupportedFunctionality,
        "RISC_PREFETCH_CTRL=0x%x: I$ prefetch with Max_Req_Count %d (2-7 supported)", data, count);
    p_tile->risc_prefetch_ctrl = data;
}

[[nodiscard]] static bool riscv_debug_regs_wr32(uint32_t tile_id, uint32_t tensix_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    TensixTile *p_tile = &g_t_tiles[tile_id];
    RISCV_DEBUG_REGS_SWITCH(offset) {
        RISCV_DEBUG_REGS_CG_CTRL_HYST0_CASES()
            TTSIM_VERIFY(!(data & 0x80808080), UnsupportedFunctionality, "cg_ctrl_hyst0=0x%x", data);
            break;
        RISCV_DEBUG_REGS_CG_CTRL_HYST1_CASES()
            TTSIM_VERIFY(!(data & 0x80808080), UnsupportedFunctionality, "cg_ctrl_hyst1=0x%x", data);
            break;
        RISCV_DEBUG_REGS_CG_CTRL_HYST2_CASES()
            TTSIM_VERIFY(!(data & 0x80808080), UnsupportedFunctionality, "cg_ctrl_hyst2=0x%x", data);
            break;
        RISCV_DEBUG_REGS_DBG_BUS_CTRL_CASES()
            TTSIM_VERIFY(!(data & 0xD9000000), UnsupportedFunctionality, "reserved bit set in DBG_BUS_CTRL=0x%x", data);
            p_tile->dbg_bus_ctrl = data;
            break;
        RISCV_DEBUG_REGS_TENSIX_CREG_READ_CASES()
            TTSIM_VERIFY(data < TENSIX_CFG_STATE_SIZE * 4, UnimplementedFunctionality,
                "TENSIX_CREG_READ: data=0x%x", data);
            p_tile->tensix_creg_rddata = tensix_cfg_rd32(&p_tile->tensix[0], 0, 4 * data);
            break;
        RISCV_DEBUG_REGS_DBG_ARRAY_RD_EN_CASES()
            TTSIM_VERIFY(data <= 1, UnsupportedFunctionality, "DBG_ARRAY_RD_EN: data=0x%x", data);
            p_tile->dbg_array_rd_en = data;
            break;
        RISCV_DEBUG_REGS_DBG_ARRAY_RD_CMD_CASES()
            TTSIM_VERIFY(p_tile->dbg_array_rd_en, UnsupportedFunctionality, "DBG_ARRAY_RD_CMD when DBG_ARRAY_RD_EN=0");
            p_tile->dbg_array_rd_cmd = data;
            break;
        RISCV_DEBUG_REGS_DBG_FEATURE_DISABLE_CASES()
            TTSIM_VERIFY(!data, UnsupportedFunctionality, "DBG_FEATURE_DISABLE=0x%x", data);
            break;
        RISCV_DEBUG_REGS_SOFT_RESET_0_CASES() {
            data &= 0x7FFFFFFF; // ignore bit 31 written by UMD
#if TT_ARCH_VERSION == 1
            // A pulse of bit 10 (Matrix Unit, SFPU, SrcA) can hang a thread whose Matrix Unit instruction is in flight,
            // or leave the Matrix Unit dropping Dst writes until the next chip reset
            TTSIM_VERIFY(!(data & 0x400), UndefinedBehavior, "SOFT_RESET_0=0x%x", data);
#endif
            TTSIM_VERIFY(!(data & ~0x47800), UnsupportedFunctionality, "SOFT_RESET_0=0x%x", data);
            static const uint32_t soft_reset_bits[] = {0x800, 0x1000, 0x2000, 0x4000, 0x40000};
            static_assert(std::size(soft_reset_bits) == RV32_CORES_PER_T_TILE);
            for (uint32_t rv32_id = 0; rv32_id < RV32_CORES_PER_T_TILE; rv32_id++) {
                if (data & soft_reset_bits[rv32_id]) { // put core into reset
                    ttsim_rv32_set_core_active('T', tile_id, rv32_id, false);
                    if ((rv32_id >= RV32_ID_TRISC0) && (rv32_id <= RV32_ID_TRISC2)) {
                        tensix_mop_reset(&p_tile->tensix[0], rv32_id - RV32_ID_TRISC0);
                    }
                    // The hardware discards the values in the mailboxes this core writes
                    for (uint32_t reader = 0; (rv32_id != RV32_ID_NCRISC) && (reader < 4); reader++) {
                        TTSIM_VERIFY(!p_tile->tensix[0].mailbox_has_data[rv32_id][reader], NonContractualBehavior,
                            "mailbox %u to %u: writer soft reset while the mailbox holds a value", rv32_id, reader);
                    }
                } else if (!ttsim_rv32_get_core_active('T', tile_id, rv32_id)) { // take core out of reset
                    ttsim_rv32_set_core_active('T', tile_id, rv32_id, true);
                    rv32_init(&p_tile->rv32[rv32_id], 'T', tile_id, rv32_id);
                    uint32_t reset_pc;
                    switch (rv32_id) {
                        case RV32_ID_BRISC: reset_pc = 0; break; // reset PC for brisc is always zero
                        case RV32_ID_TRISC0:
                            reset_pc = (p_tile->trisc_reset_pc_override & 1) ? p_tile->trisc0_reset_pc : 0x6000;
                            break;
                        case RV32_ID_TRISC1:
                            reset_pc = (p_tile->trisc_reset_pc_override & 2) ? p_tile->trisc1_reset_pc : 0xA000;
                            break;
                        case RV32_ID_TRISC2:
                            reset_pc = (p_tile->trisc_reset_pc_override & 4) ? p_tile->trisc2_reset_pc : 0xE000;
                            break;
                        case RV32_ID_NCRISC:
                            reset_pc = (p_tile->ncrisc_reset_pc_override & 1) ? p_tile->ncrisc_reset_pc : 0x12000;
                            break;
                        default: TTSIM_UNREACHABLE("rv32_id=%d", rv32_id);
                    }
                    p_tile->rv32[rv32_id].pc = reset_pc;
#if TT_ARCH_VERSION == 1
                    // BH zeroes the core's local data memory when it leaves reset (WH keeps its contents)
                    memset(p_tile->rv32_local_ram[rv32_id], 0, sizeof(p_tile->rv32_local_ram[rv32_id]));
#endif
                }
            }
            p_tile->soft_reset_0 = data;
            break;
        }
#if TT_ARCH_VERSION == 1
        RISCV_DEBUG_REGS_TRISC0_RESET_PC_CASES() p_tile->trisc0_reset_pc = data; break;
        RISCV_DEBUG_REGS_TRISC1_RESET_PC_CASES() p_tile->trisc1_reset_pc = data; break;
        RISCV_DEBUG_REGS_TRISC2_RESET_PC_CASES() p_tile->trisc2_reset_pc = data; break;
        RISCV_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_CASES() p_tile->trisc_reset_pc_override = data; break;
        RISCV_DEBUG_REGS_NCRISC_RESET_PC_CASES() p_tile->ncrisc_reset_pc = data; break;
        RISCV_DEBUG_REGS_NCRISC_RESET_PC_OVERRIDE_CASES() p_tile->ncrisc_reset_pc_override = data; break;
        RISCV_DEBUG_REGS_DEST_CG_CTRL_CASES() break;
        RISCV_DEBUG_REGS_CG_CTRL_EN_CASES()
            TTSIM_VERIFY(!(data & ~0x1FFFF), UnsupportedFunctionality, "cg_ctrl_en=0x%x", data);
            break;
#endif
        RISCV_DEBUG_REGS_WR_DEFAULT_CASES()
        default: TTSIM_ERROR(UndefinedBehavior, "offset=0x%x", offset);
    }
    return true;
}

uint32_t remap_virtual_coordinate(const BaseTile *base_tile, uint32_t noc_instance, uint32_t coord) {
    uint32_t coord_x = coord & 63;
    uint32_t coord_y = coord >> 6;
#if TT_ARCH_VERSION == 0
    TTSIM_ASSERT(coord <= 0xFFF, "coord=0x%x", coord);
    TTSIM_VERIFY((coord_x < 32) && (coord_y < 32), UnsupportedFunctionality, "virtual coordinate %d,%d", coord_x, coord_y);
    if (base_tile->niu_cfg_0[noc_instance] & NIU_CFG_0_NOC_ID_TRANSLATE_EN) {
        coord_x = noc_translation_table_get(base_tile->noc_translation_x[noc_instance], coord_x);
        coord_y = noc_translation_table_get(base_tile->noc_translation_y[noc_instance], coord_y);
    } else {
        TTSIM_ERROR(UnsupportedFunctionality, "translation disabled");
    }
    TTSIM_VERIFY((coord_x <= 9) && (coord_y <= 11), UndefinedBehavior, "coordinate after translation %d,%d is outside the grid", coord_x, coord_y);
    if (noc_instance) {
        coord_x = 9 - coord_x;
        coord_y = 11 - coord_y;
    }
    return coord_x | (coord_y << 6);
#elif TT_ARCH_VERSION == 1
    TTSIM_ASSERT(coord <= 0xFFF, "coord=0x%x", coord);
    TTSIM_VERIFY((coord_x < 32) && (coord_y < 32), UnsupportedFunctionality, "virtual coordinate %d,%d", coord_x, coord_y);
    if (base_tile->niu_cfg_0[noc_instance] & NIU_CFG_0_NOC_ID_TRANSLATE_EN) {
        uint32_t virtual_x = coord_x;
        uint32_t virtual_y = coord_y;
        if (!(base_tile->noc_id_translate_row_mask[noc_instance] & (1u << virtual_y))) {
            coord_x = noc_translation_table_get(base_tile->noc_translation_x[noc_instance], virtual_x);
        }
        if (!(base_tile->noc_id_translate_col_mask[noc_instance] & (1u << virtual_x))) {
            coord_y = noc_translation_table_get(base_tile->noc_translation_y[noc_instance], virtual_y);
        }
    }
    TTSIM_VERIFY((coord_x <= 16) && (coord_y <= 11), UndefinedBehavior, "coordinate after translation %d,%d is outside the grid", coord_x, coord_y);
    if (noc_instance) { // NOC 1 coordinates, translated or not, are mirrored
        coord_x = 16 - coord_x;
        coord_y = 11 - coord_y;
    }
#endif
    return coord_x | (coord_y << 6);
}

static uint32_t noc_node_id(uint32_t noc_instance, uint32_t coord) {
#if TT_ARCH_VERSION == 0
    if (noc_instance) {
        coord = (9 | (11 << 6)) - coord;
    }
    // XXX other fields of this register need to be filled in
    uint32_t routing_dir = !noc_instance; // true on NOC0, false on NOC1
    return coord | (10 << 12) | (12 << 19) | (routing_dir << 28);
#else
    if (noc_instance) {
        coord = (16 | (11 << 6)) - coord;
    }
    uint32_t dateline_x = (coord & 0x3F) == 0;
    uint32_t dateline_y = (coord >> 6) == 0;
    uint32_t routing_dir = !noc_instance; // true on NOC0, false on NOC1
    return coord | (17 << 12) | (12 << 19) | (dateline_x << 26) | (dateline_y << 27) | (routing_dir << 28);
#endif
}

// NOC registers common to every tile type, backed by BaseTile storage.
static uint32_t base_noc_regs_rd32(const BaseTile *p_tile, char tile_type, uint32_t tile_id, uint32_t noc_instance, uint32_t offset) {
    NOC_REGS_SWITCH(offset) {
        NOC_REGS_NOC_NODE_ID_CASES() {
            uint32_t coord = tile_to_coord(tile_type, tile_id);
            return noc_node_id(noc_instance, coord);
        }
        NOC_REGS_NIU_CFG_0_CASES() return p_tile->niu_cfg_0[noc_instance];
        NOC_REGS_ROUTER_CFG_0_CASES() return p_tile->router_cfg_0[noc_instance];
        NOC_REGS_ROUTER_CFG_1_CASES() return p_tile->router_cfg_1[noc_instance];
        NOC_REGS_ROUTER_CFG_2_CASES() return p_tile->router_cfg_2[noc_instance];
        NOC_REGS_ROUTER_CFG_3_CASES() return p_tile->router_cfg_3[noc_instance];
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_1_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_2_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_3_CASES()
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_4_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_5_CASES()
#endif
            return p_tile->noc_translation_x[noc_instance][(offset - NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0) / 4];
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_1_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_2_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_3_CASES()
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_4_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_5_CASES()
#endif
            return p_tile->noc_translation_y[noc_instance][(offset - NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0) / 4];
        NOC_REGS_NOC_ID_LOGICAL_CASES() return p_tile->noc_id_logical[noc_instance];
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_ID_TRANSLATE_COL_MASK_CASES() return p_tile->noc_id_translate_col_mask[noc_instance];
        NOC_REGS_NOC_ID_TRANSLATE_ROW_MASK_CASES() return p_tile->noc_id_translate_row_mask[noc_instance];
#endif
        NOC_REGS_NIU_MST_RD_DATA_WORD_RECEIVED_CASES()
            TTSIM_ERROR(UnsupportedFunctionality, "NIU_MST_RD_DATA_WORD_RECEIVED");
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "tile_type=%c tile_id=%d offset=0x%x", tile_type, tile_id, offset);
    }
}

#if TT_ARCH_VERSION == 1
uint32_t pcie_niu_rd32(uint32_t noc_instance, uint32_t offset) {
    return base_noc_regs_rd32(&g_p_tile.base, 'P', 0, noc_instance, offset);
}

uint32_t pcie_coord() {
    return tile_to_coord('P', 0);
}
#endif

#if TT_ARCH_VERSION == 0
// ARC reset unit scratch 6 and 7 drive the PCIe controller's sideband bits for reads and writes from the NoC. With
// this bit set, a read (scratch 6) or write (scratch 7) in the NoC-to-host window reaches the controller's own
// registers (DBI) at the window offset instead of going out through the outbound iATU.
static constexpr uint32_t RESET_UNIT_SCRATCH_PCIE_DBI = 1u << 21;
#endif

static uint32_t pcie_dbi_rd32(uint64_t offset) {
    switch (offset) {
        case DBI_DEVICE_CONTROL_DEVICE_STATUS: return g_p_tile.dbi_device_control;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "pcie_dbi: offset=0x%llx", offset);
    }
}

static void pcie_dbi_wr32(uint64_t offset, uint32_t value) {
    switch (offset) {
        case DBI_DEVICE_CONTROL_DEVICE_STATUS: g_p_tile.dbi_device_control = value; break;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "pcie_dbi: offset=0x%llx", offset);
    }
}

template<char tile_type>
static uint32_t noc_regs_rd32(uint32_t tile_id, uint32_t noc_instance, uint32_t offset) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
#if TT_ARCH_VERSION == 0
    uint32_t cmd_buf = offset / 0x400;
#elif TT_ARCH_VERSION == 1
    uint32_t cmd_buf = offset / 0x800;
#endif
    auto *p_tile = get_tile<tile_type>(tile_id);
    NOC_REGS_SWITCH(offset) {
        NOC_REGS_NOC_TARG_ADDR_LO_CASES()
            return p_tile->noc_targ_addr_lo[noc_instance][cmd_buf];
        NOC_REGS_NOC_TARG_ADDR_MID_CASES()
            return p_tile->noc_targ_addr_mid[noc_instance][cmd_buf];
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_TARG_ADDR_HI_CASES()
            return p_tile->noc_targ_addr_hi[noc_instance][cmd_buf];
#endif
        NOC_REGS_NOC_RET_ADDR_LO_CASES()
            return p_tile->noc_ret_addr_lo[noc_instance][cmd_buf];
        NOC_REGS_NOC_RET_ADDR_MID_CASES()
            return p_tile->noc_ret_addr_mid[noc_instance][cmd_buf];
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_RET_ADDR_HI_CASES()
            return p_tile->noc_ret_addr_hi[noc_instance][cmd_buf];
#endif
        NOC_REGS_NOC_PACKET_TAG_CASES()
            return p_tile->noc_packet_tag[noc_instance][cmd_buf];
        NOC_REGS_NOC_CTRL_CASES()
            return p_tile->noc_ctrl[noc_instance][cmd_buf];
        NOC_REGS_NOC_AT_LEN_BE_CASES()
            return p_tile->noc_at_len_be[noc_instance][cmd_buf];
        NOC_REGS_NOC_AT_DATA_CASES()
            return p_tile->noc_at_data[noc_instance][cmd_buf];
        NOC_REGS_NOC_CMD_CTRL_CASES()
            return 0; // always return "done" right now
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_CMD_BUF_AVAIL_CASES()
            // free FIFO entries, a byte per command buffer (0 with the FIFOs off); always 16, as commands complete when issued
            // On hardware this load can pass an earlier store to NIU_CFG_0 or NOC_CMD_CTRL still in the store queue (it
            // doesn't overlap them) and show the FIFOs as before that store, e.g. 0 right after the enable unless
            // software reads the register back or fences first. We apply stores in order, one of the legal outcomes;
            // not checked.
            if (!(p_tile->base.niu_cfg_0[noc_instance] & NIU_CFG_0_CMD_BUFFER_FIFO_EN)) {
                return 0;
            }
            // Software may now issue 16 requests on each command buffer before it reads this again (noc_regs_wr32)
            for (uint32_t buf = 0; buf < NUM_NOC_CMD_BUFS; buf++) {
                p_tile->noc_fifo_room[noc_instance][buf] = 16;
            }
            return 0x10101010;
        NOC_REGS_NOC_CMD_BUF_OVFL_CASES()
            return 0;
        NOC_REGS_NOC_BRCST_EXCLUDE_CASES()
            return 0; // the only value noc_regs_wr32 takes
#endif
        NOC_REGS_NIU_MST_ATOMIC_RESP_RECEIVED_CASES() return p_tile->niu_mst_atomic_resp_received[noc_instance];
        NOC_REGS_NIU_MST_WR_ACK_RECEIVED_CASES() return p_tile->niu_mst_wr_ack_received[noc_instance];
        NOC_REGS_NIU_MST_RD_RESP_RECEIVED_CASES() return p_tile->niu_mst_rd_resp_received[noc_instance];
        NOC_REGS_NIU_MST_POSTED_ATOMIC_SENT_CASES() return p_tile->niu_mst_posted_atomic_sent[noc_instance];
        NOC_REGS_NIU_MST_NONPOSTED_WR_REQ_SENT_CASES() return p_tile->niu_mst_nonposted_wr_req_sent[noc_instance];
        NOC_REGS_NIU_MST_POSTED_WR_REQ_SENT_CASES() return p_tile->niu_mst_posted_wr_req_sent[noc_instance];
        NOC_REGS_NIU_MST_REQS_OUTSTANDING_ID_CASES()
            return p_tile->niu_mst_reqs_outstanding[noc_instance][NOC_REGS_NIU_MST_REQS_OUTSTANDING_ID_INDEX(offset)];
        NOC_REGS_NIU_MST_WRITE_REQS_OUTGOING_ID_CASES()
            return 0; // NIU_MST_WRITE_REQS_OUTGOING_ID would be incremented and decremented by the same amount for write transactions
        default:
            return base_noc_regs_rd32(&p_tile->base, tile_type, tile_id, noc_instance, offset);
    }
}

// A NOC transfer whose far end is the issuing tile itself, from one range of its memory to another, size bytes each.
// The NIU reads the source and writes the destination a flit at a time, with nothing ordering the reads of later
// flits against the writes of earlier ones, so where the ranges overlap a destination byte whose source byte lies in
// the destination range may get either the source's old value or one this transfer already wrote there, depending on
// timing. Identical ranges are fine: every byte is written back with its own value.
static void noc_check_self_overlap(uint64_t src_addr, uint64_t dst_addr, uint64_t size) {
    TTSIM_VERIFY((src_addr == dst_addr) || (src_addr >= dst_addr + size) || (dst_addr >= src_addr + size),
        UnpredictableValue, "transfer within one tile: src_addr=0x%llx and dst_addr=0x%llx overlap, size=%llu",
        src_addr, dst_addr, size);
}

#if TT_ARCH_VERSION == 1
// A core's DRAM request on a dynamic VC can wedge NOC 1; one on NOC 1 to a channel's MRISC endpoint, which the ARC
// firmware reads over NOC 0, can make the endpoint drop one NOC's requests (HW erratum BH-100). mrisc_coords holds the
// firmware's default endpoints.
static void noc_check_dram_request(uint32_t noc_instance, uint32_t noc_ctrl, uint32_t coord, uint32_t channel) {
    static const uint32_t mrisc_coords[8] = {
        0 | (11 << 6), 0 | (2 << 6), 0 | (9 << 6), 0 | (5 << 6), 9 | (11 << 6), 9 | (3 << 6), 9 | (8 << 6), 9 | (6 << 6),
    };
    TTSIM_VERIFY((bits<7,7>(noc_ctrl)), UndefinedBehavior, // NOC_CMD_VC_STATIC
        "DRAM request without a static VC: noc_ctrl=0x%x", noc_ctrl);
    TTSIM_VERIFY(!noc_instance || (coord != mrisc_coords[channel]), UndefinedBehavior,
        "NOC 1 request to DRAM channel %d's MRISC endpoint %d,%d", channel, coord & 63, coord >> 6);
}
#endif

template<char tile_type>
static void noc_cmd_ctrl(uint32_t tile_id, uint32_t noc_instance, uint32_t cmd_buf) {
    auto *p_tile = get_tile<tile_type>(tile_id);
    uint32_t noc_at_len_be = p_tile->noc_at_len_be[noc_instance][cmd_buf];
    uint32_t txn_id = bits<13,10>(p_tile->noc_packet_tag[noc_instance][cmd_buf]);
    uint32_t noc_ctrl = p_tile->noc_ctrl[noc_instance][cmd_buf];
    TTSIM_VERIFY((!bits<2,2>(noc_ctrl)), UnsupportedFunctionality, "byte enable writes");
    // ignore bit 6 for now (NOC_CMD_VC_LINKED) -- need error checks
    TTSIM_VERIFY((!bits<9,9>(noc_ctrl)), UnsupportedFunctionality, "mem rd drop ack");
    TTSIM_VERIFY((!bits<12,10>(noc_ctrl)), UnsupportedFunctionality, "noc_ctrl=0x%x", noc_ctrl);
    if (bits<7,7>(noc_ctrl)) { // NOC_CMD_VC_STATIC
        // bit 13 (buddy) only picks between a class's two VCs, which aren't modeled
        uint32_t static_vc_class = bits<15,14>(noc_ctrl);
        TTSIM_VERIFY((bits<5,5>(noc_ctrl) ? (static_vc_class == 2) : (static_vc_class <= 1)), UndefinedBehavior,
            "static_vc_class=%d with noc_ctrl=0x%x", static_vc_class, noc_ctrl);
    }
    TTSIM_VERIFY((!bits<16,16>(noc_ctrl)), UnsupportedFunctionality, "noc_ctrl=0x%x", noc_ctrl);
    TTSIM_VERIFY((!bits<26,18>(noc_ctrl)), UnsupportedFunctionality, "noc_ctrl=0x%x", noc_ctrl);
    TTSIM_VERIFY((!bits<30,27>(noc_ctrl)), UnsupportedFunctionality, "noc_ctrl=0x%x", noc_ctrl);
    TTSIM_VERIFY((!bits<31,31>(noc_ctrl)), UnsupportedFunctionality, "noc_ctrl=0x%x", noc_ctrl);
    if (bits<5,5>(noc_ctrl)) { // multicast
#if TT_ARCH_VERSION == 0
        TTSIM_VERIFY((!bits<0,0>(noc_ctrl)), UnsupportedFunctionality, "multicast atomics");
#else
        TTSIM_VERIFY((!bits<0,0>(noc_ctrl)), UnimplementedFunctionality, "multicast atomics");
#endif
        TTSIM_VERIFY((bits<1,1>(noc_ctrl)), UnsupportedFunctionality, "multicast reads");
        TTSIM_VERIFY((!bits<3,3>(noc_ctrl)), UnimplementedFunctionality, "multicast inline writes");
#if TT_ARCH_VERSION == 0
        TTSIM_VERIFY((bits<8,8>(noc_ctrl)), UnsupportedFunctionality, "multicast without path reserve");
#endif
        // Note: two multicasts without path reservation on one VC whose trees share a link can deadlock; not checked
        // Note: HW erratum BH-85: a router can lose a flit when a later hop backs off a path-reserving multicast's
        // reservation (another packet holds the multicast VC there), hanging the NoC; not modeled
    } else {
        TTSIM_VERIFY((!bits<8,8>(noc_ctrl)), UnsupportedFunctionality, "unicast with path reserve");
        TTSIM_VERIFY((!bits<17,17>(noc_ctrl)), UnsupportedFunctionality, "unicast with broadcast src_include");
        if (bits<0,0>(noc_ctrl)) { // atomic
            TTSIM_VERIFY((!bits<1,1>(noc_ctrl)), UnsupportedFunctionality, "atomic should be a read, not a write");
        } else if (!bits<1,1>(noc_ctrl)) { // read
            TTSIM_VERIFY((!bits<3,3>(noc_ctrl)), UnsupportedFunctionality, "read with inline set");
            TTSIM_VERIFY((bits<4,4>(noc_ctrl)), UnsupportedFunctionality, "read with resp_marked clear");
        }
    }

    uint64_t noc_targ_addr = uint64_t(p_tile->noc_targ_addr_lo[noc_instance][cmd_buf]) | (uint64_t(p_tile->noc_targ_addr_mid[noc_instance][cmd_buf]) << 32);
    uint64_t noc_ret_addr = uint64_t(p_tile->noc_ret_addr_lo[noc_instance][cmd_buf]) | (uint64_t(p_tile->noc_ret_addr_mid[noc_instance][cmd_buf]) << 32);
#if TT_ARCH_VERSION == 1
    uint64_t src_addr = noc_targ_addr;
    uint64_t dst_addr = noc_ret_addr;
#else
    uint64_t src_addr = noc_targ_addr & ((1ull << 36) - 1);
    uint64_t dst_addr = noc_ret_addr & ((1ull << 36) - 1);
#endif

#if TT_ARCH_VERSION == 1
    uint32_t src_coordinate = p_tile->noc_targ_addr_hi[noc_instance][cmd_buf];
    uint32_t dst_coordinate = p_tile->noc_ret_addr_hi[noc_instance][cmd_buf];
#else
    uint32_t src_coordinate = noc_targ_addr >> 36;
    uint32_t dst_coordinate = noc_ret_addr >> 36;
#endif
    uint32_t dst_coordinate_start = dst_coordinate;
    if (bits<5,5>(noc_ctrl)) { // multicast
        dst_coordinate_start = dst_coordinate >> 12;
        dst_coordinate &= 0xFFF;
    }
    TTSIM_VERIFY(src_coordinate <= 0xFFF, UnsupportedFunctionality, "src_coordinate=0x%x", src_coordinate);
    TTSIM_VERIFY(dst_coordinate <= 0xFFF, UnsupportedFunctionality, "dst_coordinate=0x%x", dst_coordinate);
    TTSIM_VERIFY(dst_coordinate_start <= 0xFFF, UnsupportedFunctionality, "dst_coordinate_start=0x%x", dst_coordinate_start);
    src_coordinate = remap_virtual_coordinate(&p_tile->base, noc_instance, src_coordinate);
    dst_coordinate = remap_virtual_coordinate(&p_tile->base, noc_instance, dst_coordinate);
    dst_coordinate_start = remap_virtual_coordinate(&p_tile->base, noc_instance, dst_coordinate_start);
    // XXX Apparently on WH, this writes the translated coords back to the ADDR_MID registers -- not the most straightforward
    auto [src_tile_type, src_tile_id] = coord_to_tile(src_coordinate);
    auto [dst_tile_type, dst_tile_id] = coord_to_tile(dst_coordinate);

    if (bits<5,5>(noc_ctrl)) { // multicast
        TTSIM_VERIFY((noc_at_len_be >= 1) && (noc_at_len_be <= NOC_MAX_PACKET_SIZE), UnsupportedFunctionality, "multicast: noc_at_len_be=%d", noc_at_len_be);
        TTSIM_VERIFY(src_tile_type == tile_type, UnsupportedFunctionality, "multicast: src_tile_type=%c", src_tile_type);
        TTSIM_VERIFY(src_tile_id == tile_id, UnsupportedFunctionality, "multicast: src_tile_id=0x%x", src_tile_id); // write must be from current tile
        // A rectangle of the sending tile alone is never delivered or acknowledged on the hardware unless the source is
        // included and the path not reserved: the request stays outstanding and the NIU sends no later multicast
        TTSIM_VERIFY((dst_coordinate_start != src_coordinate) || (dst_coordinate != src_coordinate) ||
            (bits<17,17>(noc_ctrl) && !bits<8,8>(noc_ctrl)), UndefinedBehavior,
            "multicast to the sender alone: noc_ctrl=0x%x", noc_ctrl);
        TTSIM_VERIFY(in_bounds(src_addr, noc_at_len_be, sizeof(p_tile->sram)), UnsupportedFunctionality, "multicast: src_addr=0x%llx", src_addr);

        if (dst_addr < TENSIX_SRAM_SIZE) { // L1 -> L1
            TTSIM_VERIFY(in_bounds(dst_addr, noc_at_len_be, TENSIX_SRAM_SIZE), UnsupportedFunctionality, "multicast: dst_addr=0x%llx", dst_addr);
        } else { // L1 -> MMIO
            TTSIM_VERIFY(noc_at_len_be == 4, UnsupportedFunctionality, "multicast register write: dst_addr=0x%llx len=%d", dst_addr, noc_at_len_be);
            TTSIM_VERIFY(!(dst_addr & 3), UndefinedBehavior, "multicast register write: misaligned dst_addr=0x%llx", dst_addr);
        }
        TTSIM_VERIFY((src_addr & 15) == (dst_addr & 15), UndefinedBehavior, "multicast: alignment of src_addr=0x%llx and dst_addr=0x%llx does not match",
            src_addr, dst_addr);

        uint32_t dst_start_x = dst_coordinate_start & 63;
        uint32_t dst_start_y = dst_coordinate_start >> 6;
        uint32_t dst_end_x = dst_coordinate & 63;
        uint32_t dst_end_y = dst_coordinate >> 6;
        // XXX This does not handle spans that wrap around (i.e. start > end). For NOC1, virtualization flips the
        // order of start and end, and then the span goes in the direction we support.
        if (noc_instance) {
            TTSIM_VERIFY(dst_start_x >= dst_end_x, UnsupportedFunctionality, "dst_start_x=%d dst_end_x=%d", dst_start_x, dst_end_x);
            TTSIM_VERIFY(dst_start_y >= dst_end_y, UnsupportedFunctionality, "dst_start_y=%d dst_end_y=%d", dst_start_y, dst_end_y);
            std::swap(dst_start_x, dst_end_x);
            std::swap(dst_start_y, dst_end_y);
        } else {
            TTSIM_VERIFY(dst_start_x <= dst_end_x, UnsupportedFunctionality, "dst_start_x=%d dst_end_x=%d", dst_start_x, dst_end_x);
            TTSIM_VERIFY(dst_start_y <= dst_end_y, UnsupportedFunctionality, "dst_start_y=%d dst_end_y=%d", dst_start_y, dst_end_y);
        }
        for (uint32_t dst_y = dst_start_y; dst_y <= dst_end_y; dst_y++) {
            for (uint32_t dst_x = dst_start_x; dst_x <= dst_end_x; dst_x++) {
                dst_coordinate = dst_x | (dst_y << 6);
                // The source tile's own copy (BRCST_SRC_INCLUDE) turns back inside its NIU and is delivered whatever its
                // broadcast opt-out masks hold. Every other receiver checks its own masks; the source's stand in for
                // them, as every NIU should hold the same.
                bool to_source = (dst_coordinate == src_coordinate);
                if (to_source ? !bits<17,17>(noc_ctrl) :
                        ((p_tile->base.router_cfg_1[noc_instance] & (1ull << dst_x)) ||
                         (p_tile->base.router_cfg_3[noc_instance] & (1ull << dst_y)))) {
                    continue;
                }
                auto [multicast_tile_type, multicast_tile_id] = coord_to_tile(dst_coordinate);
                TTSIM_VERIFY(multicast_tile_type == 'T', UnsupportedFunctionality, "multicast: multicast_tile_type=%c", multicast_tile_type);
                if (to_source) {
                    noc_check_self_overlap(src_addr, dst_addr, noc_at_len_be);
                }
                tile_wr_bytes(dst_coordinate, dst_addr, &p_tile->sram[src_addr], noc_at_len_be);
                if (bits<4,4>(noc_ctrl)) { // nonposted
                    p_tile->niu_mst_wr_ack_received[noc_instance]++;
                    // NIU_MST_REQS_OUTSTANDING_ID is decremented once per response
                    p_tile->niu_mst_reqs_outstanding[noc_instance][txn_id]--;
                }
            }
        }
        if (bits<4,4>(noc_ctrl)) { // nonposted
            p_tile->niu_mst_nonposted_wr_req_sent[noc_instance]++;
            // NIU_MST_REQS_OUTSTANDING_ID is incremented once per request
            // This is the only transaction type that does not result in a net zero change in the counter
            p_tile->niu_mst_reqs_outstanding[noc_instance][txn_id]++;
        } else {
            p_tile->niu_mst_posted_wr_req_sent[noc_instance]++;
        }
    } else if (bits<0,0>(noc_ctrl)) { // atomic -- src is the remote tile, dst is the current tile
        // NOC_AT_WRAP(31) | NOC_AT_INS_INCR_GET, with bits 1:0 selecting the word within the 16B line
        TTSIM_VERIFY((noc_at_len_be & ~3u) == 0x107C, UnsupportedFunctionality, "atomic: noc_at_len_be=0x%x", noc_at_len_be);
        TTSIM_VERIFY(!(src_addr & 3), UndefinedBehavior, "atomic: misaligned src_addr=0x%llx", src_addr);
        // The increment lands on the word noc_at_len_be selects within the 16B line, the result is read from src_addr
        TTSIM_VERIFY((bits<3,2>(src_addr) == bits<1,0>(noc_at_len_be)), UnsupportedFunctionality,
            "atomic: src_addr=0x%llx noc_at_len_be=0x%x", src_addr, noc_at_len_be);
        TTSIM_VERIFY(!(dst_addr & 3), UndefinedBehavior, "atomic: misaligned dst_addr=0x%llx", dst_addr);

        TTSIM_VERIFY(dst_tile_type == tile_type, UnsupportedFunctionality, "atomic: dst_tile_type=%c", dst_tile_type);
        TTSIM_VERIFY(dst_tile_id == tile_id, UnsupportedFunctionality, "atomic: dst_tile_id=0x%x", dst_tile_id); // must be to current tile
        TTSIM_VERIFY(in_bounds(dst_addr, 4, sizeof(p_tile->sram)), UnsupportedFunctionality, "atomic: dst_addr=0x%llx", dst_addr);
        TTSIM_VERIFY((src_tile_type == 'T') || (src_tile_type == 'E'), UndefinedBehavior, "atomic: src_tile_type=%c", src_tile_type);

        uint32_t noc_at_data = p_tile->noc_at_data[noc_instance][cmd_buf];
        // A posted atomic gets no response, so its old value never comes back to dst_addr
        bool posted = !bits<4,4>(noc_ctrl);
        uint32_t old_data;
        tile_rd_bytes(src_coordinate, src_addr, &old_data, 4);
        uint32_t data = old_data + noc_at_data;
        tile_wr_bytes(src_coordinate, src_addr, &data, 4);
        if (!posted) {
            mem_wr<uint32_t>(&p_tile->sram[dst_addr], old_data);
        }

        if (bits<4,4>(noc_ctrl)) { // nonposted
            p_tile->niu_mst_atomic_resp_received[noc_instance]++;
        } else {
            p_tile->niu_mst_posted_atomic_sent[noc_instance]++;
        }
    } else if (bits<3,3>(noc_ctrl)) { // inline write -- src is the remote tile, dst is the current tile
        TTSIM_VERIFY((src_tile_type == 'T') || (src_tile_type == 'E'), UnsupportedFunctionality, "inline write: src_tile_type=%c", src_tile_type);
        TTSIM_VERIFY(dst_tile_type == tile_type, UnsupportedFunctionality, "inline write: dst_tile_type=%c", dst_tile_type);
        TTSIM_VERIFY(dst_tile_id == tile_id, UnsupportedFunctionality, "inline write: dst_tile_id=0x%x", dst_tile_id); // must be from current tile
        if (src_addr >= RISCV_LOCAL_MEM_BASE) { // inline data -> MMIO
            // noc_at_len_be is ignored for inline MMIO writes, and a 4B write is always performed
            TTSIM_VERIFY(!(src_addr & 3), UndefinedBehavior, "inline write: misaligned src_addr=0x%llx", src_addr);
        } else { // inline data -> L1
#if TT_ARCH_VERSION == 1
            TTSIM_ERROR(UndefinedBehavior, "inline write to an L1 address is unsafe on Blackhole");
#else
            TTSIM_VERIFY(noc_at_len_be, UnsupportedFunctionality, "inline write: noc_at_len_be=0x%x", noc_at_len_be);
            uint32_t shift = __builtin_ctz(noc_at_len_be);
            uint32_t be = noc_at_len_be >> shift;
            // Only support aligned 4B writes for now
            TTSIM_VERIFY(!(shift & 3) && (be == 15), UnsupportedFunctionality, "inline write: noc_at_len_be=0x%x", noc_at_len_be);
            TTSIM_VERIFY((src_addr & 15) == (shift & 15), UnsupportedFunctionality, "inline write: src_addr=0x%llx shift=%d", src_addr, shift);
            if (src_tile_type == 'T') {
                TTSIM_VERIFY(in_bounds(src_addr, 4, TENSIX_SRAM_SIZE), UnsupportedFunctionality, "inline write: src_addr=0x%llx", src_addr);
            } else {
                TTSIM_VERIFY(in_bounds(src_addr, 4, ETH_SRAM_SIZE), UnsupportedFunctionality, "inline write: src_addr=0x%llx", src_addr);
            }
#endif
        }
        uint32_t noc_at_data = p_tile->noc_at_data[noc_instance][cmd_buf];
        tile_wr_bytes(src_coordinate, src_addr, &noc_at_data, sizeof(noc_at_data));
        if (bits<4,4>(noc_ctrl)) { // nonposted
            p_tile->niu_mst_wr_ack_received[noc_instance]++;
            p_tile->niu_mst_nonposted_wr_req_sent[noc_instance]++;
        } else {
            p_tile->niu_mst_posted_wr_req_sent[noc_instance]++;
        }
    } else if (bits<1,1>(noc_ctrl)) { // write -- either L1 -> L1 or L1 -> DRAM, alignment is the same for both cases
        TTSIM_VERIFY((noc_at_len_be >= 1) && (noc_at_len_be <= NOC_MAX_PACKET_SIZE), UnsupportedFunctionality, "write: noc_at_len_be=%d", noc_at_len_be);
        TTSIM_VERIFY(src_tile_type == tile_type, UnsupportedFunctionality, "write: src_tile_type=%c", src_tile_type);
        TTSIM_VERIFY(src_tile_id == tile_id, UnsupportedFunctionality, "write: src_tile_id=0x%x", src_tile_id); // write must be from current tile
        TTSIM_VERIFY(in_bounds(src_addr, noc_at_len_be, sizeof(p_tile->sram)), UnsupportedFunctionality, "write: src_addr=0x%llx", src_addr);
        TTSIM_ASSERT((dst_tile_type == 'D') || (dst_tile_type == 'T') || (dst_tile_type == 'E') || (dst_tile_type == 'P') || (dst_tile_type == 'A'),
            "write: dst_tile_type=%c", dst_tile_type);
        TTSIM_VERIFY((src_addr & 15) == (dst_addr & 15), UndefinedBehavior, "write: alignment of src_addr=0x%llx and dst_addr=0x%llx does not match",
            src_addr, dst_addr);
        if ((dst_tile_type == tile_type) && (dst_tile_id == tile_id)) {
            noc_check_self_overlap(src_addr, dst_addr, noc_at_len_be);
        }
#if TT_ARCH_VERSION == 1
        if (dst_tile_type == 'D') {
            noc_check_dram_request(noc_instance, noc_ctrl, dst_coordinate, dst_tile_id);
        }
#endif
        tile_wr_bytes(dst_coordinate, dst_addr, &p_tile->sram[src_addr], noc_at_len_be);
        if (bits<4,4>(noc_ctrl)) { // nonposted
            p_tile->niu_mst_wr_ack_received[noc_instance]++;
            p_tile->niu_mst_nonposted_wr_req_sent[noc_instance]++;
        } else {
            p_tile->niu_mst_posted_wr_req_sent[noc_instance]++;
        }
    } else { // read
#if TT_ARCH_VERSION == 1
        // A Tensix tile's NIU answers a zero-length read to a 64B-aligned dst_addr with data flits that never end:
        // the initiator's L1 is overwritten from dst_addr upward and that NIU takes no other read, until reset.
        TTSIM_VERIFY((noc_at_len_be != 0) || (src_tile_type != 'T') || (dst_addr & 63), UndefinedBehavior,
            "read: noc_at_len_be=0 with a 64B-aligned dst_addr=0x%llx never completes", dst_addr);
#endif
        TTSIM_VERIFY((noc_at_len_be >= 1) && (noc_at_len_be <= NOC_MAX_PACKET_SIZE), UnsupportedFunctionality, "read: noc_at_len_be=%d", noc_at_len_be);
        TTSIM_VERIFY(dst_tile_type == tile_type, UnsupportedFunctionality, "read: dst_tile_type=%c", dst_tile_type);
        TTSIM_VERIFY(dst_tile_id == tile_id, UnsupportedFunctionality, "read: dst_tile_id=0x%x", dst_tile_id); // read must be to current tile
        TTSIM_VERIFY(in_bounds(dst_addr, noc_at_len_be, sizeof(p_tile->sram)), UnsupportedFunctionality, "read: dst_addr=0x%llx", dst_addr);
        TTSIM_ASSERT((src_tile_type == 'D') || (src_tile_type == 'T') || (src_tile_type == 'E') || (src_tile_type == 'P') || (src_tile_type == 'A'),
            "read: src_tile_type=%c", src_tile_type);
        if (src_tile_type == 'D') { // DRAM -> L1
#if TT_ARCH_VERSION == 1
            TTSIM_VERIFY((src_addr & 63) == (dst_addr & 63), UndefinedBehavior, "read: alignment of src_addr=0x%llx and dst_addr=0x%llx does not match",
                src_addr, dst_addr);
            noc_check_dram_request(noc_instance, noc_ctrl, src_coordinate, src_tile_id);
#else
            TTSIM_VERIFY((src_addr & 31) == (dst_addr & 31), UndefinedBehavior, "read: alignment of src_addr=0x%llx and dst_addr=0x%llx does not match",
                src_addr, dst_addr);
#endif
        } else if ((src_addr >= RISCV_LOCAL_MEM_BASE) && (src_tile_type != 'P')) { // MMIO -> L1
            TTSIM_VERIFY((noc_at_len_be <= (4 - (dst_addr & 3))), UndefinedBehavior, "read: noc_at_len_be=%d crosses a 4B boundary", noc_at_len_be);
            TTSIM_VERIFY((src_addr & 3) == (dst_addr & 3), UndefinedBehavior, "read: misaligned src_addr=0x%llx or dst_addr=0x%llx", src_addr, dst_addr);
        } else if (src_tile_type != 'P') { // L1 -> L1
            TTSIM_VERIFY((src_addr & 15) == (dst_addr & 15), UndefinedBehavior, "read: alignment of src_addr=0x%llx and dst_addr=0x%llx does not match",
                src_addr, dst_addr);
            if ((src_tile_type == tile_type) && (src_tile_id == tile_id)) {
                noc_check_self_overlap(src_addr, dst_addr, noc_at_len_be);
            }
        }
        tile_rd_bytes(src_coordinate, src_addr, &p_tile->sram[dst_addr], noc_at_len_be);
        p_tile->niu_mst_rd_resp_received[noc_instance]++;
    }
}

template<char tile_type>
static void noc_regs_wr32(uint32_t tile_id, uint32_t noc_instance, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    auto *p_tile = get_tile<tile_type>(tile_id);
#if TT_ARCH_VERSION == 0
    uint32_t cmd_buf = offset / 0x400;
#else
    uint32_t cmd_buf = offset / 0x800;
#endif
    NOC_REGS_SWITCH(offset) {
        NOC_REGS_NOC_TARG_ADDR_LO_CASES()
            p_tile->noc_targ_addr_lo[noc_instance][cmd_buf] = data;
            break;
        NOC_REGS_NOC_TARG_ADDR_MID_CASES()
            TTSIM_VERIFY(!(data & ~NOC_REGS_NOC_TARG_ADDR_MID_WRITE_MASK), NonContractualBehavior,
                "noc_targ_addr_mid=0x%x: the NIU keeps only 0x%08x", data, NOC_REGS_NOC_TARG_ADDR_MID_WRITE_MASK);
            p_tile->noc_targ_addr_mid[noc_instance][cmd_buf] = data;
            break;
#if TT_ARCH_VERSION >= 1
        NOC_REGS_NOC_TARG_ADDR_HI_CASES()
            TTSIM_VERIFY(!(data & ~NOC_REGS_NOC_TARG_ADDR_HI_WRITE_MASK), NonContractualBehavior,
                "noc_targ_addr_hi=0x%x: the NIU keeps only 0x%08x", data, NOC_REGS_NOC_TARG_ADDR_HI_WRITE_MASK);
            p_tile->noc_targ_addr_hi[noc_instance][cmd_buf] = data;
            break;
#endif
        NOC_REGS_NOC_RET_ADDR_LO_CASES()
            p_tile->noc_ret_addr_lo[noc_instance][cmd_buf] = data;
            break;
        NOC_REGS_NOC_RET_ADDR_MID_CASES()
            TTSIM_VERIFY(!(data & ~NOC_REGS_NOC_RET_ADDR_MID_WRITE_MASK), NonContractualBehavior,
                "noc_ret_addr_mid=0x%x: the NIU keeps only 0x%08x", data, NOC_REGS_NOC_RET_ADDR_MID_WRITE_MASK);
            p_tile->noc_ret_addr_mid[noc_instance][cmd_buf] = data;
            break;
#if TT_ARCH_VERSION >= 1
        NOC_REGS_NOC_RET_ADDR_HI_CASES()
            TTSIM_VERIFY(!(data & ~NOC_REGS_NOC_RET_ADDR_HI_WRITE_MASK), NonContractualBehavior,
                "noc_ret_addr_hi=0x%x: the NIU keeps only 0x%08x", data, NOC_REGS_NOC_RET_ADDR_HI_WRITE_MASK);
            p_tile->noc_ret_addr_hi[noc_instance][cmd_buf] = data;
            break;
#endif
        NOC_REGS_NOC_PACKET_TAG_CASES()
            // Only support having packet id set in the packet tag
            TTSIM_VERIFY(!(data & ~(0xF << 10)), UnsupportedFunctionality, "noc_packet_tag=0x%x", data);
            p_tile->noc_packet_tag[noc_instance][cmd_buf] = data;
            break;
        NOC_REGS_NOC_CTRL_CASES()
            p_tile->noc_ctrl[noc_instance][cmd_buf] = data;
            break;
        NOC_REGS_NOC_AT_LEN_BE_CASES()
            p_tile->noc_at_len_be[noc_instance][cmd_buf] = data;
            break;
        NOC_REGS_NOC_AT_DATA_CASES()
            p_tile->noc_at_data[noc_instance][cmd_buf] = data;
            break;
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_BRCST_EXCLUDE_CASES()
            TTSIM_VERIFY(!data, UnsupportedFunctionality, "noc_brcst_exclude=0x%x", data);
            break;
#endif
        NOC_REGS_NOC_CMD_CTRL_CASES()
            TTSIM_VERIFY(data == 1, UndefinedBehavior, "noc_cmd_ctrl[%d] data=0x%x", cmd_buf, data);
#if (TT_ARCH_VERSION == 1)
            // With the FIFOs on, a request into a full FIFO is discarded. Requests complete when issued here, so check
            // what software knows instead: no more requests than the last CMD_BUF_AVAIL read showed room for
            // (NOC_CMD_CTRL reads idle while requests still wait in the FIFO, so polling it doesn't count). ttsim-perf
            // checks the FIFO it models.
            if (p_tile->base.niu_cfg_0[noc_instance] & NIU_CFG_0_CMD_BUFFER_FIFO_EN) {
                TTSIM_VERIFY(p_tile->noc_fifo_room[noc_instance][cmd_buf], UndefinedBehavior,
                    "NOC_CMD_CTRL with command buffer %d's FIFO possibly full: more requests than the last CMD_BUF_AVAIL read showed room for",
                    cmd_buf);
                p_tile->noc_fifo_room[noc_instance][cmd_buf]--;
            }
#endif
            if constexpr (tile_type == 'E') {
                eth_set_busy(p_tile);
            }
            noc_cmd_ctrl<tile_type>(tile_id, noc_instance, cmd_buf);
            break;
        NOC_REGS_NOC_CLEAR_OUTSTANDING_REQ_CNT_CASES()
            // Only support clearing all the transaction ids
            TTSIM_VERIFY(data, UnsupportedFunctionality, "no-op mask: noc_clear_outstanding_req_cnt=0x%x", data);
            TTSIM_VERIFY(data == ((1 << NUM_NOC_TRANSACTION_IDS) - 1), UnsupportedFunctionality, "noc_clear_outstanding_req_cnt=0x%x", data);
            for (uint32_t i = 0; i < NUM_NOC_TRANSACTION_IDS; i++) {
                p_tile->niu_mst_reqs_outstanding[noc_instance][i] = 0;
            }
            break;
        NOC_REGS_NIU_CFG_0_CASES()
#if (TT_ARCH_VERSION == 1)
            // FIFOs coming on are empty: ttsim leaves no entries behind with them off
            if (data & ~p_tile->base.niu_cfg_0[noc_instance] & NIU_CFG_0_CMD_BUFFER_FIFO_EN) {
                for (uint32_t buf = 0; buf < NUM_NOC_CMD_BUFS; buf++) {
                    p_tile->noc_fifo_room[noc_instance][buf] = 16;
                }
            }
#endif
            p_tile->base.niu_cfg_0[noc_instance] = data;
            break;
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_1_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_2_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_3_CASES()
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_4_CASES()
        NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_5_CASES()
#endif
            p_tile->base.noc_translation_x[noc_instance][(offset - NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0) / 4] = data;
            break;
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_1_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_2_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_3_CASES()
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_4_CASES()
        NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_5_CASES()
#endif
            p_tile->base.noc_translation_y[noc_instance][(offset - NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0) / 4] = data;
            break;
        NOC_REGS_NOC_ID_LOGICAL_CASES() p_tile->base.noc_id_logical[noc_instance] = data; break;
#if TT_ARCH_VERSION == 1
        NOC_REGS_NOC_ID_TRANSLATE_COL_MASK_CASES() p_tile->base.noc_id_translate_col_mask[noc_instance] = data; break;
        NOC_REGS_NOC_ID_TRANSLATE_ROW_MASK_CASES() p_tile->base.noc_id_translate_row_mask[noc_instance] = data; break;
#endif
        NOC_REGS_ROUTER_CFG_0_CASES() p_tile->base.router_cfg_0[noc_instance] = data; break;
        NOC_REGS_ROUTER_CFG_1_CASES()
            TTSIM_VERIFY((data & NONTENSIX_COL_MASK) == NONTENSIX_COL_MASK, UndefinedBehavior, "router_cfg_1=0x%x", data); // cannot clear non-tensix cols
            p_tile->base.router_cfg_1[noc_instance] = data;
            break;
        NOC_REGS_ROUTER_CFG_2_CASES() p_tile->base.router_cfg_2[noc_instance] = data; break;
        NOC_REGS_ROUTER_CFG_3_CASES()
            TTSIM_VERIFY((data & NONTENSIX_ROW_MASK) == NONTENSIX_ROW_MASK, UndefinedBehavior, "router_cfg_3=0x%x", data); // cannot clear non-tensix rows
            p_tile->base.router_cfg_3[noc_instance] = data;
            break;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

template<char tile_type>
static uint32_t noc_overlay_rd32(uint32_t tile_id, uint32_t offset) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    auto *p_tile = get_tile<tile_type>(tile_id);
    uint32_t stream = offset / 0x1000;
    TTSIM_VERIFY(stream < std::size(p_tile->overlay_stream_remote_src), UndefinedBehavior, "stream=%d", stream);
    offset &= 0xFFF; // offset within stream
    switch (offset) {
        case NOC_OVERLAY_STREAM_REMOTE_SRC: return p_tile->overlay_stream_remote_src[stream];
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_START: return p_tile->overlay_stream_remote_dest_buf_start[stream];
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SIZE: return p_tile->overlay_stream_remote_dest_buf_size[stream];
        case NOC_OVERLAY_STREAM_PERF_CONFIG:
            TTSIM_VERIFY(!stream, UnsupportedFunctionality, "perf_config: stream=%d", stream);
            return p_tile->overlay_stream_perf_config;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE: return p_tile->overlay_stream_remote_dest_buf_space_available[stream];
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

template<char tile_type>
static void noc_overlay_wr32(uint32_t tile_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    auto *p_tile = get_tile<tile_type>(tile_id);
    uint32_t stream = offset / 0x1000;
    TTSIM_VERIFY(stream < std::size(p_tile->overlay_stream_remote_src), UndefinedBehavior, "stream=%d", stream);
    offset &= 0xFFF; // offset within stream
    switch (offset) {
        case NOC_OVERLAY_STREAM_REMOTE_SRC:
            TTSIM_VERIFY(data <= 0xFFFFFF, UnsupportedFunctionality, "stream_remote_src: data=0x%x", data);
            p_tile->overlay_stream_remote_src[stream] = data;
            break;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_START:
            p_tile->overlay_stream_remote_dest_buf_start[stream] = data & 0x1FFFF;
            break;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SIZE:
            p_tile->overlay_stream_remote_dest_buf_size[stream] = data & 0x1FFFF;
            p_tile->overlay_stream_remote_dest_buf_space_available[stream] = data & 0x1FFFF;
            break;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE:
            TTSIM_VERIFY(!(data & 0x3F), UnsupportedFunctionality, "stream_remote_dest_buf_space_available_update: data=0x%x", data);
            data = (p_tile->overlay_stream_remote_dest_buf_space_available[stream] + (data >> 6)) & 0x1FFFF;
            p_tile->overlay_stream_remote_dest_buf_space_available[stream] = data;
            break;
        case NOC_OVERLAY_STREAM_PERF_CONFIG:
            TTSIM_VERIFY(!stream, UnsupportedFunctionality, "perf_config: stream=%d", stream);
            TTSIM_VERIFY(!(data & 0xFFFFFFFE), UnsupportedFunctionality, "perf_config: data=0x%x", data);
            p_tile->overlay_stream_perf_config = data;
            break;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static inline std::pair<uint32_t, uint32_t> trisc_pipe(uint32_t riscv_id) {
    static_assert(RV32_ID_TRISC1 == RV32_ID_TRISC0 + 1);
    static_assert(RV32_ID_TRISC2 == RV32_ID_TRISC0 + 2);
    // Every caller's window is unmapped for the other RISCs and the NoC, where a load may never return
    TTSIM_VERIFY((riscv_id >= RV32_ID_TRISC0) && (riscv_id <= RV32_ID_TRISC2), UndefinedBehavior, "riscv_id=%d", riscv_id);
    return {0, riscv_id - RV32_ID_TRISC0};
}

static void tensix_mop_cfg_wr32(uint32_t tile_id, uint32_t riscv_id, uint32_t offset, uint32_t data) {
    TensixTile *p_tile = &g_t_tiles[tile_id];
    auto [tensix_id, pipe] = trisc_pipe(riscv_id);
    TTSIM_ASSERT(!(offset & 3), "misaligned offset=0x%x", offset);
    TENSIX_MOP_CFG_SWITCH(offset) {
        TENSIX_MOP_CFG_LOOP_CASES()
            // Not checked: on the hardware a store while one of this thread's MOPs is queued or expanding changes the
            // instructions that MOP has still to emit, and the loop counts of a MOP taken after it; ttsim copies the
            // configuration as it takes each MOP. Software waits on MOP sync first and uses that load's result: a later
            // store can pass a load whose result nothing uses
            p_tile->tensix[tensix_id].mop_cfg[pipe][TENSIX_MOP_CFG_LOOP_INDEX(offset)] = data;
            break;
        default:
            TTSIM_ERROR(UndefinedBehavior, "offset=0x%x", offset); // unmapped past the LOOP words
    }
}

static uint32_t tensix_regfile_rd32(uint32_t tile_id, uint32_t riscv_id, uint32_t offset) {
    TensixTile *p_tile = &g_t_tiles[tile_id];
    // BRISC's window holds all three threads' GPRs, thread t's at offset 0x100 * t. Nothing orders the read against a
    // Tensix instruction still in flight that writes the GPR: it returns the old value or the new one. Offsets 0x400
    // and up alias the offset with bits 11:10 clear (NonContractualBehavior); a slot with no thread hangs BRISC.
    if (riscv_id == RV32_ID_BRISC) {
        TTSIM_VERIFY((offset & 0x3FF) < 0x300, UndefinedBehavior, "offset=0x%x", offset);
        TTSIM_VERIFY(offset < 0x400, UnsupportedFunctionality, "BRISC GPR alias, offset=0x%x", offset);
        riscv_id = RV32_ID_TRISC0 + (offset >> 8);
        offset &= 0xFF;
    } else {
        // A TRISC's window holds its own thread's GPRs; offsets 0x100 and up alias the offset with bits 11:8 clear
        // (NonContractualBehavior)
        TTSIM_VERIFY(offset < 0x100, UnsupportedFunctionality, "TRISC GPR alias, offset=0x%x", offset);
    }
    auto [tensix_id, pipe] = trisc_pipe(riscv_id);
    TTSIM_ASSERT(!(offset & 3), "misaligned offset=0x%x", offset);
    TENSIX_REGFILE_SWITCH(offset) {
        TENSIX_REGFILE_GPR_CASES()
            return p_tile->tensix[tensix_id].dma_regs[pipe][TENSIX_REGFILE_GPR_INDEX(offset)];
        default:
            TTSIM_ERROR(UndefinedBehavior, "offset=0x%x", offset);
    }
}

static void tensix_regfile_wr32(uint32_t tile_id, uint32_t riscv_id, uint32_t offset, uint32_t data) {
    TensixTile *p_tile = &g_t_tiles[tile_id];
    // BRISC's window also holds threads 1 and 2's GPRs (address bits 9:8 pick the thread); its writes there are legal,
    // not modeled. Offsets 0x400 and up alias as for reads.
    if (riscv_id == RV32_ID_BRISC) {
        TTSIM_VERIFY((offset & 0x3FF) < 0x300, UndefinedBehavior, "offset=0x%x", offset);
        TTSIM_VERIFY(offset < 0x400, UnsupportedFunctionality, "BRISC GPR alias, offset=0x%x", offset);
        TTSIM_VERIFY(offset < 0x100, UnsupportedFunctionality, "BRISC write to thread %d GPRs, offset=0x%x", offset >> 8,
            offset);
    } else {
        TTSIM_VERIFY(offset < 0x100, UnsupportedFunctionality, "TRISC GPR alias, offset=0x%x", offset);
    }
    riscv_id = (riscv_id == RV32_ID_BRISC) ? RV32_ID_TRISC0 : riscv_id;
    auto [tensix_id, pipe] = trisc_pipe(riscv_id);
    TTSIM_ASSERT(!(offset & 3), "misaligned offset=0x%x", offset);
    TENSIX_REGFILE_SWITCH(offset) {
        TENSIX_REGFILE_GPR_CASES()
            p_tile->tensix[tensix_id].dma_regs[pipe][TENSIX_REGFILE_GPR_INDEX(offset)] = data;
            break;
        default:
            TTSIM_ERROR(UndefinedBehavior, "offset=0x%x", offset);
    }
}

// The store stalls while the thread cannot accept another instruction, as a TTI does
[[nodiscard]] static bool tensix_inst_wr32(uint32_t tile_id, uint32_t riscv_id, uint32_t pipe_aperture, uint32_t offset,
                                           uint32_t data) {
    TTSIM_VERIFY(!offset, UnsupportedFunctionality, "offset=0x%x", offset);
    TensixTile *p_tile = &g_t_tiles[tile_id];
    if (riscv_id == RV32_ID_BRISC) {
        if (!tensix_can_push_inst(&p_tile->tensix[0], pipe_aperture, true)) {
            return false;
        }
        tensix_push_inst(&p_tile->tensix[0], pipe_aperture, data, true); // bypasses MOP expander
        return true;
    }
    TTSIM_VERIFY(!pipe_aperture, UnsupportedFunctionality, "TENSIX_INST%d aperture only mapped for brisc", pipe_aperture);
    auto [tensix_id, pipe] = trisc_pipe(riscv_id);
    if (!tensix_can_push_inst(&p_tile->tensix[tensix_id], pipe, false)) {
        return false;
    }
    tensix_push_inst(&p_tile->tensix[tensix_id], pipe, data, false);
    return true;
}

static std::pair<bool, uint32_t> tensix_pc_buf_rd32(uint32_t tile_id, uint32_t riscv_id, uint32_t offset) {
    TTSIM_VERIFY(riscv_id != RV32_ID_BRISC, UnimplementedFunctionality, "BRISC side of the PC buffer");
    auto [tensix_id, pipe] = trisc_pipe(riscv_id);
    TensixTile *p_tile = &g_t_tiles[tile_id];
    TTSIM_ASSERT(!(offset & 3), "misaligned offset=0x%x", offset);
    TENSIX_PC_BUF_SWITCH(offset) {
        TENSIX_PC_BUF_PC_CASES()
            // Retrying the read changes nothing, so stop stepping the core, unless it was put into reset earlier in
            // this clock
            if ((p_tile->rv32_cores_active >> riscv_id) & 1) {
                p_tile->rv32_cores_active &= ~(1 << riscv_id);
                p_tile->rv32_cores_parked |= 1 << riscv_id;
            }
            return {false, 0}; // stall until a PC is pushed, i.e. forever, as pushes are unimplemented
        TENSIX_PC_BUF_TENSIX_SYNC_CASES()
            // Not checked: while this load waits, the hardware still takes the RISC's next load from the PC buffer.
            // A semaphore load then ends this one at once, before the thread is idle, with the semaphore's value, and
            // gets this load's answer later; another done-check load hangs the RISC. A PC buffer load within two
            // (Wormhole) or six (Blackhole) instructions after this one gets there, unless one of those instructions
            // uses this load's value
            if (!tensix_thread_idle(&p_tile->tensix[tensix_id], pipe)) {
                return {false, 0}; // stall until previously issued Tensix instructions from this thread have finished
            }
#if TT_ARCH_VERSION == 0
            // An idle thread's STALLWAIT on its own units has been released, though a SEMWAIT may still be latched
            // Not checked: one whose condition on shared state (C8..C12) is never met holds the thread forever, where
            // a SEMWAIT after this load replaces it unless that STALLWAIT's block mask has B1
            if (!p_tile->tensix[tensix_id].wait_sems[pipe]) {
                p_tile->tensix[tensix_id].wait_block[pipe] = 0;
            }
#endif
            return {true, 0};
        TENSIX_PC_BUF_MOP_SYNC_CASES()
            return {tensix_mop_expander_idle(&p_tile->tensix[tensix_id], pipe), 0}; // stall until done expanding MOPs
        TENSIX_PC_BUF_SEMAPHORE_CASES() {
            // Not checked: a semaphore load right after another one, with no instruction between them, can be lost and
            // hang the TRISC (on Blackhole always, otherwise at three of the four positions of the pair in a 16-byte
            // block)
            uint32_t sem_index = TENSIX_PC_BUF_SEMAPHORE_INDEX(offset);
            TTSIM_ASSERT(sem_index < std::size(p_tile->tensix[tensix_id].sem));
            return {true, p_tile->tensix[tensix_id].sem[sem_index]};
        }
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static bool tensix_pc_buf_wr32(uint32_t tile_id, uint32_t riscv_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(riscv_id != RV32_ID_BRISC, UnimplementedFunctionality, "BRISC side of the PC buffer");
    auto [tensix_id, pipe] = trisc_pipe(riscv_id);
    TensixTile *p_tile = &g_t_tiles[tile_id];
    TTSIM_ASSERT(!(offset & 3), "misaligned offset=0x%x", offset);
    TENSIX_PC_BUF_SWITCH(offset) {
        TENSIX_PC_BUF_TENSIX_SYNC_CASES() break;
        TENSIX_PC_BUF_MOP_SYNC_CASES() break;
        TENSIX_PC_BUF_SEMAPHORE_CASES() {
            uint32_t sem_index = TENSIX_PC_BUF_SEMAPHORE_INDEX(offset);
            TTSIM_ASSERT(sem_index < std::size(p_tile->tensix[tensix_id].sem));
            TensixState *p_tensix = &p_tile->tensix[tensix_id];
            if (data == 1) {
                TTSIM_VERIFY(p_tensix->sem[sem_index], NonContractualBehavior, "sem%d underflow", sem_index);
                p_tensix->sem[sem_index]--;
            } else {
                TTSIM_VERIFY(!data, UnsupportedFunctionality, "sem%d: data=0x%x", sem_index, data);
                TTSIM_VERIFY(p_tensix->sem[sem_index] < p_tensix->sem_max[sem_index], NonContractualBehavior,
                    "sem%d overflow: sem=%d sem_max=%d", sem_index, p_tensix->sem[sem_index], p_tensix->sem_max[sem_index]);
                p_tensix->sem[sem_index]++;
            }
            break;
        }
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
    return true;
}

// XXX only provides one message per writer and reader, where the hardware queues them in a pool per writer; SW that
// queues a second message for a reader before the first is read stalls here where the hardware would not
// XXX we don't implement the query whether the mailbox has data in it
static std::pair<TensixState *, uint32_t> tensix_mailbox_party(uint32_t tile_id, uint32_t riscv_id) {
    TTSIM_VERIFY(riscv_id < 4, UndefinedBehavior, "riscv_id=%d", riscv_id); // note that NCRISC cannot use the mailboxes
    return {&g_t_tiles[tile_id].tensix[0], riscv_id};
}

static std::pair<bool, uint32_t> tensix_mailbox_rd32(uint32_t tile_id, uint32_t riscv_id, uint32_t instance, uint32_t offset) {
    TTSIM_VERIFY(!offset, UnsupportedFunctionality, "offset=0x%x", offset);
    auto [p_tensix, reader] = tensix_mailbox_party(tile_id, riscv_id);
    // The hardware forgets a read waiting at a writer held in soft reset, and the reader hangs
    TTSIM_VERIFY(p_tensix->mailbox_has_data[instance][reader] || ttsim_rv32_get_core_active('T', tile_id, instance),
        UndefinedBehavior, "mailbox %u to %u: read while the writer is in soft reset", instance, reader);
    if (!p_tensix->mailbox_has_data[instance][reader]) {
        return {false, 0};
    }
    p_tensix->mailbox_has_data[instance][reader] = false;
    return {true, p_tensix->mailbox_data[instance][reader]};
}

static bool tensix_mailbox_wr32(uint32_t tile_id, uint32_t riscv_id, uint32_t instance, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!offset, UnsupportedFunctionality, "offset=0x%x", offset);
    auto [p_tensix, writer] = tensix_mailbox_party(tile_id, riscv_id);
    if (p_tensix->mailbox_has_data[writer][instance]) {
        return false;
    }
    p_tensix->mailbox_has_data[writer][instance] = true;
    p_tensix->mailbox_data[writer][instance] = data;
    return true;
}

static uint32_t eth_txq_regs_rd32(uint32_t tile_id, uint32_t offset) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    EthTile *p_tile = &g_e_tiles[tile_id];
    uint32_t queue_id = offset / 0x1000;
    offset &= 0xFFF;
    TTSIM_VERIFY(queue_id < ETH_NUM_TX_RX_QUEUES, UndefinedBehavior, "queue_id=%d", queue_id);
    switch (offset) {
        case ETH_TXQ_CONTROL: return p_tile->eth_txq_control[queue_id];
        case ETH_TXQ_CMD: return p_tile->eth_txq_cmd[queue_id];
#if TT_ARCH_VERSION == 1
        case ETH_TXQ_STATUS: return p_tile->eth_txq_status[queue_id];
        case ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT: return p_tile->eth_txq_local_seq_update_timeout[queue_id];
#endif
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static void eth_txq_regs_wr32(uint32_t tile_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    EthTile *p_tile = &g_e_tiles[tile_id];
    uint32_t queue_id = offset / 0x1000;
    offset &= 0xFFF;
    TTSIM_VERIFY(queue_id < ETH_NUM_TX_RX_QUEUES, UndefinedBehavior, "queue_id=%d", queue_id);
    switch (offset) {
#if TT_ARCH_VERSION == 1
        case ETH_TXQ_CONTROL:
            TTSIM_VERIFY(data == 1, UnsupportedFunctionality, "eth_txq_control=0x%x", data);
            p_tile->eth_txq_control[queue_id] = data;
            break;
#endif
        case ETH_TXQ_CMD:
            eth_set_busy(p_tile);
#if TT_ARCH_VERSION == 0
            TTSIM_ASSERT(!p_tile->eth_txq_cmd[queue_id], "eth_txq_cmd=0x%x", p_tile->eth_txq_cmd[queue_id]);
            TTSIM_VERIFY(p_tile->erisc_mac_0 == 0x30000001, UnsupportedFunctionality, "ERISC_MAC_0=0x%x", p_tile->erisc_mac_0);
            TTSIM_VERIFY(p_tile->erisc_mac_1 == 7, UnsupportedFunctionality, "ERISC_MAC_1=0x%x", p_tile->erisc_mac_1);
#else
            TTSIM_ASSERT(!p_tile->eth_txq_status[queue_id], "eth_txq_status=0x%x", p_tile->eth_txq_status[queue_id]);
#endif
            if (data == 2) {
                uint32_t start_addr = p_tile->eth_txq_transfer_start_addr[queue_id];
                uint32_t size_bytes = p_tile->eth_txq_transfer_size_bytes[queue_id];
                uint32_t dest_addr = p_tile->eth_txq_dest_addr[queue_id];
                TTSIM_VERIFY(!(start_addr & 15), UndefinedBehavior, "eth_txq_transfer_start_addr=0x%x", start_addr);
                TTSIM_VERIFY(!(size_bytes & 15), UndefinedBehavior, "eth_txq_transfer_size_bytes=0x%x", size_bytes);
                TTSIM_VERIFY(!(dest_addr & 15), UndefinedBehavior, "eth_txq_dest_addr=0x%x", dest_addr);
                uint32_t remote_chip_id = 0;
                uint32_t remote_tile_id = 0;
                TTSIM_VERIFY(eth_peer(tile_id, &remote_chip_id, &remote_tile_id), UnimplementedFunctionality,
                    "eth_txq_cmd=0x%x tile_id=%d", data, tile_id);
                TTSIM_VERIFY(in_bounds(start_addr, size_bytes, ETH_SRAM_SIZE), UndefinedBehavior,
                    "eth_txq_transfer_start_addr=0x%x eth_txq_transfer_size_bytes=0x%x", start_addr, size_bytes);
                TTSIM_VERIFY(in_bounds(dest_addr, size_bytes, ETH_SRAM_SIZE), UndefinedBehavior,
                    "eth_txq_dest_addr=0x%x eth_txq_transfer_size_bytes=0x%x", dest_addr, size_bytes);
                // eth_send_packet (ETH_TXQ_CMD_START_DATA): copy local L1 to the peer eth tile's L1. The source is read
                // here, at the command. Blackhole reads it as each packet is sent, which can be well after CMD_ONGOING
                // clears (behind earlier packets on the queue), and again for a resend, so a sender that rewrites the
                // source before the receiver has acknowledged the data sends the new bytes there, never here.
                uint32_t saved_chip_id = g_current_chip_id;
                ttsim_select_chip(remote_chip_id);
                eth_set_busy(&g_e_tiles[remote_tile_id]);
                memcpy(&g_e_tiles[remote_tile_id].sram[dest_addr], &p_tile->sram[start_addr], size_bytes);
                ttsim_select_chip(saved_chip_id);
                p_tile->eth_txq_cmd[queue_id] = 0;
            } else if (data == 4) {
#if TT_ARCH_VERSION == 0
                TTSIM_VERIFY(queue_id != 1, UnimplementedFunctionality, "queue_id=%d", queue_id);
#else
                TTSIM_VERIFY(queue_id != 2, UnimplementedFunctionality, "queue_id=%d", queue_id);
#endif
                TTSIM_VERIFY(!(p_tile->eth_txq_dest_addr[queue_id] & 3), UndefinedBehavior, "eth_txq_dest_addr=0x%x", p_tile->eth_txq_dest_addr[queue_id]);
                uint32_t remote_chip_id = 0;
                uint32_t remote_tile_id = 0;
                TTSIM_VERIFY(eth_peer(tile_id, &remote_chip_id, &remote_tile_id), UnimplementedFunctionality,
                    "eth_txq_cmd=0x%x tile_id=%d", data, tile_id);
                // eth_write_remote_reg (ETH_TXQ_CMD_START_REG): 32-bit MMIO write to the peer eth tile
                uint32_t saved_chip_id = g_current_chip_id;
                uint32_t dest_addr = p_tile->eth_txq_dest_addr[queue_id];
                TTSIM_VERIFY((dest_addr >= NOC_OVERLAY_BASE) && (dest_addr <= NOC_OVERLAY_LIMIT), UnsupportedFunctionality,
                    "remote register write: eth_txq_dest_addr=0x%x is not an overlay stream register", dest_addr);
                uint32_t remote_reg_data = p_tile->eth_txq_remote_reg_data[queue_id];
                ttsim_select_chip(remote_chip_id);
                uint32_t coord = tile_to_coord('E', remote_tile_id);
                tile_wr_bytes(coord, dest_addr, &remote_reg_data, sizeof(remote_reg_data));
                ttsim_select_chip(saved_chip_id);
                p_tile->eth_txq_cmd[queue_id] = 0;
            } else {
                TTSIM_ERROR(UnsupportedFunctionality, "eth_txq_cmd=0x%x", data);
            }
            break;
        case ETH_TXQ_TRANSFER_START_ADDR:
            p_tile->eth_txq_transfer_start_addr[queue_id] = data;
            break;
        case ETH_TXQ_TRANSFER_SIZE_BYTES:
            p_tile->eth_txq_transfer_size_bytes[queue_id] = data;
            break;
        case ETH_TXQ_DEST_ADDR:
            p_tile->eth_txq_dest_addr[queue_id] = data;
            break;
        case ETH_TXQ_REMOTE_REG_DATA:
            p_tile->eth_txq_remote_reg_data[queue_id] = data;
            break;
        case ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD:
            break;
#if TT_ARCH_VERSION == 1
        case ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT: // the keepalive period; ttsim's links send no keepalives
            p_tile->eth_txq_local_seq_update_timeout[queue_id] = data;
            break;
        case ETH_TXQ_TXPKT_CFG_SEL_SW:
            TTSIM_VERIFY((data & 15) < ETH_NUM_TX_HEADER_TABLE_ENTRIES, UnsupportedFunctionality, "eth_txq_txpkt_cfg_sel_sw=0x%x", data);
            TTSIM_VERIFY(((data >> 4) & 15) < ETH_NUM_TX_HEADER_TABLE_ENTRIES, UnsupportedFunctionality, "eth_txq_txpkt_cfg_sel_sw=0x%x", data);
            TTSIM_VERIFY((data >> 8) < ETH_NUM_TX_HEADER_TABLE_ENTRIES, UnsupportedFunctionality, "eth_txq_txpkt_cfg_sel_sw=0x%x", data);
            break;
        case ETH_TXQ_TXPKT_CFG_SEL_HW:
            TTSIM_VERIFY(data < ETH_NUM_TX_HEADER_TABLE_ENTRIES, UnsupportedFunctionality, "eth_txq_txpkt_cfg_sel_hw=0x%x", data);
            break;
#endif
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

#if TT_ARCH_VERSION == 1
static void eth_txpkt_cfg_wr32(uint32_t tile_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    uint32_t header_entry = offset / 0x80;
    offset &= 0x7F;
    TTSIM_VERIFY(header_entry < ETH_NUM_TX_HEADER_TABLE_ENTRIES, UndefinedBehavior, "header_entry=%d", header_entry);
    switch (offset) {
        case ETH_TXPKT_CFG_MAC_DA_LO: break;
        case ETH_TXPKT_CFG_MAC_DA_HI:
            TTSIM_VERIFY(data <= 0xFFFF, UnsupportedFunctionality, "eth_txpkt_cfg_mac_da_hi=0x%x", data);
            break;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}
#endif

static uint32_t eth_rxq_regs_rd32(uint32_t tile_id, uint32_t offset) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    EthTile *p_tile = &g_e_tiles[tile_id];
    uint32_t queue_id = offset / 0x1000;
    offset &= 0xFFF;
    TTSIM_VERIFY(queue_id < ETH_NUM_TX_RX_QUEUES, UndefinedBehavior, "queue_id=%d", queue_id);
    switch (offset) {
        case ETH_RXQ_CONTROL: return p_tile->eth_rxq_control[queue_id];
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static void eth_rxq_regs_wr32(uint32_t tile_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    EthTile *p_tile = &g_e_tiles[tile_id];
    uint32_t queue_id = offset / 0x1000;
    offset &= 0xFFF;
    TTSIM_VERIFY(queue_id < ETH_NUM_TX_RX_QUEUES, UndefinedBehavior, "queue_id=%d", queue_id);
    switch (offset) {
        case ETH_RXQ_CONTROL:
            TTSIM_VERIFY(data == 2, UnsupportedFunctionality, "eth_rxq_control=0x%x", data);
            p_tile->eth_rxq_control[queue_id] = data;
            break;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static uint32_t eth_ctrl_regs_rd32(uint32_t tile_id, uint32_t offset) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    EthTile *p_tile = &g_e_tiles[tile_id];
    switch (offset) {
#if TT_ARCH_VERSION == 0
        case ETH_CTRL_REGS_ERISC_IRAM_LOAD: return p_tile->erisc_iram_load;
        case ETH_CTRL_REGS_IERISC_RESET_PC: return p_tile->ierisc_reset_pc;
#elif TT_ARCH_VERSION == 1
        case ETH_CTRL_REGS_MAC_RX_ADDR_ROUTING: return p_tile->eth_mac_rx_addr_routing;
        case ETH_CTRL_REGS_PCS_STATUS: return 1; // link is always trained/up
#endif
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static void eth_ctrl_regs_wr32(uint32_t tile_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    EthTile *p_tile = &g_e_tiles[tile_id];
    switch (offset) {
#if TT_ARCH_VERSION == 0
        case ETH_CTRL_REGS_ERISC_IRAM_LOAD:
            TTSIM_VERIFY(p_tile->erisc_mac_0 == 0x30000000, UnsupportedFunctionality, "ERISC_MAC_0=0x%x", p_tile->erisc_mac_0);
            TTSIM_VERIFY(p_tile->erisc_mac_1 == 6, UnsupportedFunctionality, "ERISC_MAC_1=0x%x", p_tile->erisc_mac_1);
            p_tile->erisc_iram_load = data; // Last bit gets set, then unset after copy is complete
            TTSIM_VERIFY(in_bounds(data, RV32_IRAM_SIZE / 16, sizeof(p_tile->sram) / 16), UnsupportedFunctionality, "invalid data=0x%x", data);
            memcpy(p_tile->erisc_iram, &p_tile->sram[data * 16], RV32_IRAM_SIZE);
            break;
        case ETH_CTRL_REGS_IERISC_RESET_PC: p_tile->ierisc_reset_pc = data; break;
#endif
#if TT_ARCH_VERSION == 1
        case ETH_CTRL_REGS_MAC_RX_ROUTING:
            TTSIM_VERIFY(!data, UnsupportedFunctionality, "mac_rx_routing=0x%x", data);
            break;
        case ETH_CTRL_REGS_MAC_RX_ADDR_ROUTING:
            p_tile->eth_mac_rx_addr_routing = data;
            break;
#endif
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

#if TT_ARCH_VERSION == 0
static void eth_mac_regs_wr32(uint32_t tile_id, uint32_t offset, uint32_t data) {
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    EthTile *p_tile = &g_e_tiles[tile_id];
    switch (offset) {
        case ETH_MAC_REGS_ERISC_MAC_0:
            TTSIM_VERIFY((data == 0x30000000) || (data == 0x30000001), UnsupportedFunctionality, "ERISC_MAC_0=0x%x", data);
            p_tile->erisc_mac_0 = data;
            break;
        case ETH_MAC_REGS_ERISC_MAC_1:
            TTSIM_VERIFY((data == 6) || (data == 7), UnsupportedFunctionality, "ERISC_MAC_1=0x%x", data);
            p_tile->erisc_mac_1 = data;
            break;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}
#endif

static std::pair<bool, uint32_t> t_tile_mmio_rd32(uint32_t tile_id, uint32_t riscv_id, uint64_t addr) {
    switch (addr) {
        case RISCV_TDMA_REGS_BASE ... RISCV_TDMA_REGS_LIMIT:
#if TT_ARCH_VERSION == 1
            // Only BRISC and the TRISCs reach these on BH: an access from NCRISC or the NoC never completes, and a NoC
            // one also stops the tile's own reads of its NIU registers
            TTSIM_VERIFY(riscv_id < 4, UndefinedBehavior, "TDMA-RISC registers from riscv_id=%d", riscv_id);
#endif
            return {true, riscv_tdma_regs_rd32(tile_id, addr - RISCV_TDMA_REGS_BASE)};
        case RISCV_DEBUG_REGS_BASE ... RISCV_DEBUG_REGS_LIMIT:
            return {true, riscv_debug_regs_rd32<'T'>(tile_id, 0, addr - RISCV_DEBUG_REGS_BASE)};
        case NOC0_REGS_BASE ... NOC0_REGS_LIMIT:
            return {true, noc_regs_rd32<'T'>(tile_id, 0, addr - NOC0_REGS_BASE)};
        case NOC1_REGS_BASE ... NOC1_REGS_LIMIT:
            return {true, noc_regs_rd32<'T'>(tile_id, 1, addr - NOC1_REGS_BASE)};
        case NOC_OVERLAY_BASE ... NOC_OVERLAY_LIMIT:
            return {true, noc_overlay_rd32<'T'>(tile_id, addr - NOC_OVERLAY_BASE)};
#if TT_ARCH_VERSION >= 1
        case TENSIX_DST_BASE ... TENSIX_DST_LIMIT: {
            auto [tensix_id, pipe] = trisc_pipe(riscv_id);
            return {true, tensix_dst_window_load(&g_t_tiles[tile_id].tensix[tensix_id], pipe, addr - TENSIX_DST_BASE, 4)};
        }
#endif
        case TENSIX_REGFILE_BASE ... TENSIX_REGFILE_LIMIT:
            return {true, tensix_regfile_rd32(tile_id, riscv_id, addr - TENSIX_REGFILE_BASE)};
        case TENSIX_PC_BUF_BASE ... TENSIX_PC_BUF_LIMIT:
            return tensix_pc_buf_rd32(tile_id, riscv_id, addr - TENSIX_PC_BUF_BASE);
        case TENSIX_MAILBOX0_BASE ... TENSIX_MAILBOX0_LIMIT:
            return tensix_mailbox_rd32(tile_id, riscv_id, 0, addr - TENSIX_MAILBOX0_BASE);
        case TENSIX_MAILBOX1_BASE ... TENSIX_MAILBOX1_LIMIT:
            return tensix_mailbox_rd32(tile_id, riscv_id, 1, addr - TENSIX_MAILBOX1_BASE);
        case TENSIX_MAILBOX2_BASE ... TENSIX_MAILBOX2_LIMIT:
            return tensix_mailbox_rd32(tile_id, riscv_id, 2, addr - TENSIX_MAILBOX2_BASE);
        case TENSIX_MAILBOX3_BASE ... TENSIX_MAILBOX3_LIMIT:
            return tensix_mailbox_rd32(tile_id, riscv_id, 3, addr - TENSIX_MAILBOX3_BASE);
        case TENSIX_CFG_BASE ... TENSIX_CFG_LIMIT:
            TTSIM_VERIFY(riscv_id < 4, UndefinedBehavior, "riscv_id=%d", riscv_id); // unmapped for NCRISC and the NoC on WH/BH
            return {true, tensix_cfg_rd32(&g_t_tiles[tile_id].tensix[0], 0, addr - TENSIX_CFG_BASE)};
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "addr=0x%llx", addr);
    }
}

static std::pair<bool, uint64_t> t_tile_mmio_rd64(uint32_t tile_id, uint32_t riscv_id, uint64_t addr) {
    switch (addr) {
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "addr=0x%llx", addr);
    }
}

static bool t_tile_mmio_wr32(uint32_t tile_id, uint32_t riscv_id, uint64_t addr, uint32_t data) {
    switch (addr) {
        case RISCV_TDMA_REGS_BASE ... RISCV_TDMA_REGS_LIMIT:
#if TT_ARCH_VERSION == 1
            TTSIM_VERIFY(riscv_id < 4, UndefinedBehavior, "TDMA-RISC registers from riscv_id=%d", riscv_id);
#endif
            riscv_tdma_regs_wr32(tile_id, addr - RISCV_TDMA_REGS_BASE, data);
            return true;
        case RISCV_DEBUG_REGS_BASE ... RISCV_DEBUG_REGS_LIMIT:
            return riscv_debug_regs_wr32(tile_id, 0, addr - RISCV_DEBUG_REGS_BASE, data);
        case NOC0_REGS_BASE ... NOC0_REGS_LIMIT:
            noc_regs_wr32<'T'>(tile_id, 0, addr - NOC0_REGS_BASE, data);
            return true;
        case NOC1_REGS_BASE ... NOC1_REGS_LIMIT:
            noc_regs_wr32<'T'>(tile_id, 1, addr - NOC1_REGS_BASE, data);
            return true;
        case NOC_OVERLAY_BASE ... NOC_OVERLAY_LIMIT:
            noc_overlay_wr32<'T'>(tile_id, addr - NOC_OVERLAY_BASE, data);
            return true;
        case TENSIX_MOP_CFG_BASE ... TENSIX_MOP_CFG_LIMIT:
            tensix_mop_cfg_wr32(tile_id, riscv_id, addr - TENSIX_MOP_CFG_BASE, data);
            return true;
#if TT_ARCH_VERSION >= 1
        case TENSIX_DST_BASE ... TENSIX_DST_LIMIT:
            TTSIM_ERROR(UnsupportedFunctionality, "tensix_dst: offset=0x%x", uint32_t(addr - TENSIX_DST_BASE));
#endif
        case TENSIX_REGFILE_BASE ... TENSIX_REGFILE_LIMIT:
            tensix_regfile_wr32(tile_id, riscv_id, addr - TENSIX_REGFILE_BASE, data);
            return true;
        case TENSIX_INST_BASE ... TENSIX_INST_LIMIT:
            return tensix_inst_wr32(tile_id, riscv_id, 0, addr - TENSIX_INST_BASE, data);
        case TENSIX_INST1_BASE ... TENSIX_INST1_LIMIT:
            return tensix_inst_wr32(tile_id, riscv_id, 1, addr - TENSIX_INST1_BASE, data);
        case TENSIX_INST2_BASE ... TENSIX_INST2_LIMIT:
            return tensix_inst_wr32(tile_id, riscv_id, 2, addr - TENSIX_INST2_BASE, data);
        case TENSIX_PC_BUF_BASE ... TENSIX_PC_BUF_LIMIT:
            return tensix_pc_buf_wr32(tile_id, riscv_id, addr - TENSIX_PC_BUF_BASE, data);
        case TENSIX_MAILBOX0_BASE ... TENSIX_MAILBOX0_LIMIT:
            return tensix_mailbox_wr32(tile_id, riscv_id, 0, addr - TENSIX_MAILBOX0_BASE, data);
        case TENSIX_MAILBOX1_BASE ... TENSIX_MAILBOX1_LIMIT:
            return tensix_mailbox_wr32(tile_id, riscv_id, 1, addr - TENSIX_MAILBOX1_BASE, data);
        case TENSIX_MAILBOX2_BASE ... TENSIX_MAILBOX2_LIMIT:
            return tensix_mailbox_wr32(tile_id, riscv_id, 2, addr - TENSIX_MAILBOX2_BASE, data);
        case TENSIX_MAILBOX3_BASE ... TENSIX_MAILBOX3_LIMIT:
            return tensix_mailbox_wr32(tile_id, riscv_id, 3, addr - TENSIX_MAILBOX3_BASE, data);
        case TENSIX_CFG_BASE ... TENSIX_CFG_LIMIT: {
            TTSIM_VERIFY(riscv_id < 4, UndefinedBehavior, "riscv_id=%d", riscv_id); // unmapped for NCRISC and the NoC on WH/BH
            tensix_cfg_wr32(&g_t_tiles[tile_id].tensix[0], 0, addr - TENSIX_CFG_BASE, data);
            return true;
        }
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "addr=0x%llx", addr);
    }
}

static bool t_tile_mmio_wr64(uint32_t tile_id, uint32_t riscv_id, uint64_t addr, uint64_t data) {
    switch (addr) {
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "addr=0x%llx", addr);
    }
}

static uint32_t e_tile_mmio_rd32(uint32_t tile_id, uint64_t addr) {
#if TT_ARCH_VERSION == 1
    EthTile *p_tile = &g_e_tiles[tile_id];
#endif
    switch (addr) {
        case RISCV_DEBUG_REGS_BASE ... RISCV_DEBUG_REGS_LIMIT:
            return riscv_debug_regs_rd32<'E'>(tile_id, 0, addr - RISCV_DEBUG_REGS_BASE);
#if TT_ARCH_VERSION == 1
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_IERISC_RESET_PC:
            return p_tile->ierisc_reset_pc;
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_SUBORDINATE_IERISC_RESET_PC:
            return p_tile->subordinate_ierisc_reset_pc;
#endif
        case NOC0_REGS_BASE ... NOC0_REGS_LIMIT:
            return noc_regs_rd32<'E'>(tile_id, 0, addr - NOC0_REGS_BASE);
        case NOC1_REGS_BASE ... NOC1_REGS_LIMIT:
            return noc_regs_rd32<'E'>(tile_id, 1, addr - NOC1_REGS_BASE);
        case NOC_OVERLAY_BASE ... NOC_OVERLAY_LIMIT:
            return noc_overlay_rd32<'E'>(tile_id, addr - NOC_OVERLAY_BASE);
        case ETH_RXQ_BASE ... ETH_RXQ_LIMIT:
            return eth_rxq_regs_rd32(tile_id, addr - ETH_RXQ_BASE);
        case ETH_TXQ_BASE ... ETH_TXQ_LIMIT:
            return eth_txq_regs_rd32(tile_id, addr - ETH_TXQ_BASE);
        case ETH_CTRL_REGS_BASE ... ETH_CTRL_REGS_LIMIT:
            return eth_ctrl_regs_rd32(tile_id, addr - ETH_CTRL_REGS_BASE);
        default: TTSIM_ERROR(UnimplementedFunctionality, "addr=0x%llx", addr);
    }
}

static bool e_tile_mmio_wr32(uint32_t tile_id, uint64_t addr, uint32_t data) {
    EthTile *p_tile = &g_e_tiles[tile_id];
    switch (addr) {
#if TT_ARCH_VERSION == 0
        case 0xFFB12FF0: // ETH_FW_SIM_ERROR_ADDR (must match fw/eth/eth_fw.c)
            TTSIM_ERROR(UndefinedBehavior, "eth base fw reported error code %u on eth tile %u", data, tile_id);
#endif
        case RISCV_DEBUG_REGS_BASE + RISCV_DEBUG_REGS_SOFT_RESET_0:
            data &= ~(TT_ARCH_VERSION ? 0x80046000 : 0x80047000); // ignored bits written by UMD
#if TT_ARCH_VERSION == 1
            TTSIM_VERIFY((data & ~0x1800) == 0, UnsupportedFunctionality, "soft reset 0x%x", data);
            if (data & 0x800) { // Put first erisc into reset
                ttsim_rv32_set_core_active('E', tile_id, 0, false);
            } else if (!ttsim_rv32_get_core_active('E', tile_id, 0)) { // Take first erisc out of reset
                // Take out of reset only if the reset PC has been programmed. bh_eth_link_init
                // seeds it with the base fw entry on multi-chip builds, so 0 means "nothing to
                // run": single-chip, or metal never set up the idle erisc.
                if (p_tile->ierisc_reset_pc) {
                    rv32_init(&p_tile->rv32[0], 'E', tile_id, 0);
                    p_tile->rv32[0].pc = p_tile->ierisc_reset_pc;
                    ttsim_rv32_set_core_active('E', tile_id, 0, true);
                }
            }
            if (data & 0x1000) { // Put second erisc into reset
                ttsim_rv32_set_core_active('E', tile_id, 1, false);
            } else if (!ttsim_rv32_get_core_active('E', tile_id, 1)) { // Take second erisc out of reset
                // Only start the subordinate erisc once its reset PC has been programmed.
                // 0 guards against running it when multi-erisc mode is disabled and metal
                // never set it up -- mirrors the primary erisc guard above (without this,
                // erisc1 runs from a garbage PC with an invalid stack pointer).
                if (p_tile->subordinate_ierisc_reset_pc) {
                    rv32_init(&p_tile->rv32[1], 'E', tile_id, 1);
                    p_tile->rv32[1].pc = p_tile->subordinate_ierisc_reset_pc;
                    ttsim_rv32_set_core_active('E', tile_id, 1, true);
                }
            }
#else
            TTSIM_VERIFY((data & ~0x800) == 0, UnsupportedFunctionality, "soft reset 0x%x", data);
            if (data == 0x800) { // Put core into reset
                ttsim_rv32_set_core_active('E', tile_id, 0, false);
            } else if (!ttsim_rv32_get_core_active('E', tile_id, 0)) { // Take core out of reset
                rv32_init(&p_tile->rv32[0], 'E', tile_id, 0);
                p_tile->rv32[0].pc = p_tile->ierisc_reset_pc;
                ttsim_rv32_set_core_active('E', tile_id, 0, true);
            }
#endif
            p_tile->soft_reset_0 = data;
            return true;
#if TT_ARCH_VERSION == 1
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_IERISC_RESET_PC:
            p_tile->ierisc_reset_pc = data;
            return true;
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_SUBORDINATE_IERISC_RESET_PC:
            p_tile->subordinate_ierisc_reset_pc = data;
            return true;
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_INTERRUPT_MODE(0):
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_INTERRUPT_MODE(1):
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_INTERRUPT_MODE(2):
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_INTERRUPT_MODE(3):
        case ETH_RISC_CTRL_BASE + ETH_RISC_CTRL_INTERRUPT_MODE(4):
            TTSIM_VERIFY(data == 0, UnsupportedFunctionality, "eth interrupt mode=0x%x", data);
            return true;
#endif
        case NOC0_REGS_BASE ... NOC0_REGS_LIMIT:
            noc_regs_wr32<'E'>(tile_id, 0, addr - NOC0_REGS_BASE, data);
            return true;
        case NOC1_REGS_BASE ... NOC1_REGS_LIMIT:
            noc_regs_wr32<'E'>(tile_id, 1, addr - NOC1_REGS_BASE, data);
            return true;
        case NOC_OVERLAY_BASE ... NOC_OVERLAY_LIMIT:
            noc_overlay_wr32<'E'>(tile_id, addr - NOC_OVERLAY_BASE, data);
            return true;
        case ETH_TXQ_BASE ... ETH_TXQ_LIMIT:
            eth_txq_regs_wr32(tile_id, addr - ETH_TXQ_BASE, data);
            return true;
        case ETH_RXQ_BASE ... ETH_RXQ_LIMIT:
            eth_rxq_regs_wr32(tile_id, addr - ETH_RXQ_BASE, data);
            return true;
        case ETH_CTRL_REGS_BASE ... ETH_CTRL_REGS_LIMIT:
            eth_ctrl_regs_wr32(tile_id, addr - ETH_CTRL_REGS_BASE, data);
            return true;
#if TT_ARCH_VERSION == 1
        case ETH_TXPKT_CFG_BASE ... ETH_TXPKT_CFG_LIMIT:
            eth_txpkt_cfg_wr32(tile_id, addr - ETH_TXPKT_CFG_BASE, data);
            return true;
#endif
#if TT_ARCH_VERSION == 0
        case ETH_MAC_REGS_BASE ... ETH_MAC_REGS_LIMIT:
            eth_mac_regs_wr32(tile_id, addr - ETH_MAC_REGS_BASE, data);
            return true;
#endif
        default: TTSIM_ERROR(UnimplementedFunctionality, "addr=0x%llx", addr);
    }
}

std::pair<bool, uint32_t> tile_mmio_rd32(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr) {
    if (tile_type == 'T') {
        return t_tile_mmio_rd32(tile_id, riscv_id, addr);
    } else if (tile_type == 'E') {
        return {true, e_tile_mmio_rd32(tile_id, addr)};
    } else {
        TTSIM_UNREACHABLE("tile_type=%c", tile_type);
    }
}

#if TT_ARCH_VERSION == 1
// Dst's fp16/bf16 reads are the only 16-bit MMIO loads software makes (other chips refuse them all)
std::pair<bool, uint32_t> tile_mmio_rd16(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr) {
    TTSIM_VERIFY((tile_type == 'T') && (addr >= TENSIX_DST_BASE) && (addr <= TENSIX_DST_LIMIT), UnsupportedFunctionality,
        "16-bit MMIO loads outside Dst: addr=0x%llx", addr);
    auto [tensix_id, pipe] = trisc_pipe(riscv_id);
    return {true, tensix_dst_window_load(&g_t_tiles[tile_id].tensix[tensix_id], pipe, addr - TENSIX_DST_BASE, 2)};
}
#endif

std::pair<bool, uint64_t> tile_mmio_rd64(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr) {
    if (tile_type == 'T') {
        return t_tile_mmio_rd64(tile_id, riscv_id, addr);
    } else {
        TTSIM_UNREACHABLE("tile_type=%c", tile_type);
    }
}

bool tile_mmio_wr32(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr, uint32_t data) {
    if (tile_type == 'T') {
        return t_tile_mmio_wr32(tile_id, riscv_id, addr, data);
    } else if (tile_type == 'E') {
#if TT_ARCH_VERSION == 1
        NOC_REGS_SWITCH(addr - NOC0_REGS_BASE) { // E0's base fw waits on NoC 0 NIU counters
            NOC_REGS_NOC_CMD_CTRL_CASES()
                TTSIM_VERIFY((riscv_id != 1) || (g_e_tiles[tile_id].ierisc_reset_pc != eth_fw_base) || !ttsim_rv32_get_core_active('E', tile_id, 0), UndefinedBehavior,
                    "RISCV E1 issued a NoC 0 request on eth tile %u: E1 issues NoC requests on NoC 1 only while the base firmware runs on E0", tile_id);
        }
#endif
        return e_tile_mmio_wr32(tile_id, addr, data);
    } else {
        TTSIM_UNREACHABLE("tile_type=%c", tile_type);
    }
}

bool tile_mmio_wr64(char tile_type, uint32_t tile_id, uint32_t riscv_id, uint64_t addr, uint64_t data) {
    if (tile_type == 'T') {
        return t_tile_mmio_wr64(tile_id, riscv_id, addr, data);
    } else {
        TTSIM_UNREACHABLE("tile_type=%c", tile_type);
    }
}

static uint64_t translate_pci_dma_addr(uint64_t addr, uint32_t size) {
    TTSIM_VERIFY(size, UndefinedBehavior, "size=%d", size);
#if TT_ARCH_VERSION == 0
    constexpr uint64_t WINDOW_SIZE = 0xFFFE0000ull;
    TTSIM_VERIFY(addr >= PCIE_HOST_WINDOW_BASE, UnimplementedFunctionality, "addr=0x%llx size=%d", addr, size);
    uint64_t offset = addr - PCIE_HOST_WINDOW_BASE;
    TTSIM_VERIFY(in_bounds(offset, size, WINDOW_SIZE), UnimplementedFunctionality, "addr=0x%llx size=%d", addr, size);
#else
    // NoC-to-host is 64 windows of 2^58 bytes. Windows 0-3 go straight to the host IOMMU.
    // Windows 4-7 pass through the outbound iATU first, then onwards to the host IOMMU.
    constexpr uint64_t SUBWINDOW_SIZE = 1ull << 58;
    uint64_t offset = addr & (SUBWINDOW_SIZE - 1);
    TTSIM_VERIFY(in_bounds(offset, size, SUBWINDOW_SIZE), UndefinedBehavior, "addr=0x%llx size=%d crosses a window", addr, size);
    uint64_t window = addr >> 58;
    if (window < 4) {
        return offset;
    }
    TTSIM_VERIFY(window < 8, UnimplementedFunctionality, "addr=0x%llx size=%d", addr, size);
#endif
    bool matched = false;
    uint64_t translated = 0;
    for (size_t i = 0; i < 16; i++) {
        const IatuRegion &r = g_p_tile.iatu_outbound[i];
        if (!(r.ctrl_2 & IATU_REGION_ENABLE)) {
            continue;
        }
        uint64_t base = (uint64_t(r.upper_base) << 32) | r.lower_base;
#if TT_ARCH_VERSION == 0
        uint64_t limit = (uint64_t(r.upper_base) << 32) | r.lower_limit;
#else
        uint64_t limit = (uint64_t(r.upper_limit) << 32) | r.lower_limit;
#endif
        if ((offset >= base) && (offset + size - 1 <= limit)) {
            TTSIM_VERIFY(!matched, UndefinedBehavior,
                "bar2: outbound iATU offset=0x%llx size=%u matches multiple enabled regions", offset, size);
            uint64_t target = (uint64_t(r.upper_target) << 32) | r.lower_target;
            translated = target + (offset - base);
            matched = true;
        }
    }
    // The iATU passes an offset outside every enabled region through unchanged, straight to the host
    TTSIM_VERIFY(matched, UnsupportedFunctionality, "outbound iATU offset=0x%llx size=%u matches no enabled region", offset, size);
    return translated;
}

#define ARC_MISC_CNTL_IRQ0 (1u << 16)

static uint32_t arc_reset_unit_rd32(uint32_t offset) {
    TTSIM_ASSERT(!(offset & 3));
    RESET_UNIT_SWITCH(offset) {
        RESET_UNIT_SCRATCH_CASES()
#if TT_ARCH_VERSION == 0
            TTSIM_VERIFY(RESET_UNIT_SCRATCH_INDEX(offset) != 1, UndefinedBehavior, "scratch 1 is reserved");
#endif
            return g_a_tile.reset_unit_scratch[RESET_UNIT_SCRATCH_INDEX(offset)];
        RESET_UNIT_ARC_MISC_CNTL_CASES()
            return g_a_tile.arc_misc_cntl;
#if TT_ARCH_VERSION == 0
        RESET_UNIT_NOC_NODEID_X_0_CASES()
            return ARC_CSM_BASE + ARC_TELEMETRY_TABLE_CSM_OFFSET;
        RESET_UNIT_NOC_NODEID_Y_0_CASES()
            return ARC_CSM_BASE + ARC_TELEMETRY_VALUES_CSM_OFFSET;
        RESET_UNIT_ARC_MSG_QCB_PTR_CASES()
            return 0; // indicates firmware does not support ARC msg queue
#elif TT_ARCH_VERSION == 1
        RESET_UNIT_SCRATCH_RAM_CASES()
            return g_a_tile.scratch_ram[RESET_UNIT_SCRATCH_RAM_INDEX(offset)];
#endif
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static uint32_t arc_harvesting_mask(uint32_t chip_id) {
#if TT_ARCH_VERSION == 0
    constexpr uint8_t LOGICAL_TO_ARC_BIT[] = {1, 3, 5, 7, 9, 8, 6, 4, 2, 0};
    uint32_t logical_mask = logical_harvesting_mask(chip_id);
    uint32_t arc_mask = 0;
    for (uint32_t row = 0; row < std::size(LOGICAL_TO_ARC_BIT); row++) {
        if (logical_mask & (1u << row)) {
            arc_mask |= 1u << LOGICAL_TO_ARC_BIT[row];
        }
    }
    return arc_mask;
#else
    return logical_harvesting_mask(chip_id);
#endif
}

static void arc_service_message(uint8_t code, uint32_t *resp) {
#if TT_ARCH_VERSION == 0
    uint32_t exit_code = 0;
#endif
    switch (code) {
#if TT_ARCH_VERSION == 0
        case 0x2C: // GET_SMBUS_TELEMETRY_ADDR
            *resp = ARC_SMBUS_TELEMETRY_CSM_OFFSET;
            break;
        case 0x34: // GET_AICLK
            *resp = AICLK_MHZ;
            break;
#endif
        case 0x57: // ARC_GET_HARVESTING
            *resp = arc_harvesting_mask(g_current_chip_id);
            break;
        case 0x58: // SET_ETH_DRAM_TRAINED_STATUS
            *resp = 1; // report DRAM training complete
            break;
        case 0x11: // NOP
        case 0x21: // POWER_SETTING
        case 0x51: // PCIE_INDEX
        case 0x52: // ARC_GO_BUSY
        case 0x53: // ARC_GO_SHORT_IDLE
        case 0x54: // ARC_GO_LONG_IDLE
        case 0x90: // TEST
        case 0xA0: // ASIC_STATE0
        case 0xA3: // ASIC_STATE3
#if TT_ARCH_VERSION == 0
        case 0xB6: // PCIE_RETRAIN
#endif
        case 0xB7: // CURR_DATE
        case 0xBC: // UPDATE_M3_AUTO_RESET_TIMEOUT
        case 0xBA: // DEASSERT_RISCV_RESET
        case 0xC1: // SET_WDT_TIMEOUT
#if TT_ARCH_VERSION == 1
        case 0xC7: // TT_PCIE_LOG
#endif
            break; // does not modify modeled subsystems
        case 0x56: // TRIGGER_RESET
#if TT_ARCH_VERSION == 1
        case 0xB6: // TOGGLE_GDDR_RESET
#endif
            TTSIM_ERROR(UnsupportedFunctionality, "arc message code=0x%x", code);
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "arc message code=0x%x", code);
    }
#if TT_ARCH_VERSION == 0
    g_a_tile.reset_unit_scratch[5] = (exit_code << 16) | code;
#endif
}

#if TT_ARCH_VERSION == 1
// Drain one queue's request ring, writing a response for each request.
static void arc_drain_queue(uint32_t queue, uint32_t num_entries) {
    uint32_t req_wr_ptr = mem_rd<uint32_t>(&g_a_tile.csm[queue + 0x00]);
    uint32_t req_rd_ptr = mem_rd<uint32_t>(&g_a_tile.csm[queue + 0x10]);
    uint32_t res_wr_ptr = mem_rd<uint32_t>(&g_a_tile.csm[queue + 0x14]);
    uint32_t req_base = queue + ARC_MSG_QUEUE_HEADER_SIZE;
    uint32_t res_base = req_base + num_entries * ARC_MSG_ENTRY_SIZE;
    uint32_t occupied = (req_wr_ptr - req_rd_ptr) % (2 * num_entries);
    TTSIM_VERIFY(occupied <= num_entries, UndefinedBehavior, "arc msg queue: occupied=%u num_entries=%u", occupied, num_entries);
    for (uint32_t k = 0; k < occupied; k++) {
        uint32_t req_off = req_base + (req_rd_ptr % num_entries) * ARC_MSG_ENTRY_SIZE;
        uint32_t res_off = res_base + (res_wr_ptr % num_entries) * ARC_MSG_ENTRY_SIZE;
        uint32_t req[8], resp[8];
        for (uint32_t i = 0; i < 8; i++) {
            req[i] = mem_rd<uint32_t>(&g_a_tile.csm[req_off + 4 * i]);
        }
        uint8_t code = req[0] & 0xff;
        for (uint32_t i = 0; i < 8; i++) {
            resp[i] = 0;
        }
        arc_service_message(code, resp);
        for (uint32_t i = 0; i < 8; i++) {
            mem_wr<uint32_t>(&g_a_tile.csm[res_off + 4 * i], resp[i]);
        }
        res_wr_ptr = (res_wr_ptr + 1) % (2 * num_entries);
        req_rd_ptr = (req_rd_ptr + 1) % (2 * num_entries);
    }
    mem_wr<uint32_t>(&g_a_tile.csm[queue + 0x10], req_rd_ptr);
    mem_wr<uint32_t>(&g_a_tile.csm[queue + 0x14], res_wr_ptr);
}

// host<->ARC message queues, laid out in CSM: the queue control block points at an array of ARC_MSG_NUM_QUEUES queues.
// Each queue is a 32-byte header + num_entries 32-byte request slots + the same response slots.
static void arc_process_message_queue() {
    TTSIM_VERIFY(g_a_tile.scratch_ram[11] >= ARC_CSM_BASE, UndefinedBehavior, "arc msg queue ptr=%x", g_a_tile.scratch_ram[11]);
    uint32_t qcb = g_a_tile.scratch_ram[11] - ARC_CSM_BASE;
    // The control block and the queues are wherever the host's pointers say; all of them have to be in CSM
    TTSIM_VERIFY(in_bounds(qcb, 8, ARC_CSM_SIZE), UndefinedBehavior, "arc msg queue ptr=%x", g_a_tile.scratch_ram[11]);
    uint32_t queue_base = mem_rd<uint32_t>(&g_a_tile.csm[qcb]) - ARC_CSM_BASE;
    uint32_t num_entries = mem_rd<uint32_t>(&g_a_tile.csm[qcb + 4]) & 0xff;
    TTSIM_VERIFY(num_entries, UndefinedBehavior, "arc msg queue: num_entries is zero");
    uint32_t stride = ARC_MSG_QUEUE_HEADER_SIZE + 2 * num_entries * ARC_MSG_ENTRY_SIZE;
    TTSIM_VERIFY(in_bounds(queue_base, ARC_MSG_NUM_QUEUES * stride, ARC_CSM_SIZE), UndefinedBehavior,
        "arc msg queue: queues at 0x%x with num_entries=%u run past CSM", queue_base + ARC_CSM_BASE, num_entries);
    for (uint32_t q = 0; q < ARC_MSG_NUM_QUEUES; q++) {
        arc_drain_queue(queue_base + q * stride, num_entries);
    }
}
#endif

static void arc_reset_unit_wr32(uint32_t offset, uint32_t value) {
    TTSIM_ASSERT(!(offset & 3));
    RESET_UNIT_SWITCH(offset) {
        RESET_UNIT_SCRATCH_CASES()
#if TT_ARCH_VERSION == 0
            TTSIM_VERIFY(RESET_UNIT_SCRATCH_INDEX(offset) != 1, UndefinedBehavior, "scratch 1 is reserved");
#endif
            g_a_tile.reset_unit_scratch[RESET_UNIT_SCRATCH_INDEX(offset)] = value;
            break;
#if TT_ARCH_VERSION == 1
        RESET_UNIT_SCRATCH_RAM_CASES()
            g_a_tile.scratch_ram[RESET_UNIT_SCRATCH_RAM_INDEX(offset)] = value;
            break;
#endif
        RESET_UNIT_ARC_MISC_CNTL_CASES()
            g_a_tile.arc_misc_cntl = value;
            if (value & ARC_MISC_CNTL_IRQ0) {
#if TT_ARCH_VERSION == 0
                uint8_t code = g_a_tile.reset_unit_scratch[5] & 0xff;
                arc_service_message(code, &g_a_tile.reset_unit_scratch[3]);
#else
                arc_process_message_queue();
#endif
                g_a_tile.arc_misc_cntl &= ~ARC_MISC_CNTL_IRQ0;
            }
            break;
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static uint32_t arc_apb_rd32(uint32_t apb_offset) {
    switch (apb_offset) {
        case ARC_APB_RESET_UNIT_BASE ... ARC_APB_RESET_UNIT_LIMIT:
            return arc_reset_unit_rd32(apb_offset - ARC_APB_RESET_UNIT_BASE);
        case ARC_APB_NIU0_BASE ... ARC_APB_NIU0_LIMIT:
            return base_noc_regs_rd32(&g_a_tile.base, 'A', 0, 0, apb_offset - ARC_APB_NIU0_BASE);
        case ARC_APB_NIU1_BASE ... ARC_APB_NIU1_LIMIT:
            return base_noc_regs_rd32(&g_a_tile.base, 'A', 0, 1, apb_offset - ARC_APB_NIU1_BASE);
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", apb_offset);
    }
}

static void arc_apb_wr32(uint32_t apb_offset, uint32_t value) {
    switch (apb_offset) {
        case ARC_APB_RESET_UNIT_BASE ... ARC_APB_RESET_UNIT_LIMIT:
            arc_reset_unit_wr32(apb_offset - ARC_APB_RESET_UNIT_BASE, value);
            break;
#if TT_ARCH_VERSION == 1
        case ARC_APB_MSI_FIFO_BASE ... ARC_APB_MSI_FIFO_LIMIT:
            arc_process_message_queue();
            break;
#endif
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", apb_offset);
    }
}

static void arc_tile_rd_bytes(uint64_t addr, void *p, uint32_t size) {
#if TT_ARCH_VERSION == 0
    switch (addr) {
        case ARC_NOC_NIU0_BASE ... ARC_NOC_NIU0_LIMIT:
            TTSIM_VERIFY((size == 4) && !(addr & 3), UndefinedBehavior, "arc_niu: addr=0x%llx size=%d", addr, size);
            mem_wr<uint32_t>(p, base_noc_regs_rd32(&g_a_tile.base, 'A', 0, 0, uint32_t(addr - ARC_NOC_NIU0_BASE)));
            return;
        case ARC_NOC_NIU1_BASE ... ARC_NOC_NIU1_LIMIT:
            TTSIM_VERIFY((size == 4) && !(addr & 3), UndefinedBehavior, "arc_niu: addr=0x%llx size=%d", addr, size);
            mem_wr<uint32_t>(p, base_noc_regs_rd32(&g_a_tile.base, 'A', 0, 1, uint32_t(addr - ARC_NOC_NIU1_BASE)));
            return;
    }
    TTSIM_VERIFY((addr >= ARC_NOC_XBAR_BASE) && (addr <= ARC_NOC_XBAR_LIMIT), UnimplementedFunctionality,
        "arc: addr=0x%llx size=%d", addr, size);
    uint64_t offset = addr - ARC_NOC_XBAR_BASE;
#else
    uint64_t offset = addr;
#endif
    switch (offset) {
        case ARC_CSM_BASE ... ARC_CSM_LIMIT: {
            uint32_t csm_offset = offset - ARC_CSM_BASE;
            TTSIM_VERIFY(uint64_t(csm_offset) + uint64_t(size) <= ARC_CSM_SIZE, UndefinedBehavior,
                "arc_csm overrun: offset=0x%x size=%d", csm_offset, size);
            memcpy(p, &g_a_tile.csm[csm_offset], size);
            break;
        }
        case ARC_APB_BASE ... ARC_APB_LIMIT: {
            uint32_t apb_offset = offset - ARC_APB_BASE;
            TTSIM_VERIFY((size == 4) && !(apb_offset & 3), UndefinedBehavior,
                "arc_apb: offset=0x%x size=%d", apb_offset, size);
            mem_wr<uint32_t>(p, arc_apb_rd32(apb_offset));
            break;
        }
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "arc: offset=0x%llx size=%d", offset, size);
    }
}

static void arc_tile_wr_bytes(uint64_t addr, const void *p, uint32_t size) {
#if TT_ARCH_VERSION == 0
    TTSIM_VERIFY((addr >= ARC_NOC_XBAR_BASE) && in_bounds(addr, size, ARC_NOC_XBAR_LIMIT + 1),
        UnimplementedFunctionality, "arc: addr=0x%llx size=%d", addr, size);
    uint64_t offset = addr - ARC_NOC_XBAR_BASE;
#else
    uint64_t offset = addr;
#endif
    switch (offset) {
        case ARC_CSM_BASE ... ARC_CSM_LIMIT: {
            uint32_t csm_offset = offset - ARC_CSM_BASE;
            TTSIM_VERIFY(uint64_t(csm_offset) + uint64_t(size) <= ARC_CSM_SIZE, UndefinedBehavior,
                "arc_csm overrun: offset=0x%x size=%d", csm_offset, size);
            memcpy(&g_a_tile.csm[csm_offset], p, size);
            break;
        }
        case ARC_APB_BASE ... ARC_APB_LIMIT: {
            uint32_t apb_offset = offset - ARC_APB_BASE;
            TTSIM_VERIFY((size == 4) && !(apb_offset & 3), UndefinedBehavior,
                "arc_apb: offset=0x%x size=%d", apb_offset, size);
            arc_apb_wr32(apb_offset, mem_rd<uint32_t>(p));
            break;
        }
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "arc: offset=0x%llx size=%d", offset, size);
    }
}

#if TT_ARCH_VERSION == 1
// A tile whose clock is off (NIU_CFG_0_TILE_CLK_OFF in either NIU) answers only its NIU and router registers; any other
// request is never answered, and its sender hangs
static void check_tile_clock_on(const BaseTile *p_base, char tile_type, uint32_t tile_id, uint64_t addr) {
    bool clock_off = (p_base->niu_cfg_0[0] | p_base->niu_cfg_0[1]) & NIU_CFG_0_TILE_CLK_OFF;
    TTSIM_VERIFY(!clock_off || ((addr >= NOC0_REGS_BASE) && (addr <= NOC1_REGS_LIMIT)), UndefinedBehavior,
        "tile=%c%d addr=0x%llx: the tile's clock is off", tile_type, tile_id, addr);
}
#endif

// A transfer within one tile can pass a pointer into the same L1 (noc_check_self_overlap admits identical ranges only),
// hence memmove for the L1 copies.
void tile_rd_bytes(uint32_t coord, uint64_t addr, void *p, uint32_t size) {
    auto [tile_type, tile_id] = coord_to_tile(coord);
#if TT_ARCH_VERSION == 1
    if (tile_type == 'T') {
        check_tile_clock_on(&g_t_tiles[tile_id].base, tile_type, tile_id, addr);
    } else if (tile_type == 'E') {
        check_tile_clock_on(&g_e_tiles[tile_id].base, tile_type, tile_id, addr);
    }
#endif
    if (tile_type == 'D') {
#if TT_ARCH_VERSION == 0
        if ((addr >= DRAM_APB_BASE) && (addr <= DRAM_APB_LIMIT)) {
            uint32_t apb_offset = addr - DRAM_APB_BASE;
            TTSIM_VERIFY((size == 4) && !(apb_offset & 3), UndefinedBehavior, "dram apb offset=0x%x, size=%d", apb_offset, size);
            TTSIM_VERIFY((apb_offset >= DRAM_APB_NIU_BASE) && (apb_offset <= DRAM_APB_NIU_LIMIT),
                UnimplementedFunctionality, "dram apb offset=0x%x", apb_offset);
            uint32_t niu_offset = apb_offset % 0x8000;
            uint32_t noc_instance = (apb_offset / 0x8000) % 2;
            TTSIM_VERIFY(niu_offset == NOC_REGS_NOC_NODE_ID, UnimplementedFunctionality, "dram apb niu offset=0x%x", niu_offset);
            mem_wr<uint32_t>(p, noc_node_id(noc_instance, coord));
            return;
        }
#elif TT_ARCH_VERSION == 1
        // The top 16 MiB below 4 GiB is the NIU register range, not GDDR; the address page picks the NIU
        if ((addr >= DRAM_CHANNEL_SIZE) && (addr < 0x100000000ull)) {
            bool node_id_0 = (addr == NOC0_REGS_BASE + NOC_REGS_NOC_NODE_ID(0));
            bool node_id_1 = (addr == NOC1_REGS_BASE + NOC_REGS_NOC_NODE_ID(0));
            TTSIM_VERIFY((node_id_0 || node_id_1) && (size == 4), UnimplementedFunctionality,
                "dram niu addr=0x%llx size=%d", addr, size);
            mem_wr<uint32_t>(p, noc_node_id(node_id_1, coord));
            return;
        }
#endif
        TTSIM_VERIFY(in_bounds(addr, size, DRAM_CHANNEL_SIZE), UndefinedBehavior, "DRAM read overrun");
        memcpy(p, &g_dram[tile_id].p_mem[addr], size);
    } else if (tile_type == 'E') {
        if (addr < ETH_SRAM_SIZE) {
            TTSIM_VERIFY(in_bounds(addr, size, ETH_SRAM_SIZE), UndefinedBehavior, "ETH read overrun");
            memmove(p, &g_e_tiles[tile_id].sram[addr], size);
            return;
        }
        TTSIM_VERIFY(size == 4, UnimplementedFunctionality, "tile=%c%d addr=0x%llx size=%d", tile_type, tile_id, addr, size);
        mem_wr<uint32_t>(p, e_tile_mmio_rd32(tile_id, addr));
    } else if (tile_type == 'T') {
        if (addr < sizeof(g_t_tiles[tile_id].sram)) {
            TTSIM_VERIFY(in_bounds(addr, size, sizeof(g_t_tiles[tile_id].sram)), UndefinedBehavior, "access past end of tensix_sram");
            memmove(p, &g_t_tiles[tile_id].sram[addr], size);
            return;
        }
        if (size == 4) {
            auto [done, data] = t_tile_mmio_rd32(tile_id, 0xFFFFFFFF, addr); // no riscv_id in this path
            TTSIM_VERIFY(done, UnimplementedFunctionality, "t_tile_mmio_rd32 failed: addr=0x%llx", addr);
            mem_wr<uint32_t>(p, data);
        } else {
            TTSIM_VERIFY(size == 8, UnsupportedFunctionality, "tile=%c%d addr=0x%llx size=%d", tile_type, tile_id, addr, size);
            auto [done, data] = t_tile_mmio_rd64(tile_id, 0xFFFFFFFF, addr); // no riscv_id in this path
            TTSIM_ASSERT(done, "t_tile_mmio_rd64 failed: addr=0x%llx", addr);
            mem_wr<uint64_t>(p, data);
        }
    } else if (tile_type == 'P') {
        TTSIM_ASSERT(!tile_id, "tile=%c%d", tile_type, tile_id);
#if TT_ARCH_VERSION == 1
        if ((addr >= PCIE_DBI_BASE) && (addr <= PCIE_DBI_LIMIT)) {
            TTSIM_VERIFY((size == 4) && !(addr & 3), UndefinedBehavior, "pcie_dbi: addr=0x%llx size=%d", addr, size);
            mem_wr<uint32_t>(p, pcie_dbi_rd32(addr - PCIE_DBI_BASE));
            return;
        }
#elif TT_ARCH_VERSION == 0
        if ((g_a_tile.reset_unit_scratch[6] & RESET_UNIT_SCRATCH_PCIE_DBI) && (addr >= PCIE_HOST_WINDOW_BASE)) {
            TTSIM_VERIFY((size == 4) && !(addr & 3), UndefinedBehavior, "pcie_dbi: addr=0x%llx size=%d", addr, size);
            mem_wr<uint32_t>(p, pcie_dbi_rd32(addr - PCIE_HOST_WINDOW_BASE));
            return;
        }
#endif
        libttsim_pci_dma_mem_rd_bytes(translate_pci_dma_addr(addr, size), p, size);
    } else if (tile_type == 'A') {
        TTSIM_ASSERT(!tile_id, "tile=%c%d", tile_type, tile_id);
        arc_tile_rd_bytes(addr, p, size);
    } else {
        TTSIM_UNREACHABLE("tile_type=%c", tile_type);
    }
}

void tile_wr_bytes(uint32_t coord, uint64_t addr, const void *p, uint32_t size) {
    auto [tile_type, tile_id] = coord_to_tile(coord);
#if TT_ARCH_VERSION == 1
    if (tile_type == 'T') {
        check_tile_clock_on(&g_t_tiles[tile_id].base, tile_type, tile_id, addr);
    } else if (tile_type == 'E') {
        check_tile_clock_on(&g_e_tiles[tile_id].base, tile_type, tile_id, addr);
    }
#endif
    if (tile_type == 'D') {
        TTSIM_VERIFY(in_bounds(addr, size, DRAM_CHANNEL_SIZE), UndefinedBehavior, "DRAM write overrun");
        memcpy(&g_dram[tile_id].p_mem[addr], p, size);
    } else if (tile_type == 'E') {
        if (addr < ETH_SRAM_SIZE) {
            TTSIM_VERIFY(in_bounds(addr, size, ETH_SRAM_SIZE), UndefinedBehavior, "ETH write overrun");
#if TT_ARCH_VERSION == 0
            // Base FW switches to user code when LAUNCH_ERISC_APP_FLAG is set
            // This is the active erisc case
            if (addr == 0x9004) {
                TTSIM_VERIFY(size == 4, UnsupportedFunctionality, "LAUNCH_ERISC_APP_FLAG size=0x%x", size);
                uint32_t data = mem_rd<uint32_t>(p);
                uint32_t old_data = mem_rd<uint32_t>(&g_e_tiles[tile_id].sram[addr]);
                if ((data == 1) && (old_data != 1)) { // Start active erisc core
                    g_e_tiles[tile_id].rv32[0].pc = 0x9040; // FIRMWARE_BASE
                    g_e_tiles[tile_id].rv32[0].x_regs[1] = g_e_tiles[tile_id].ierisc_reset_pc;
                    g_e_tiles[tile_id].rv32[0].x_regs[2] = RISCV_LOCAL_MEM_LIMIT + 1; // sp: the top of local memory
                    ttsim_rv32_set_core_active('E', tile_id, 0, true);
                } else if ((data == 0) && (old_data == 1)) { // Stop active erisc core
                    ttsim_rv32_set_core_active('E', tile_id, 0, false);
                }
            }
#elif TT_ARCH_VERSION == 1
            if (addr == 0x7D000 || addr == 0x7D010 || addr == 0x7D020 || addr == 0x7D030) { // ETH_MAILBOX
                TTSIM_VERIFY(size == 4, UnsupportedFunctionality, "ETH_MAILBOX size=0x%x", size);
                // The eth base fw (fw/eth/bh_eth_fw.c) services only ETH_MSG_CALL | ETH_MSG_RELEASE_CORE.
                uint32_t data = mem_rd<uint32_t>(p);
                TTSIM_VERIFY(data == 0xCA110002, UnsupportedFunctionality, "ETH_MAILBOX data=0x%x", data);
            }
#endif
            eth_set_busy(&g_e_tiles[tile_id]);
            memmove(&g_e_tiles[tile_id].sram[addr], p, size);
            return;
        }
        TTSIM_VERIFY(size == 4, UnimplementedFunctionality, "tile=%c%d addr=0x%llx size=%d", tile_type, tile_id, addr, size);
        bool done = e_tile_mmio_wr32(tile_id, addr, mem_rd<uint32_t>(p));
        TTSIM_ASSERT(done, "e_tile_mmio_wr32 failed: addr=0x%llx", addr);
    } else if (tile_type == 'T') {
        if (addr < sizeof(g_t_tiles[tile_id].sram)) {
            TTSIM_VERIFY(in_bounds(addr, size, sizeof(g_t_tiles[tile_id].sram)), UndefinedBehavior, "access past end of tensix_sram");
            memmove(&g_t_tiles[tile_id].sram[addr], p, size);
            return;
        }
        if (size == 4) {
            bool done = t_tile_mmio_wr32(tile_id, 0xFFFFFFFF, addr, mem_rd<uint32_t>(p)); // no riscv_id in this path
            TTSIM_VERIFY(done, UnimplementedFunctionality, "t_tile_mmio_wr32 failed: addr=0x%llx", addr);
        } else {
            TTSIM_VERIFY(size == 8, UnsupportedFunctionality, "tile=%c%d addr=0x%llx size=%d", tile_type, tile_id, addr, size);
            bool done = t_tile_mmio_wr64(tile_id, 0xFFFFFFFF, addr, mem_rd<uint64_t>(p)); // no riscv_id in this path
            TTSIM_ASSERT(done, "t_tile_mmio_wr64 failed: addr=0x%llx", addr);
        }
    } else if (tile_type == 'P') {
        TTSIM_ASSERT(!tile_id, "tile=%c%d", tile_type, tile_id);
#if TT_ARCH_VERSION == 1
        if ((addr >= PCIE_DBI_BASE) && (addr <= PCIE_DBI_LIMIT)) {
            TTSIM_VERIFY((size == 4) && !(addr & 3), UndefinedBehavior, "pcie_dbi: addr=0x%llx size=%d", addr, size);
            pcie_dbi_wr32(addr - PCIE_DBI_BASE, mem_rd<uint32_t>(p));
            return;
        }
#elif TT_ARCH_VERSION == 0
        if ((g_a_tile.reset_unit_scratch[7] & RESET_UNIT_SCRATCH_PCIE_DBI) && (addr >= PCIE_HOST_WINDOW_BASE)) {
            TTSIM_VERIFY((size == 4) && !(addr & 3), UndefinedBehavior, "pcie_dbi: addr=0x%llx size=%d", addr, size);
            pcie_dbi_wr32(addr - PCIE_HOST_WINDOW_BASE, mem_rd<uint32_t>(p));
            return;
        }
#endif
        libttsim_pci_dma_mem_wr_bytes(translate_pci_dma_addr(addr, size), p, size);
    } else if (tile_type == 'A') {
        TTSIM_ASSERT(!tile_id, "tile=%c%d", tile_type, tile_id);
        arc_tile_wr_bytes(addr, p, size);
    } else {
        TTSIM_UNREACHABLE("tile_type=%c", tile_type);
    }
}
