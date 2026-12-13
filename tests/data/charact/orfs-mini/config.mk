# A trimmed ORFS platform config.mk (modelled on platforms/sky130hd/config.mk)
export PLATFORM               = sky130hd

export PROCESS = 130

#-----------------------------------------------------
# Tech/Libs
# ----------------------------------------------------
export TECH_LEF = $(PLATFORM_DIR)/lef/sky130_fd_sc_hd.tlef
export SC_LEF = $(PLATFORM_DIR)/lef/sky130_fd_sc_hd_merged.lef

export LIB_FILES = $(PLATFORM_DIR)/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
export GDS_FILES = $(wildcard $(PLATFORM_DIR)/gds/*.gds)

# Dont use cells to ease congestion
# Specify at least one filler cell if none
export DONT_USE_CELLS += \
    sky130_fd_sc_hd__probe_p_8 sky130_fd_sc_hd__probe_n_8 \
    sky130_fd_sc_hd__lpflow_bleeder_1
export DONT_USE_CELLS += sky130_fd_sc_hd__lpflow_*

# Define fill cells
export FILL_CELLS ?= sky130_fd_sc_hd__fill_1 sky130_fd_sc_hd__fill_2

# Set the TIEHI/TIELO cells
# These are used in yosys synthesis to avoid logical 1/0's in the netlist
export TIEHI_CELL_AND_PORT ?= sky130_fd_sc_hd__conb_1 HI
export TIELO_CELL_AND_PORT ?= sky130_fd_sc_hd__conb_1 LO

# Used in synthesis
export MIN_BUF_CELL_AND_PORTS = sky130_fd_sc_hd__buf_4 A X

# Yosys mapping files
export LATCH_MAP_FILE = $(PLATFORM_DIR)/cells_latch_hd.v
export CLKGATE_MAP_FILE = $(PLATFORM_DIR)/cells_clkgate_hd.v
export ADDER_MAP_FILE ?= $(PLATFORM_DIR)/cells_adders_hd.v

export ABC_DRIVER_CELL = sky130_fd_sc_hd__buf_1
export ABC_LOAD_IN_FF = 5

export PLACE_SITE = unithd

ifeq ($(USE_FILL),1)
export DONT_USE_CELLS += sky130_fd_sc_hd__fill_1
endif

export SET_RC_TCL = $(PLATFORM_DIR)/setRC.tcl
