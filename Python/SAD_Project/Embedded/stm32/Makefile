# Makefile -- SAD estimator + control kernel on STM32H755 (Cortex-M7)

TARGET = sad_kernel

DEBUG ?= 0
ifeq ($(DEBUG),1)
  OPT = -Og -g3
else
  OPT = -O2 -g
endif

BUILD_DIR = build
SAD_ROOT  = $(abspath $(dir $(lastword $(MAKEFILE_LIST)))../..)
REF_ROOT  = /Users/giuliomastromartino/Documents/Polispace/Distributed/Distributed
MICRO     = $(REF_ROOT)/microroseth

EIGEN = $(SAD_ROOT)/../env/lib/python3.1/site-packages/bsk_sdk/include/eigen3
ifeq ($(wildcard $(EIGEN)/Eigen/Dense),)
  EIGEN = $(SAD_ROOT)/../env/lib/python3.11/site-packages/bsk_sdk/include/eigen3
endif

CPU = -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard
CFLAGS   = $(CPU) $(OPT) -Wall -Wextra -DSTM32H755xx -DCORE_CM7 -DARM_MATH_CM7 -DSAD_TIMING_DISABLE \
           -I$(SAD_ROOT)/cpp -I$(SAD_ROOT)/cpp/core -I$(SAD_ROOT)/cpp/estimation \
           -I$(SAD_ROOT)/cpp/control -I$(SAD_ROOT)/cpp/dynamics -I$(EIGEN) \
           -I$(MICRO)/CM7/Core/Inc \
           -I$(MICRO)/Drivers/CMSIS/Device/ST/STM32H7xx/Include \
           -I$(MICRO)/Drivers/CMSIS/Include \
           -Iinc -Istartup
CXXFLAGS = $(CFLAGS) -std=c++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics

LDSCRIPT = linker/stm32h755xx_flash_CM7.ld
LDFLAGS  = $(CPU) -T$(LDSCRIPT) -Wl,--gc-sections -Wl,-Map=$(BUILD_DIR)/$(TARGET).map \
           -specs=nosys.specs -specs=nano.specs -lm -lstdc++ -lc -lgcc

C_SOURCES = \
    startup/system_stm32h7xx.c

CPP_SOURCES = \
    src/main.cpp \
    $(SAD_ROOT)/cpp/estimation/sad_att_ukf.cpp \
    $(SAD_ROOT)/cpp/estimation/sad_qraukf.cpp \
    $(SAD_ROOT)/cpp/control/sad_controller_quat_pd.cpp

ASM_SOURCES = \
    startup/startup_stm32h755xx.s

all: $(BUILD_DIR)/$(TARGET).elf

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)/startup $(BUILD_DIR)/src

$(BUILD_DIR)/startup/%.o: startup/%.c | $(BUILD_DIR)
	arm-none-eabi-gcc $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/startup/%.o: startup/%.s | $(BUILD_DIR)
	arm-none-eabi-gcc $(CPU) -c $< -o $@

$(BUILD_DIR)/src/%.o: src/%.cpp | $(BUILD_DIR)
	arm-none-eabi-g++ $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/sad_att_ukf.o: $(SAD_ROOT)/cpp/estimation/sad_att_ukf.cpp | $(BUILD_DIR)
	arm-none-eabi-g++ $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/sad_qraukf.o: $(SAD_ROOT)/cpp/estimation/sad_qraukf.cpp | $(BUILD_DIR)
	arm-none-eabi-g++ $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/sad_controller_quat_pd.o: $(SAD_ROOT)/cpp/control/sad_controller_quat_pd.cpp | $(BUILD_DIR)
	arm-none-eabi-g++ $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/$(TARGET).elf: $(BUILD_DIR)/startup/system_stm32h7xx.o \
                            $(BUILD_DIR)/startup/startup_stm32h755xx.o \
                            $(BUILD_DIR)/src/main.o \
                            $(BUILD_DIR)/sad_att_ukf.o \
                            $(BUILD_DIR)/sad_qraukf.o \
                            $(BUILD_DIR)/sad_controller_quat_pd.o
	arm-none-eabi-g++ $(LDFLAGS) $^ -o $@
	arm-none-eabi-size $@
	arm-none-eabi-objcopy -O binary $@ $(BUILD_DIR)/$(TARGET).bin

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
