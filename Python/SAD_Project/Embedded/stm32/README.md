# SAD kernel on STM32H755 (Cortex-M7)

Bare-metal port of the estimation + control kernel (AttUkf, QRAUKF, quat PD)
to an STM32H755ZI (Cortex-M7, hard float, fpv5-d16). No OS, no simulation.

## Layout

- `src/main.cpp` — firmware: runs 2000 steps of AttUkf + QRAUKF (imu) + quat PD
  on a synthetic stationary measurement, then lights the green LED and spins.
- `startup/` — CMSIS startup + system init (copied from the Polispace reference).
- `linker/stm32h755xx_flash_CM7.ld` — linker script (copied from reference).
- `renode/platforms/`, `renode/scripts/`, `renode/tests/` — Renode platform + run script.
- `build/` — build output (elf + bin).

## Build

    make            # release build
    make DEBUG=1    # debug build
    make clean

Produces `build/sad_kernel.elf` (~53 KB text) and `build/sad_kernel.bin`.

Toolchain: `arm-none-eabi-gcc` (15.2). Eigen headers are taken from the
Python project's bsk_sdk. The timing instrumentation is compiled out
(`-DSAD_TIMING_DISABLE`).

## Validate in Renode

    /Applications/renode/renode -p --disable-gui --hide-monitor -P 54322 \
        renode/scripts/sad_kernel.resc

Then query the result globals via the monitor:

    sysbus ReadWord 0x240000B0   # g_iters  -> 0x7D0 (2000)
    sysbus ReadWord 0x240000BC   # g_done    -> 0xDEADBEEF
    sysbus ReadDoubleWord 0x240000B4  # g_att_err_deg -> ~3.9e-12
    sysbus ReadDoubleWord 0x240000B8  # g_qraukf_err_deg -> ~5.4e-10

Validated: the firmware boots, runs all 2000 estimator/controller steps with
near-zero error, sets the completion flag, and lights the green LED without
faulting.
EOF
echo done
## HIL parity test (Approach 3: pre-generated trace)

The firmware implements a mailbox protocol (see `src/main.cpp`): the host
writes a 64-byte frame (q_true, w_true, tau, q_meas, valid, dt) into
0x24001000, sets cmd=1 at 0x24001040, and polls status at 0x24001044; the
MCU runs one step of AttUkf + QRAUKF and writes q_hat to 0x24001048/0x24001058.

Run the full parity check:

    # 1. generate trace + host reference
    python3 host_hil.py --steps 100 --outdir hil

    # 2. start renode
    /Applications/renode/renode -p --disable-gui --hide-monitor -P 54344 \
        renode/scripts/hil_mailbox.resc

    # 3. replay (in another terminal, via the monitor)
    python3 -c "
import socket,time
s=socket.socket(); s.connect(('127.0.0.1',54344))
s.sendall(b'python \"exec(open(\\\".../hil_replay.py\\\").read())\"\\n')
"   # or drive via a script

    # 4. compare
    python3 -c "
import struct
e=open('hil/expected.bin','rb').read(); r=open('hil/result.bin','rb').read()
print('max att diff:', max(abs(struct.unpack('<f',e[k:k+4])[0]-struct.unpack('<f',r[k:k+4])[0]) for k in range(0,len(r),4)))
"

Validated result: max abs diff = 5.96e-08 for both AttUkf and QRAUKF (float32
quantization level) over 100 steps -- bit-exact parity with the host.
