# Embedded kernel (estimation + control only)

This directory contains a standalone, self-contained build of the **estimation
and control algorithms only** — no simulation, no sensors, no actuators, no
mission batch, no Python bindings.

Contents:

- `libsad_embedded.dylib` — the single shared kernel (macOS). Exports
  `sad::att_ukf_*`, `sad::qraukf_*` and `sad::quatpd_*` (init / step / reset)
  plus their state/param types. Links only against `libc++` and `libSystem`,
  so it can be dropped into an embedded target.
- `include/{core,estimation,control}/` — the headers needed to call it.
- `CMakeLists.txt` — rebuild with `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build`.

Size: ~146 KB (Release, stripped). Compare with the full Python kernel
`sad_py.cpython-311-darwin.so` (984 KB), which also carries the simulation,
sensors, actuators, environment, guidance, mission and python bindings.

The QRAUKF (opt-in) and the AttUkf are both included; select between them via
`QraUkfParams::enabled` / `AttUkfParams` usage at the call site, exactly as
in `cpp/simulation/sad_single_run.cpp`.

## STM32 port

`stm32/` contains a bare-metal port to STM32H755 (Cortex-M7, hard float),
built with `arm-none-eabi-gcc` and validated in Renode. See `stm32/README.md`.
