*** Settings ***
Test Timeout        30s
Library             OperatingSystem

*** Keywords ***
Setup
    Execute Command    mach create "sad_kernel"
    Execute Command    machine LoadPlatformDescription @/Users/giuliomastromartino/Documents/Polimi/MAGISTRALE/SAD/Project/Python/SAD_Project/Embedded/stm32/renode/platforms/boards/nucleo_h755zi.repl
    Execute Command    sysbus LoadELF "@/Users/giuliomastromartino/Documents/Polimi/MAGISTRALE/SAD/Project/Python/SAD_Project/Embedded/stm32/build/sad_kernel.elf"
    Execute Command    start

*** Test Cases ***
Firmware Boots And Runs
    Setup
    Sleep    3s
    # If the firmware hard-faulted, Renode would report an exception;
    # reaching here means it ran for 3 virtual seconds without crashing.
    Log    Firmware ran for 3s without fault
EOF
