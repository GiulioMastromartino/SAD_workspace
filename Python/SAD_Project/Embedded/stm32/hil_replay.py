# hil_replay.py -- Renode in-process replay of a pre-generated trace (Approach 3).
import struct, time

TRACE = "/Users/giuliomastromartino/Documents/Polimi/MAGISTRALE/SAD/Project/Python/SAD_Project/Embedded/stm32/hil/trace.bin"
RESULT = "/Users/giuliomastromartino/Documents/Polimi/MAGISTRALE/SAD/Project/Python/SAD_Project/Embedded/stm32/hil/result.bin"

IN_BASE   = 0x24001000
CMD_ADDR  = 0x24001040
STAT_ADDR = 0x24001044
ATT_RES   = 0x24001048
QRA_RES   = 0x24001058

m = monitor.Machine
sb = m.SystemBus

def rd(addr):
    u = sb.ReadDoubleWord(addr)
    return u & 0xFFFFFFFF

def wr(addr, val):
    sb.WriteDoubleWord(addr, val)

def f2u(f):
    u = struct.unpack("<I", struct.pack("<f", float(f)))[0]
    if u >= 0x80000000:
        u -= 0x100000000
    return u

def u2f(u):
    u = u & 0xFFFFFFFF
    return struct.unpack("<f", struct.pack("<I", u))[0]

def step(frame_bytes):
    vals = struct.unpack("<16f", frame_bytes)
    for i in range(16):
        wr(IN_BASE + (i << 2), f2u(vals[i]))
    wr(STAT_ADDR, 0)
    wr(CMD_ADDR, 1)
    for _ in range(10000):
        if rd(STAT_ADDR) == 1 and rd(CMD_ADDR) == 0:
            break
        time.sleep(0.001)
    if rd(STAT_ADDR) != 1:
        raise RuntimeError("MCU did not acknowledge step")
    att = [u2f(rd(ATT_RES + (i << 2))) for i in range(4)]
    qra = [u2f(rd(QRA_RES + (i << 2))) for i in range(4)]
    return att, qra

def main():
    data = open(TRACE, "rb").read()
    n = len(data) >> 6
    print("replay: %d steps" % n)
    out = open(RESULT, "wb")
    for k in range(n):
        frame = data[k << 6:(k + 1) << 6]
        att, qra = step(frame)
        out.write(struct.pack("<ffffffff", att[0], att[1], att[2], att[3],
                              qra[0], qra[1], qra[2], qra[3]))
        out.flush()
        if k % 50 == 0 or k == n - 1:
            print("step %d/%d done" % (k + 1, n))
    out.close()
    print("wrote " + RESULT)

main()
