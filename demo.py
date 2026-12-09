#!/usr/bin/env python3
"""stripfix 演示：坏尾受控拒绝，合法班次正常解码，并实读接缝。

场景：8MiB 盘分为 A/B/C 三段。先送一个尾校验坏的班次展示受控拒绝
（盘保持班首原样），再送合法班次交换 B、C 两段，收尾前用 old/trial
双视图实读两处接缝，收尾后独立读盘核对试排原样落盘。
"""

import sys
import zlib

import stripfix

N = 8 << 20
CHUNK = 32 << 10


class Disk:
    """8MiB 模拟盘：按字节偏移全量读写，单次 <= 32KiB。"""

    def __init__(self, data):
        assert len(data) == N
        self.data = bytearray(data)

    def read(self, p, n):
        assert 0 <= p and 0 <= n <= CHUNK and p + n <= N, (p, n)
        return bytes(self.data[p:p + n])

    def write(self, p, b):
        assert 0 <= p and len(b) <= CHUNK and p + len(b) <= N, (p, len(b))
        self.data[p:p + len(b)] = bytes(b)


def enc_instr(lo, mid, hi):
    return (lo | ((mid - 1) << 23) | ((hi - 1) << 46)).to_bytes(9, "little")


def enc_package(ops):
    body = bytearray(b"SR01")
    body.append(len(ops))
    for lo, mid, hi in ops:
        body += enc_instr(lo, mid, hi)
    body += zlib.crc32(bytes(body)).to_bytes(4, "little")
    return bytes(body)


def enc_tail(trial):
    return b"SE01" + zlib.crc32(bytes(trial)).to_bytes(4, "little")


def model_apply(model, ops):
    for lo, mid, hi in ops:
        model[lo:hi] = model[mid:hi] + model[lo:mid]


def show(label, b, seam=None):
    text = "".join(chr(c) if 32 <= c < 127 else "." for c in b)
    if seam is not None:
        text = text[:seam] + "|" + text[seam:]
    print("    %-24s %s" % (label, text))


def main():
    ok = True

    print("== [0] 规格小例：abcde 交换 [1,3) 与 [3,5) ==")
    d0 = Disk(b"abcde" + bytes(N - 5))
    s0 = stripfix.Session(d0)
    ops0 = [(1, 3, 5)]
    m0 = bytearray(d0.data)
    model_apply(m0, ops0)
    s0.feed(enc_package(ops0) + enc_tail(m0))
    print("    trial[:5] =", s0.read("trial", 0, 5))
    print("    end()     =", s0.end())
    print("    disk[:5]  =", bytes(d0.data[:5]))
    ok = ok and bytes(d0.data[:5]) == b"adebc"

    # 盘面：A(2MiB) B(3MiB) C(3MiB)
    A_END = 2 << 20
    B_END = 5 << 20
    data = bytearray(N)
    data[:A_END] = b"A" * A_END
    data[A_END:B_END] = b"B" * (B_END - A_END)
    data[B_END:] = b"C" * (N - B_END)
    disk = Disk(data)
    crc0 = zlib.crc32(bytes(disk.data))
    s = stripfix.Session(disk)
    ops = [(A_END, B_END, N)]                      # 交换 B、C 两段
    model = bytearray(data)
    model_apply(model, ops)
    good_tail = enc_tail(model)

    print("== [1] 坏尾班次：受控拒绝 ==")
    bad_tail = good_tail[:-1] + bytes([good_tail[-1] ^ 0xFF])
    s.feed(enc_package(ops) + bad_tail)
    r = s.end()
    crc1 = zlib.crc32(bytes(disk.data))
    print("    end() = %s" % r)
    print("    盘 CRC32 %08x -> %08x（保持班首原样）" % (crc0, crc1))
    ok = ok and r == "rejected" and disk.data == data

    print("== [2] 合法班次：交换 [0x%x,0x%x) 与 [0x%x,0x%x)，实读接缝 =="
          % (A_END, B_END, B_END, N))
    s.feed(enc_package(ops))
    for seam in (A_END, B_END):
        show("old   @0x%x" % seam, s.read("old", seam - 10, 20), 10)
        show("trial @0x%x" % seam, s.read("trial", seam - 10, 20), 10)
    s.feed(good_tail)
    r = s.end()
    print("    end() = %s" % r)
    ok = ok and r == "accepted"
    for seam in (A_END, B_END):
        got = disk.read(seam - 10, 20)             # 独立读盘
        show("disk  @0x%x" % seam, got, 10)
        ok = ok and got == s.read("trial", seam - 10, 20)
    ok = ok and disk.read(A_END - 1, 2) == b"AC"   # 接缝 1：A|C
    ok = ok and disk.read(B_END - 1, 2) == b"CB"   # 接缝 2：C|B
    ok = ok and zlib.crc32(bytes(disk.data)) == zlib.crc32(bytes(model))

    print("demo", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
