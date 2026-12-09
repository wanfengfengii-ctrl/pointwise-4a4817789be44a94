#!/usr/bin/env python3
"""stripfix 核验入口。

覆盖：规格小例、参数校验、种子 9173 满盘两班（各 32 包 x 32 条，先坏尾后
好尾）、坏包停更、各类畸形流拒绝、随机多班物化对照、查询零盘写、
tracemalloc 峰值增量 <= 2MiB。任一检查失败以非零退出。
"""

import random
import sys
import zlib

import stripfix

N = 8 << 20          # 8MiB
CHUNK = 32 << 10     # 32KiB

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("  FAIL %s" % msg)


class Disk:
    """8MiB 模拟盘：按字节偏移全量读写，单次 <= 32KiB（越界/超长触发断言）。"""

    def __init__(self, data):
        assert len(data) == N
        self.data = bytearray(data)
        self.read_calls = 0
        self.write_calls = 0

    def read(self, p, n):
        assert 0 <= p and 0 <= n <= CHUNK and p + n <= N, (p, n)
        self.read_calls += 1
        return bytes(self.data[p:p + n])

    def write(self, p, b):
        b = bytes(b)
        assert 0 <= p and len(b) <= CHUNK and p + len(b) <= N, (p, len(b))
        self.data[p:p + len(b)] = b
        self.write_calls += 1


# ---------------------------------------------------------------- 编码助手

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
    """在 bytearray 模型上应用指令序列（独立参照实现）。"""
    for lo, mid, hi in ops:
        model[lo:hi] = model[mid:hi] + model[lo:mid]


def gen_ops(rng, n):
    ops = []
    for _ in range(n):
        lo = rng.randrange(0, N - 2)
        mid = rng.randrange(lo + 1, N - 1)
        hi = rng.randrange(mid + 1, N + 1)
        ops.append((lo, mid, hi))
    return ops


def gen_shift(rng, n_pkg, n_instr):
    """n_pkg 个包、每包 n_instr 条指令：返回 (按包分组, 平铺指令)。"""
    pkgs = []
    flat = []
    for _ in range(n_pkg):
        ops = gen_ops(rng, n_instr)
        pkgs.append(ops)
        flat.extend(ops)
    return pkgs, flat


def feed_chunks(sess, data, rng=None):
    """分片送入（每片 <= 32KiB），夹杂空片（空片应被忽略）。"""
    i = 0
    while i < len(data):
        c = len(data) - i
        if rng is not None:
            c = min(c, rng.randrange(1, CHUNK + 1))
        else:
            c = min(c, CHUNK)
        sess.feed(data[i:i + c])
        i += c
        if rng is not None and rng.random() < 0.05:
            sess.feed(b"")


def spot_reads(sess, old_model, trial_model, rng, count, seams=()):
    """随机点 + 接缝点比对双视图；全部一致返回 True。"""
    for _ in range(count):
        p = rng.randrange(0, N - CHUNK)
        n = rng.randrange(1, CHUNK + 1)
        if sess.read("old", p, n) != bytes(old_model[p:p + n]):
            return False
        if sess.read("trial", p, n) != bytes(trial_model[p:p + n]):
            return False
    for c in seams:
        for base in (c - 1, c - 7, c):
            p = max(0, min(N - 64, base))
            if sess.read("trial", p, 64) != bytes(trial_model[p:p + 64]):
                return False
            if sess.read("old", p, 64) != bytes(old_model[p:p + 64]):
                return False
    return True


# ---------------------------------------------------------------- 用例

def t_spec_example():
    print("[t_spec_example] abcde 交换 [1,3) 与 [3,5)")
    disk = Disk(b"abcde" + bytes(N - 5))
    s = stripfix.Session(disk)
    ops = [(1, 3, 5)]
    model = bytearray(disk.data)
    model_apply(model, ops)
    stream = enc_package(ops) + enc_tail(model)
    s.feed(stream[:7])
    s.feed(b"")                          # 空片忽略
    s.feed(bytearray(stream[7:]))        # bytearray 分片同样接收
    check(s.read("trial", 0, 5) == b"adebc", "trial reads adebc")
    check(s.read("old", 0, 5) == b"abcde", "old reads abcde")
    check(s.end() == "accepted", "end() accepted")
    check(bytes(disk.data[:5]) == b"adebc", "disk materialized")
    check(s.read("trial", 0, 5) == b"adebc" and s.read("old", 0, 5) == b"adebc",
          "both views match disk after end")


def t_value_errors():
    print("[t_value_errors] 错视图/负数/越界/n>32KiB -> ValueError")
    disk = Disk(bytes(N))
    s = stripfix.Session(disk)
    bad_calls = [
        lambda: s.read("new", 0, 1),      # 错视图
        lambda: s.read(b"old", 0, 1),
        lambda: s.read("", 0, 1),
        lambda: s.read("old", -1, 1),     # 负数
        lambda: s.read("trial", 0, -1),
        lambda: s.read("old", 0, CHUNK + 1),   # n > 32KiB
        lambda: s.read("trial", N, 1),         # 越界
        lambda: s.read("old", N - CHUNK + 1, CHUNK),
        lambda: s.read("old", N + 1, 0),
        lambda: s.read("old", 0.5, 1),
        lambda: s.read("old", 0, "x"),
    ]
    for i, fn in enumerate(bad_calls):
        try:
            fn()
            check(False, "case %d raised ValueError" % i)
        except ValueError:
            pass
        except Exception as e:  # noqa: BLE001
            check(False, "case %d raised ValueError (got %r)" % (i, e))
    check(True, "%d bad-argument cases all raised ValueError" % len(bad_calls))
    check(s.read("old", N, 0) == b"", "empty read at end of disk")
    check(s.read("trial", 0, 0) == b"", "empty read at start")
    check(s.read("old", 0, CHUNK) == bytes(CHUNK), "full 32KiB read allowed")


def t_seeded_two_shifts():
    print("[t_seeded_two_shifts] 种子9173 满盘 两班各32包x32条 先坏尾后好尾")
    rng = random.Random(9173)
    disk0 = rng.randbytes(N)                     # 满盘
    pkgs1, flat1 = gen_shift(rng, 32, 32)        # 班 1：32 包 x 32 条
    pkgs2, flat2 = gen_shift(rng, 32, 32)        # 班 2：32 包 x 32 条

    disk = Disk(disk0)
    s = stripfix.Session(disk)

    # ---- 班 1：32 包全合法，尾 CRC 坏 -> rejected，盘恢复班首原样
    model1 = bytearray(disk0)
    model_apply(model1, flat1)
    good_tail1 = enc_tail(model1)
    bad_tail1 = b"SE01" + (int.from_bytes(good_tail1[4:], "little")
                           ^ 0x5A5A5A5A).to_bytes(4, "little")
    stream1 = b"".join(enc_package(p) for p in pkgs1) + bad_tail1

    w0 = disk.write_calls
    feed_chunks(s, stream1, random.Random(101))
    check(disk.write_calls == w0, "shift1: feed/read cause zero disk writes")
    seams1 = [x for op in flat1[:6] for x in op]
    check(spot_reads(s, disk0, model1, random.Random(202), 40, seams1),
          "shift1: trial reflects all 32 verified pkgs; old == shift start")
    check(s.end() == "rejected", "shift1: bad tail -> rejected")
    check(bytes(disk.data) == disk0, "shift1: disk restored to shift start")
    check(disk.write_calls == w0, "shift1: reject writes nothing")
    check(spot_reads(s, disk0, disk0, random.Random(203), 8),
          "shift1: both views == disk after reject")

    # ---- 班 2：同进程照收，好尾 -> accepted，独立读盘得试排原样
    model2 = bytearray(disk0)                    # 班 1 被拒，班首仍是 disk0
    rr = random.Random(303)
    w0 = disk.write_calls
    ok = True
    for k, ops in enumerate(pkgs2):
        feed_chunks(s, enc_package(ops), rr)
        model_apply(model2, ops)
        if k % 8 == 7 or k == 31:
            seams = [x for op in ops[:2] for x in op]
            ok = ok and spot_reads(s, disk0, model2, rr, 6, seams)
    check(ok, "shift2: views track verified packages mid-shift")
    s.feed(b"")
    s.feed(enc_tail(model2))
    check(disk.write_calls == w0, "shift2: zero disk writes before end")
    check(s.end() == "accepted", "shift2: good tail -> accepted")
    check(disk.write_calls > w0, "shift2: accept materializes to disk")
    check(bytes(disk.data) == bytes(model2),
          "shift2: independent disk read == trial")
    check(spot_reads(s, model2, model2, random.Random(404), 20),
          "shift2: both views == disk after accept")


def t_bad_package_freeze():
    print("[t_bad_package_freeze] 坏包起试排停更，收尾后双视图同盘")
    rng = random.Random(4242)
    disk0 = rng.randbytes(N)
    disk = Disk(disk0)
    s = stripfix.Session(disk)
    p1 = gen_ops(rng, 5)
    p2 = gen_ops(rng, 5)
    p3 = gen_ops(rng, 5)
    model = bytearray(disk0)
    model_apply(model, p1)                       # 只有 p1 应验

    s.feed(enc_package(p1))
    bad = bytearray(enc_package(p2))
    bad[-1] ^= 0xFF                              # 坏包校验
    s.feed(bytes(bad))
    check(spot_reads(s, disk0, model, rng, 20),
          "trial frozen at p1 after bad pkg")
    s.feed(enc_package(p3))                      # 坏包之后不再更新
    s.feed(enc_tail(model))                      # 即便尾与冻结试排自洽
    check(spot_reads(s, disk0, model, rng, 20),
          "later good pkg ignored")
    check(s.end() == "rejected", "bad pkg shift -> rejected")
    check(bytes(disk.data) == disk0, "disk restored after reject")
    check(s.read("trial", 999, 1000) == disk0[999:999 + 1000],
          "both views match disk after close")


def t_malformed():
    print("[t_malformed] 各类畸形流 -> rejected，下一班同进程照收")
    rng = random.Random(777)
    disk0 = rng.randbytes(N)
    disk = Disk(disk0)
    s = stripfix.Session(disk)
    good_ops = [(100, 2000, 3000), (0, 1, N)]
    good_pkg = enc_package(good_ops)
    good_model = bytearray(disk0)
    model_apply(good_model, good_ops)
    good_tail = enc_tail(good_model)

    cases = []
    cases.append(("bad magic", b"XX01" + good_pkg[4:] + good_tail))
    cases.append(("count 0", b"SR01\x00"
                  + zlib.crc32(b"SR01\x00").to_bytes(4, "little") + good_tail))
    body33 = bytearray(b"SR01\x21") + b"\x00" * (33 * 9)
    body33 += zlib.crc32(bytes(body33)).to_bytes(4, "little")
    cases.append(("count 33", bytes(body33) + good_tail))
    # 非法指令：高 3 位非零 / lo==mid / mid==hi / lo>mid（包 CRC 本身正确）
    for name, v in [
        ("instr top bits", 1 | (2 << 23) | (4 << 46) | (1 << 69)),
        ("instr lo==mid", 5 | (4 << 23) | (9 << 46)),
        ("instr mid==hi", 1 | (2 << 23) | (2 << 46)),
        ("instr lo>mid", 10 | (2 << 23) | (9 << 46)),
    ]:
        body = bytearray(b"SR01\x01") + v.to_bytes(9, "little")
        body += zlib.crc32(bytes(body)).to_bytes(4, "little")
        cases.append((name, bytes(body) + good_tail))
    bad_pkg = bytearray(good_pkg)
    bad_pkg[-1] ^= 0xFF
    cases.append(("bad pkg crc", bytes(bad_pkg) + good_tail))
    cases.append(("no pkg crc", good_pkg[:-4]))
    cases.append(("truncated instr", good_pkg[:10]))
    cases.append(("truncated tail", good_pkg + good_tail[:5]))
    cases.append(("missing tail", good_pkg))
    cases.append(("trailing bytes", good_pkg + good_tail + b"x"))
    cases.append(("zero packages", good_tail))
    many = b"".join(enc_package([(0, 1, 2)]) for _ in range(33))
    cases.append(("33 packages", many + good_tail))
    bad_tail = b"SE01" + (zlib.crc32(bytes(good_model)) ^ 1).to_bytes(4, "little")
    cases.append(("bad tail crc", good_pkg + bad_tail))
    cases.append(("bad tail magic", good_pkg + b"SE02" + good_tail[4:]))
    cases.append(("empty shift", b""))

    ok_all = True
    for idx, (name, stream) in enumerate(cases):
        w0 = disk.write_calls
        feed_chunks(s, stream, random.Random(5000 + idx))
        r = s.end()
        ok = (r == "rejected" and bytes(disk.data) == disk0
              and disk.write_calls == w0)
        check(ok, "%-18s -> rejected, disk intact" % name)
        ok_all = ok_all and ok
        # 下一班同进程照收：合法班次仍可接受
        feed_chunks(s, good_pkg + good_tail, random.Random(1))
        r = s.end()
        ok = (r == "accepted" and bytes(disk.data) == bytes(good_model))
        check(ok, "%-18s -> next shift accepted" % name)
        ok_all = ok_all and ok
        disk.data[:] = disk0                       # 复位盘面供下一用例
    return ok_all


def t_random_shifts():
    print("[t_random_shifts] 随机多班（含边界指令）物化对照")
    rng = random.Random(20261209)
    disk0 = rng.randbytes(N)
    disk = Disk(disk0)
    s = stripfix.Session(disk)
    model = bytearray(disk0)

    def edge_instr():
        if rng.random() < 0.2:
            c = rng.randrange(6)
            if c == 0:
                return (0, 1, 2)
            if c == 1:
                return (0, 1, N)
            if c == 2:
                return (0, N - 1, N)
            if c == 3:
                return (N - 2, N - 1, N)
            if c == 4:
                return (0, N // 2, N)
            return (0, rng.randrange(1, N), N)
        lo = rng.randrange(0, N - 2)
        mid = rng.randrange(lo + 1, N - 1)
        hi = rng.randrange(mid + 1, N + 1)
        return (lo, mid, hi)

    for shift_no in range(3):
        shift_start = bytes(model)
        n_pkg = rng.randrange(1, 9)
        stream = bytearray()
        seams = []
        for _ in range(n_pkg):
            ops = [edge_instr() for _ in range(rng.randrange(1, 9))]
            stream += enc_package(ops)
            model_apply(model, ops)
            seams.extend(x for op in ops[:2] for x in op)
        tail = enc_tail(model)
        feed_chunks(s, bytes(stream), rng)         # 先送包
        check(spot_reads(s, shift_start, model, rng, 10, seams[:12]),
              "random shift %d: old==shift start, trial==model" % shift_no)
        feed_chunks(s, tail, rng)                  # 再送尾
        check(s.end() == "accepted", "random shift %d accepted" % shift_no)
        check(bytes(disk.data) == bytes(model),
              "random shift %d disk == model" % shift_no)
        check(spot_reads(s, model, model, rng, 10),
              "random shift %d: views == disk after accept" % shift_no)


def t_memory():
    print("[t_memory] 导入备料后 tracemalloc 峰值增量 <= 2MiB")
    import tracemalloc

    rng = random.Random(9173)
    data = rng.randbytes(N)
    pkgs, flat = gen_shift(random.Random(555), 32, 32)
    model = bytearray(data)
    model_apply(model, flat)
    stream = b"".join(enc_package(p) for p in pkgs) + enc_tail(model)
    del model, pkgs, flat
    disk = Disk(data)

    tracemalloc.start()
    try:
        import stripfix as sf                      # 导入
        s = sf.Session(disk)                       # 备料
        base = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        feed_chunks(s, stream, random.Random(66))
        rr = random.Random(77)
        for _ in range(64):
            p = rr.randrange(0, N - CHUNK)
            s.read("trial", p, CHUNK)
            s.read("old", p, 1000)
        r = s.end()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    inc = peak - base
    check(r == "accepted", "memory-phase shift accepted")
    check(inc <= 2 << 20,
          "tracemalloc peak increment %.1f KiB <= 2MiB" % (inc / 1024.0))


def main():
    tests = [
        t_spec_example,
        t_value_errors,
        t_seeded_two_shifts,
        t_bad_package_freeze,
        t_malformed,
        t_random_shifts,
        t_memory,
    ]
    for t in tests:
        t()
    print()
    if FAILURES:
        print("VERIFY FAILED: %d check(s) failed" % len(FAILURES))
        return 1
    print("VERIFY PASSED: all checks green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
