"""stripfix —— 线扫带试排修复库。

``Session(d)`` 接手一张独占的 8MiB 原样盘，盘设备提供按字节偏移的全量读写::

    d.read(p, n)  -> bytes        单次 <= 32KiB
    d.write(p, b)                 单次 <= 32KiB

班的位流经 ``feed(bytes)`` 分片送入（分片 <= 32KiB，空片忽略）：

* 包：``b"SR01"`` + u8 条数(1-32) + 条数 x 9 字节指令 + 小端 u32 CRC32
  （CRC 覆盖此前全部包字节）。每班 1-32 包。
* 指令：小端 72 位位域，低起各 23 位依次为 ``lo``、``mid-1``、``hi-1``，
  高 3 位为零。语义：交换当前相邻非空区间 ``[lo, mid)`` 与 ``[mid, hi)``，
  区间内部保持原序（abcde 交换 [1,3) 与 [3,5) 得 adebc）。
* 尾：``b"SE01"`` + 试排全盘的小端 u32 CRC32，且必须紧接流末。

``read(view, p, n)`` 返回 bytes：``"old"`` 读班首原样，``"trial"`` 读已验
整包叠加出的试排（坏包起试排停更，收尾前可查）；查询不做任何盘写。
错视图、负数、越界或 n > 32KiB 抛 ``ValueError``。

``end()`` 收尾：合法尾紧接流末返回 ``"accepted"``，试排物化到盘上，独立读盘
即得试排原样；坏魔数、错条数、非法指令、坏校验、截断、缺尾或尾随字节返回
``"rejected"``，盘保持班首原样。收尾后双视图同盘，下一班同进程照收。

实现要点：班内不落盘，试排用「试排位置 -> 盘位置」的平移分段映射维护，
接受时按指令重放物化，拒绝时无需恢复；全程只占用盘与小堆（分段表 + 指令
清单为 KiB 级），不写临时文件。
"""

import zlib
from bisect import bisect_left, bisect_right

__all__ = ["Session"]

CHUNK = 32 * 1024          # 单次盘读写上限 32KiB
SIZE = 8 * 1024 * 1024     # 盘容量 8MiB
MAX_PER_PKG = 32           # 每包 1-32 条指令
MAX_PER_SHIFT = 32         # 每班 1-32 包

_MAGIC_PKG = b"SR01"
_MAGIC_END = b"SE01"
_MASK23 = (1 << 23) - 1


class _TrialMap:
    """试排位置 -> 盘位置 的分段平移映射（初始为恒等）。"""

    __slots__ = ("size", "starts", "srcs")

    def __init__(self, size):
        self.size = size
        self.starts = [0]   # 各段试排起点，递增，覆盖 [0, size)
        self.srcs = [0]     # 各段对应的盘起点

    def reset(self):
        self.starts = [0]
        self.srcs = [0]

    def apply(self, lo, mid, hi):
        """叠加一次相邻区间交换：[lo,mid) 与 [mid,hi) 互换，内部原序。"""
        starts = self.starts
        srcs = self.srcs
        # 在 lo/mid/hi 处切开分段，保证边界对齐
        for c in (lo, mid, hi):
            if 0 < c < self.size:
                i = bisect_right(starts, c) - 1
                if starts[i] < c:
                    starts.insert(i + 1, c)
                    srcs.insert(i + 1, srcs[i] + (c - starts[i]))
        i_lo = bisect_left(starts, lo)
        i_mid = bisect_left(starts, mid)
        i_hi = bisect_left(starts, hi)
        len_a = mid - lo
        len_b = hi - mid
        ns = starts[:i_lo]
        nv = srcs[:i_lo]
        # 原 [mid,hi) 各段整体前移 len_a，落到 [lo, lo+len_b)
        for i in range(i_mid, i_hi):
            ns.append(starts[i] - len_a)
            nv.append(srcs[i])
        # 原 [lo,mid) 各段整体后移 len_b，落到 [lo+len_b, hi)
        for i in range(i_lo, i_mid):
            ns.append(starts[i] + len_b)
            nv.append(srcs[i])
        ns.extend(starts[i_hi:])
        nv.extend(srcs[i_hi:])
        # 合并盘地址同样相邻的分段，控制分段数
        ms = [ns[0]]
        mv = [nv[0]]
        for s, v in zip(ns[1:], nv[1:]):
            if v - s != mv[-1] - ms[-1]:
                ms.append(s)
                mv.append(v)
        self.starts = ms
        self.srcs = mv

    def segments(self, p, n):
        """把试排区间 [p, p+n) 拆成 (盘位置, 长度) 序列。"""
        starts = self.starts
        srcs = self.srcs
        end = p + n
        i = bisect_right(starts, p) - 1
        last = len(starts) - 1
        while p < end:
            pe = starts[i + 1] if i < last else self.size
            take = pe - p
            if take > end - p:
                take = end - p
            yield srcs[i] + (p - starts[i]), take
            p += take
            i += 1


class Session:
    """一条 8MiB 原样盘上的试排班次会话。"""

    def __init__(self, disk):
        self.d = disk
        self.size = SIZE
        self._map = _TrialMap(SIZE)
        self._reset()

    # ---------------------------------------------------------- 对外接口

    def feed(self, data):
        """送入位流分片（<= 32KiB）；空片忽略。"""
        if not data:
            return
        st = self._state
        if st == "failed":      # 坏包起试排停更，后续字节照收不解析
            return
        if st == "done":        # 合法尾之后只应剩空片
            self._fail()        # 尾随字节
            return
        self._buf += data
        self._parse()

    def read(self, view, p, n):
        """读视图：view 为 "old"（班首）或 "trial"（已验整包试排）。"""
        if view != "old" and view != "trial":
            raise ValueError("unknown view: %r" % (view,))
        if not isinstance(p, int) or not isinstance(n, int):
            raise ValueError("offset and length must be int")
        if p < 0 or n < 0:
            raise ValueError("negative offset or length")
        if n > CHUNK:
            raise ValueError("length exceeds 32KiB")
        if p > self.size or p + n > self.size:
            raise ValueError("read out of range")
        if n == 0:
            return b""
        if view == "old":
            return self._read_disk(p, n)
        parts = []
        for pos, length in self._map.segments(p, n):
            parts.append(self._read_disk(pos, length))
        if len(parts) == 1:
            return parts[0]
        return b"".join(parts)

    def end(self):
        """收尾本班：合法尾紧接流末 -> "accepted"，否则 -> "rejected"。"""
        ok = self._state == "done"
        if ok:
            # 试排物化：按经验证的指令顺序在盘上重放相邻区间交换
            for lo, mid, hi in self._ops:
                self._swap(lo, mid, hi)
        self._reset()
        return "accepted" if ok else "rejected"

    # ---------------------------------------------------------- 解析

    def _reset(self):
        self._buf = bytearray()
        self._state = "magic"   # magic/count/instr/pcrc/tailcrc/done/failed
        self._pkg_count = 0
        self._need = 0          # 当前包指令区字节数
        self._ops = []          # 本班已验整包的指令（按序）
        self._pending = None    # 当前包待校验的指令
        self._pkg_crc = 0       # 当前包 CRC 累计值
        self._map.reset()

    def _fail(self):
        self._state = "failed"
        self._buf = bytearray()
        self._pending = None

    def _parse(self):
        buf = self._buf
        while True:
            st = self._state
            if st == "magic":
                if len(buf) < 4:
                    return
                magic = bytes(buf[:4])
                del buf[:4]
                if magic == _MAGIC_PKG:
                    if self._pkg_count >= MAX_PER_SHIFT:
                        return self._fail()      # 班内超过 32 包
                    self._pkg_crc = zlib.crc32(magic)
                    self._state = "count"
                elif magic == _MAGIC_END:
                    if self._pkg_count < 1:
                        return self._fail()      # 班内至少 1 包
                    self._state = "tailcrc"
                else:
                    return self._fail()          # 坏魔数
            elif st == "count":
                if len(buf) < 1:
                    return
                c = buf[0]
                del buf[:1]
                if c < 1 or c > MAX_PER_PKG:
                    return self._fail()          # 错条数
                self._need = c * 9
                self._pkg_crc = zlib.crc32(bytes((c,)), self._pkg_crc)
                self._state = "instr"
            elif st == "instr":
                need = self._need
                if len(buf) < need:
                    return
                raw = bytes(buf[:need])
                del buf[:need]
                self._pkg_crc = zlib.crc32(raw, self._pkg_crc)
                ops = []
                ap = ops.append
                for off in range(0, need, 9):
                    v = int.from_bytes(raw[off:off + 9], "little")
                    lo = v & _MASK23
                    midm1 = (v >> 23) & _MASK23
                    him1 = (v >> 46) & _MASK23
                    if (v >> 69) or lo > midm1 or midm1 >= him1:
                        return self._fail()      # 非法指令
                    ap((lo, midm1 + 1, him1 + 1))
                self._pending = ops
                self._state = "pcrc"
            elif st == "pcrc":
                if len(buf) < 4:
                    return
                want = int.from_bytes(buf[:4], "little")
                del buf[:4]
                if want != self._pkg_crc:
                    return self._fail()          # 坏校验（包）
                for lo, mid, hi in self._pending:
                    self._map.apply(lo, mid, hi)
                self._ops.extend(self._pending)
                self._pending = None
                self._pkg_count += 1
                self._state = "magic"
            elif st == "tailcrc":
                if len(buf) < 4:
                    return
                want = int.from_bytes(buf[:4], "little")
                del buf[:4]
                if want != self._crc_trial():
                    return self._fail()          # 坏校验（尾）
                self._state = "done"
                if buf:
                    return self._fail()          # 尾随字节
                return
            else:
                return

    # ---------------------------------------------------------- 盘访问（单次 <= 32KiB）

    def _read_disk(self, p, n):
        if n <= CHUNK:
            return bytes(self.d.read(p, n)) if n else b""
        parts = []
        while n > 0:
            c = CHUNK if n > CHUNK else n
            parts.append(bytes(self.d.read(p, c)))
            p += c
            n -= c
        return b"".join(parts)

    def _write_disk(self, p, b):
        n = len(b)
        if n <= CHUNK:
            if n:
                self.d.write(p, b)
            return
        off = 0
        while off < n:
            c = CHUNK if n - off > CHUNK else n - off
            self.d.write(p + off, b[off:off + c])
            off += c

    def _move(self, src, dst, n):
        """盘上搬运 n 字节，允许区间交叠。"""
        if n <= 0 or src == dst:
            return
        read = self.d.read
        write = self.d.write
        if dst < src:                    # 前向拷贝
            off = 0
            while off < n:
                c = CHUNK if n - off > CHUNK else n - off
                write(dst + off, read(src + off, c))
                off += c
        else:                            # 后向拷贝
            off = n
            while off > 0:
                c = CHUNK if off > CHUNK else off
                off -= c
                write(dst + off, read(src + off, c))

    def _exchange(self, u, v, n):
        """交换盘上两段等长且不交叠的区间。"""
        read = self.d.read
        write = self.d.write
        off = 0
        while off < n:
            c = CHUNK if n - off > CHUNK else n - off
            a = read(u + off, c)
            b = read(v + off, c)
            write(u + off, b)
            write(v + off, a)
            off += c

    def _swap(self, lo, mid, hi):
        """盘上交换相邻区间 [lo,mid) 与 [mid,hi)（原地旋转）。"""
        p = lo
        x = mid - lo
        y = hi - mid
        while x > 0 and y > 0:
            if x <= CHUNK or y <= CHUNK:
                if x <= y:               # 短块入内存，长块整体平移
                    tmp = self._read_disk(p, x)
                    self._move(p + x, p, y)
                    self._write_disk(p + y, tmp)
                else:
                    tmp = self._read_disk(p + x, y)
                    self._move(p, p + y, x)
                    self._write_disk(p, tmp)
                return
            if x < y:                    # 欧几里得式等长块交换
                self._exchange(p, p + x, x)
                p += x
                y -= x
            elif x > y:
                self._exchange(p + x - y, p + x, y)
                x -= y
            else:
                self._exchange(p, p + x, x)
                return

    # ---------------------------------------------------------- 校验

    def _crc_trial(self):
        """试排全盘的 CRC32（只读盘，经分段映射）。"""
        crc = 0
        read = self.d.read
        for pos, length in self._map.segments(0, self.size):
            while length > 0:
                c = CHUNK if length > CHUNK else length
                crc = zlib.crc32(read(pos, c), crc)
                pos += c
                length -= c
        return crc
