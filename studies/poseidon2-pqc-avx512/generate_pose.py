"""Generate C functions using GCC extended asm for fixed AVX-512 allocation.
Registers 0..t-1 hold the state, 24..31 are scratch. AT&T operand order.
"""
import json
from pathlib import Path

R = 1 << 32
ODD = "%{%%k1%}"
FIX = "%{%%k2%}"


def reg(n):
    return f"%%zmm{n}" if isinstance(n, int) else n


def array(name, values):
    print(f"static const uint32_t {name}[] = {{")
    for i in range(0, len(values), 8):
        print("    " + ", ".join(str(v % R) + "u" for v in values[i:i+8]) + ",")
    print("};")


class Vector:
    def __init__(self, cfg, lazy):
        self.c, self.lazy = cfg, lazy
        self.t, self.p = cfg["t"], cfg["p"]
        self.delta = 2**31 - self.p
        self.bear = self.delta != 1
        self.words = []
        self.code = []

    def emit(self, op, *args):
        self.code.append(op + " " + ", ".join(map(reg, args)))

    def const(self, n, wide=False):
        if wide:
            parts = [n % R, n >> 32]
            for i in range(len(self.words)-1):
                if self.words[i:i+2] == parts:
                    break
            else:
                i = len(self.words)
                self.words.extend(parts)
        else:
            if n not in self.words:
                self.words.append(n)
            i = self.words.index(n)
        return f"{4*i}(%[pool])"

    def bc(self, n, z, wide=False):
        self.emit("vpbroadcastq" if wide else "vpbroadcastd", self.const(n, wide), z)

    def reset(self):
        self.bc(self.p, 31)
        if self.bear:
            self.bc(pow(self.p, -1, R), 30)
        elif self.lazy:
            self.bc(1 << 31, 30)

    def positive(self, x):
        self.emit("vpmovd2m", x, "%%k2")
        self.emit("vpaddd", 31, x, reg(x)+FIX)

    def canonical(self, x):
        self.emit("vpcmpud", "$5", 31, x, "%%k2")
        self.emit("vpsubd", 31, x, reg(x)+FIX)

    def add(self, a, b, dst):
        self.emit("vpaddd", a, b, dst)
        self.canonical(dst)

    def sub(self, a, b, dst):
        self.emit("vpsubd", b, a, dst)
        self.positive(dst)

    def pack(self, a, b, dst, tmp):
        self.emit("vpsllq", "$32", b, tmp)
        self.emit("vpblendmd", tmp, a, reg(dst)+ODD)

    def multiply(self, x, y, z, finish=False):
        # Signed pairs in z24,z25. REDC uses only low dwords of inverse products.
        e = self.emit
        e("vpmuldq", x, y, 24)
        e("vpsrlq", "$32", x, 25)
        if x != y:
            e("vpsrlq", "$32", y, 26)
        e("vpmuldq", 25, 25 if x == y else 26, 25)
        if self.bear:
            for k in (24, 25):
                e("vpmuldq", 30, k, k+2)
            for k in (24, 25):
                e("vpmuldq", 31, k+2, k+2)
            for k in (24, 25):
                e("vpsubq", k+2, k, k)
            e("vpsrlq", "$32", 24, 24)
            e("vpblendmd", 25, 24, reg(z)+ODD)
            if finish or not self.lazy:
                self.positive(z)
        else:
            self.pack(24, 25, 26, 27)
            e("vpsrlq", "$32", 24, 24)
            e("vpblendmd", 25, 24, reg(24)+ODD)
            e("vpshldd", "$1", 26, 24, 24)
            e("vpandd", 31, 26, 26)
            if self.lazy:
                # A square always has a nonnegative high part.
                if x == y:
                    e("vpsubd", 31, 26, 26)
                else:
                    e("vptestnmd", 24, 30, "%%k2")
                    e("vpsubd", 31, 26, reg(26)+FIX)
            e("vpaddd", 24, 26, z)
            if not self.lazy:
                self.canonical(z)

    def sbox(self, x):
        self.emit("vpaddd", f"{4*x}(%[rc])%{{1to16%}}", x, x)
        if not self.lazy:
            self.canonical(x)
        self.multiply(x, x, 28)
        power = self.c["alpha"]
        if power == 7:
            self.multiply(28, 28, 29)
            self.multiply(28, x, 28)
            self.multiply(28, 29, x)
        else:
            if power == 5:
                self.multiply(28, 28, 28)
            self.multiply(28, x, x)

    def block(self, v, wide):
        # ab, cd, s. y0=s+ab+b, y2=s+cd+d, y1=s+b+2c, y3=s+d+2a.
        a, b, c, d = v
        add = (lambda x, y, z: self.emit("vpaddq", x, y, z)) if wide else self.add
        add(a, b, 28)
        add(c, d, 29)
        add(28, 29, 30)
        if wide:
            self.emit("vpaddq", self.const(7*self.p, True)+"%{1to8%}", 30, 30)
        add(a, a, a)
        add(c, c, c)
        add(d, a, a)
        add(b, c, c)
        add(28, b, b)
        add(29, d, d)
        add(30, a, 28)
        add(30, b, a)
        add(30, c, b)
        add(30, d, c)
        self.emit("vmovdqa32", 28, d)

    def fold_pair(self, a, b, dst):
        # Split s into low 31 bits and the quotient. The latter fits a dword.
        e = self.emit
        e("vpsrlq", "$32", a, 28)
        e("vpblendmd", b, 28, reg(28)+ODD)
        self.pack(a, b, dst, 30)
        e("vpshldd", "$1", dst, 28, 28)
        e("vpandd", self.const(2**31-1)+"%{1to16%}", dst, dst)
        if self.bear:
            e("vpmulld", self.const(self.delta)+"%{1to16%}", 28, 28)
        e("vpaddd", 28, dst, dst)
        self.canonical(dst)

    def wide_block(self, v):
        for j, x in enumerate(v):
            self.emit("vpsraq", "$32", x, 24+j)
            self.emit("vpmuldq", self.const(1, True)+"%{1to8%}", x, x)
        self.block(v, True)
        self.block(range(24, 28), True)
        for j, x in enumerate(v):
            self.fold_pair(x, 24+j, x)

    def total(self, v):
        # Result in z24. The input coordinates remain live.
        if not self.lazy:
            for j in range(0, len(v), 4):
                self.add(v[j], v[j+1], 25)
                if j+2 < len(v):
                    self.add(v[j+2], v[j+3], 26)
                    self.add(25, 26, 25)
                if j:
                    self.add(24, 25, 24)
                else:
                    self.emit("vmovdqa32", 25, 24)
            return
        e = self.emit
        self.bc(R-1, 28, True)
        # Two canonical words fit in one unsigned dword. Widen only the pairs.
        for j in range(0, len(v), 2):
            i = j // 2
            x = v[j]
            if j+1 < len(v):
                e("vpaddd", x, v[j+1], 29)
                x = 29
            e("vpandq", 28, x, 26 if i else 24)
            e("vpsrlq", "$32", x, 27 if i else 25)
            if i:
                e("vpaddq", 26, 24, 24)
                e("vpaddq", 27, 25, 25)
        if len(v) > 14 and self.c["alpha"] == 7:
            self.bc(2**31-1, 28, True)
            self.bc(self.delta, 29)
            for x in (24, 25):
                e("vpsrlq", "$31", x, 26)
                e("vpandq", 28, x, x)
                e("vpmuludq", 29, 26, 26)
                e("vpaddq", 26, x, x)
        self.fold_pair(24, 25, 24)

    def external(self):
        for j in range(0, self.t, 4):
            v = range(j, j+4)
            if self.lazy:
                self.wide_block(v)
            else:
                self.block(v, False)
        for j in range(4):
            v = range(j, self.t, 4)
            self.total(v)
            for x in v:
                self.add(24, x, x)
        self.reset()

    def diagonal(self, x, d):
        e = self.emit
        minus = False
        if d in (1, 2, 3, 4, self.p-2, self.p-3, self.p-4):
            m = min(d, self.p-d)
            minus = m != d
            if m > 1:
                self.add(x, x, 25)
                if m == 3:
                    self.add(x, 25, x)
                elif m == 4:
                    self.add(25, 25, x)
                else:
                    (self.sub if minus else self.add)(24, 25, x)
                    return
        elif self.bear:
            inv = pow(d, -1, self.p)
            factor = min(inv, self.p-inv)
            minus = inv != factor
            k = factor.bit_length()-1
            if (1 << k) != factor or (self.p-1) % factor:
                raise ValueError("non-dyadic diagonal")
            e("vpandd", self.const(factor-1)+"%{1to16%}", x, 25)
            e("vpsrld", f"${k}", x, x)
            e("vpmulld", self.const((self.p-1)//factor)+"%{1to16%}", 25, 25)
            self.sub(x, 25, x)
        else:
            k = d.bit_length()-1
            if d != 1 << k:
                raise ValueError("bad rotation")
            e("vpaddd", x, x, 25)
            e("vpshldd", f"${k}", 25, x, x)
            e("vpandd", 31, x, x)
        (self.sub if minus else self.add)(24, x, x)

    def internal(self):
        self.sbox(0)
        if self.lazy:
            self.positive(0)
            # The sum of coordinates 1..t-1 can issue alongside the nonlinear path.
            self.total(range(1, self.t))
            self.sub(24, 0, 25)
            self.add(24, 0, 24)
            self.emit("vmovdqa32", 25, 0)
        else:
            self.total(range(self.t))
        for x, d in enumerate(self.c["diag"]):
            if x or not self.lazy:
                self.diagonal(x, d)
        self.reset()

    def convert(self, finish):
        if self.bear:
            self.bc(1 if finish else R**2 % self.p, 29)
            for x in range(self.t):
                self.multiply(x, 29, x, True)

    def generate(self, constants):
        name = self.c["name"] + ("_delayed" if self.lazy else "_eager")
        e = self.emit
        e("movl", "$43690", "%[cnt]")
        e("kmovw", "%[cnt]", "%%k1")
        self.reset()
        for i in range(self.t):
            e("vmovdqu32", f"{64*i}(%[src])", i)
        self.convert(False)
        self.external()
        for n, rounds in enumerate((4, self.c["rp"], 4)):
            e("movl", f"${rounds}", "%[cnt]")
            e(f"{n+1}:")
            if n == 1:
                self.internal()
                e("addq", "$4", "%[rc]")
            else:
                for x in range(self.t):
                    self.sbox(x)
                self.external()
                e("addq", f"${self.t*4}", "%[rc]")
            e("decl", "%[cnt]")
            e("jnz", f"{n+1}b")
        self.convert(True)
        for i in range(self.t):
            e("vmovdqu32", i, f"{64*i}(%[dst])")
        array(name+"_pool", self.words)
        rc = [(x*(R if self.bear else 1)) % self.p for x in constants]
        array(name+"_rc", [x-self.p if self.lazy else x for x in rc])
        print(f"__attribute__((noinline)) void {name}(uint32_t *out,const uint32_t *in) {{")
        print(f"    const uint32_t *rc = {name}_rc;")
        print("    unsigned cnt;")
        print("    __asm__ volatile(")
        for line in self.code:
            print('        "' + line + '\\n"')
        print('        : [rc] "+&r"(rc), [cnt] "=&r"(cnt)')
        print('        : [src] "r"(in), [dst] "r"(out), [pool] "r"('+name+'_pool)')
        print('        : "cc", "memory", "k1", "k2",')
        print("          " + ", ".join(f'"zmm{i}"' for i in range(32)) + ");\n}")


def main():
    table = []
    for c in json.loads(Path("params.json").read_text()):
        name, p, t = c["name"], c["p"], c["t"]
        rc = sum(c["external"][:4], []) + c["internal"] + sum(c["external"][4:], [])
        array(name+"_rc", rc)
        array(name+"_diag", c["diag"])
        print('__attribute__((noinline,optimize("no-tree-vectorize")))')
        print(f'void {name}_scalar(uint32_t *out,const uint32_t *in) {{')
        print(f'    scalar_impl(out,in,{p},{t},{c["alpha"]},{c["rp"]},{name}_rc,{name}_diag);\n}}')
        for lazy in (False, True):
            Vector(c, lazy).generate(rc)
        table.append(f'    {{"{name}",{p},{t},{name}_scalar,{name}_eager,{name}_delayed}},')
    print("const pose_profile profiles[] = {")
    print("\n".join(table))
    print("};\nconst size_t nprofiles=sizeof profiles/sizeof profiles[0];")


if __name__ == "__main__":
    main()
