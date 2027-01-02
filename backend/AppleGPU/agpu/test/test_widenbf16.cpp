// bfloat locals become float registers, narrowed where they are read.
#include "agpu/emit/EmitWidenBf16.h"
#include "harness.h"
#include "render.h"

using namespace agpu;
using namespace agpu::msl;
using agpu_test::render;

namespace {

Type bf16() { return Type::scalar(Scalar::BF16); }

bool has(const std::string &s, const char *what) {
  return s.find(what) != std::string::npos;
}

std::string widened(Context &c, Block b) {
  widenBf16Locals(c, b);
  return render(b);
}

const char *const kNarrowS = "as_type<bfloat>(ushort(as_type<uint>(s) >> 16))";

} // namespace

int main() {
  CASE("a choice between bfloat values is made in float");
  {
    Context c;
    Expr *at = c.subscript(c.var("arg"), c.var("i"));
    const std::string s = widened(
        c, Block{c.declStmt(bf16(), "l", at),
                 c.declStmt(bf16(), "s",
                            c.ternary(c.var("m"), c.var("l"),
                                      c.litF(0.0, bf16()))),
                 c.assign(c.subscript(c.var("out"), c.var("i")), c.var("s"))});
    CHECK(has(s, "float l = float(arg[i]);"));
    CHECK(has(s, "float s = m ? l : 0"));
    CHECK(has(s, kNarrowS));
    CHECK(!has(s, "bfloat s"));
  }

  CASE("an if result and a loop-carried value are assigned in float");
  {
    Context c;
    const std::string s = widened(
        c, Block{c.declStmt(bf16(), "l", c.var("p0")),
                 c.declStmt(bf16(), "s"),
                 c.ifStmt(c.var("m"), Block{c.assign(c.var("s"), c.var("l"))})});
    CHECK(has(s, "float s;"));
    CHECK(has(s, "s = l;"));
    CHECK(!has(s, "bfloat"));
  }

  CASE("a choice in the stored value is narrowed once, outside it");
  {
    Context c;
    const std::string s = widened(
        c, Block{c.declStmt(bf16(), "a", c.var("p0")),
                 c.assign(c.var("o"), c.ternary(c.var("m"), c.var("a"),
                                                c.litF(1.0, bf16())))});
    CHECK(has(s, "as_type<uint>(m ? a : 1"));
  }

  CASE("widening a register back to float reads it as it is");
  {
    Context c;
    const std::string s = widened(
        c, Block{c.declStmt(bf16(), "a", c.var("p0")),
                 c.declStmt(Context::f32(), "x",
                            c.cast(Context::f32(), c.var("a")))});
    CHECK(has(s, "float x = a;"));
  }

  CASE("an expression owned twice is rewritten once");
  {
    Context c;
    Expr *sum = c.add(c.var("s"), c.var("t"));
    const std::string s =
        widened(c, Block{c.declStmt(bf16(), "s", c.var("p0")),
                         c.assign(c.var("o"), sum), c.assign(c.var("q"), sum)});
    CHECK(!has(s, "as_type<uint>(as_type"));
    CHECK_EQ(s.find(kNarrowS) != s.rfind(kNarrowS), true);
  }

  CASE("a literal bfloat cannot hold keeps its own rounding");
  {
    Context c;
    const std::string s =
        widened(c, Block{c.declStmt(bf16(), "s", c.litF(0.1, bf16()))});
    CHECK(has(s, "float s = float(bfloat("));
  }

  CASE("a name whose address is taken, or with two types, stays");
  {
    Context c;
    const std::string s = widened(
        c, Block{c.declStmt(bf16(), "a", c.var("p0")),
                 c.exprStmt(c.addrOf(c.var("a"))),
                 c.scope(Block{c.declStmt(bf16(), "b", c.var("p0"))}),
                 c.scope(Block{c.declStmt(Context::i32(), "b", c.lit(1))})});
    CHECK(has(s, "bfloat a = p0;"));
    CHECK(has(s, "bfloat b = p0;"));
  }

  CASE("half and bfloat4 are untouched");
  {
    Context c;
    const Type f16 = Type::scalar(Scalar::F16);
    Block b{c.declStmt(f16, "h", c.ternary(c.var("m"), c.var("x"),
                                           c.litF(0.0, f16))),
            c.declStmt(Type::vector(Scalar::BF16, 4), "v", c.var("w"))};
    const std::string before = render(b);
    CHECK_EQ(widened(c, b), before);
  }
  return ::agpu_test::report("WidenBf16");
}
