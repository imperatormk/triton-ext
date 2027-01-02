// EmitWidenBf16.h - bfloat values are held in float registers.
//
// The AGX compiler miscompiles a choice made in `bfloat`: with `c ? a : b`, an
// `if` result or a loop-carried value of that type feeding scalar stores, the
// store writes the `half` bits of the right value (M4 Pro, macOS 27.3).
// Vector stores are spared, so only extents that are no multiple of the vector
// width fail. The same choices made in `float` are right.
//
// So every bfloat local becomes a float one: widened where it is written,
// narrowed where it is read. A register always holds an exact bfloat value, so
// narrowing keeps its top 16 bits and rounds nothing.
#ifndef AGPU_EMIT_WIDEN_BF16_H
#define AGPU_EMIT_WIDEN_BF16_H

#include "agpu/msl/AstWalk.h"
#include "agpu/msl/Context.h"

#include <cstdint>
#include <cstring>

namespace agpu {

namespace detail {

class Bf16Widener {
public:
  Bf16Widener(msl::Context &c, msl::Block &body) : c_(c) { collect(body); }

  void run(msl::Block &body) {
    if (names_.empty())
      return;
    for (msl::Stmt *s : body)
      msl::visitStmtsOnly(s, [&](msl::Stmt *n) { rewrite(n); });
  }

private:
  static bool isScalar(const msl::Type &t, msl::Scalar s) {
    return t.form() == msl::Type::Form::Scalar &&
           t.addrSpace() == msl::AddrSpace::None && t.scalarKind() == s;
  }
  static bool isBf16(const msl::Type &t) {
    return isScalar(t, msl::Scalar::BF16);
  }
  static msl::Type bf16() { return msl::Type::scalar(msl::Scalar::BF16); }

  // A name is widened when every declaration of it is a bfloat scalar, its
  // address is never taken (a pointer to it would still read bfloat) and no
  // compound assignment targets it (that one rounds to the type of its target).
  void collect(msl::Block &body) {
    msl::PtrSet<msl::Str> kept;
    msl::visitBlock(
        body,
        [&](msl::Stmt *s) {
          if (s->kind == msl::StmtKind::Decl) {
            auto *d = static_cast<msl::Decl *>(s);
            (isBf16(d->type) ? names_ : kept).insert(d->name);
          } else if (s->kind == msl::StmtKind::ArrayDecl) {
            kept.insert(static_cast<msl::ArrayDecl *>(s)->name);
          } else if (s->kind == msl::StmtKind::Assign) {
            auto *a = static_cast<msl::Assign *>(s);
            if (a->compound && a->target->kind == msl::ExprKind::VarRef)
              kept.insert(static_cast<msl::VarRef *>(a->target)->name);
          }
        },
        [&](msl::Expr *e) {
          if (e->kind != msl::ExprKind::AddrOf)
            return;
          msl::Expr *of = static_cast<msl::AddrOf *>(e)->operand;
          if (of->kind == msl::ExprKind::VarRef)
            kept.insert(static_cast<msl::VarRef *>(of)->name);
        });
    for (const msl::Str &n : kept)
      names_.erase(n);
  }

  bool isWidened(const msl::Expr *e) const {
    return e->kind == msl::ExprKind::VarRef &&
           names_.count(static_cast<const msl::VarRef *>(e)->name);
  }

  // Whether `e` is known to be a bfloat; false when its type is not visible.
  bool knownBf16(const msl::Expr *e) const {
    switch (e->kind) {
    case msl::ExprKind::VarRef:
      return isWidened(e);
    case msl::ExprKind::Literal:
      return isBf16(static_cast<const msl::Literal *>(e)->type);
    case msl::ExprKind::Cast:
      return isBf16(static_cast<const msl::Cast *>(e)->to);
    case msl::ExprKind::Ternary: {
      auto *t = static_cast<const msl::Ternary *>(e);
      return knownBf16(t->whenTrue) && knownBf16(t->whenFalse);
    }
    default:
      return false;
    }
  }

  msl::Expr *narrow(msl::Expr *f) {
    const msl::Type u32 = msl::Type::scalar(msl::Scalar::U32);
    const msl::Type u16 = msl::Type::scalar(msl::Scalar::U16);
    return c_.bitcast(
        bf16(), c_.construct(u16, c_.binary(msl::BinOp::Shr,
                                            c_.bitcast(u32, f), c_.lit(16))));
  }

  // A bfloat expression, as the float of the same value.
  msl::Expr *wide(msl::Expr *e) {
    if (isWidened(e))
      return e;
    if (e->kind == msl::ExprKind::Ternary) {
      auto *t = static_cast<msl::Ternary *>(e);
      return c_.ternary(narrowReads(t->cond), wide(t->whenTrue),
                        wide(t->whenFalse));
    }
    if (e->kind == msl::ExprKind::Literal) {
      auto *l = static_cast<msl::Literal *>(e);
      if (l->form == msl::Literal::Form::Float && exactInBf16(l->floatValue))
        return c_.litF(l->floatValue);
    }
    return c_.construct(msl::Context::f32(), narrowReads(e));
  }

  // Any other bfloat literal is rounded by its own `bfloat(...)` spelling.
  static bool exactInBf16(double v) {
    const float f = (float)v;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return (double)f == v && (bits & 0xffff) == 0;
  }

  // `e` with its type unchanged, each widened name it reads narrowed.
  msl::Expr *narrowReads(msl::Expr *e) {
    if (isWidened(e))
      return narrow(e);
    if (e->kind == msl::ExprKind::Ternary && knownBf16(e))
      return narrow(wide(e));
    if (e->kind == msl::ExprKind::Cast) {
      auto *k = static_cast<msl::Cast *>(e);
      if (k->style != msl::Cast::Style::Bits &&
          isScalar(k->to, msl::Scalar::F32) && knownBf16(k->operand))
        return wide(k->operand);
    }
    if (seen_.insert(e).second)
      msl::forEachExprSlot(
          e, [&](msl::Expr *&child) { child = narrowReads(child); });
    return e;
  }

  void rewrite(msl::Stmt *s) {
    if (!seenStmts_.insert(s).second)
      return;
    if (s->kind == msl::StmtKind::Decl) {
      auto *d = static_cast<msl::Decl *>(s);
      if (names_.count(d->name)) {
        d->type = msl::Context::f32();
        if (d->init)
          d->init = wide(d->init);
        return;
      }
    }
    if (s->kind == msl::StmtKind::Assign) {
      auto *a = static_cast<msl::Assign *>(s);
      if (isWidened(a->target)) {
        a->value = wide(a->value);
        return;
      }
    }
    msl::forEachExprSlot(s,
                         [&](msl::Expr *&e) { e = narrowReads(e); });
  }

  msl::Context &c_;
  msl::PtrSet<msl::Str> names_;
  msl::PtrSet<msl::Expr *> seen_;
  msl::PtrSet<msl::Stmt *> seenStmts_;
};

} // namespace detail

inline void widenBf16Locals(msl::Context &c, msl::Block &body) {
  detail::Bf16Widener(c, body).run(body);
}

} // namespace agpu

#endif // AGPU_EMIT_WIDEN_BF16_H
