/** Stop transmissions T(x, y) and component expressions f(x, y, z): the same grammar and
 *  whitelists as grinray.expr (Python); golden cases in expr_cases.json (tests/expr_golden.py). */
export class ExprError extends Error {}

type Node = (x: number, y: number, z: number) => number;
type Funcs = Record<string, [number, (...a: number[]) => number]>;
/** Component expressions (grinray.expr.FUNCTIONS). */
const FUNCTIONS: Funcs = {
  exp: [1, Math.exp], log: [1, Math.log], sqrt: [1, Math.sqrt], sin: [1, Math.sin],
  cos: [1, Math.cos], tan: [1, Math.tan], sinh: [1, Math.sinh], cosh: [1, Math.cosh],
  tanh: [1, Math.tanh], atan2: [2, Math.atan2], abs: [1, Math.abs],
};
/** Stop transmissions also allow step() (grinray.expr.STOP_FUNCTIONS). */
const STOP_FUNCTIONS: Funcs = { ...FUNCTIONS, step: [1, (u) => (u > 0 ? 1 : 0)] };
const CONSTS: Record<string, number> = { pi: Math.PI, E: Math.E };

type Tok = { k: "num"; v: number } | { k: "name"; v: string } | { k: "op"; v: string };

function tokenize(src: string): Tok[] {
  const out: Tok[] = [];
  const s = src.replace(/\^/g, "**");
  let i = 0;
  while (i < s.length) {
    const c = s[i];
    if (/\s/.test(c)) { i++; continue; }
    const num = /^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/.exec(s.slice(i));
    if (num) { out.push({ k: "num", v: Number(num[0]) }); i += num[0].length; continue; }
    const name = /^[A-Za-z_]\w*/.exec(s.slice(i));
    if (name) { out.push({ k: "name", v: name[0] }); i += name[0].length; continue; }
    if (s.startsWith("**", i)) { out.push({ k: "op", v: "**" }); i += 2; continue; }
    if ("+-*/(),".includes(c)) { out.push({ k: "op", v: c }); i++; continue; }
    throw new ExprError(`not allowed in an expression: ${JSON.stringify(c)}`);
  }
  return out;
}

/** A stop's transmission T(x, y) (z is not allowed, step() is). */
export function compileTransmission(text: string): (x: number, y: number) => number {
  const f = compile(text, ["x", "y"], STOP_FUNCTIONS);
  return (x, y) => f(x, y, 0);
}

/** A component expression f(x, y, z) in local coordinates (no step()). */
export function compileExpression(text: string): Node {
  return compile(text, ["x", "y", "z"], FUNCTIONS);
}

function compile(text: string, vars: string[], FUNCS: Funcs): Node {
  const toks = tokenize(text);
  if (!toks.length) throw new ExprError("empty expression");
  let p = 0;
  const peek = () => toks[p];
  const isOp = (v: string) => peek()?.k === "op" && peek().v === v;
  const expect = (v: string) => { if (!isOp(v)) throw new ExprError(`expected ${v}`); p++; };

  function expr(): Node {
    let a = term();
    while (isOp("+") || isOp("-")) {
      const op = toks[p++].v; const l = a, r = term();
      a = op === "+" ? (x, y, z) => l(x, y, z) + r(x, y, z) : (x, y, z) => l(x, y, z) - r(x, y, z);
    }
    return a;
  }
  function term(): Node {
    let a = unary();
    while (isOp("*") || isOp("/")) {
      const op = toks[p++].v; const l = a, r = unary();
      a = op === "*" ? (x, y, z) => l(x, y, z) * r(x, y, z) : (x, y, z) => l(x, y, z) / r(x, y, z);
    }
    return a;
  }
  function unary(): Node {
    if (isOp("-")) { p++; const u = unary(); return (x, y, z) => -u(x, y, z); }
    if (isOp("+")) { p++; return unary(); }
    return power();
  }
  function power(): Node {
    const base = atom();
    if (isOp("**")) { p++; const e = unary(); return (x, y, z) => Math.pow(base(x, y, z), e(x, y, z)); }
    return base;
  }
  function atom(): Node {
    const t = toks[p++];
    if (!t) throw new ExprError("unexpected end of expression");
    if (t.k === "num") { const v = t.v; return () => v; }
    if (t.k === "op" && t.v === "(") { const e = expr(); expect(")"); return e; }
    if (t.k === "name") {
      if (isOp("(")) {
        const f = FUNCS[t.v];
        if (!f) throw new ExprError(`only these functions can be called: ${Object.keys(FUNCS).join(", ")}`);
        p++;
        const args: Node[] = [];
        if (!isOp(")")) { args.push(expr()); while (isOp(",")) { p++; args.push(expr()); } }
        expect(")");
        if (args.length !== f[0]) throw new ExprError(`${t.v}() takes ${f[0]} argument(s)`);
        const fn = f[1];
        return args.length === 1 ? (x, y, z) => fn(args[0](x, y, z)) : (x, y, z) => fn(args[0](x, y, z), args[1](x, y, z));
      }
      if (vars.includes(t.v)) {
        if (t.v === "x") return (x) => x;
        if (t.v === "y") return (_x, y) => y;
        return (_x, _y, z) => z;
      }
      if (t.v in CONSTS) { const v = CONSTS[t.v]; return () => v; }
      if (t.v in FUNCS) throw new ExprError(`'${t.v}' is a function: write ${t.v}(...)`);
      throw new ExprError(`unknown name '${t.v}' (allowed: ${vars.join(", ")}, pi, E, ${Object.keys(FUNCS).join(", ")})`);
    }
    throw new ExprError(`unexpected ${JSON.stringify(t.v)}`);
  }
  const root = expr();
  if (p !== toks.length) throw new ExprError(`unexpected ${JSON.stringify((toks[p] as Tok).v)}`);
  return root;
}

/** clip(T, 0, 1), NaN counted as 0 (as in Python). */
export function clipT(t: number): number {
  return Number.isNaN(t) ? 0 : t < 0 ? 0 : t > 1 ? 1 : t;
}
