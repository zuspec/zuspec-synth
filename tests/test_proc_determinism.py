"""The lowering writes the same text in every run.

Term hashes order the operands of commutative operators and the members of
term sets. They must not depend on Python's per-run string hash
(``PYTHONHASHSEED``), or the netlist changes from run to run."""
import os
import subprocess
import sys
import textwrap

_SCRIPT = textwrap.dedent('''
    from zuspec.synth.proc import ir as P
    from zuspec.synth.proc import term as T
    from zuspec.synth.proc.emit import emit_verilog
    from zuspec.synth.proc.lower import LowerOptions, lower, optimize

    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    ins = [P.Var(n, 8, "in") for n in ("alpha", "beta", "gamma", "delta")]
    acc = P.Var("acc", 8, "reg")
    a, b, c, d = (T.var(v.name, v.w) for v in ins)
    s = T.add(T.and_(a, b), T.or_(c, d))
    nxt = T.xor(T.mul(s, T.var("acc", 8)), T.ite(T.eq(a, c), b, d))
    body = [P.Await(None, initial=True), P.Assign(acc, nxt, nb=True)]
    proc = P.Proc("p", [P.Loop(body=body)])
    dsg = P.Design("det", clk, rst, ports=[P.Port("acc_o", 8, "out", acc)],
                   vars=[clk, rst, *ins, acc], procs=[proc])
    print(emit_verilog(optimize(lower(dsg, LowerOptions()))))
''')


def _run(seed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=seed)
    r = subprocess.run([sys.executable, "-c", _SCRIPT], env=env, capture_output=True,
                       text=True, check=True)
    return r.stdout


def test_same_text_under_any_hash_seed():
    outs = {_run(s) for s in ("1", "2", "3", "4")}
    assert len(outs) == 1


def test_term_hash_is_seed_independent():
    code = ("from zuspec.synth.proc import term as T;"
            "print(hash(T.and_(T.var('x', 4), T.var('y', 4))))")
    hs = {subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=s),
                         capture_output=True, text=True, check=True).stdout
          for s in ("1", "2", "3")}
    assert len(hs) == 1
