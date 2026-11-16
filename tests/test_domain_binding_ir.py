"""DomainBinding reads the domain IR only (fw-hdl core-domains-plan "D8
design"): from hand-built IR with no zdc objects, and from a zdc component
after the IR is serialized, which drops zdc's own domain objects."""
import zuspec.dataclasses as zdc
import zuspec.ir.core as ir
from zuspec.dataclasses.data_model_factory import DataModelFactory
from zuspec.ir.core.deserializer import IRDeserializer
from zuspec.ir.core.serializer import IRSerializer
from zuspec.synth.sprtl.fsm_ir import DomainBinding


def _c(v):
    return ir.ExprConstant(value=v)


def _comp(**kw):
    return ir.DataTypeComponent(name="c", super=None, **kw)


def _own(name, kind):
    return ir.DomainAssoc(target=[], kind=kind, domain=ir.DomainRef(decl=name))


def test_hand_built_ir():
    t = _comp(
        domains=[ir.DomainDecl(name="ck", kind="fw_clock_kind",
                               params={"div": _c(1), "period": _c(2_500_000)}),
                 ir.DomainDecl(name="rs", kind="fw_reset_kind", params={"style": _c(0)})],
        domain_assocs=[_own("ck", "fw_clock_kind"), _own("rs", "fw_reset_kind")],
        domain_drivers=[ir.DomainDriver(domain=ir.DomainRef(decl="ck"), signal=["core_clk"]),
                        ir.DomainDriver(domain=ir.DomainRef(decl="rs"), signal=["rst"],
                                        attr={"active_low": _c(0)})])
    db = DomainBinding.from_component_ir(t)
    assert (db.has_clock, db.clock_name, db.period.as_ns()) == (True, "core_clk", 2.5)
    assert (db.has_reset, db.reset_name, db.reset_active_low, db.reset_async) == \
        (True, "rst", False, True)


def test_only_own_default_counts():
    """A domain the component creates but does not take as its default,
    or a named association, is not its clock."""
    t = _comp(domains=[ir.DomainDecl(name="ck", kind="fw_clock_kind")],
              domain_assocs=[ir.DomainAssoc(target=["u"], kind="fw_clock_kind",
                                            domain=ir.DomainRef(decl="ck")),
                             ir.DomainAssoc(target=[], kind="fw_clock_kind", assoc="wr",
                                            domain=ir.DomainRef(decl="ck"))])
    db = DomainBinding.from_component_ir(t)
    assert not db.has_clock and db.clock_name == "clk"
    assert DomainBinding.from_component_ir(_comp()) == DomainBinding()


@zdc.dataclass
class Ctr(zdc.Component):
    clock_domain = zdc.ClockDomain(period=zdc.Time.ns(10), name="sys_clk")
    reset_domain = zdc.ResetDomain(polarity="active_low", style="async")
    count: zdc.b8 = zdc.output(reset=0)

    @zdc.sync
    def _count(self):
        self.count = self.count + 1


def test_same_after_serialization():
    ctx = DataModelFactory().build(Ctr)
    t = next(v for k, v in ctx.type_m.items() if "Ctr" in k)
    before = DomainBinding.from_component_ir(t)
    d = IRDeserializer()
    d.auto_register(ir)
    back, _ = d.deserialize(IRSerializer().serialize(ctx, None))
    t2 = next(v for k, v in back.type_m.items() if "Ctr" in k)
    assert t2.clock_domain is None
    after = DomainBinding.from_component_ir(t2)
    assert after == before
    assert (after.clock_name, after.period.as_ns(), after.reset_name, after.reset_async) == \
        ("sys_clk", 10, "rst_n", True)
