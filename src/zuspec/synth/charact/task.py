"""dv-flow task ``zuspec.synth.Characterize`` (declared in ``synth/flow.dv``)."""
import os

from dv_flow.mgr import FileSet, TaskDataResult
from dv_flow.mgr.task_data import SeverityE, TaskMarker

from .. import charact


async def Characterize(ctxt, input) -> TaskDataResult:
    """``charact run`` with the task's params; the model and measure JSON go
    in the rundir (``work`` defaults to ``<rundir>/work``)."""
    p = input.params
    rundir = input.rundir
    os.makedirs(rundir, exist_ok=True)
    seeds = [int(s) for s in p.seeds] if p.seeds else None
    ops = ",".join(p.ops) if isinstance(p.ops, list) else p.ops
    logf = open(os.path.join(rundir, "charact.log"), "w")

    def log(m):
        logf.write(m + "\n")
        logf.flush()
    try:
        model, _, paths = charact.run_corner(
            p.techlib, p.corner or None, tier=p.tier or None, ops=ops, seeds=seeds,
            work=p.work or os.path.join(rundir, "work"), out=rundir, j=p.j,
            reuse=p.reuse, log=log)
    except ValueError as e:
        return TaskDataResult(status=1, changed=False, output=[],
                              markers=[TaskMarker(msg=str(e), severity=SeverityE.Error)])
    finally:
        logf.close()
    return TaskDataResult(status=0, changed=True, output=[
        FileSet(src=input.name, filetype="delayModel", basedir=rundir,
                files=[os.path.basename(paths[1])]),
        FileSet(src=input.name, filetype="text", basedir=rundir,
                files=[os.path.basename(paths[0]), "charact.log"])])
