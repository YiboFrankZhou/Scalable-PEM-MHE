"""OpenMP scheduling for independent MHE windows in the generated acados solver."""
from ctypes import POINTER, c_int, c_void_p
from pathlib import Path
from shutil import copyfile

import numpy as np


def configure_queue(ocp, observer):
    directory = Path(ocp.code_export_directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = observer.name
    copyfile(Path(__file__).with_suffix(".c"), directory / "mhe_queue.c")
    (directory / "mhe_queue.h").write_text(f"""#include "acados_solver_{name}.h"
typedef {name}_solver_capsule mhe_capsule;
#define mhe_reset {name}_acados_reset
enum {{ NX = {observer.nx}, NU = {observer.nu}, NY = {observer.ny}, NW = {observer.nw} }};
int custom_update_init_function(mhe_capsule *);
int custom_update_function(mhe_capsule *, double *, int);
int custom_update_terminate_function(mhe_capsule *);
""")
    options = ocp.solver_options
    options.custom_update_filename = "mhe_queue.c"
    options.custom_update_header_filename = "mhe_queue.h"
    options.custom_update_copy = False


class WindowQueue:
    def __init__(self, observer):
        if not observer.solver.acados_lib_uses_omp:
            raise RuntimeError("For MHE_THREADS > 1 build acados with "
                               "-DACADOS_WITH_OPENMP=ON -DACADOS_NUM_THREADS=1.")
        solvers = observer.batch_solver.ocp_solvers
        self.capsules = (c_void_p * len(solvers))(*(s.capsule for s in solvers))
        self.solve = observer.solver.shared_lib.mhe_solve_windows
        doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        integers = np.ctypeslib.ndpointer(np.intc, flags="C_CONTIGUOUS")
        self.solve.argtypes = [POINTER(c_void_p), c_int, c_int, c_int, doubles, doubles,
                               doubles, doubles, doubles, integers]
        self.solve.restype = c_int

    def __call__(self, observer, us, ys, states, attempts):
        n, horizon = len(us), observer.N
        if (not n or us.shape != (n, horizon, observer.nu) or ys.shape != (n, horizon, observer.ny)
                or states.shape != (n, horizon + 1, observer.nx)):
            raise ValueError("Unexpected MHE window or warm-start shape")
        windows = np.ascontiguousarray(np.concatenate((us, ys), axis=2), dtype=np.float64)
        # C replaces the seeds with solutions. Never overwrite the cached warm starts.
        x = np.array(states, dtype=np.float64, order="C", copy=True)
        u = np.ascontiguousarray(observer.warmstart_controls(us, x))
        pi = np.empty((n, horizon, observer.nx))
        costs = np.empty(n)
        statuses = np.empty(n, dtype=np.intc)
        if self.solve(self.capsules, min(len(self.capsules), n), n, attempts,
                      windows, x, u, pi, costs, statuses):
            raise RuntimeError("Failed to set MHE window inputs")
        return (x, u[:, :, observer.nu:], -(2.0 / observer.T) * pi), costs, statuses
