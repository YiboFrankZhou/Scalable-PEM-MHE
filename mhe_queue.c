#include "mhe_queue.h"

#include <omp.h>
#include <string.h>

int custom_update_init_function(mhe_capsule *capsule)
{
    (void)capsule;
    return 0;
}

int custom_update_function(mhe_capsule *capsule, double *data, int data_len)
{
    const int stride = NU + NY;
    const int horizon = capsule->nlp_solver_plan->N;
    if (data_len != horizon * stride) {
        return 1;
    }

    ocp_nlp_config *config = capsule->nlp_config;
    ocp_nlp_dims *dims = capsule->nlp_dims;
    ocp_nlp_in *in = capsule->nlp_in;
    ocp_nlp_out *out = capsule->nlp_out;
    double yref[NY + NW] = {0};

    for (int k = 0; k < horizon; ++k) {
        double *u = data + k * stride;
        if (ocp_nlp_constraints_model_set(config, dims, in, out, k, "lbu", u)
            || ocp_nlp_constraints_model_set(config, dims, in, out, k, "ubu", u)) {
            return 1;
        }
        if (k > 0) {
            // The arrival cost at stage 0 is updated through p_global.
            memcpy(yref, data + (k - 1) * stride + NU, NY * sizeof(double));
            if (ocp_nlp_cost_model_set(config, dims, in, k, "yref", yref)) {
                return 1;
            }
        }
    }
    return 0;
}

int custom_update_terminate_function(mhe_capsule *capsule)
{
    (void)capsule;
    return 0;
}

ACADOS_SYMBOL_EXPORT int mhe_solve_windows(mhe_capsule **capsules, int threads,
    int count, int attempts, double *windows, double *x, double *u, double *pi,
    double *costs, int *status)
{
    const int n = capsules[0]->nlp_solver_plan->N;
    const int stride = n * (NU + NY);
    int error = 0;
    int one = 1;
    for (int i = 0; i < threads; ++i)
        ocp_nlp_solver_opts_set(capsules[i]->nlp_config, capsules[i]->nlp_opts, "num_threads", &one);

    // One solver per worker. Each window owns its input and output slices.
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(|:error)
    for (int i = 0; i < count; ++i) {
        mhe_capsule *c = capsules[omp_get_thread_num()];
        ocp_nlp_solver *solver = c->nlp_solver;
        ocp_nlp_in *in = c->nlp_in;
        ocp_nlp_out *out = c->nlp_out;
        double *xi = x + i * (n + 1) * NX;
        double *ui = u + i * n * (NU + NW);

        mhe_reset(c, 1);
        if (custom_update_function(c, windows + i * stride, stride)) {
            error = 1;
            continue;
        }
        ocp_nlp_set_all(solver, in, out, "x", xi);
        ocp_nlp_set_all(solver, in, out, "u", ui);
        for (int j = 0; j < attempts; ++j) {
            status[i] = ocp_nlp_solve(solver, in, out);
            if (status[i] == 0) break;
        }
        ocp_nlp_get_all(solver, in, out, "x", xi);
        ocp_nlp_get_all(solver, in, out, "u", ui);
        ocp_nlp_get_all(solver, in, out, "pi", pi + i * n * NX);
        ocp_nlp_eval_cost(solver, in, out);
        ocp_nlp_get(solver, "cost_value", costs + i);
    }
    return error;
}
