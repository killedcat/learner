#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(A, B) ((A) > (B) ? (A) : (B))

static uint32_t rng_state = 42;

static uint32_t rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float frnd(void) {
    return (float) ((int64_t) rnd() % 2000001 - 1000000) / 1000000.0f;
}

struct scenario {
    const char * name;
    int n_in;
    int n_out;
    int n_expert;
    int n_used_ids;
    int n_used_b;
    int n_tokens;
    int scale_kind;
    int grad_b_probes;
    int grad_a_probes;
};

static double run_scenario(const struct scenario * s, const float * as_data, const float * b_data,
        const int32_t * ids_data, const float * scale_data, const float * r_data,
        float * grad_b_out, float * grad_a_out) {
    const size_t nel_as = (size_t) s->n_in * s->n_out * s->n_expert;
    const size_t nel_b  = (size_t) s->n_in * s->n_used_b * s->n_tokens;
    const size_t nel_ids = (size_t) s->n_used_ids * s->n_tokens;
    const size_t nel_c  = (size_t) s->n_out * s->n_used_ids * s->n_tokens;

    struct ggml_init_params ip = {
        .mem_size   = 256*1024*1024,
        .mem_buffer = NULL,
        .no_alloc   = false,
    };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * as = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s->n_in, s->n_out, s->n_expert);
    struct ggml_tensor * b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s->n_in, s->n_used_b, s->n_tokens);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s->n_used_ids, s->n_tokens);

    memcpy(as->data, as_data, nel_as*sizeof(float));
    memcpy(b->data,  b_data,  nel_b*sizeof(float));
    memcpy(ids->data, ids_data, nel_ids*sizeof(int32_t));

    ggml_set_name(as, "as");
    ggml_set_name(b,  "b");
    ggml_set_param(b);
    ggml_set_param(as);

    struct ggml_tensor * scale = NULL;
    if (s->scale_kind == 1) {
        scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    } else if (s->scale_kind == 2) {
        scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s->n_expert);
    } else if (s->scale_kind == 3) {
        scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s->n_out, s->n_expert);
    }
    if (scale) {
        memcpy(scale->data, scale_data, ggml_nbytes(scale));
    }

    struct ggml_tensor * c = scale ?
        ggml_mul_mat_id_ext(ctx, as, b, ids, scale, NULL) :
        ggml_mul_mat_id(ctx, as, b, ids);
    ggml_set_name(c, "c");

    struct ggml_tensor * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s->n_out, s->n_used_ids, s->n_tokens);
    memcpy(r->data, r_data, nel_c*sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
    ggml_build_forward_expand(gf, c);

    struct ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, c, r));
    ggml_set_name(loss, "L");
    ggml_set_loss(loss);
    ggml_build_forward_expand(gf, loss);

    struct ggml_tensor ** grad_accs = calloc((size_t) gf->n_nodes, sizeof(struct ggml_tensor *));
    struct ggml_tensor * acc_b = NULL;
    struct ggml_tensor * acc_a = NULL;
    for (int i = 0; i < gf->n_nodes; ++i) {
        struct ggml_tensor * node = gf->nodes[i];
        if (node == b || node == as || node == loss) {
            grad_accs[i] = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            if (node == b) acc_b = grad_accs[i];
            if (node == as) acc_a = grad_accs[i];
        }
    }

    ggml_build_backward_expand(ctx, gf, grad_accs);

    ggml_graph_reset(gf);

    if (ggml_graph_compute_with_ctx(ctx, gf, 4) != GGML_STATUS_SUCCESS) {
        printf("%s: graph compute failed\n", __func__);
        exit(1);
    }

    memcpy(grad_b_out, acc_b->data, nel_b*sizeof(float));
    memcpy(grad_a_out, acc_a->data, nel_as*sizeof(float));

    if (getenv("MMID_DEBUG")) {
        const struct ggml_tensor * gc = ggml_graph_get_tensor(gf, "grad for c");
        const struct ggml_tensor * lv = ggml_graph_get_tensor(gf, "L");
        printf("  debug: loss=%g grad_c[0..2]=%g %g %g grad_b[0..2]=%g %g %g\n",
                lv ? ((const float *) lv->data)[0] : -1.0f,
                gc ? ((const float *) gc->data)[0] : -1.0f,
                gc ? ((const float *) gc->data)[1] : -1.0f,
                gc ? ((const float *) gc->data)[2] : -1.0f,
                acc_b->data ? ((const float *) acc_b->data)[0] : -1.0f,
                acc_b->data ? ((const float *) acc_b->data)[1] : -1.0f,
                acc_b->data ? ((const float *) acc_b->data)[2] : -1.0f);
        for (int i = 0; i < gf->n_nodes; ++i) {
            struct ggml_tensor * node = gf->nodes[i];
            if (node->op == GGML_OP_MUL_MAT_ID_BACK) {
                printf("  debug: mmid_back node %d mode=%d out ne=[%lld,%lld,%lld] dst[0]=%g\n",
                        i, ggml_get_op_params_i32(node, 0), (long long) node->ne[0], (long long) node->ne[1],
                        (long long) node->ne[2], ((const float *) node->data)[0]);
            }
        }
    }

    const struct ggml_tensor * c_node = ggml_graph_get_tensor(gf, "c");
    const float * c_data = (const float *) c_node->data;
    double loss_sum = 0.0;
    for (size_t i = 0; i < nel_c; ++i) {
        loss_sum += (double) c_data[i] * r_data[i];
    }

    ggml_free(ctx);
    return loss_sum;
}

static double num_grad_b(const struct scenario * s, const float * as_data, const float * b_data0,
        const int32_t * ids_data, const float * scale_data, const float * r_data,
        size_t i, float * grad_b_scratch, float * grad_a_scratch, float eps) {
    const size_t nel_b = (size_t) s->n_in * s->n_used_b * s->n_tokens;
    float * b_mod = malloc(nel_b*sizeof(float));
    memcpy(b_mod, b_data0, nel_b*sizeof(float));
    b_mod[i] += eps;
    const double lp = run_scenario(s, as_data, b_mod, ids_data, scale_data, r_data, grad_b_scratch, grad_a_scratch);
    b_mod[i] = b_data0[i] - eps;
    const double lm = run_scenario(s, as_data, b_mod, ids_data, scale_data, r_data, grad_b_scratch, grad_a_scratch);
    free(b_mod);
    return (lp - lm)/(2.0*eps);
}

static double num_grad_a(const struct scenario * s, const float * as_data0, const float * b_data,
        const int32_t * ids_data, const float * scale_data, const float * r_data,
        size_t i, float * grad_b_scratch, float * grad_a_scratch, float eps) {
    const size_t nel_as = (size_t) s->n_in * s->n_out * s->n_expert;
    float * as_mod = malloc(nel_as*sizeof(float));
    memcpy(as_mod, as_data0, nel_as*sizeof(float));
    as_mod[i] += eps;
    const double lp = run_scenario(s, as_mod, b_data, ids_data, scale_data, r_data, grad_b_scratch, grad_a_scratch);
    as_mod[i] = as_data0[i] - eps;
    const double lm = run_scenario(s, as_mod, b_data, ids_data, scale_data, r_data, grad_b_scratch, grad_a_scratch);
    free(as_mod);
    return (lp - lm)/(2.0*eps);
}

static int check_grad(const char * what, const float * analytic, size_t n, int n_probes,
        double (*numfn)(const struct scenario *, const float *, const float *, const int32_t *,
            const float *, const float *, size_t, float *, float *, float),
        const struct scenario * s, const float * a_data, const float * o_data,
        const int32_t * ids_data, const float * scale_data, const float * r_data,
        float * gb_scratch, float * ga_scratch) {
    double max_rel = 0.0;
    int fails = 0;
    if (getenv("MMID_DEBUG")) {
        printf("  debug: check %s analytic[0..2]=%g %g %g\n", what, analytic[0], analytic[1], analytic[2]);
    }
    for (int p = 0; p < n_probes; ++p) {
        const size_t i = rnd() % n;
        const double num = numfn(s, a_data, o_data, ids_data, scale_data, r_data, i, gb_scratch, ga_scratch, 0.01f);
        const double ana = analytic[i];
        const double diff = fabs(num - ana);
        const double denom = MAX(fabs(num), fabs(ana));
        const double rel = denom > 1e-5 ? diff/denom : (diff > 1e-4 ? diff : 0.0);
        if (rel > max_rel) {
            max_rel = rel;
        }
        if (rel > 1e-2) {
            fails++;
            printf("  %s FAIL probe %d: idx %zu analytic %g numeric %g rel %g\n", what, p, i, ana, num, rel);
        }
    }
    printf("  %s: max rel error %.3e over %d probes\n", what, max_rel, n_probes);
    return fails;
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        rng_state = (uint32_t) atoi(argv[1]);
    }

    const struct scenario scenarios[] = {
        { "plain",        16, 8, 4,  4,  4, 32, 0, 48, 32 },
        { "broadcast",    16, 8, 4,  8,  4, 32, 0, 48, 32 },
        { "scale_per_t",  16, 8, 4,  4,  4, 32, 1, 32, 24 },
        { "scale_expert", 16, 8, 4,  4,  4, 32, 2, 32, 24 },
        { "scale_ch_exp", 16, 8, 4,  4,  4, 32, 3, 32, 24 },
    };

    int total_fails = 0;

    for (size_t si = 0; si < sizeof(scenarios)/sizeof(scenarios[0]); ++si) {
        const struct scenario * s = &scenarios[si];
        printf("scenario %s: n_in=%d n_out=%d n_expert=%d used_ids=%d used_b=%d tokens=%d\n",
                s->name, s->n_in, s->n_out, s->n_expert, s->n_used_ids, s->n_used_b, s->n_tokens);

        const size_t nel_as = (size_t) s->n_in * s->n_out * s->n_expert;
        const size_t nel_b  = (size_t) s->n_in * s->n_used_b * s->n_tokens;
        const size_t nel_ids = (size_t) s->n_used_ids * s->n_tokens;
        const size_t nel_c  = (size_t) s->n_out * s->n_used_ids * s->n_tokens;

        float * as_data = malloc(nel_as*sizeof(float));
        float * b_data  = malloc(nel_b*sizeof(float));
        int32_t * ids_data = malloc(nel_ids*sizeof(int32_t));
        float * r_data = malloc(nel_c*sizeof(float));
        float * scale_data = malloc(nel_as*sizeof(float));

        for (size_t i = 0; i < nel_as; ++i) as_data[i] = frnd();
        for (size_t i = 0; i < nel_b;  ++i) b_data[i]  = frnd();
        for (size_t i = 0; i < nel_c;  ++i) r_data[i]  = frnd();

        const int n_expert = s->n_expert;
        for (size_t i = 0; i < nel_ids; ++i) {
            ids_data[i] = (rnd() % 100) < 15 ? -1 : (int32_t) (rnd() % n_expert);
        }
        for (size_t i = 0; i < nel_as; ++i) {
            scale_data[i] = 0.5f + frnd();
        }

        float * grad_b = malloc(nel_b*sizeof(float));
        float * grad_a = malloc(nel_as*sizeof(float));
        float * grad_b_scratch = malloc(nel_b*sizeof(float));
        float * grad_a_scratch = malloc(nel_as*sizeof(float));

        run_scenario(s, as_data, b_data, ids_data, s->scale_kind ? scale_data : NULL, r_data, grad_b, grad_a);

        if (getenv("MMID_DEBUG")) {
            printf("  debug: main grad_b[0..2]=%g %g %g grad_a[0..2]=%g %g %g\n",
                    grad_b[0], grad_b[1], grad_b[2], grad_a[0], grad_a[1], grad_a[2]);
        }

        total_fails += check_grad("grad b", grad_b, nel_b, s->grad_b_probes, num_grad_b,
                s, as_data, b_data, ids_data, s->scale_kind ? scale_data : NULL, r_data, grad_b_scratch, grad_a_scratch);
        total_fails += check_grad("grad as", grad_a, nel_as, s->grad_a_probes, num_grad_a,
                s, as_data, b_data, ids_data, s->scale_kind ? scale_data : NULL, r_data, grad_b_scratch, grad_a_scratch);

        free(as_data); free(b_data); free(ids_data); free(r_data); free(scale_data);
        free(grad_b); free(grad_a); free(grad_b_scratch); free(grad_a_scratch);
    }

    printf("%s\n", total_fails ? "TEST FAILED" : "TEST PASSED");
    return total_fails ? 1 : 0;
}
