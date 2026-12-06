/*
 * Thin C bridge to the official COCO code (coco.c / coco.h, coco-experiment
 * 2.8.4, https://github.com/numbbo/coco-experiment, BSD-3-Clause), used by
 * src/problems/bbob.cpp. coco.c is compiled only through this file, which
 * includes it, so that the optimum f_opt of an instance can be read from the
 * problem structure. coco.c and coco.h are the unmodified files of the
 * coco-experiment 2.8.4 package.
 */
#include "coco.c"

void *optim_bbob_new(size_t function, size_t dimension, size_t instance) {
  return (void *)coco_get_bbob_problem(function, dimension, instance);
}

double optim_bbob_fopt(const void *problem) {
  return ((const coco_problem_t *)problem)->best_value[0];
}

double optim_bbob_eval(void *problem, const double *x) {
  double y;
  coco_evaluate_function((coco_problem_t *)problem, x, &y);
  return y;
}

void optim_bbob_free(void *problem) {
  coco_problem_free((coco_problem_t *)problem);
}
