#pragma once

#include <vector>

using std::vector;


#define PRINT_SHAPE(t) \
  fprintf(stdout, ">>> Shape: [ "); \
  for (size_t i = 0; i < t->ndim; i++) { \
    fprintf(stdout, "%zu ", t->shape[i]); \
  } \
  fprintf(stdout, "]\n"); \

#define PRINT_FRONT_ELEMS(t, n) \
  fprintf(stdout, "> Front %d elements: ", n); \
  for (size_t i = 0; i < n; i++) { \
    fprintf(stdout, "%f ", t->buf[i]); \
  } \

#define PRINT_BACK_ELEMS(t, n) \
  fprintf(stdout, "> Back %d elements: ", n); \
  for (size_t i = t->num_elem() - n; i < t->num_elem(); i++) { \
    fprintf(stdout, "%f ", t->buf[i]); \
  } \

#define PRINT_FRONT_BACK_ELEMS(t, n) \
  PRINT_FRONT_ELEMS(t, n) \
  PRINT_BACK_ELEMS(t, n) \
  fprintf(stdout, "\n"); \

/* [Tensor Structure] */
struct Tensor {
  size_t ndim = 0;
  size_t shape[4];
  float *buf = nullptr;

  Tensor(const vector<size_t> &shape_);
  Tensor(const vector<size_t> &shape_, float *buf_);
  ~Tensor();

  size_t num_elem();
};

typedef Tensor Parameter;
typedef Tensor Activation;