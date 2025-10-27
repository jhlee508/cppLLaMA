#pragma once

#include <vector>

#include "tensor.h"
#include "model.h"

using std::vector;

void embedding(vector<int> in, Tensor *et, Tensor *out);
void silu(Tensor *inout);
void softmax(Tensor *inout);
void rms_norm(Tensor *inout, Tensor *gamma, float eps);
void copy(Tensor *in, Tensor *out);
void add(Tensor *inout, Tensor *x);
void linear(Tensor *in, Tensor *w, Tensor *b, Tensor *out);
void matmul(Tensor *in1, Tensor *in2, Tensor *out);
void scaling(Tensor *inout, float scale);
void elemwise_mult(Tensor *inout, Tensor *x);
void split_head(Tensor *in, size_t n_head, Tensor *out);
void repeat_interleave(Tensor *in, size_t n_group, Tensor *out);
void generate_mask(Tensor *inout);
void transpose(Tensor *in, Tensor *out);

/* Elementwise operations */
void concat_head(Tensor *in, Tensor *out);
void extract_qkv(Tensor *in, size_t head_idx, size_t n_head, Tensor *q,
                 Tensor *k, Tensor *v);
void merge_head(Tensor *in, size_t head_idx, size_t n_head, Tensor *out);
int top1_sampling(Tensor *in);