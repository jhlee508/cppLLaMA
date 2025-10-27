#pragma once

#include <cstdio>
#include <vector>

#include "tensor.h"

using std::vector;

#define BATCH_SIZE 3

/* Model configuration */
#define VOCAB_SIZE 128256
#define MAX_SEQ_LEN 8192
#define HIDDEN_DIM 3072
#define INTERMED_DIM 8192
#define NUM_HEAD 24
#define NUM_KV_HEAD 8
#define HEAD_DIM (HIDDEN_DIM/NUM_HEAD) // 128
#define NUM_KV_GROUP (NUM_HEAD/NUM_KV_HEAD) // 3
#define NUM_LAYER 28

void alloc_and_set_parameters(float *param, size_t param_size);
void generate_tokens(int *input, int *output, size_t n_prompt, 
                     size_t tokens_per_prompt, size_t n_token);
void free_parameters();