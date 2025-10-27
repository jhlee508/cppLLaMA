#include "layer.h"

/* Embedding
 * @param [in1]  in: [BS, s]
 * @param [in2]  et: [VS, H]
 * @param [out] out: [BS, s, H]
 * 'BS' is the BATCH_SIZE.
 * 's' is the number of tokens in the prompt.
 * 'VS' is the VOCAB_SIZE.
 * 'H' is the HIDDEN_DIM.
 */
void embedding(vector<int> in, Tensor *et, Tensor *out) {
  size_t s = in.size() / BATCH_SIZE;
  size_t H = et->shape[1];

  for (size_t i = 0; i < BATCH_SIZE; i++) {
    for (size_t j = 0; j < s; j++) {
      for (size_t k = 0; k < H; k++) {
        out->buf[i * s * H + j * H + k] = et->buf[in[i * s + j] * H + k];
      }
    }
  }
}

/* SiLU
 * @param [in & out] inout: [N]
 * 'N' is the number of elements in the tensor.
 */
void silu(Tensor *inout) {
  size_t N = inout->num_elem();

  for (size_t i = 0; i < N; i++) {
    inout->buf[i] = inout->buf[i] / (1 + exp(-inout->buf[i]));
  }
}

/* Softmax (w/ Max Trick)
 * @param [in & out] inout: [BS, n_head, s, H]
 * 'BS' is the BATCH_SIZE.
 * 'n_head' is the number of heads.
 * 's' is the number of tokens in the prompt.
 * 'H' is the hidden dimension.
 */
void softmax(Tensor *inout) {
  size_t BS = inout->shape[0];
  size_t n_head = inout->shape[1];
  size_t s = inout->shape[1];
  size_t H = inout->shape[2];

  for (size_t i = 0; i < BS; i++) {
    for (size_t j = 0; j < n_head; j++) {
      for (size_t k = 0; k < s; k++) {
        float max_val = inout->buf[i * n_head * s * H + j * s * H + k * H];
        for (size_t l = 0; l < H; l++) {
          if (inout->buf[i * n_head * s * H + j * s * H + k * H + l] > max_val) {
            max_val = inout->buf[i * n_head * s * H + j * s * H + k * H + l];
          }
        }

        float sum = 0;
        for (size_t l = 0; l < H; l++) {
          inout->buf[i * n_head * s * H + j * s * H + k * H + l] =
              exp(inout->buf[i * n_head * s * H + j * s * H + k * H + l] - max_val);
          sum += inout->buf[i * n_head * s * H + j * s * H + k * H + l];
        }

        for (size_t l = 0; l < H; l++) {
          inout->buf[i * n_head * s * H + j * s * H + k * H + l] /= sum;
        }
      }
    }
  }
}

/* Root Mean Square Normalization (RMSNorm)
 * @param [in1 & out] inout: [BS, s, H]
 * @param [in2]       gamma: [H]
 * @param [in3]         eps: [1] 
 * 'BS' is the BATCH_SIZE.
 * 's' is the number of tokens in the prompt.
 * 'H' is the hidden dimension.
 */
void rms_norm(Tensor *inout, Tensor *gamma, float eps) {
  size_t BS = inout->shape[0];
  size_t s = inout->shape[1];
  size_t H = inout->shape[2];

  for (size_t i = 0; i < BS; i++) {
    for (size_t j = 0; j < s; j++) {
      float mean = 0;
      for (size_t k = 0; k < H; k++) {
        mean += inout->buf[i * s * H + j * H + k] *
                inout->buf[i * s * H + j * H + k];
      }
      mean = sqrt(mean / H);

      for (size_t k = 0; k < H; k++) {
        inout->buf[i * s * H + j * H + k] =
          gamma->buf[k] * inout->buf[i * s * H + j * H + k] /
          (mean + eps);
      }
    }
  }
}

/* Element-wise Multiply
 * @param [in1 & out] inout: [BS, s, H]
 * @param [in2]           x: [BS, s, H]
 */
void elemwise_mult(Tensor *inout, Tensor *x) {
  size_t BS = inout->shape[0];
  size_t s = inout->shape[1];
  size_t H = inout->shape[2];

  for (size_t i = 0; i < BS; i++) {
    for (size_t j = 0; j < s; j++) {
      for (size_t k = 0; k < H; k++) {
        inout->buf[i * s * H + j * H + k] *= x->buf[i * s * H + j * H + k];
      }
    }
  }
}

/* Linear (w/o bias)
 * @param [in1]  in: [BS, M, K]
 * @param [in2]   w: [N, K]
 * @param [in3]   b: [N]
 * @param [out] out: [BS, M, N]
 */
void linear(Tensor *in, Tensor *w, Tensor *b, Tensor *out) {
  size_t BS = in->shape[0];
  size_t M = in->shape[1];
  size_t N = w->shape[0];
  size_t K = w->shape[1];

  for (size_t i = 0; i < BS; i++) {
#pragma omp parallel for
    for (size_t j = 0; j < M; j++) {
      for (size_t k = 0; k < N; k++) {
        out->buf[i * M * N + j * N + k] = 0;
        for (size_t l = 0; l < K; l++) {
          out->buf[i * M * N + j * N + k] +=
            in->buf[i * M * K + j * K + l] * w->buf[k * K + l];
        }
        out->buf[i * M * N + j * N + k] += b->buf[k];
      }
    }
  }
}

/* Matmul (w/ batch and multiple heads)
 * @param [in1]  in1: [BS, n_head, M, K]
 * @param [in2]  in2: [BS, n_head, K, N]
 * @param [out]  out: [BS, n_head, M, N]
 */
void matmul(Tensor *in1, Tensor *in2, Tensor *out) {
  size_t BS = in1->shape[0];
  size_t n_head = in1->shape[1];
  size_t M = in1->shape[2];
  size_t K = in1->shape[3];
  size_t N = in2->shape[3];

  for (size_t i = 0; i < BS; i++) {
    for (size_t j = 0; j < n_head; j++) {
#pragma omp parallel for
      for (size_t k = 0; k < M; k++) {
        for (size_t l = 0; l < N; l++) {
          out->buf[i * n_head * M * N + j * M * N + k * N + l] = 0;
          for (size_t m = 0; m < K; m++) {
            out->buf[i * n_head * M * N + j * M * N + k * N + l] +=
                in1->buf[i * n_head * M * K + j * M * K + k * K + m] *
                in2->buf[i * n_head * K * N + j * K * N + m * N + l];
          }
        }
      }
    }
  }
} 

/* Transpose
 * @param [in1]  in: [..., M, N]
 * @param [out] out: [..., N, M]
 */
void transpose(Tensor *in, Tensor *out) {
  size_t M = in->shape[in->ndim - 2];
  size_t N = in->shape[in->ndim - 1];

  for (size_t i = 0; i < in->num_elem() / (M * N); i++) {
    for (size_t j = 0; j < M; j++) {
      for (size_t k = 0; k < N; k++) {
        out->buf[i * M * N + k * M + j] = in->buf[i * M * N + j * N + k];
      }
    }
  }
}

/* Scaling
 * @param [in1 & out] inout: [N]
 * @param [in2]       scale: [1]
 * 'N' is the number of elements in the tensor.
 */
void scaling(Tensor *inout, float scale) {
  size_t N = inout->num_elem();

  for (size_t i = 0; i < N; i++) { inout->buf[i] *= scale; }
}

/* Generate mask
 * @param [in & out] inout: [BS, n_head, s, s]
 * 'BS' is the BATCH_SIZE.
 * 's' is the number of tokens in the prompt.
 * 'n_head' is the number of heads.
 */
void generate_mask(Tensor *inout) {
  size_t BS = inout->shape[0];
  size_t n_head = inout->shape[1];
  size_t s = inout->shape[2];

  for (size_t i = 0; i < BS; i++) {
    for (size_t j = 0; j < n_head; j++) {
      for (size_t k = 0; k < s; k++) {
        for (size_t l = 0; l < s; l++) {
          if (k >= l) {
            inout->buf[i * n_head * s * s + j * s * s + k * s + l] = 0;
          } else {
            inout->buf[i * n_head * s * s + j * s * s + k * s + l] = -INFINITY;
          }
        }
      }
    }
  }
}

/* Copy
 * @param [in1]  in: [N]
 * @param [out] out: [N]
 * 'N' is the number of elements in the tensor.
 */
void copy(Tensor *in, Tensor *out) {
  size_t N = in->num_elem();

  for (size_t i = 0; i < N; i++) { out->buf[i] = in->buf[i]; }
}

/* Add
 * @param [in1 & out] inout: [N]
 * @param [in2]           x: [N]
 * 'N' is the number of elements in the tensor.
 */
void add(Tensor *inout, Tensor *x) {
  size_t N = inout->num_elem();

  for (size_t i = 0; i < N; i++) { inout->buf[i] += x->buf[i]; }
}

/* Split into multiple heads
 * @param [in1]     in: [BS, s, H]
 * @param [in2] n_head: [1]
 * @param [out]    out: [BS, n_head, s, H/n_head]
 * 's' is the number of tokens in the prompt.
 * 'H' is the hidden dimension.
 * 'n_head' is the number of heads.
 */
void split_head(Tensor *in, size_t n_head, Tensor *out) {
  size_t BS = in->shape[0];
  size_t s = in->shape[1];
  size_t H = in->shape[2];

  for (size_t i = 0; i < BS; i++) {
    for (size_t j = 0; j < n_head; j++) {
      for (size_t k = 0; k < s; k++) {
        for (size_t l = 0; l < H / n_head; l++) {
          out->buf[i * n_head * s * (H / n_head) + j * s * (H / n_head) +
                   k * (H / n_head) + l] =
              in->buf[i * s * H + k * H + j * (H / n_head) + l];
        }
      }
    }
  }
}

/* Repeat elements for head groups
 * @param [in1]      in: [BS, n_head, s, H/n_head]
 * @param [in2] n_group: [1]
 * @param [out]     out: [BS, n_head*n_group, s, H/n_head]
 * 's' is the number of tokens in the prompt.
 * 'H' is the hidden dimension.
 * 'n_head' is the number of heads.
 * 'n_group' is the number of head groups.
 */
void repeat_interleave(Tensor *in, size_t n_group, Tensor *out) {
  size_t BS = in->shape[0];
  size_t n_head = in->shape[1];
  size_t s = in->shape[2];
  size_t H_ = in->shape[3];  // = HIDDEN_DIM/NUM_HEADS

  for (size_t i = 0; i < BS; i++) {
    for (size_t j = 0; j < n_head; j++) {
      for (size_t k = 0; k < n_group; k++) {
        for (size_t l = 0; l < s; l++) {
          for (size_t m = 0; m < H_; m++) {
            out->buf[i * n_head * n_group * s * H_ + j * n_group * s * H_ +
                     k * s * H_ + l * H_ + m] =
                in->buf[i * n_head * s * H_ + j * s * H_ + l * H_ + m];
          }
        }
      }
    }
  }
}

/* Extract Q, K, V from QKV head
 * @param [in1]       in: [3, n_head, s, H_]
 * @param [in2] head_idx: [1]
 * @param [in3]   n_head: [1]
 * @param [out]        q: [s, H_]
 * @param [out]        k: [s, H_]
 * @param [out]        v: [s, H_]
 * 's' is the number of tokens in the prompt.
 * 'H_' is the hidden dimension/n_head.
 * 'n_head' is the number of heads.
 */
void extract_qkv(Tensor *in, size_t head_idx, size_t n_head, Tensor *q,
                 Tensor *k, Tensor *v) {
  size_t s = in->shape[2];
  size_t H_ = in->shape[3];  // = HIDDEN_DIM/NUM_HEADS

  for (size_t i = 0; i < s; i++) {
    for (size_t j = 0; j < H_; j++) {
      q->buf[i * H_ + j] =
          in->buf[0 * n_head * s * H_ + head_idx * s * H_ + i * H_ + j];
      k->buf[i * H_ + j] =
          in->buf[1 * n_head * s * H_ + head_idx * s * H_ + i * H_ + j];
      v->buf[i * H_ + j] =
          in->buf[2 * n_head * s * H_ + head_idx * s * H_ + i * H_ + j];
    }
  }
}

/* Merge each heads
 * @param [in1]       in: [s, H_]
 * @param [in2] head_idx: [1]
 * @param [in3]   n_head: [1]
 * @param [out]      out: [n_head, s, H_]
 * 's' is the number of tokens in the prompt.
 * 'H_' is the hidden dimension/n_head.
 * 'n_head' is the number of heads.
 */
void merge_head(Tensor *in, size_t head_idx, size_t n_head, Tensor *out) {
  size_t s = in->shape[0];
  size_t H_ = in->shape[1];  // = HIDDEN_DIM/NUM_HEADS

  for (size_t i = 0; i < s; i++) {
    for (size_t j = 0; j < H_; j++) {
      out->buf[head_idx * s * H_ + i * H_ + j] = in->buf[i * H_ + j];
    }
  }
}

/* Concatenate each heads
 * @param [in1]     in: [n_head, s, H_]
 * @param [out]    out: [s, H_*n_head]
 * 'n_head' is the number of heads.
 * 's' is the number of tokens in the prompt.
 * 'H_' is the hidden dimension/n_head.
 */
void concat_head(Tensor *in, Tensor *out) {
  size_t n_head = in->shape[0];
  size_t s = in->shape[1];
  size_t H_ = in->shape[2];  // = HIDDEN_DIM/NUM_HEADS

  for (size_t i = 0; i < s; i++) {
    for (size_t j = 0; j < n_head; j++) {
      for (size_t k = 0; k < H_; k++) {
        out->buf[i * n_head * H_ + j * H_ + k] =
            in->buf[j * s * H_ + i * H_ + k];
      }
    }
  }
}

/* Greedy Max Sampling
 * @param  [in1]  in: [s, V]
 * @return [ret] out: [1]
 * 's' is the number of tokens in the prompt.
 * 'V' is the number of vocabulary.
 */
int top1_sampling(Tensor *in) {
  size_t s = in->shape[0];
  size_t V = in->shape[1];

  int out = 0;
  float max = -INFINITY;
  for (size_t i = 0; i < V; i++) {
    if (in->buf[(s - 1) * V + i] > max) {
      max = in->buf[(s - 1) * V + i];
      out = i;
    }
  }

  return out;
}