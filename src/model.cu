#include <cmath>
#include <cstdio>

#include "layer.h"
#include "model.h"

/* Model Parameters 
 * _w: Weight parameter
 */
Parameter *embed_tokens_w;
Parameter *q_proj_w[NUM_LAYER];
Parameter *k_proj_w[NUM_LAYER];
Parameter *v_proj_w[NUM_LAYER];
Parameter *o_proj_w[NUM_LAYER];
Parameter *gate_proj_w[NUM_LAYER];
Parameter *up_proj_w[NUM_LAYER];
Parameter *down_proj_w[NUM_LAYER];
Parameter *input_layernorm_w[NUM_LAYER];
Parameter *post_layernorm_w[NUM_LAYER];
Parameter *norm_w;

void alloc_and_set_parameters(float *param, size_t param_size) {
  size_t pos = 0;
  int order[] = {
    0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 
    18, 19, 2, 20, 21, 22, 23, 24, 25, 26, 
    27, 3, 4, 5, 6, 7, 8, 9,
  };

  embed_tokens_w = new Parameter({VOCAB_SIZE, HIDDEN_DIM}, param + pos);
  pos += VOCAB_SIZE * HIDDEN_DIM;

  for (int i = 0; i < NUM_LAYER; i++) {
    q_proj_w[order[i]] = new Parameter({HIDDEN_DIM, HIDDEN_DIM}, param + pos);
    pos += HIDDEN_DIM * HIDDEN_DIM;
    k_proj_w[order[i]] = new Parameter({HIDDEN_DIM/NUM_KV_GROUP, HIDDEN_DIM}, param + pos);
    pos += HIDDEN_DIM/NUM_KV_GROUP * HIDDEN_DIM;
    v_proj_w[order[i]] = new Parameter({HIDDEN_DIM/NUM_KV_GROUP, HIDDEN_DIM}, param + pos);
    pos += HIDDEN_DIM/NUM_KV_GROUP * HIDDEN_DIM;
    o_proj_w[order[i]] = new Parameter({HIDDEN_DIM, HIDDEN_DIM}, param + pos);
    pos += HIDDEN_DIM * HIDDEN_DIM;

    gate_proj_w[order[i]] = new Parameter({INTERMED_DIM, HIDDEN_DIM}, param + pos);
    pos += INTERMED_DIM * HIDDEN_DIM;
    up_proj_w[order[i]] = new Parameter({INTERMED_DIM, HIDDEN_DIM}, param + pos);
    pos += INTERMED_DIM * HIDDEN_DIM;
    down_proj_w[order[i]] = new Parameter({HIDDEN_DIM, INTERMED_DIM}, param + pos);
    pos += HIDDEN_DIM * INTERMED_DIM;
    
    input_layernorm_w[order[i]] = new Parameter({HIDDEN_DIM}, param + pos);
    pos += HIDDEN_DIM;
    post_layernorm_w[order[i]] = new Parameter({HIDDEN_DIM}, param + pos);
    pos += HIDDEN_DIM;
  }

  norm_w = new Parameter({HIDDEN_DIM}, param + pos);
  pos += HIDDEN_DIM;

  if (pos != param_size) {
    fprintf(stderr, "Parameter size mismatched: %zu != %zu\n", 
            pos, param_size);
    exit(EXIT_FAILURE);
  }
}

void free_parameters() {
  delete embed_tokens_w;
  for (int i = 0; i < NUM_LAYER; i++) {
    delete q_proj_w[i];
    delete k_proj_w[i];
    delete v_proj_w[i];
    delete o_proj_w[i];
    delete gate_proj_w[i];
    delete up_proj_w[i];
    delete down_proj_w[i];
    delete input_layernorm_w[i];
    delete post_layernorm_w[i];
  }
  delete norm_w; 
}

/* Model Activations */
Activation *embed_tokens_a;
Activation *residual_a;
Activation *gate_proj_a, *up_proj_a, *down_proj_a, *swiglu_a;
Activation *zero_hidden_dim_a, *zero_intermed_dim_a, *zero_hidden_kv_dim_a;
Activation *query_a, *key_a, *value_a;
Activation *mha_out_a;
Activation *query_split_a, *key_split_a, *value_split_a;
Activation *key_split_repeat_a, *value_split_repeat_a;
Activation *mask_a;
Activation *attn_score_a, *attn_concat_a, *attn_out_a;
Activation *k_transposed_a;
Activation *logit_a;
Activation *decoder_block_a;

Activation *ffn_proj_a;
Activation *mha_qkv_proj_a, *mha_split_qkv_a, *mha_split_head_a,
  *mha_mask_a, *mha_merge_head_a, *mha_q_a, *mha_k_a, *mha_v_a,
  *mha_attn_out_a, *mha_concat_head_a;


void alloc_activations(size_t prompt_size) {
  embed_tokens_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM});
  residual_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM});
  gate_proj_a = new Activation({BATCH_SIZE, prompt_size, INTERMED_DIM});
  up_proj_a = new Activation({BATCH_SIZE, prompt_size, INTERMED_DIM});
  down_proj_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM});
  swiglu_a = new Activation({BATCH_SIZE, prompt_size, INTERMED_DIM});
  zero_hidden_dim_a = new Activation({HIDDEN_DIM});
  zero_hidden_kv_dim_a = new Activation({HIDDEN_DIM/NUM_KV_GROUP});
  zero_intermed_dim_a = new Activation({INTERMED_DIM});
  query_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM});
  key_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM/NUM_KV_GROUP});
  value_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM/NUM_KV_GROUP});
  mha_out_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM});
  query_split_a = new Activation({BATCH_SIZE, NUM_HEAD, prompt_size, HEAD_DIM});
  key_split_a = new Activation({BATCH_SIZE, NUM_KV_HEAD, prompt_size, HEAD_DIM});
  value_split_a = new Activation({BATCH_SIZE, NUM_KV_HEAD, prompt_size, HEAD_DIM});
  key_split_repeat_a = new Activation({BATCH_SIZE, NUM_HEAD, prompt_size, HEAD_DIM});
  value_split_repeat_a = new Activation({BATCH_SIZE, NUM_HEAD, prompt_size, HEAD_DIM});
  mask_a = new Activation({BATCH_SIZE, NUM_HEAD, prompt_size, prompt_size});
  attn_out_a = new Activation({BATCH_SIZE, NUM_HEAD, prompt_size, HEAD_DIM});
  attn_score_a = new Activation({BATCH_SIZE, NUM_HEAD, prompt_size, prompt_size});
  attn_concat_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM});
  k_transposed_a = new Activation({BATCH_SIZE, NUM_HEAD, HEAD_DIM, prompt_size});
  logit_a = new Activation({BATCH_SIZE, prompt_size, VOCAB_SIZE});
  decoder_block_a = new Activation({BATCH_SIZE, prompt_size, HIDDEN_DIM});

  // mha_qkv_proj_a = new Activation({prompt_size, 3 * HIDDEN_DIM});
  // mha_split_qkv_a = new Activation({3, prompt_size, HIDDEN_DIM});
  // mha_split_head_a =
  //     new Activation({3, NUM_HEAD, prompt_size, HIDDEN_DIM / NUM_HEAD});
  // mha_mask_a = new Activation({prompt_size, prompt_size});
  // mha_merge_head_a =
  //     new Activation({NUM_HEAD, prompt_size, HIDDEN_DIM / NUM_HEAD});
  // mha_q_a = new Activation({prompt_size, HIDDEN_DIM / NUM_HEAD});
  // mha_k_a = new Activation({prompt_size, HIDDEN_DIM / NUM_HEAD});
  // mha_v_a = new Activation({prompt_size, HIDDEN_DIM / NUM_HEAD});
  // mha_attn_out_a = new Activation({prompt_size, HIDDEN_DIM / NUM_HEAD});
  // mha_concat_head_a = new Activation({prompt_size, HIDDEN_DIM});

  // attn_score_a = new Activation({prompt_size, prompt_size});
  // k_transposed_a = new Activation({HIDDEN_DIM / NUM_HEAD, prompt_size});

  // wte_transposed_a = new Activation({HIDDEN_DIM, VOCAB_SIZE});
}

void free_activations() {
  delete embed_tokens_a;
}

/* Feed-Forward Network (SiLU)
 * @param [in1]          in: [BATCH_SIZE, seq_len, HIDDEN_DIM]
 * @param [in2] gate_proj_w: [INTERMED_DIM, HIDDEN_DIM]
 * @param [in3]   up_proj_w: [INTERMED_DIM, HIDDEN_DIM]
 * @param [in4] down_proj_w: [HIDDEN_DIM, INTERMED_DIM]
 * @param [out]         out: [BATCH_SIZE, seq_len, HIDDEN_DIM]
 */
void ffn(Activation *in, Parameter *gate_proj_w, Parameter *up_proj_w,
         Parameter *down_proj_w, Activation *out) {
  /* Gate projection:
    [BATCH_SIZE, seq_len, HIDDEN_DIM] -> 
    [BATCH_SIZE, seq_len, INTERMED_DIM] */
  linear(in, gate_proj_w, zero_intermed_dim_a, gate_proj_a);
  /* SiLU */
  silu(gate_proj_a);
  /* Up projection:
    [BATCH_SIZE, seq_len, INTERMED_DIM] -> 
    [BATCH_SIZE, seq_len, INTERMED_DIM] */
  linear(in, up_proj_w, zero_intermed_dim_a, up_proj_a);
  /* Element-wise multiply:
    [BATCH_SIZE, seq_len, INTERMED_DIM] -> 
    [BATCH_SIZE, seq_len, INTERMED_DIM] */
  elemwise_mult(gate_proj_a, up_proj_a);
  /* Down projection:
    [BATCH_SIZE, seq_len, INTERMED_DIM] -> 
    [BATCH_SIZE, seq_len, HIDDEN_DIM] */
  linear(gate_proj_a, down_proj_w, zero_hidden_dim_a, down_proj_a);
}

/* Attention
 * @param [in1]    q: [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM]
 * @param [in2]    k: [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM]
 * @param [in3]    v: [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM]
 * @param [in4] mask: [BATCH_SIZE, NUM_HEAD, seq_len, seq_len]
 * @param [out]  out: [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM]
 */
void attention(Activation *q, Activation *k, Activation *v, Activation *mask,
               Activation *out) {
  /* Get Attention score by q @ k */
  transpose(k, k_transposed_a);
  matmul(q, k_transposed_a, attn_score_a);
  
  /* Scaling */
  scaling(attn_score_a, (1.0 / sqrt(k->shape[3]))); 

  /* Masking */
  add(attn_score_a, mask);

  /* Softmax */
  softmax(attn_score_a);

  /* Attention score @ v */
  matmul(attn_score_a, v, out);
}

/* Masked Multi-Head Self Attention (GQA)
 * @param [in1]       in: [BATCH_SIZE, seq_len, HIDDEN_DIM]
 * @param [in2] q_proj_w: [HIDDEN_DIM, HIDDEN_DIM]
 * @param [in3] k_proj_w: [HIDDEN_DIM/NUM_KV_GROUP, HIDDEN_DIM]
 * @param [in4] v_proj_w: [HIDDEN_DIM/NUM_KV_GROUP, HIDDEN_DIM]
 * @param [in5] o_proj_w: [HIDDEN_DIM, HIDDEN_DIM]
 * @param [out]      out: [BATCH_SIZE, seq_len, HIDDEN_DIM]
 */
void mha(Activation *in, Parameter *q_proj_w, Parameter *k_proj_w,
         Parameter *v_proj_w, Parameter *o_proj_w, Activation *out) {
  /* Query projection:
    [BATCH_SIZE, seq_len, HIDDEN_DIM] -> 
    [BATCH_SIZE, seq_len, HIDDEN_DIM] */
  linear(in, q_proj_w, zero_hidden_dim_a, query_a);
  /* Key projection:
    [BATCH_SIZE, seq_len, HIDDEN_DIM] -> 
    [BATCH_SIZE, seq_len, HIDDEN_DIM/NUM_KV_GROUP] */
  linear(in, k_proj_w, zero_hidden_kv_dim_a, key_a);
  /* Value projection:
    [BATCH_SIZE, seq_len, HIDDEN_DIM] -> 
    [BATCH_SIZE, seq_len, HIDDEN_DIM/NUM_KV_GROUP] */
  linear(in, v_proj_w, zero_hidden_kv_dim_a, value_a);

  /* Split Query into NUM_HEAD:
    [BATCH_SIZE, seq_len, HIDDEN_DIM] ->
    [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM] */
  split_head(query_a, NUM_HEAD, query_split_a);

  /* Split Key, Value into NUM_KV_HEAD:
    [BATCH_SIZE, seq_len, HIDDEN_DIM/NUM_KV_GROUP] ->
    [BATCH_SIZE, NUM_KV_HEAD, seq_len, HEAD_DIM] */
  split_head(key_a, NUM_KV_HEAD, key_split_a); 
  split_head(value_a, NUM_KV_HEAD, value_split_a);

  /* Apply RoPE to Query, Key:
    [BATCH_SIZE, seq_len, HIDDEN_DIM] -> 
    [BATCH_SIZE, seq_len, HIDDEN_DIM] */
  // apply_rope(query_split_a);
  // apply_rope(key_split_a);

  /* Repeat Key, Value for NUM_KV_GROUP times:
    [BATCH_SIZE, NUM_KV_HEAD, seq_len, HEAD_DIM] ->
    [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM] */
  repeat_interleave(key_split_a, NUM_KV_GROUP, key_split_repeat_a);
  repeat_interleave(value_split_a, NUM_KV_GROUP, value_split_repeat_a);
  
  /* Generate mask:
    [BATCH_SIZE, NUM_HEAD, prompt_size, prompt_size] */
  generate_mask(mask_a);

  /* Perform Attention:
    [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM] ->
    [BATCH_SIZE, NUM_HEAD, seq_len, HEAD_DIM] */
  attention(query_split_a, key_split_repeat_a, value_split_repeat_a, mask_a, attn_out_a);

  PRINT_SHAPE(attn_out_a);
  exit(0);
  
  /* Concat each heads:
    [BATCH_SIZE, NUM_HEAD, seq_len, HIDDEN_DIM/NUM_HEAD] ->
    [BATCH_SIZE, seq_len, HIDDEN_DIM] */
  concat_head(attn_out_a, attn_concat_a);

  /* OUT projection:
    [BATCH_SIZE, seq_len, HIDDEN_DIM] -> 
    [BATCH_SIZE, seq_len, HIDDEN_DIM] */
  linear(mha_concat_head_a, o_proj_w, zero_hidden_dim_a, out);  
}

/* Decoder Layer
 * @param [in1]                in: [BATCH_SIZE, seq_len, HIDDEN_DIM]
 * @param [in2]          q_proj_w: [HIDDEN_DIM, HIDDEN_DIM]
 * @param [in3]          k_proj_w: [HIDDEN_DIM/NUM_KV_GROUP, HIDDEN_DIM]
 * @param [in4]          v_proj_w: [HIDDEN_DIM/NUM_KV_GROUP, HIDDEN_DIM]
 * @param [in5]          o_proj_w: [HIDDEN_DIM, HIDDEN_DIM]
 * @param [in6]       gate_proj_w: [INTERMED_DIM, HIDDEN_DIM]
 * @param [in7]         up_proj_w: [INTERMED_DIM, HIDDEN_DIM]
 * @param [in8]       down_proj_w: [HIDDEN_DIM, INTERMED_DIM]
 * @param [in9] input_layernorm_w: [HIDDEN_DIM]
 * @param [in10] post_layernorm_w: [HIDDEN_DIM]
 * @param [out]               out: [BATCH_SIZE, seq_len, HIDDEN_DIM]
 */
void decoder_block(Activation *in, Parameter *q_proj_w, Parameter *k_proj_w,
                    Parameter *v_proj_w, Parameter *o_proj_w, 
                    Parameter *gate_proj_w, Parameter *up_proj_w,
                    Parameter *down_proj_w, Parameter *input_layernorm_w,
                    Parameter *post_layernorm_w, Activation *out) {
  /* Copy Residual */
  copy(in, residual_a);

  /* RMS Normalization */
  rms_norm(in, input_layernorm_w, 1e-05);

  /* Multi-Head Attention (GQA) */
  mha(in, q_proj_w, k_proj_w, v_proj_w, o_proj_w, mha_out_a);

  /* Add Residual */
  add(mha_out_a, residual_a);

  /* Copy Residual */
  copy(mha_out_a, residual_a);

  /* RMS Normalization */
  rms_norm(mha_out_a, post_layernorm_w, 1e-05);

  /* Feed-Forward Network */
  ffn(mha_out_a, gate_proj_w, up_proj_w, down_proj_w, out);

  /* Add Residual */
  add(out, residual_a);
}

/* [Model Computation: Token Generation] */
void generate_tokens(int *input, int *output, size_t n_prompt, 
                    size_t prompt_size, size_t n_token) {

  /* Generate tokens for each prompt */
  for (size_t p = 0; p < n_prompt; p += BATCH_SIZE) {

    /* Initialize input prompt (size: [BATCH_SIZE x prompt_size]) */
    vector<int> input_prompt(BATCH_SIZE * prompt_size);
    memcpy(input_prompt.data(), input + p * prompt_size, 
           BATCH_SIZE * prompt_size * sizeof(int));

    /* Initialize position ids */
    vector<int> position_ids(prompt_size);
    for (size_t i = 0; i < prompt_size; i++) {
      position_ids[i] = i;
    }

    /* Generate next token */
    for (size_t t = 0; t < n_token; t++) {
      /* Initialize activations */
      alloc_activations(prompt_size);

      embedding(input_prompt, embed_tokens_w, embed_tokens_a);

      /* Forward path of Decoder layers */
      for (size_t l = 0; l < NUM_LAYER; l++) {
        decoder_block(embed_tokens_a, 
                      q_proj_w[l], k_proj_w[l], v_proj_w[l], 
                      o_proj_w[l], gate_proj_w[l], up_proj_w[l], 
                      down_proj_w[l], input_layernorm_w[l], 
                      post_layernorm_w[l], decoder_block_a);

        /* Copy output to embd_a for next block */
        copy(decoder_block_a, embed_tokens_a);
      }

      /* Final Layer Normalization */
      rms_norm(embed_tokens_a, norm_w, 1e-05);

      /* Projection to vocab dimension */
      linear(embed_tokens_a, embed_tokens_w, zero_hidden_dim_a, logit_a);

    //   /* Greedy sampling (only last timestep is considered) */
    //   int next_token_id = top1_sampling(logit_a);

    //   /* Update input prompt and prompt size */
    //   input_prompt.push_back(next_token_id);
    //   prompt_size += 1;

    //   /* Store generated token to output */
    //   output[p * n_token + t] = next_token_id;

    //   /* Finalize activations for next token generation */
    //   free_activations();
    }
    
  }
}