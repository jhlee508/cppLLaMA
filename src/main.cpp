#include <cuda_runtime.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include <cassert>
#include <vector>

#include "model.h"

static size_t num_prompts = 3;
static size_t tokens_per_prompt = 6;
static size_t num_generate_token = 5;
static bool run_validation = false;

static char input_fname[100] = "./data/input_batch_0.bin";
static char param_fname[100] = "./model/llama-3.2-3b-instruct-fp32.bin";
static char answer_fname[100] = "./data/answer.bin";
static char output_fname[100] = "./data/output.bin";

double get_time() {
  struct timespec tv;
  clock_gettime(CLOCK_MONOTONIC, &tv);

  return tv.tv_sec + tv.tv_nsec * 1e-9;
}

void print_help() {
  fprintf(stdout,
          " Usage: ./main [-i 'pth'] [-p 'pth'] [-o 'pth'] [-a 'pth']"
          " [-t 'tokens'] [-n 'prompts'] [-v] [-h]\n");
  fprintf(stdout, " Options:\n");
  fprintf(stdout, "  -i: Input binary path (default: ./data/input_batch_0.bin)\n");
  fprintf(stdout,
          "  -p: Model parameter path (default: "
          "./model/llama-3.2-3b-instruct-fp32.bin)\n");
  fprintf(stdout, "  -o: Output binary path (default: ./data/output.bin)\n");
  fprintf(stdout, "  -a: Answer binary path (default: ./data/answer.bin)\n");
  fprintf(stdout, "  -n: Number of input prompts (default: 1)\n");
  fprintf(stdout, "  -t: Number of tokens to generate (default: 8)\n");
  fprintf(stdout, "  -v: Enable validation (default: OFF)\n");
  fprintf(stdout, "  -h: Print manual and options (default: OFF)\n");
}

void parse_args(int argc, char **argv) {
  int args;
  while ((args = getopt(argc, argv, "i:o:a:p:n:t:vh")) != -1) {
    switch (args) {
      case 'i': strcpy(input_fname, optarg); break;
      case 'o': strcpy(output_fname, optarg); break;
      case 'a': strcpy(answer_fname, optarg); break;
      case 'p': strcpy(param_fname, optarg); break;
      case 'n': num_prompts = atoi(optarg); break;
      case 't': num_generate_token = atoi(optarg); break;
      case 'v': run_validation = true; break;
      case 'h':
        print_help();
        exit(0);
        break;
      default:
        print_help();
        exit(0);
        break;
    }
  }
  
  fprintf(stdout, "\n=============================================\n");
  fprintf(stdout, " Model: Llama-3.2-3B-Instruct (HuggingFace) \n");
  fprintf(stdout, "---------------------------------------------\n");
  fprintf(stdout, " Validation: %s\n", run_validation ? "ON" : "OFF");
  fprintf(stdout, " Number of prompts: %ld\n", num_prompts);
  fprintf(stdout, " Number of tokens to generate: %ld\n", num_generate_token);
  fprintf(stdout, " Input binary path: %s\n", input_fname);
  fprintf(stdout, " Model parameter path: %s\n", param_fname);
  fprintf(stdout, " Answer binary path: %s\n", answer_fname);
  fprintf(stdout, " Output binary path: %s\n", output_fname);
  fprintf(stdout, "=============================================\n\n");
}

int validate(int *output, int *answer, int size_) {
  float threshold = 1e-3;
  float max_min_err = 0.0f;

  for (int i = 0; i < size_; i++) {
    float abs_err = fabs(output[i] - answer[i]);
    float rel_err = (fabs(answer[i]) > 1e-8) ? abs_err / fabs(answer[i]) : abs_err;
    float min_err = fmin(abs_err, rel_err);
 
    max_min_err = fmax(max_min_err, min_err);

    if (max_min_err > threshold || std::isnan(output[i])) {
      return i;
    }
  }

  return -1; 
}

void *read_binary(const char *fname, size_t *size) {
  FILE *f = fopen(fname, "rb");
  if (f == NULL) {
    fprintf(stdout, "[ERROR] Cannot open file \'%s\'\n", fname);
    exit(-1);
  }

  fseek(f, 0, SEEK_END);
  size_t size_ = ftell(f);
  rewind(f);

  void *buf = malloc(size_);
  size_t ret = fread(buf, 1, size_, f);
  if (ret == 0) {
    fprintf(stdout, "[ERROR] Cannot read file \'%s\'\n", fname);
    exit(-1);
  }
  fclose(f);

  if (size != NULL) *size = (size_t)(size_ / 4); // 4B per Float or Int

  return buf;
}

void write_binary(int *output, const char *filename, int size_) {
  FILE *f = (FILE *) fopen(filename, "w");
  fwrite(output, sizeof(int), size_, f);
  fclose(f);
}

int main(int argc, char **argv) {
  parse_args(argc, argv);

  ////////////////////////////////////////////////////////////////////
  // INITIALIZATION                                                 //
  ////////////////////////////////////////////////////////////////////

  int *input = nullptr, *output = nullptr;
  float *param = nullptr;
  size_t param_size = 0;

  /* Initialize input, output and parameters */
  fprintf(stdout, "Initializing input and parameters..."); fflush(stdout);

  /* Load input (size: num_prompts x tokens_per_prompt) from file  */
  size_t input_size;
  input = (int *) read_binary(input_fname, &input_size);

  if (input_size % tokens_per_prompt != 0) {
    fprintf(stdout, "Invalid input size\n");
    exit(1);
  }

  /* Allocate output (size: num_prompts x num_generate_token) */
  output = (int *) malloc(num_prompts * num_generate_token * sizeof(int));

  param = (float *) read_binary(param_fname, &param_size);
  alloc_and_set_parameters(param, param_size);

  fprintf(stdout, "Done!\n");

  assert(tokens_per_prompt + num_generate_token <= MAX_SEQ_LEN);

  ////////////////////////////////////////////////////////////////////
  // MODEL COMPUTATION                                              //
  ////////////////////////////////////////////////////////////////////

  double st = 0.0, et = 0.0;
  for (size_t i = 0; i < 4; i++) {
    cudaSetDevice(i);
    cudaDeviceSynchronize();
  }

  fprintf(stdout, "Generating tokens..."); fflush(stdout);
  st = get_time();

  /* Call the main computation (optimization target) of the program. */
  generate_tokens(input, output, num_prompts, 
                  tokens_per_prompt, num_generate_token);
  
  for (size_t i = 0; i < 4; i++) {
    cudaSetDevice(i);
    cudaDeviceSynchronize();
  }

  et = get_time();

  /* Print the result */
  fprintf(stdout, "Done!\n");
  fprintf(stdout, "Elapsed time: %lf (sec)\n", et - st);
  fprintf(stdout, "Throughput: %lf (tokens/sec)\n",
          num_prompts * num_generate_token / (et - st));

  ////////////////////////////////////////////////////////////////////
  // FINALIZATION                                                   //
  ////////////////////////////////////////////////////////////////////

  /* Finalize parameters */
  fprintf(stdout, "Finalizing...");
  free_parameters();
  fprintf(stdout, "Done!\n");

  /* Save output */
  fprintf(stdout, "Saving output to %s...", output_fname);
  write_binary(output, output_fname, num_prompts * num_generate_token);
  fprintf(stdout, "Done!\n");

  /* Validation */
  if (run_validation) {
    fprintf(stdout, "Validation...");

    int *answer = (int *) read_binary(answer_fname, NULL);
    int ret = validate(output, answer, num_prompts * num_generate_token);
    if (ret == -1) {
      fprintf(stdout, "PASSED!\n");
    } else {
      fprintf(stdout,
              "FAILED!\nFirst mismatch "
              "at prompt[#%ld], token_ID[#%ld] (output[%d]=%d <-> "
              "answer[%d]=%d)\n",
              ret / num_generate_token, ret % num_generate_token, ret,
              output[ret], ret, answer[ret]);
    }
  }

  return 0;
}