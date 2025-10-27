from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse
import os

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--output_dir", type=str, required=True)
  parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
  args = parser.parse_args()

  tokenizer = AutoTokenizer.from_pretrained(args.model_name)
  model = AutoModelForCausalLM.from_pretrained(args.model_name)

  model.save_pretrained(args.output_dir)
  tokenizer.save_pretrained(args.output_dir)