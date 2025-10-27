from transformers import AutoModelForCausalLM
import torch
import argparse
import numpy as np

def save_to_bin(model, bin_file_path):
  total_params_in_weight_map = model.named_parameters()
  with open(bin_file_path, "wb") as f:
    for name, param in total_params_in_weight_map:
      f.write(param.detach().to(torch.float32).cpu().numpy().tobytes())

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--model_path", type=str, required=True)
  parser.add_argument("--output_path", type=str, required=True)
  args = parser.parse_args()

  model_path = args.model_path # "/data/s1/jaehwan/Llama-3.2-3B-Instruct"
  bin_file_path = args.output_path # "./model/llama-3.2-3b-instruct=fp32.bin"

  model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)

  # Calculate the total number of parameters in thlse model
  total_params = sum(p.numel() for p in model.parameters())
  print(f"Total parameters: {total_params}")

  # Save the model to a .bin file
  save_to_bin(model, bin_file_path)

  print("Model successfully saved to .bin file!")