from transformers import AutoTokenizer
import torch
import argparse
import os

def save_to_bin(input, bin_file_path):
	with open(bin_file_path, "wb") as f:
		f.write(input.detach().to(torch.int32).cpu().numpy().tobytes())

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--model_path", type=str, required=True)
  parser.add_argument("--output_dir", type=str, required=True)
  args = parser.parse_args()

  model_path = args.model_path # "/data/s1/jaehwan/Llama-3.2-3B-Instruct"
  output_dir = args.output_dir # "./data/"

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

dataset = ['Apple and orange are ', 'short', 'Apple and orange are ']

max_batch_size = 3
dataset_size = len(dataset)

for i in range(0, dataset_size, max_batch_size):
	batch_size = min(max_batch_size, dataset_size - i)
	minibatch = [dataset[j] for j in range(i, i+batch_size)]
	toked_minibatch = tokenizer(minibatch, return_tensors="pt", 
															padding=True, padding_side='left')
	print(toked_minibatch)
	print(toked_minibatch['input_ids'].shape)
	print(toked_minibatch['input_ids'].dtype)
	
	# Save the toked minibatch to a .bin file
	save_to_bin(toked_minibatch['input_ids'], 
							os.path.join(output_dir, f"input_batch_{i}.bin"))    
	print(f"Minibatch {i} successfully saved to .bin file!")

