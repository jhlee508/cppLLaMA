from transformers import AutoModelForCausalLM
import argparse
import numpy as np

if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--model_path", type=str, required=True)
	args = parser.parse_args()

	model_path = args.model_path # "/data/s1/jaehwan/Llama-3.2-3B-Instruct"
	model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)

	print("=====================================")

	# Calculate the total number of layers in the model
	total_layers = len(model.model.layers)
	print(f"Total number of layers: {total_layers}")

	# Calculate the total number of parameters in the model
	total_params = sum(p.numel() for p in model.parameters())
	print(f"Total parameters: {total_params}")

	print("=====================================")

	# Print the number of params in each weight maps in the model
	for name, param in model.named_parameters():
		print(f"{name} - Shape: {param.shape}")   

	print("=====================================")

	# Print the number of parameters in the embedding layer
	embedding_params = sum(p.numel() for p in model.model.embed_tokens.parameters())
	print(f"Embedding layer: {embedding_params} parameters")

	# Print all the layers and their number of parameters
	for i, layer in enumerate(model.model.layers):
		layer_params = sum(p.numel() for p in layer.parameters())
		print(f"Layer {i}: {layer_params} parameters")

	# Print the number of parameters in the last RMSNorm layer
	last_norm_params = sum(p.numel() for p in model.model.norm.parameters())
	print(f"Last RMSNorm layer: {last_norm_params} parameters")

	print("=====================================")

	# Define the sizes for parameter in model.embed_tokens
	parameter_sizes_embed_tokens = [
		(128256, 3072),  # embed_tokens.weight
	]

	# Define the sizes for each parameter in model.layers.0
	parameter_sizes_layer_0 = [
		(3072, 3072),  # layers.0.self_attn.q_proj.weight
		(1024, 3072),  # layers.0.self_attn.k_proj.weight
		(1024, 3072),  # layers.0.self_attn.v_proj.weight
		(3072, 3072),  # layers.0.self_attn.o_proj.weight
		(8192, 3072),  # layers.0.mlp.gate_proj.weight
		(8192, 3072),  # layers.0.mlp.up_proj.weight
		(3072, 8192),  # layers.0.mlp.down_proj.weight
		(3072,),       # layers.0.input_layernorm.weight
		(3072,)        # layers.0.post_attention_layernorm.weight
	]

	# Define the sizes for parameter in model.norm (Last RMSNorm)
	parameter_sizes_norm = [
		(3072,),  # norm.weight
	]

	# Calculate the total number of parameters in model.embed_tokens, model.layers.0, and model.norm
	total_params_embed_tokens = sum(np.prod(size) for size in parameter_sizes_embed_tokens)
	total_params_layer_0 = sum(np.prod(size) for size in parameter_sizes_layer_0)
	total_params_norm = sum(np.prod(size) for size in parameter_sizes_norm)
	print(f"Embedding layer: {total_params_embed_tokens} parameters")
	print(f"Each Tranformer layer: {total_params_layer_0} parameters")
	print(f"Last RMSNorm layer: {total_params_norm} parameters")
	print(f"Total: {total_params_embed_tokens + total_params_layer_0 * total_layers + total_params_norm} parameters")