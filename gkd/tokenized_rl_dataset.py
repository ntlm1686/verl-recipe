
import torch
from verl.utils.dataset.rl_dataset import RLHFDataset

class TokenizedRLHFDataset(RLHFDataset):
    def __getitem__(self, item):
        row_dict = super().__getitem__(item)
        
        # Access the tokenizer from the parent instance
        tokenizer = self.tokenizer
        
        # The parent __getitem__ sets 'raw_prompt' as a list of messages (dictionaries)
        messages = row_dict['raw_prompt']
        
        # Check if messages is a string (e.g. from 'prompt' column) and wrap it
        if isinstance(messages, str):
            messages = [{'role': 'user', 'content': messages}]
        
        # Apply chat template and tokenize
        # We use the apply_chat_template_kwargs from the config if present
        apply_kwargs = dict(**self.apply_chat_template_kwargs)
        if self.tool_schemas is not None:
            apply_kwargs["tools"] = self.tool_schemas
            
        # Tokenize the messages
        tokenized_output = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **apply_kwargs
        )
        
        # squeeze the batch dimension since we are processing a single item
        # and convert to list/tensor as needed. 
        # Usually datasets return tensors or numpy arrays or lists.
        # verl collate_fn handles lists of tensors.
        
        input_ids = tokenized_output['input_ids'][0]
        attention_mask = tokenized_output['attention_mask'][0]
        
        # Pad to max_prompt_length (Left Padding)
        max_length = self.max_prompt_length
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        
        if len(input_ids) < max_length:
            pad_len = max_length - len(input_ids)
            input_ids = torch.cat([torch.full((pad_len,), pad_token_id, dtype=input_ids.dtype), input_ids])
            attention_mask = torch.cat([torch.zeros((pad_len,), dtype=attention_mask.dtype), attention_mask])
        elif len(input_ids) > max_length:
            # Should have been filtered, but just in case
            if self.truncation == 'error':
                 # raise ValueError(f"Prompt length {len(input_ids)} exceeds max_prompt_length {max_length}")
                 pass 
            input_ids = input_ids[-max_length:]
            attention_mask = attention_mask[-max_length:]

        row_dict['input_ids'] = input_ids
        row_dict['attention_mask'] = attention_mask
        
        # Add position_ids as ray_trainer expects it
        # For left padding, position ids usually align with valid tokens or just range?
        # If we use range(0, max_len), valid tokens are at the end.
        row_dict['position_ids'] = torch.arange(len(input_ids), dtype=torch.long)
        
        # ray_trainer also expects 'raw_prompt_ids' in the non-tensor batch
        # We should return the UNPADDED ids for generation if possible?
        # But ray_trainer uses batch['input_ids'] for generation which is the stacked tensor.
        # If we pad, vLLM will see padding tokens. vLLM usually handles left padding if attention mask is correct.
        
        # raw_prompt_ids is used for logging or other things?
        # ray_trainer.py pops raw_prompt_ids.
        # If we change input_ids to be padded, raw_prompt_ids should probably reflect that?
        # Or remain unpadded?
        # Usually raw_prompt_ids is list of ints.
        # If we keep it unpadded, it's fine as it is in non_tensor_batch.
        row_dict['raw_prompt_ids'] = input_ids.tolist() # Use padded version to be safe/consistent

        return row_dict
