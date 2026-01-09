
import torch
from verl.utils.dataset.rl_dataset import RLHFDataset

class TokenizedRLHFDataset(RLHFDataset):
    def __getitem__(self, item):
        row_dict = super().__getitem__(item)
        
        # Access the tokenizer from the parent instance
        tokenizer = self.tokenizer
        
        # The parent __getitem__ sets 'raw_prompt' as a list of messages (dictionaries)
        messages = row_dict['raw_prompt']
        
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
        
        row_dict['input_ids'] = input_ids
        row_dict['attention_mask'] = attention_mask
        
        # Add position_ids as ray_trainer expects it
        row_dict['position_ids'] = torch.arange(len(input_ids), dtype=torch.long)
        
        # ray_trainer also expects 'raw_prompt_ids' in the non-tensor batch
        row_dict['raw_prompt_ids'] = input_ids.tolist()

        return row_dict
