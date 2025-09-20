import tiktoken
import torch
from typing import List, Dict, Tuple
import pickle
import os


class TextTokenizer:
    """
    Text tokenizer using tiktoken for text summarization tasks.
    Handles encoding, decoding, and vocabulary management.
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        """
        Initialize the tokenizer with tiktoken.
        
        Args:
            model_name: The tiktoken model to use
        """
        self.encoding = tiktoken.encoding_for_model(model_name)
        self.vocab_size = self.encoding.n_vocab
        
        # Special tokens
        self.pad_token = "<|pad|>"
        self.bos_token = "<|startoftext|>"
        self.eos_token = "<|endoftext|>"
        self.unk_token = "<|unk|>"
        
        # Add special tokens to vocabulary
        self.special_tokens = {
            self.pad_token: self.vocab_size,
            self.bos_token: self.vocab_size + 1,
            self.eos_token: self.vocab_size + 2,
            self.unk_token: self.vocab_size + 3
        }
        
        # Update vocab size to include special tokens
        self.vocab_size += len(self.special_tokens)
        
        # Token IDs
        self.pad_token_id = self.special_tokens[self.pad_token]
        self.bos_token_id = self.special_tokens[self.bos_token]
        self.eos_token_id = self.special_tokens[self.eos_token]
        self.unk_token_id = self.special_tokens[self.unk_token]
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text to encode
            add_special_tokens: Whether to add BOS/EOS tokens
            
        Returns:
            List of token IDs
        """
        try:
            tokens = self.encoding.encode(text)
        except Exception:
            # Handle encoding errors by using unk token
            tokens = [self.unk_token_id]
        
        if add_special_tokens:
            tokens = [self.bos_token_id] + tokens + [self.eos_token_id]
        
        return tokens
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.
        
        Args:
            token_ids: List of token IDs to decode
            skip_special_tokens: Whether to skip special tokens in output
            
        Returns:
            Decoded text
        """
        if skip_special_tokens:
            # Filter out special tokens
            token_ids = [tid for tid in token_ids 
                        if tid not in self.special_tokens.values()]
        
        try:
            text = self.encoding.decode(token_ids)
        except Exception:
            text = ""
        
        return text
    
    def batch_encode(self, texts: List[str], max_length: int = None, 
                    padding: bool = True, truncation: bool = True) -> Dict[str, torch.Tensor]:
        """
        Encode a batch of texts.
        
        Args:
            texts: List of input texts
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            
        Returns:
            Dictionary with 'input_ids' and 'attention_mask' tensors
        """
        encoded_texts = []
        attention_masks = []
        
        for text in texts:
            tokens = self.encode(text)
            
            if truncation and max_length and len(tokens) > max_length:
                tokens = tokens[:max_length]
            
            attention_mask = [1] * len(tokens)
            
            if padding and max_length:
                padding_length = max_length - len(tokens)
                tokens.extend([self.pad_token_id] * padding_length)
                attention_mask.extend([0] * padding_length)
            
            encoded_texts.append(tokens)
            attention_masks.append(attention_mask)
        
        return {
            'input_ids': torch.tensor(encoded_texts, dtype=torch.long),
            'attention_mask': torch.tensor(attention_masks, dtype=torch.long)
        }
    
    def get_vocab_size(self) -> int:
        """Return the vocabulary size."""
        return self.vocab_size
    
    def save(self, filepath: str):
        """Save tokenizer configuration."""
        config = {
            'model_name': 'gpt-3.5-turbo',
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens
        }
        with open(filepath, 'wb') as f:
            pickle.dump(config, f)
    
    def load(self, filepath: str):
        """Load tokenizer configuration."""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                config = pickle.load(f)
            # Reinitialize with saved config
            self.__init__(config['model_name'])


def create_tokenizer() -> TextTokenizer:
    """Create and return a TextTokenizer instance."""
    return TextTokenizer()


if __name__ == "__main__":
    # Test the tokenizer
    tokenizer = create_tokenizer()
    
    # Test encoding/decoding
    text = "This is a test sentence for tokenization."
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    
    print(f"Original text: {text}")
    print(f"Token IDs: {tokens}")
    print(f"Decoded text: {decoded}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    
    # Test batch encoding
    texts = ["First sentence.", "Second sentence is longer."]
    batch = tokenizer.batch_encode(texts, max_length=20)
    print(f"Batch input_ids shape: {batch['input_ids'].shape}")
    print(f"Batch attention_mask shape: {batch['attention_mask'].shape}")
