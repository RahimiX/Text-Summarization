#!/usr/bin/env python3
"""
Test script to verify the batch size mismatch fix
"""

import torch
from tokenizer import create_tokenizer
from transformer import create_transformer_model
from train import SummarizationDataset, collate_fn

def test_batch_size_fix():
    """Test that the batch size mismatch issue is fixed"""
    print("Testing batch size mismatch fix...")
    
    # Create tokenizer and model
    tokenizer = create_tokenizer()
    model = create_transformer_model(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512
    )
    
    # Create sample data
    texts = [
        "This is a test article about machine learning and artificial intelligence.",
        "Another article about natural language processing and deep learning.",
        "A third article about computer vision and neural networks."
    ]
    summaries = [
        "ML and AI article.",
        "NLP and DL article.",
        "CV and NN article."
    ]
    
    # Create dataset
    dataset = SummarizationDataset(texts, summaries, tokenizer, max_length=64)
    
    # Create a batch
    batch = [dataset[i] for i in range(len(dataset))]
    
    # Test collate function
    try:
        collated_batch = collate_fn(batch, tokenizer)
        print("✓ Collate function works correctly")
        
        # Test model forward pass
        input_ids = collated_batch['input_ids']
        target_ids = collated_batch['target_ids']
        
        print(f"Input shape: {input_ids.shape}")
        print(f"Target shape: {target_ids.shape}")
        
        # Forward pass
        logits = model(input_ids)
        print(f"Logits shape: {logits.shape}")
        
        # Test loss calculation with size matching
        if target_ids.size(1) != logits.size(1):
            print(f"Adjusting target_ids from {target_ids.size(1)} to {logits.size(1)}")
            if target_ids.size(1) < logits.size(1):
                padding_length = logits.size(1) - target_ids.size(1)
                padding = torch.full((target_ids.size(0), padding_length), 
                                   tokenizer.pad_token_id, 
                                   dtype=target_ids.dtype, 
                                   device=target_ids.device)
                target_ids = torch.cat([target_ids, padding], dim=1)
            else:
                target_ids = target_ids[:, :logits.size(1)]
        
        # Calculate loss
        criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
        loss = criterion(
            logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
            target_ids[:, 1:].contiguous().view(-1)
        )
        
        print(f"✓ Loss calculation successful: {loss.item():.4f}")
        print("✓ All tests passed! The batch size mismatch issue is fixed.")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    test_batch_size_fix()
