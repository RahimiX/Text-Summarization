import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import Dict, List, Tuple, Optional
import time
from tqdm import tqdm
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class SummarizationDataset(Dataset):
    """
    Dataset class for text summarization
    """
    
    def __init__(self, texts: List[str], summaries: List[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.summaries = summaries
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        summary = self.summaries[idx]
        
        # Tokenize text and summary
        text_tokens = self.tokenizer.encode(text, add_special_tokens=True)
        summary_tokens = self.tokenizer.encode(summary, add_special_tokens=True)
        
        # Truncate if too long
        if len(text_tokens) > self.max_length:
            text_tokens = text_tokens[:self.max_length]
        
        if len(summary_tokens) > self.max_length // 2:  # Summary should be shorter
            summary_tokens = summary_tokens[:self.max_length // 2]
        
        return {
            'input_ids': torch.tensor(text_tokens, dtype=torch.long),
            'target_ids': torch.tensor(summary_tokens, dtype=torch.long),
            'text': text,
            'summary': summary
        }


def collate_fn(batch, tokenizer=None):
    """
    Collate function for DataLoader
    """
    input_ids = [item['input_ids'] for item in batch]
    target_ids = [item['target_ids'] for item in batch]
    texts = [item['text'] for item in batch]
    summaries = [item['summary'] for item in batch]
    
    # Pad sequences
    max_input_len = max(len(ids) for ids in input_ids)
    max_target_len = max(len(ids) for ids in target_ids)
    
    padded_input_ids = []
    padded_target_ids = []
    
    # Use proper pad token ID from tokenizer
    if tokenizer is not None:
        pad_token_id = tokenizer.pad_token_id
    else:
        pad_token_id = 0  # Default fallback
    
    for input_id, target_id in zip(input_ids, target_ids):
        # Pad input
        input_padding = [pad_token_id] * (max_input_len - len(input_id))
        padded_input_ids.append(input_id.tolist() + input_padding)
        
        # Pad target
        target_padding = [pad_token_id] * (max_target_len - len(target_id))
        padded_target_ids.append(target_id.tolist() + target_padding)
    
    return {
        'input_ids': torch.tensor(padded_input_ids, dtype=torch.long),
        'target_ids': torch.tensor(padded_target_ids, dtype=torch.long),
        'texts': texts,
        'summaries': summaries
    }


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                tokenizer, num_epochs: int = 10, learning_rate: float = 1e-4,
                device: str = 'cuda', save_path: str = 'model.pt') -> Dict:
    """
    Train the transformer model for summarization.
    
    Args:
        model: Transformer model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        tokenizer: Text tokenizer
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        device: Device to train on
        save_path: Path to save the trained model
        
    Returns:
        Training history dictionary
    """
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_bleu': [],
        'val_bleu': []
    }
    
    best_val_loss = float('inf')
    
    print(f"Starting training on {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_bleu_scores = []
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch in train_pbar:
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            
            # Forward pass
            logits = model(input_ids)
            
            # Calculate loss (shift targets for next token prediction)
            # Ensure target_ids has the same sequence length as logits
            if target_ids.size(1) != logits.size(1):
                # Pad or truncate target_ids to match logits sequence length
                if target_ids.size(1) < logits.size(1):
                    # Pad target_ids with pad_token_id
                    padding_length = logits.size(1) - target_ids.size(1)
                    padding = torch.full((target_ids.size(0), padding_length), 
                                       tokenizer.pad_token_id, 
                                       dtype=target_ids.dtype, 
                                       device=target_ids.device)
                    target_ids = torch.cat([target_ids, padding], dim=1)
                else:
                    # Truncate target_ids
                    target_ids = target_ids[:, :logits.size(1)]
            
            loss = criterion(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                target_ids[:, 1:].contiguous().view(-1)
            )
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            # Calculate BLEU score for a few samples
            if len(train_bleu_scores) < 10:  # Sample only a few for efficiency
                with torch.no_grad():
                    generated = model.generate_summary(
                        input_ids[:1], max_length=50,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    )
                    generated_text = tokenizer.decode(
                        generated[0].tolist(), skip_special_tokens=True
                    )
                    bleu_score = calculate_bleu(
                        generated_text, batch['summaries'][0]
                    )
                    train_bleu_scores.append(bleu_score)
            
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        avg_train_bleu = np.mean(train_bleu_scores) if train_bleu_scores else 0.0
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_bleu_scores = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for batch in val_pbar:
                input_ids = batch['input_ids'].to(device)
                target_ids = batch['target_ids'].to(device)
                
                logits = model(input_ids)
                
                # Ensure target_ids has the same sequence length as logits
                if target_ids.size(1) != logits.size(1):
                    # Pad or truncate target_ids to match logits sequence length
                    if target_ids.size(1) < logits.size(1):
                        # Pad target_ids with pad_token_id
                        padding_length = logits.size(1) - target_ids.size(1)
                        padding = torch.full((target_ids.size(0), padding_length), 
                                           tokenizer.pad_token_id, 
                                           dtype=target_ids.dtype, 
                                           device=target_ids.device)
                        target_ids = torch.cat([target_ids, padding], dim=1)
                    else:
                        # Truncate target_ids
                        target_ids = target_ids[:, :logits.size(1)]
                
                loss = criterion(
                    logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                    target_ids[:, 1:].contiguous().view(-1)
                )
                
                val_loss += loss.item()
                
                # Calculate BLEU score
                generated = model.generate_summary(
                    input_ids[:1], max_length=50,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
                generated_text = tokenizer.decode(
                    generated[0].tolist(), skip_special_tokens=True
                )
                bleu_score = calculate_bleu(
                    generated_text, batch['summaries'][0]
                )
                val_bleu_scores.append(bleu_score)
                
                val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_val_loss = val_loss / len(val_loader)
        avg_val_bleu = np.mean(val_bleu_scores)
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_bleu'].append(avg_train_bleu)
        history['val_bleu'].append(avg_val_bleu)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_loss': avg_val_loss,
                'tokenizer_config': {
                    'vocab_size': tokenizer.get_vocab_size(),
                    'pad_token_id': tokenizer.pad_token_id,
                    'eos_token_id': tokenizer.eos_token_id
                }
            }, save_path)
            print(f"Saved best model with validation loss: {avg_val_loss:.4f}")
        
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train BLEU: {avg_train_bleu:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val BLEU: {avg_val_bleu:.4f}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 50)
    
    return history


def test_model(model: nn.Module, test_loader: DataLoader, tokenizer,
               device: str = 'cuda', num_samples: int = 5) -> Dict:
    """
    Test the trained model and generate sample summaries.
    
    Args:
        model: Trained transformer model
        test_loader: Test data loader
        tokenizer: Text tokenizer
        device: Device to test on
        num_samples: Number of samples to show
        
    Returns:
        Test results dictionary
    """
    model = model.to(device)
    model.eval()
    
    test_loss = 0.0
    bleu_scores = []
    rouge_scores = []
    
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    print("Testing model...")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Testing")):
            input_ids = batch['input_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            
            # Calculate loss
            logits = model(input_ids)
            
            # Ensure target_ids has the same sequence length as logits
            if target_ids.size(1) != logits.size(1):
                # Pad or truncate target_ids to match logits sequence length
                if target_ids.size(1) < logits.size(1):
                    # Pad target_ids with pad_token_id
                    padding_length = logits.size(1) - target_ids.size(1)
                    padding = torch.full((target_ids.size(0), padding_length), 
                                       tokenizer.pad_token_id, 
                                       dtype=target_ids.dtype, 
                                       device=target_ids.device)
                    target_ids = torch.cat([target_ids, padding], dim=1)
                else:
                    # Truncate target_ids
                    target_ids = target_ids[:, :logits.size(1)]
            
            loss = criterion(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                target_ids[:, 1:].contiguous().view(-1)
            )
            test_loss += loss.item()
            
            # Generate summaries
            generated = model.generate_summary(
                input_ids, max_length=100,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
            # Calculate metrics for each sample in batch
            for j in range(len(batch['texts'])):
                generated_text = tokenizer.decode(
                    generated[j].tolist(), skip_special_tokens=True
                )
                reference_text = batch['summaries'][j]
                
                # Calculate BLEU score
                bleu_score = calculate_bleu(generated_text, reference_text)
                bleu_scores.append(bleu_score)
                
                # Calculate ROUGE score
                rouge_score = calculate_rouge(generated_text, reference_text)
                rouge_scores.append(rouge_score)
                
                # Show sample results
                if i * len(batch['texts']) + j < num_samples:
                    print(f"\nSample {i * len(batch['texts']) + j + 1}:")
                    print(f"Original Text: {batch['texts'][j][:200]}...")
                    print(f"Reference Summary: {reference_text}")
                    print(f"Generated Summary: {generated_text}")
                    print(f"BLEU Score: {bleu_score:.4f}")
                    print(f"ROUGE Score: {rouge_score:.4f}")
                    print("-" * 80)
    
    avg_test_loss = test_loss / len(test_loader)
    avg_bleu = np.mean(bleu_scores)
    avg_rouge = np.mean(rouge_scores)
    
    results = {
        'test_loss': avg_test_loss,
        'bleu_score': avg_bleu,
        'rouge_score': avg_rouge,
        'num_samples': len(bleu_scores)
    }
    
    print(f"\nTest Results:")
    print(f"Average Test Loss: {avg_test_loss:.4f}")
    print(f"Average BLEU Score: {avg_bleu:.4f}")
    print(f"Average ROUGE Score: {avg_rouge:.4f}")
    
    return results


def calculate_bleu(prediction: str, reference: str) -> float:
    """
    Calculate BLEU score between prediction and reference.
    Simplified version for demonstration.
    """
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    
    if len(pred_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    
    # Calculate 1-gram precision
    pred_set = set(pred_tokens)
    ref_set = set(ref_tokens)
    
    matches = len(pred_set.intersection(ref_set))
    precision = matches / len(pred_set) if len(pred_set) > 0 else 0.0
    
    # Brevity penalty
    bp = min(1.0, len(pred_tokens) / len(ref_tokens)) if len(ref_tokens) > 0 else 0.0
    
    return precision * bp


def calculate_rouge(prediction: str, reference: str) -> float:
    """
    Calculate ROUGE-L score between prediction and reference.
    Simplified version for demonstration.
    """
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    
    if len(pred_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    
    # Calculate longest common subsequence
    def lcs_length(a, b):
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i-1] == b[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    lcs = lcs_length(pred_tokens, ref_tokens)
    
    precision = lcs / len(pred_tokens) if len(pred_tokens) > 0 else 0.0
    recall = lcs / len(ref_tokens) if len(ref_tokens) > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f1_score = 2 * precision * recall / (precision + recall)
    return f1_score


def load_pretrained_model(model_name: str = "facebook/bart-large-cnn") -> Tuple:
    """
    Load a pretrained summarization model from Hugging Face.
    
    Args:
        model_name: Name of the pretrained model
        
    Returns:
        Tuple of (model, tokenizer)
    """
    print(f"Loading pretrained model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    return model, tokenizer


def save_training_history(history: Dict, filepath: str):
    """Save training history to file."""
    import json
    with open(filepath, 'w') as f:
        json.dump(history, f, indent=2)


def load_training_history(filepath: str) -> Dict:
    """Load training history from file."""
    import json
    with open(filepath, 'r') as f:
        return json.load(f)


if __name__ == "__main__":
    # Test the training functions
    print("Training functions loaded successfully!")
    print("Available functions:")
    print("- train_model: Train transformer model")
    print("- test_model: Test trained model")
    print("- calculate_bleu: Calculate BLEU score")
    print("- calculate_rouge: Calculate ROUGE score")
    print("- load_pretrained_model: Load Hugging Face model")
