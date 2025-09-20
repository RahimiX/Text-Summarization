import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from datasets import load_dataset
import argparse
import os
import json
from typing import Tuple, List

# Import our custom modules
from tokenizer import TextTokenizer, create_tokenizer
from transformer import TransformerSummarizer, create_transformer_model
from train import (
    SummarizationDataset, collate_fn, train_model, test_model,
    load_pretrained_model, save_training_history
)


def load_and_prepare_dataset(dataset_name: str = "cnn_dailymail", 
                           max_samples: int = 1000,
                           max_length: int = 512) -> Tuple[List[str], List[str]]:
    """
    Load and prepare dataset from Hugging Face.
    
    Args:
        dataset_name: Name of the dataset to load
        max_samples: Maximum number of samples to use
        max_length: Maximum length of input sequences
        
    Returns:
        Tuple of (texts, summaries)
    """
    print(f"Loading dataset: {dataset_name}")
    
    # Load dataset
    if dataset_name == "billsum":
        dataset = load_dataset(dataset_name, split="train")
    else:
        dataset = load_dataset(dataset_name, "3.0.0", split="train")
    
    # Limit dataset size for faster training
    if len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))
    
    print(f"Loaded {len(dataset)} samples")
    
    # Extract texts and summaries
    texts = []
    summaries = []
    
    for example in dataset:
        # Get text and summary based on dataset structure
        if dataset_name == "xsum":
            text = example["document"]
            summary = example["summary"]
        elif dataset_name == "cnn_dailymail":
            text = example["article"]
            summary = example["highlights"]
        elif dataset_name == "billsum":
            text = example["text"]
            summary = example["summary"]
        else:
            # Generic fallback - assume first two fields are text and summary
            fields = list(example.keys())
            if len(fields) >= 2:
                text = example[fields[0]]
                summary = example[fields[1]]
            else:
                continue
        
        # Filter out very short or very long texts
        if len(text.split()) < 50 or len(text.split()) > 1000:
            continue
        if len(summary.split()) < 5 or len(summary.split()) > 100:
            continue
        
        texts.append(text)
        summaries.append(summary)
    
    print(f"Prepared {len(texts)} valid samples")
    return texts, summaries


def create_data_loaders(texts: List[str], summaries: List[str], tokenizer,
                       batch_size: int = 8, train_ratio: float = 0.8,
                       val_ratio: float = 0.1) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        texts: List of input texts
        summaries: List of target summaries
        tokenizer: Text tokenizer
        batch_size: Batch size for data loaders
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create dataset
    dataset = SummarizationDataset(texts, summaries, tokenizer)
    
    # Split dataset
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create collate function with tokenizer
    def collate_with_tokenizer(batch):
        return collate_fn(batch, tokenizer)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_with_tokenizer
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_with_tokenizer
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_with_tokenizer
    )
    
    print(f"Data split: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


def train_from_scratch(texts: List[str], summaries: List[str], 
                       config: dict, device: str) -> Tuple[nn.Module, TextTokenizer]:
    """
    Train transformer model from scratch.
    
    Args:
        texts: Training texts
        summaries: Training summaries
        config: Training configuration
        device: Device to train on
        
    Returns:
        Tuple of (trained_model, tokenizer)
    """
    print("Training model from scratch...")
    
    # Create tokenizer
    tokenizer = create_tokenizer()
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        texts, summaries, tokenizer, config['batch_size']
    )
    
    # Create model
    model = create_transformer_model(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        d_ff=config['d_ff']
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Train model
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate'],
        device=device,
        save_path=config['save_path']
    )
    
    # Save training history
    save_training_history(history, config['history_path'])
    
    # Test model
    print("\nTesting trained model...")
    test_results = test_model(model, test_loader, tokenizer, device)
    
    return model, tokenizer


def use_pretrained_model(config: dict, device: str) -> Tuple[nn.Module, object]:
    """
    Load and use pretrained model from Hugging Face.
    
    Args:
        config: Configuration dictionary
        device: Device to use
        
    Returns:
        Tuple of (pretrained_model, tokenizer)
    """
    print("Using pretrained model...")
    
    model, tokenizer = load_pretrained_model(config['pretrained_model_name'])
    model = model.to(device)
    
    print(f"Loaded pretrained model: {config['pretrained_model_name']}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, tokenizer


def generate_sample_summaries(model, tokenizer, texts: List[str], 
                            summaries: List[str], device: str, num_samples: int = 3):
    """
    Generate sample summaries for demonstration.
    
    Args:
        model: Trained model
        tokenizer: Text tokenizer
        texts: Sample texts
        summaries: Reference summaries
        device: Device to use
        num_samples: Number of samples to show
    """
    print(f"\nGenerating {num_samples} sample summaries...")
    
    model.eval()
    
    for i in range(min(num_samples, len(texts))):
        text = texts[i]
        reference_summary = summaries[i]
        
        print(f"\n--- Sample {i+1} ---")
        print(f"Original Text: {text[:300]}...")
        print(f"Reference Summary: {reference_summary}")
        
        # Tokenize input
        if hasattr(tokenizer, 'encode'):  # Our custom tokenizer
            input_tokens = tokenizer.encode(text, add_special_tokens=True)
            input_ids = torch.tensor([input_tokens], dtype=torch.long).to(device)
            
            # Generate summary
            with torch.no_grad():
                generated = model.generate_summary(
                    input_ids, max_length=100,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
                generated_text = tokenizer.decode(
                    generated[0].tolist(), skip_special_tokens=True
                )
        else:  # Hugging Face tokenizer
            inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
            input_ids = inputs["input_ids"].to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    input_ids, max_length=100, num_beams=4, early_stopping=True
                )
                generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"Generated Summary: {generated_text}")
        print("-" * 80)


def main():
    """Main function to run the text summarization project."""
    parser = argparse.ArgumentParser(description="Text Summarization with PyTorch")
    parser.add_argument("--train_from_scratch", action="store_true", 
                       help="Train model from scratch instead of using pretrained")
    parser.add_argument("--dataset", type=str, default="xsum",
                       help="Dataset name (xsum, cnn_dailymail, billsum)")
    parser.add_argument("--max_samples", type=int, default=1000,
                       help="Maximum number of samples to use")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=5,
                       help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--d_model", type=int, default=256,
                       help="Model dimension")
    parser.add_argument("--num_heads", type=int, default=8,
                       help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=4,
                       help="Number of transformer layers")
    parser.add_argument("--d_ff", type=int, default=None,
                       help="Feed-forward dimension (default: 4 * d_model)")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (cuda, cpu, auto)")
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Configuration
    config = {
        'dataset_name': args.dataset,
        'max_samples': args.max_samples,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'd_model': args.d_model,
        'num_heads': args.num_heads,
        'num_layers': args.num_layers,
        'd_ff': args.d_ff if args.d_ff is not None else args.d_model * 4,  # Standard practice: d_ff = 4 * d_model
        'pretrained_model_name': "facebook/bart-large-cnn",
        'save_path': 'transformer_summarizer.pt',
        'history_path': 'training_history.json'
    }
    
    # Load dataset
    texts, summaries = load_and_prepare_dataset(
        config['dataset_name'], config['max_samples']
    )
    
    # Choose between training from scratch or using pretrained model
    if args.train_from_scratch:
        print("=" * 60)
        print("TRAINING FROM SCRATCH")
        print("=" * 60)
        
        model, tokenizer = train_from_scratch(texts, summaries, config, device)
        
    else:
        print("=" * 60)
        print("USING PRETRAINED MODEL")
        print("=" * 60)
        
        model, tokenizer = use_pretrained_model(config, device)
    
    # Generate sample summaries
    generate_sample_summaries(model, tokenizer, texts, summaries, device)
    
    print("\n" + "=" * 60)
    print("TEXT SUMMARIZATION COMPLETE!")
    print("=" * 60)
    
    if args.train_from_scratch:
        print(f"Trained model saved to: {config['save_path']}")
        print(f"Training history saved to: {config['history_path']}")
    else:
        print("Used pretrained model from Hugging Face")


if __name__ == "__main__":
    main()
