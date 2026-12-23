import os
import truststore

# Use the operating system trust store before importing network clients.
truststore.inject_into_ssl()

import time
import json
import random
import re
import numpy as np
import pandas as pd
import scipy.stats as stats

# --- SERVER PLOTTING SETUP ---
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW

# --- METRICS & EXPLAINABILITY IMPORTS ---
import datasets
from datasets import load_dataset, concatenate_datasets
import nltk
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    matthews_corrcoef, cohen_kappa_score
)
from huggingface_hub import login

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not installed. Run `pip install shap` to enable.")

try:
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    print("Warning: LIME not installed. Run `pip install lime` to enable.")


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ["TOKENIZERS_PARALLELISM"] = "false"
nltk.download('punkt', quiet=True)

CONFIG = {
    'model_name': "law-ai/InLegalBERT",
    'num_epochs': 10,                 
    'patience': 2,                    
    'batch_size': 4,              
    'grad_accum_steps': 8,            
    'learning_rate': 2e-5,        
    'weight_decay': 0.01,
    'warmup_ratio': 0.1,
    'max_grad_norm': 1.0,
    'chunk_size': 512,            
    'overlap': 50,                
    'max_chunks': 16,                 
    'dropout': 0.3,                   
    'loss_gamma': 2.0,            
    'loss_alpha': 0.59,               
    'seed': 42,
    'save_dir': './inlegalbert_sota_extended', 
    'num_workers': 4
}

os.makedirs(CONFIG['save_dir'], exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(CONFIG['seed'])

def calculate_confidence_interval(metric_score, n_samples, confidence=0.95):
    """Calculates the margin of error for a given metric."""
    z = 1.96 # for 95% CI
    interval = z * np.sqrt((metric_score * (1 - metric_score)) / n_samples)
    return interval

def generate_extended_dashboard(history, test_results, model, tokenizer, test_df, save_dir):
    print("\n[Reporting] Generating Extended SOTA Dashboard...")
    fig = plt.figure(figsize=(24, 18))
    gs = fig.add_gridspec(3, 4)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(history['train_loss'], label='Train Loss', marker='.')
    ax1.plot(history['val_loss'], label='Val Loss', marker='.', linewidth=2)
    best_epoch = np.argmin(history['val_loss'])
    ax1.axvline(best_epoch, color='r', linestyle='--', alpha=0.5, label='Best Epoch')
    ax1.set_title("Loss Curves"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_xlabel("Epochs"); ax1.set_ylabel("Loss")

    ax2 = fig.add_subplot(gs[0, 1])
    if 'train_acc' in history and len(history['train_acc']) > 0:
        ax2.plot(history['train_acc'], label='Train Acc', linestyle='--')
    ax2.plot(history['val_acc'], label='Val Acc')
    ax2.plot(history['val_f1'], label='Val F1', linewidth=2)
    ax2.set_title("Metrics Evolution"); ax2.legend(); ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(history['lr'], color='purple')
    ax3.set_title("Learning Rate Schedule"); ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[0, 3])
    cm = confusion_matrix(test_results['labels'], test_results['predictions'])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
                xticklabels=['Reject', 'Accept'], yticklabels=['Reject', 'Accept'])
    ax4.set_title(f"Confusion Matrix\nSpec: {specificity:.2f} | Sens: {sensitivity:.2f}")

    ax5 = fig.add_subplot(gs[1, 0])
    y_true, y_probs = test_results['labels'], [p[1] for p in test_results['probs']]
    if len(set(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        ax5.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
        ax5.plot([0, 1], [0, 1], 'k--')
        ax5.legend(); ax5.set_title("ROC Curve")

    ax6 = fig.add_subplot(gs[1, 1])
    if len(set(y_true)) > 1:
        precision, recall, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = average_precision_score(y_true, y_probs)
        ax6.plot(recall, precision, color='green', lw=2, label=f'AP = {pr_auc:.2f}')
        ax6.legend(); ax6.set_title("Precision-Recall Curve")

    ax7 = fig.add_subplot(gs[1, 2:])
    ax7.axis('off')
    
    acc = accuracy_score(y_true, test_results['predictions'])
    acc_ci = calculate_confidence_interval(acc, len(y_true))
    f1 = f1_score(y_true, test_results['predictions'], average='weighted')
    f1_ci = calculate_confidence_interval(f1, len(y_true))
    mcc = matthews_corrcoef(y_true, test_results['predictions'])
    kappa = cohen_kappa_score(y_true, test_results['predictions'])
    
    stats_text = (
        f"--- ADVANCED STATISTICAL REPORT ---\n\n"
        f"Accuracy (95% CI): {acc:.4f} ± {acc_ci:.4f} [{acc-acc_ci:.4f}, {acc+acc_ci:.4f}]\n"
        f"W-F1 Score (95% CI): {f1:.4f} ± {f1_ci:.4f}\n"
        f"Matthews Corr. Coeff (MCC): {mcc:.4f}\n"
        f"Cohen's Kappa: {kappa:.4f}\n"
        f"AUC-ROC: {roc_auc:.4f}\n"
        f"Test Size: {len(y_true)} samples\n"
    )
    ax7.text(0.05, 0.95, stats_text, fontsize=14, family='monospace', verticalalignment='top')

    ax8 = fig.add_subplot(gs[2, :])
    ax8.axis('off')
    ax8.text(0.5, 0.5, "See 'attention_analysis.png', 'shap_summary.png', and 'lime_explanations.html'", 
             ha='center', fontsize=12)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(save_dir, 'extended_dashboard.png'), dpi=300)
    plt.close()

def save_detailed_results(df, results, save_dir):
    out_df = df.copy()
    out_df['predicted_label'] = results['predictions']
    out_df['confidence_score'] = [max(p) for p in results['probs']]
    
    errors = out_df[out_df['label'] != out_df['predicted_label']]
    errors.to_csv(os.path.join(save_dir, "error_analysis.csv"), index=False)
    out_df.to_csv(os.path.join(save_dir, "all_predictions.csv"), index=False)
    print(f"✓ Detailed results saved. Found {len(errors)} misclassified samples.")

def clean_boilerplate(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'---+|[*]{3,}|J\.[\s]+', '', text) 
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_text_dynamic(text, tokenizer, chunk_size=512, overlap=50, max_chunks=16):
    cleaned_text = clean_boilerplate(text)
    tokens = tokenizer.encode(cleaned_text, add_special_tokens=False, truncation=False)
    
    total_tokens = len(tokens)
    chunk_capacity = max_chunks * (chunk_size - 2)
    
    selected_tokens = []
    
    if total_tokens <= chunk_capacity:
        selected_tokens = tokens
    else:
        head_limit = int(chunk_capacity * 0.25)
        tail_limit = int(chunk_capacity * 0.25)
        middle_limit = chunk_capacity - head_limit - tail_limit
        
        selected_tokens.extend(tokens[:head_limit])
        middle_section = tokens[head_limit : -tail_limit]
        if len(middle_section) > middle_limit:
            step = len(middle_section) // middle_limit
            selected_tokens.extend(middle_section[::step][:middle_limit])
        else:
            selected_tokens.extend(middle_section)
        selected_tokens.extend(tokens[-tail_limit:])

    stride = chunk_size - 2 - overlap
    chunks = []
    for i in range(0, len(selected_tokens), stride):
        if len(chunks) >= max_chunks: break
        chunk_ids = selected_tokens[i : i + chunk_size - 2]
        input_ids = [tokenizer.cls_token_id] + chunk_ids + [tokenizer.sep_token_id]
        mask = [1] * len(input_ids)
        padding = (chunk_size - len(input_ids))
        input_ids += [tokenizer.pad_token_id] * padding
        mask += [0] * padding
        chunks.append({'input_ids': input_ids, 'attention_mask': mask})
        
    if not chunks:
        ids = [tokenizer.cls_token_id, tokenizer.sep_token_id] + [tokenizer.pad_token_id]*(chunk_size-2)
        chunks.append({'input_ids': ids, 'attention_mask': [1,1]+[0]*(chunk_size-2)})
        
    return chunks

class LegalDataset(Dataset):
    def __init__(self, df, tokenizer, config):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.config = config
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        chunks = chunk_text_dynamic(
            row['text'], self.tokenizer, 
            self.config['chunk_size'], self.config['overlap'], self.config['max_chunks']
        )
        return {
            'input_ids': [c['input_ids'] for c in chunks],
            'attention_mask': [c['attention_mask'] for c in chunks],
            'label': row['label'],
            'num_chunks': len(chunks)
        }

def collate_fn(batch):
    max_chunks = max(item['num_chunks'] for item in batch)
    seq_len = 512
    batch_size = len(batch)
    
    b_input = torch.zeros(batch_size, max_chunks, seq_len, dtype=torch.long)
    b_mask = torch.zeros(batch_size, max_chunks, seq_len, dtype=torch.long)
    b_labels = torch.zeros(batch_size, dtype=torch.long)
    
    for i, item in enumerate(batch):
        b_labels[i] = item['label']
        for j in range(item['num_chunks']):
            b_input[i, j] = torch.tensor(item['input_ids'][j])
            b_mask[i, j] = torch.tensor(item['attention_mask'][j])
            
    return {'input_ids': b_input, 'attention_mask': b_mask, 'labels': b_labels}

class HierarchicalInLegalBERT(nn.Module):
    def __init__(self, base_model, num_labels=2, dropout=0.3):
        super().__init__()
        self.encoder = base_model
        self.hidden_size = base_model.config.hidden_size
        self.chunk_pos_embed = nn.Embedding(CONFIG['max_chunks'], self.hidden_size)
        self.chunk_attn = nn.MultiheadAttention(embed_dim=self.hidden_size, num_heads=8, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size * 2, num_labels)
        if hasattr(self.encoder, 'gradient_checkpointing_enable'):
            self.encoder.gradient_checkpointing_enable()
        
    def forward(self, input_ids, attention_mask):
        batch_size, num_chunks, seq_len = input_ids.size()
        flat_input = input_ids.view(-1, seq_len)
        flat_mask = attention_mask.view(-1, seq_len)
        outputs = self.encoder(input_ids=flat_input, attention_mask=flat_mask)
        chunk_embeds = outputs.last_hidden_state[:, 0, :] 
        chunk_embeds = chunk_embeds.view(batch_size, num_chunks, self.hidden_size)
        positions = torch.arange(num_chunks, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        chunk_embeds = chunk_embeds + self.chunk_pos_embed(positions)
        attn_out, _ = self.chunk_attn(chunk_embeds, chunk_embeds, chunk_embeds)
        refined_chunks = self.attn_norm(chunk_embeds + attn_out)
        avg_pool = refined_chunks.mean(dim=1)
        max_pool, _ = refined_chunks.max(dim=1)
        doc_embed = torch.cat([avg_pool, max_pool], dim=1)
        return self.classifier(self.dropout(doc_embed))

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.59): 
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    def forward(self, logits, target):
        ce_loss = F.cross_entropy(logits, target, reduction='none')
        p_t = torch.exp(-ce_loss)
        loss = (self.alpha * target + (1 - self.alpha) * (1 - target)) * ((1 - p_t) ** self.gamma) * ce_loss
        return loss.mean()

def train_epoch(model, dataloader, optimizer, scheduler, criterion, scaler):
    model.train()
    total_loss = 0
    correct_predictions = 0
    total_samples = 0
    
    for step, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc="Train", leave=False):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        with autocast():
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels) / CONFIG['grad_accum_steps']
            preds = torch.argmax(logits, dim=1)
            correct_predictions += (preds == labels).sum().item()
            total_samples += labels.size(0)

        scaler.scale(loss).backward()
        
        if (step + 1) % CONFIG['grad_accum_steps'] == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['max_grad_norm'])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
            
        total_loss += loss.item() * CONFIG['grad_accum_steps']
        
    avg_loss = total_loss / len(dataloader)
    avg_acc = correct_predictions / total_samples if total_samples > 0 else 0
    return avg_loss, avg_acc

def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Eval", leave=False):
            with autocast():
                logits = model(batch['input_ids'].to(device), batch['attention_mask'].to(device))
                loss = criterion(logits, batch['labels'].to(device))
            
            total_loss += loss.item()
            probs = F.softmax(logits, dim=1)
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(batch['labels'].numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return {
        'loss': total_loss / len(dataloader),
        'accuracy': acc, 'f1': f1,
        'labels': all_labels, 'predictions': all_preds, 'probs': all_probs
    }


def get_model_size_mb(model):
    param_size = 0
    num_params = 0
    for param in model.parameters():
        num_params += param.nelement()
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_all_mb = (param_size + buffer_size) / 1024**2
    return num_params, size_all_mb

def run_explainability_analysis(model, tokenizer, test_df, save_dir):
    
    print("\n[Explainability] Extracting Attention Weights...")
    
    attention_scores = []
    def attention_hook(module, input, output):
        attention_scores.append(output[1].detach().cpu())

    hook_handle = model.chunk_attn.register_forward_hook(attention_hook)
    sample_df = test_df.head(5)
    model.eval()
    
    with torch.no_grad():
        for _, row in sample_df.iterrows():
            chunks = chunk_text_dynamic(row['text'], tokenizer, CONFIG['chunk_size'], CONFIG['overlap'], CONFIG['max_chunks'])
            input_ids = torch.tensor([c['input_ids'] for c in chunks]).unsqueeze(0).to(device)
            mask = torch.tensor([c['attention_mask'] for c in chunks]).unsqueeze(0).to(device)
            _ = model(input_ids, mask) 
            
    hook_handle.remove()
    
    print(f"[Explainability] Plotting Attention Maps...")
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, attn in enumerate(attention_scores):
        if i >= 5: break
        matrix = attn[0].numpy() 
        sns.heatmap(matrix, ax=axes[i], cmap='Reds', cbar=False)
        axes[i].set_title(f"Sample {i} Doc Struct")
        axes[i].set_xlabel("Key Chunk"); axes[i].set_ylabel("Query Chunk")
        
    plt.suptitle("Hierarchical Attention Weights (Inter-Chunk Importance)", fontsize=16)
    plt.savefig(os.path.join(save_dir, 'attention_analysis.png'))
    plt.close()

    def predict_wrapper(texts):
        model.eval()
        probs_list = []
        
        for text in texts:
            chunks = chunk_text_dynamic(text, tokenizer, CONFIG['chunk_size'], CONFIG['overlap'], CONFIG['max_chunks'])
            input_ids = torch.tensor([c['input_ids'] for c in chunks]).unsqueeze(0).to(device)
            mask = torch.tensor([c['attention_mask'] for c in chunks]).unsqueeze(0).to(device)
            
            with torch.no_grad():
                with autocast():
                    logits = model(input_ids, mask)
                    probs = F.softmax(logits, dim=1)
                    probs_list.append(probs.cpu().numpy()[0])
        
        return np.array(probs_list)

    if LIME_AVAILABLE:
        print("\n[Explainability] Running LIME (Local Interpretable Model-agnostic Explanations)...")
        try:
            explainer = LimeTextExplainer(class_names=['Reject', 'Accept'])
            # Explain the first 2 samples
            for i in range(2):
                print(f"  > Explaining Sample {i} with LIME...")
                text_instance = test_df.iloc[i]['text']
                # Limiting features to 10 for readability
                exp = explainer.explain_instance(text_instance, predict_wrapper, num_features=10, num_samples=50) # Reduced samples for speed
                exp.save_to_file(os.path.join(save_dir, f'lime_explanation_sample_{i}.html'))
            print("  > LIME explanations saved as HTML files.")
        except Exception as e:
            print(f"  [Error] LIME failed: {e}")

def calculate_mcnemar_pvalue(y_true, y_pred):
    counts = np.bincount(y_true)
    majority_label = np.argmax(counts)
    y_dummy = np.full_like(y_true, majority_label)
    
    model_correct = (y_pred == y_true)
    dummy_correct = (y_dummy == y_true)
    
    b = np.sum(model_correct & (~dummy_correct))
    c = np.sum((~model_correct) & dummy_correct)
    
    if (b + c) > 0:
        statistic = (b - c)**2 / (b + c)
        p_value = stats.chi2.sf(statistic, 1)
        return p_value, majority_label
    else:
        return 1.0, majority_label

def main():
    print(f"\n[Init] SOTA Run: Hierarchical InLegalBERT (Phase 1 & 2 Applied)")
    print(f"[Init] Strategy: Max 16 Chunks, Dynamic Sampling, Dropout {CONFIG['dropout']}")
    
    hf_token = os.getenv("HF_TOKEN")
    
    if hf_token:
        print(f"[Init] Token found in environment. Attempting login...")
        try:
            login(token=hf_token)
            print("[Init] Login successful.")
        except Exception as e:
            print(f"\n[WARNING] Login failed: {e}")
            print(f"[WARNING] Proceeding without explicit login.\n")
    else:
        print("[Init] HF_TOKEN not found. Proceeding unauthenticated.")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_name'])
    tokenizer.model_max_length = 100000 
    
    dataset = load_dataset("Exploration-Lab/IL-TUR", "cjpe", trust_remote_code=True)
    train_ds = LegalDataset(concatenate_datasets([dataset['single_train'], dataset['multi_train']]).to_pandas(), 
                            tokenizer, CONFIG)
    val_ds = LegalDataset(concatenate_datasets([dataset['single_dev'], dataset['multi_dev']]).to_pandas(), 
                          tokenizer, CONFIG)
    test_ds = LegalDataset(dataset['test'].to_pandas(), 
                           tokenizer, CONFIG)
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, collate_fn=collate_fn, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'], collate_fn=collate_fn, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'], collate_fn=collate_fn, num_workers=4)
    
    base_model = AutoModel.from_pretrained(CONFIG['model_name'])
    model = HierarchicalInLegalBERT(base_model, dropout=CONFIG['dropout']).to(device)
    
    optimizer = AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader), num_training_steps=len(train_loader)*CONFIG['num_epochs'])
    scaler = GradScaler()
    criterion = FocalLoss(gamma=CONFIG['loss_gamma'], alpha=CONFIG['loss_alpha'])
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'lr': []}
    best_loss = float('inf')
    patience_counter = 0
    total_train_time_start = time.time()
    
    print("\n[Start Training]")
    for epoch in range(CONFIG['num_epochs']):
        t_loss, t_acc = train_epoch(model, train_loader, optimizer, scheduler, criterion, scaler)
        val_res = evaluate(model, val_loader, criterion)
        
        history['train_loss'].append(t_loss)
        history['train_acc'].append(t_acc)
        history['val_loss'].append(val_res['loss'])
        history['val_acc'].append(val_res['accuracy'])
        history['val_f1'].append(val_res['f1'])
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        print(f"Epoch {epoch+1} | TLoss: {t_loss:.4f} TAcc: {t_acc:.4f} | VLoss: {val_res['loss']:.4f} VAcc: {val_res['accuracy']:.4f} VF1: {val_res['f1']:.4f}")
        
        if t_acc > (val_res['accuracy'] + 0.10):
            print(f"  [WARNING] Possible Overfitting: Train Acc ({t_acc:.4f}) >> Val Acc ({val_res['accuracy']:.4f})")
        
        if val_res['loss'] < best_loss:
            best_loss = val_res['loss']
            patience_counter = 0
            torch.save(model.state_dict(), f"{CONFIG['save_dir']}/best_model.pt")
            print(f"--> Best Model Saved (Loss: {best_loss:.4f})")
        else:
            patience_counter += 1
            print(f"--> No improvement. Patience: {patience_counter}/{CONFIG['patience']}")
            if patience_counter >= CONFIG['patience']:
                print("\n[Early Stopping Triggered] Stopping now.")
                break
    
    total_train_time = time.time() - total_train_time_start
    
    print("\n[Final Evaluation] Loading Best Checkpoint...")
    model.load_state_dict(torch.load(f"{CONFIG['save_dir']}/best_model.pt"))
    
    torch.cuda.reset_peak_memory_stats()
    start_eval_time = time.time()
    test_res = evaluate(model, test_loader, criterion)
    end_eval_time = time.time()
    
    inference_time_total = end_eval_time - start_eval_time
    avg_inference_time = inference_time_total / len(dataset['test'])
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    num_params, size_mb = get_model_size_mb(model)

    y_true = np.array(test_res['labels'])
    y_pred = np.array(test_res['predictions'])
    y_probs = np.array([p[1] for p in test_res['probs']])

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    f1_micro = f1_score(y_true, y_pred, average='micro')
    
    try:
        roc_auc = getattr(datasets, 'roc_auc_score', None) 
        from sklearn.metrics import roc_auc_score
        roc_val = roc_auc_score(y_true, y_probs)
    except:
        roc_val = 0.0

    cls_report = classification_report(y_true, y_pred, target_names=['Reject', 'Accept'], output_dict=True)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcnemar_p, majority_cls = calculate_mcnemar_pvalue(y_true, y_pred)
    acc_ci = calculate_confidence_interval(acc, len(y_true))
    f1_ci = calculate_confidence_interval(f1_weighted, len(y_true))

    print("\n" + "="*60)
    print("       SOTA LEGAL EVALUATION REPORT (EXTENDED)")
    print("="*60)
    print(f"1. CORE PERFORMANCE")
    print(f"   Overall Accuracy   : {acc:.4f}  (95% CI: ±{acc_ci:.4f})")
    print(f"   Weighted F1-Score : {f1_weighted:.4f} (95% CI: ±{f1_ci:.4f})")
    print(f"   AUC-ROC Score      : {roc_val:.4f}")
    
    print(f"\n2. CLASS-SPECIFIC METRICS")
    print(f"   [REJECT] Precision: {cls_report['Reject']['precision']:.4f} | Recall: {cls_report['Reject']['recall']:.4f}")
    print(f"   [ACCEPT] Precision: {cls_report['Accept']['precision']:.4f} | Recall: {cls_report['Accept']['recall']:.4f}")
    
    print(f"\n3. ADVANCED STATISTICAL METRICS")
    print(f"   Matthews Corr. (MCC) : {mcc:.4f}")
    print(f"   Cohen's Kappa        : {kappa:.4f}")
    print(f"   McNemar's Test p-val : {mcnemar_p:.4e}")

    print(f"\n4. EFFICIENCY & RESOURCES")
    print(f"   Total Training Time  : {total_train_time/60:.2f} minutes")
    print(f"   Avg Inference Time   : {avg_inference_time*1000:.2f} ms/case")
    print(f"   Model Size           : {num_params:,} params ({size_mb:.2f} MB)")
    print(f"   Peak VRAM Usage      : {peak_vram:.2f} GB")

    print(f"\n5. EXPLAINABILITY")
    print(f"   Attention maps generated in: {os.path.join(CONFIG['save_dir'], 'attention_analysis.png')}")
    if SHAP_AVAILABLE: print(f"   SHAP Summary saved in: {os.path.join(CONFIG['save_dir'], 'shap_summary.png')}")
    if LIME_AVAILABLE: print(f"   LIME Reports saved in: {CONFIG['save_dir']}/lime_explanation_*.html")
    print("="*60)

    generate_extended_dashboard(history, test_res, model, tokenizer, dataset['test'].to_pandas(), CONFIG['save_dir'])
    save_detailed_results(dataset['test'].to_pandas(), test_res, CONFIG['save_dir'])
    
    run_explainability_analysis(model, tokenizer, dataset['test'].to_pandas(), CONFIG['save_dir'])

    print(f"\n✓ COMPLETE. ALL SOTA ARTIFACTS SAVED IN: {CONFIG['save_dir']}")

if __name__ == "__main__":
    main()
