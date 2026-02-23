import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from dataclasses import dataclass
import csv
import os

@dataclass
class Instance:
    text: list[str]
    label: str
    
class NLPData(Dataset):
    def __init__(self,max_size_text=-1, min_freq_text=0):
        
        """
            Dataset for NLP tasks, holding instances and vocabularies.
            Args:
                instances (list[Instance]): List of data instances.
                text_vocab (Vocab): Vocabulary for text data.
                label_vocab (Vocab): Vocabulary for labels.
        """
        self.instances = []
        self.text_vocab = None
        self.label_vocab = None
        self.max_size_text = max_size_text
        self.min_freq_text = min_freq_text
        
    def __getitem__(self, index):
        """
            Return numericalized text and label tensors for the given index.
        """
        
        text, label = self.instances[index].text, self.instances[index].label
        text_indices = self.text_vocab.encode(text)
        label_index = self.label_vocab.encode(label)

        return text_indices, label_index
    
    def __len__(self):
        """
            Return the number of instances in the dataset.
        """
        return len(self.instances)
    
    def from_file(self, filepath, delimiter=","):
        """
            Load instances from a CSV file.
            Args:
                filepath (str): Path to the CSV file.
                delimiter (str): Delimiter used in the CSV file.
        """
        instances = []
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                text = row[0].strip().split(" ")
                label = row[1].strip()
                instances.append(Instance(text=text, label=label))
        self.instances = instances

    def build_vocabularies(self, text_frequencies, labels, max_size_text=-1, min_freq_text=1):
        """
            Build vocabularies for text and labels from the dataset instances.
            Args:
                text_frequencies (dict): Token frequencies for text data.
                labels (dict): Label frequencies or mapping.
                max_size_text (int): Maximum size of the text vocabulary.
                min_freq_text (int): Minimum frequency for text tokens to be included.
        """
        
        self.text_vocab = Vocab(text_frequencies, max_size=max_size_text, min_freq=min_freq_text, use_special_tokens=True, labels=False)
        self.label_vocab = Vocab(labels, use_special_tokens=False, labels=True)
        
        
class Vocab:
    def __init__(self, frequencies: dict, max_size: int = -1, min_freq: int = 1, use_special_tokens: bool = True, labels: bool = False):

        self.itos = {}
        self.stoi = {}
        self.labels = labels

        # Special tokens apply to text vocabularies, not labels.
        if use_special_tokens and not self.labels:
            self.itos[0] = "<PAD>"
            self.itos[1] = "<UNK>"
            self.stoi["<PAD>"] = 0
            self.stoi["<UNK>"] = 1

        if self.labels:
            # Do not sort labels; use provided mapping/order as-is.
            items = list(frequencies.items())

            # If values appear to be explicit IDs, use them directly.
            if all(isinstance(v, int) for _, v in items):
                for token, idx in items:
                    self.stoi[token] = idx
                    self.itos[idx] = token
            else:
                # Otherwise, enumerate in insertion order
                start_idx = len(self.itos)
                for offset, (token, _) in enumerate(items):
                    idx = start_idx + offset
                    self.itos[idx] = token
                    self.stoi[token] = idx
        else:
            # Sort by frequency (higher frequency first)
            sorted_items = sorted(frequencies.items(), key=lambda x: x[1], reverse=True)
            
            # Filter by min_freq
            sorted_items = [item for item in sorted_items if item[1] >= min_freq]

            # Limit by max_size (accounting for any special tokens already added)
            if max_size > 0:
                sorted_items = sorted_items[: max_size - len(self.itos)]

            # Build vocab from sorted items
            for token, _ in sorted_items:
                idx = len(self.itos)
                self.itos[idx] = token
                self.stoi[token] = idx

    def encode(self, tokens):
        # Accept a single string label/token or a list of strings.
        if isinstance(tokens, str):
            tokens = [tokens]
        elif isinstance(tokens, list):
            pass
        else:
            raise TypeError("encode() expects a string or a list of strings")

        indices = []
        if self.labels:
            # Labels: require exact match; no UNK fallback unless explicitly present.
            for token in tokens:
                if token in self.stoi:
                    indices.append(self.stoi[token])
                elif "<UNK>" in self.stoi:
                    indices.append(self.stoi["<UNK>"])
                else:
                    raise KeyError(f"Label '{token}' not in vocabulary.")
        else:
            # Text: use UNK when available.
            for token in tokens:
                if token in self.stoi:
                    indices.append(self.stoi[token])
                else:
                    indices.append(self.stoi["<UNK>"])

        return torch.tensor(indices, dtype=torch.long)

def embed_text(vocab: list[str],pretrained_embeddings: dict | None = None,
               embed_dim: int = 300, use_pretrained: bool = True):

    embedding_matrix = torch.randn(len(vocab), embed_dim)
    embedding_matrix[0] = torch.zeros(embed_dim) # Padding index

    if use_pretrained and pretrained_embeddings is not None:
        for idx, token in enumerate(vocab):
            if token == "<PAD>":
                continue
            if token in pretrained_embeddings:
                vec = vec = pretrained_embeddings[token].detach().clone()
                embedding_matrix[idx] = vec.detach().clone()

        freeze = True
    else:
        freeze = False

    return torch.nn.Embedding.from_pretrained(embedding_matrix,freeze=freeze,padding_idx=0)

def pad_collate_fn(batch, pad_idx=0):
    texts, labels = zip(*batch)
    lengths = torch.tensor([len(text) for text in texts], dtype=torch.long)
    padded_texts = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=pad_idx)
    labels = torch.tensor(labels, dtype=torch.long)
    return padded_texts, labels, lengths


def train_one_epoch(model, dataloader, optimizer, criterion, device, clip_value=None):
    model.train()

    total_loss = 0.0
    total_samples = 0
    correct = 0

    for batch_idx, (texts, labels, lengths) in enumerate(dataloader):
        texts = texts.to(device)
        labels = labels.to(device)
        labels = labels.float()

        model.zero_grad()

        _ , _ , logits = model(texts, lengths)
        loss = criterion(logits, labels)
        loss.backward()

        if clip_value is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)

        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()

    avg_loss = round(total_loss / total_samples, 4)
    accuracy = correct / total_samples
    accuracy = round(accuracy * 100.0, 2)

    return avg_loss, accuracy


def eval(model,dataloader,criterion,device):
    """
    Binary evaluator for:
        positive sentiment -> label 0
        negative sentiment -> label 1
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0

    # Confusion matrix entries w.r.t POSITIVE (label 0)
    tp = fp = fn = tn = 0

    POS_LABEL = 0.0
    NEG_LABEL = 1.0

    with torch.no_grad():
        for texts, labels, lengths in dataloader:
            texts = texts.to(device)
            labels = labels.to(device)
            labels = labels.float()

            _ , _ , logits = model(texts, lengths)
            loss = criterion(logits, labels)

            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            # Metrics computed for POSITIVE class (label 0)
            tp += ((preds == POS_LABEL) & (labels == POS_LABEL)).sum().item()
            fp += ((preds == POS_LABEL) & (labels == NEG_LABEL)).sum().item()
            fn += ((preds == NEG_LABEL) & (labels == POS_LABEL)).sum().item()
            tn += ((preds == NEG_LABEL) & (labels == NEG_LABEL)).sum().item()

    avg_loss = round(total_loss / total_samples, 4)
    accuracy = (tp + tn) / total_samples
    accuracy = round(accuracy * 100.0, 2)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    confusion_matrix = torch.tensor([[tp, fp],   
                                     [fn, tn]])

    return avg_loss, accuracy, precision, recall, f1, confusion_matrix

if __name__ == "__main__":
        
    input_file = os.path.join(".", "dataset/sst_train_raw.csv")

    text_counter = Counter()
     
    
    train_dataset = NLPData(max_size_text=-1, min_freq_text=0)
    train_dataset.from_file(input_file, delimiter=",")
    
    for instance in train_dataset.instances:
        text_counter.update(instance.text)
    
    labels = {'positive': 0, 'negative': 1}
    
    train_dataset.build_vocabularies(text_counter, labels, max_size_text=-1, min_freq_text=0)
    
    # Create DataLoader with custom collate function
    train_dataset = DataLoader(dataset=train_dataset, batch_size=2, shuffle=False, collate_fn=pad_collate_fn)
    texts, labels, lengths = next(iter(train_dataset))
    print(texts)
    print(labels)
    print(lengths)

    # Print the batch as text to verify correct labels
    for i in range(texts.size(0)):
        text_tokens = [train_dataset.dataset.text_vocab.itos[idx.item()] for idx in texts[i] if idx.item() != 0]
        label_token = train_dataset.dataset.label_vocab.itos[labels[i].item()]
        print(f"Text: {' '.join(text_tokens)}, Label: {label_token}")
