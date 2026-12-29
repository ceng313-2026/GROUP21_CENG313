import torch
import torchaudio.transforms as T
from sklearn.metrics import f1_score
from tqdm import tqdm
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

def normalize_mels(mels_db):
    """Per-sample standardization to stabilize CNN training."""
    mean = mels_db.mean(dim=(2, 3), keepdim=True)
    std = mels_db.std(dim=(2, 3), keepdim=True)
    return (mels_db - mean) / (std + 1e-6)


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    mel_transform,
    amplitude_to_db,
    scaler=None,
    use_spec_augment=True,
    use_mixup=True,
    mixup_alpha=0.4,
    mixup_prob=0.5,
):
    model.train()

    running_loss = torch.zeros((), device=device)
    all_preds = []
    all_labels = []

    freq_masking = T.FrequencyMasking(freq_mask_param=15).to(device)
    time_masking = T.TimeMasking(time_mask_param=35).to(device)

    amp_enabled = device.type == "cuda"

    pbar = tqdm(dataloader, desc="Training")

    for waveforms, labels in pbar:

        # Transfer data asynchronously
        waveforms = waveforms.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Mel spectrogram and SpecAugment
        with torch.no_grad():
            mels = mel_transform(waveforms)
            mels_db = amplitude_to_db(mels)
            mels_db = normalize_mels(mels_db)

            if use_spec_augment:
                mels_db = freq_masking(mels_db)
                mels_db = time_masking(mels_db)

        # Mixup
        apply_mixup = use_mixup and (np.random.rand() < mixup_prob)

        if apply_mixup:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(mels_db.size(0), device=device)

            mels_db = (
                lam * mels_db +
                (1.0 - lam) * mels_db[perm]
            )

            labels_a = labels
            labels_b = labels[perm]

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled
        ):
            outputs = model(mels_db)

        # Loss
        if apply_mixup:
            loss = (
                lam * criterion(outputs.float(), labels_a)
                + (1.0 - lam) * criterion(outputs.float(), labels_b)
            )
        else:
            loss = criterion(outputs.float(), labels)

        # Backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

        # Accumulate loss on GPU
        running_loss += loss.detach()

        # Accumulate predictions and labels on GPU
        with torch.no_grad():
            preds = outputs.detach().argmax(dim=1)

            all_preds.append(preds)
            all_labels.append(labels)

    # Transfer results to CPU only once per epoch
    all_preds = torch.cat(all_preds).cpu().numpy()
    all_labels = torch.cat(all_labels).cpu().numpy()

    epoch_loss = (running_loss / len(dataloader)).item()

    epoch_acc = (all_preds == all_labels).mean()

    epoch_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_acc, epoch_f1


def evaluate(model, dataloader, criterion, device, mel_transform, amplitude_to_db):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation")
        for waveforms, labels in pbar:
            waveforms = waveforms.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            mels = mel_transform(waveforms)
            mels_db = amplitude_to_db(mels)
            mels_db = normalize_mels(mels_db)

            outputs = model(mels_db)
            loss = criterion(outputs.float(), labels)

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return epoch_loss, epoch_acc, epoch_f1   
    
    
import torchaudio
import torch.nn.functional as F
import os


def evaluate_chunked(
    model,
    val_df,
    audio_dir,
    device,
    mel_transform,
    amplitude_to_db,
    sample_rate=32000,
    chunk_duration=5,
    max_chunks=12,
):
    """
    Evaluates validation audio files by splitting them into consecutive 5-second
    chunks and applying Max Pooling over chunk logits (or probabilities).
    """
    model.eval()
    chunk_samples = sample_rate * chunk_duration
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Chunked Val"):
            filepath = os.path.join(audio_dir, row["filename"])
            label = row["label_id"]

            waveform, sr = torchaudio.load(filepath)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if sr != sample_rate:
                resampler = torchaudio.transforms.Resample(sr, sample_rate)
                waveform = resampler(waveform)

            total_len = waveform.shape[1]
            chunks = []

            if total_len <= chunk_samples:
                pad_len = chunk_samples - total_len
                chunks.append(F.pad(waveform, (0, pad_len)))
            else:
                for start in range(0, total_len, chunk_samples):
                    chunk = waveform[:, start : start + chunk_samples]
                    if chunk.shape[1] < chunk_samples:
                        # Skip very short tail (< 1s) if we already have chunks
                        if len(chunks) > 0 and chunk.shape[1] < sample_rate:
                            continue
                        chunk = F.pad(chunk, (0, chunk_samples - chunk.shape[1]))
                    chunks.append(chunk)
                    if len(chunks) >= max_chunks:
                        break

            # Stack chunks into a single batch: (num_chunks, 1, chunk_samples)
            batch = torch.stack(chunks, dim=0).to(device)
            mels = mel_transform(batch)
            mels_db = amplitude_to_db(mels)
            mels_db = normalize_mels(mels_db)

            logits = model(mels_db)
            probs = torch.softmax(logits, dim=1)

            # Max pooling across all chunks for this audio file
            max_probs, _ = probs.max(dim=0)
            pred = torch.argmax(max_probs).item()

            all_preds.append(pred)
            all_labels.append(label)

    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, macro_f1



def evaluate_ensemble_chunked(
    models_list,
    weights,
    val_df,
    audio_dir,
    device,
    mel_transform,
    amplitude_to_db,
    num_classes=206,
    sample_rate=32000,
    chunk_duration=5,
    max_chunks=12,
):
    """
    Evaluates an ensemble of models on validation audio files using
    5-second chunking, weighted probability averaging, and Max Pooling.
    Returns Accuracy, Macro-F1, Macro ROC-AUC, predictions, labels, and probabilities.
    """
    for m in models_list:
        m.eval()

    chunk_samples = sample_rate * chunk_duration
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Ensemble Chunked Val"):
            filepath = os.path.join(audio_dir, row["filename"])
            label = row["label_id"]

            waveform, sr = torchaudio.load(filepath)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if sr != sample_rate:
                resampler = torchaudio.transforms.Resample(sr, sample_rate)
                waveform = resampler(waveform)

            total_len = waveform.shape[1]
            chunks = []

            if total_len <= chunk_samples:
                chunks.append(F.pad(waveform, (0, chunk_samples - total_len)))
            else:
                for start in range(0, total_len, chunk_samples):
                    chunk = waveform[:, start : start + chunk_samples]
                    if chunk.shape[1] < chunk_samples:
                        if len(chunks) > 0 and chunk.shape[1] < sample_rate:
                            continue
                        chunk = F.pad(chunk, (0, chunk_samples - chunk.shape[1]))
                    chunks.append(chunk)
                    if len(chunks) >= max_chunks:
                        break

            batch = torch.stack(chunks, dim=0).to(device)
            mels = mel_transform(batch)
            mels_db = amplitude_to_db(mels)
            mels_db = normalize_mels(mels_db)

            ensemble_probs = None
            for m, w in zip(models_list, weights):
                logits = m(mels_db)
                probs = torch.softmax(logits, dim=1) * w
                ensemble_probs = probs if ensemble_probs is None else ensemble_probs + probs

            max_probs, _ = ensemble_probs.max(dim=0)
            pred = torch.argmax(max_probs).item()

            all_preds.append(pred)
            all_labels.append(label)
            all_probs.append(max_probs.cpu().numpy())

    all_probs = np.vstack(all_probs)
    all_labels_arr = np.array(all_labels)

    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # Compute BirdCLEF official metric: Macro ROC-AUC (one-vs-rest)
    y_true_onehot = np.eye(num_classes)[all_labels_arr]
    class_aucs = []
    for c in range(num_classes):
        if y_true_onehot[:, c].sum() > 0:
            class_aucs.append(roc_auc_score(y_true_onehot[:, c], all_probs[:, c]))
    macro_roc_auc = float(np.mean(class_aucs))

    return acc, macro_f1, macro_roc_auc, all_preds, all_labels, all_probs