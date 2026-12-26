import torch
import torchaudio.transforms as T
from sklearn.metrics import f1_score
from tqdm import tqdm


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
):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    freq_masking = T.FrequencyMasking(freq_mask_param=15).to(device)
    time_masking = T.TimeMasking(time_mask_param=35).to(device)

    pbar = tqdm(dataloader, desc="Training")
    for waveforms, labels in pbar:
        waveforms = waveforms.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=(scaler is not None)):
            mels = mel_transform(waveforms)
            mels_db = amplitude_to_db(mels)

            if use_spec_augment:
                mels_db = freq_masking(mels_db)
                mels_db = time_masking(mels_db)

            outputs = model(mels_db)
            loss = criterion(outputs, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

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

            outputs = model(mels_db)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return epoch_loss, epoch_acc, epoch_f1