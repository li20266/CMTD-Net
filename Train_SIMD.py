from torch.amp import autocast, GradScaler
from DataLoader.loader_3D import *
from model.SIMD_Net import *
from utils import *
from config import *



if __name__ == '__main__':
    ce = nn.CrossEntropyLoss()
    trainset = NSCLCDataset(root_dir=root_dir, mode='train')
    valset = NSCLCDataset(root_dir=root_dir, mode='val')
    trainLoader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    valLoader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    net = SIMD().to(device)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=0.000, betas=(0.9, 0.999), amsgrad=False, eps=0.00000001)
    scaler = GradScaler(enabled=amp)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_num_epochs, eta_min=lr * 0.01)

    best_acc = 0.3
    best_auc = 0.3
    accum_step = 0
    for epoch in range(0, train_num_epochs):
        epoch_loss = 0.0
        for data, label, mask, is_box in trainLoader:
            data = data.to(device)
            mask = mask.to(device)
            label = label.to(device).long()
            is_box = is_box.to(device)

            with autocast(enabled=amp, device_type=device):
                result, loss = net(data,mask,is_box,label)
                loss = loss + ce(result[0], label[:,0]) + ce(result[1], label[:,1])

            loss = loss / gradient_accumulate_every
            scaler.scale(loss).backward()
            accum_step += 1
            if accum_step % gradient_accumulate_every == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                accum_step = 0
            epoch_loss += loss.item() * gradient_accumulate_every
        scheduler.step()
        print(f'{epoch}: loss:{epoch_loss/len(trainLoader)}')
        print('current lr:', optimizer.param_groups[0]['lr'])

        if (epoch % 10 ==0) or epoch > 100:
            net.eval()
            result_stage = []
            result_sub = []
            label_all = []
            for data, label, mask, is_box in valLoader:
                with torch.no_grad():
                    label = label.to(device).long()
                    data = data.to(device)
                    mask = mask.to(device)
                    is_box = is_box.to(device)
                    result = net.test(data, mask, is_box)

                    label_all.append(label)
                    result_stage.append(result[0])
                    result_sub.append(result[1])
            label_all = torch.cat(label_all, dim=0)
            result_stage = torch.cat(result_stage, dim=0)
            result_sub = torch.cat(result_sub, dim=0)
            metr_stage = evalute(label_all[:, 0], result_stage.softmax(-1))
            metr_sub = evalute(label_all[:, 1], result_sub.softmax(-1))
            print(f'acc_stage:{metr_stage[0]}, acc_sub:{metr_sub[0]}')

            if (metr_stage[3]+metr_sub[3])/2.0 > best_acc:
                best_f1 = (metr_stage[3]+metr_sub[3])/2.0
                print(f'best_stage_f1:{metr_stage[3]}, best_sub_f1:{metr_sub[3]}')
                params = {
                    'step': epoch,
                    'model': net.state_dict(),
                    'scaler': scaler.state_dict(),
                }
                save_best_model(params, epoch, metr_stage[3], results_folder, metr_sub[3])

            net.train()
    print('training completed')
