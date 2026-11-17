import torch


batch_size = 4
train_num_epochs     = 800
gradient_accumulate_every = 2
amp                 = True
ema_decay           = 0.995
step_start_ema      = 2000
update_ema_every    = 10
save_and_sample_every = 50
results_folder      = "./checkpoints"
max_grad_norm       = 1.0
device              = 'cuda:0' if torch.cuda.is_available() else 'cpu'
root_dir = "./data"
lr = 1e-4
