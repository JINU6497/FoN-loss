import torch
from torch.utils.data import Dataset, DataLoader

from collator import CLDataCollator


class TimeDataset(Dataset):
    def __init__(self, data, return_index=False):
        super().__init__()
        self.data = []
        self.orig_idx = []           # SoftCLT: row index in the prepared training array
        self.return_index = return_index
        for n, instance in enumerate(data):
            values, times, mask = instance
            if len(values) == len(times) and len(times) == len(mask) and len(values) >= 2:
                self.data.append(instance)
                self.orig_idx.append(n)
                
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if self.return_index:
            return self.data[index], self.orig_idx[index]
        return self.data[index]


def generate_irregular_samples(data, input_dim):
    combined_data = []
    max_len = 0
    for i in range(data.shape[0]):
        zero_time_indices_list = torch.where(data[i, :, -1][1:] == 0)[0]
        curr_len = zero_time_indices_list[0].item() + 1 if len(zero_time_indices_list) else data.shape[1]
        max_len = max(max_len, curr_len)
        values = data[i, :curr_len, : input_dim]
        times = data[i, :curr_len, -1]
        mask = data[i, :curr_len, input_dim: 2 * input_dim]
        single_data = [values, times, mask]
        combined_data.append(single_data)
    return combined_data, max_len


def generate_batches(X_train, X_val, args, clustering):
    
    input_dim = (X_train.shape[2] - 1) // 2
    if clustering:
        input_dim += 1

    X_train, train_max_len = generate_irregular_samples(X_train, input_dim)
    max_len = train_max_len
    
    pretrain_data = TimeDataset(X_train, return_index=getattr(args, 'softclt_on', False))

    train_cl_collator = CLDataCollator(max_len=max_len, args=args)

    batch_size = min(min(len(pretrain_data), args.batch_size), 256)
    
    train_dataloader = DataLoader(pretrain_data, batch_size=batch_size, shuffle=True, collate_fn=train_cl_collator,
                                  num_workers=2, pin_memory=True)

    data_objects = {"train_dataloader": train_dataloader,
                    "input_dim": input_dim,
                    "max_len": max_len,
                    "n_train_batches": len(train_dataloader),
                    }

    return data_objects


def get_unlabeled_pretrain_data(X_train, args, clustering=False):
    X_train = torch.from_numpy(X_train)
    print('X_train: ' + str(X_train.shape))
    data_objects = generate_batches(X_train, None, args, clustering)

    return data_objects
